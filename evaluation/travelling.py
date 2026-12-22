"""Do two scans of one person look alike after harmonization? Every pair of a person's scans is compared, on two different
scanners and on the same scanner. The excess, scanner pairs minus rescan pairs, is what the scanner adds.

  python evaluation/travelling.py --data onharmony --visits visits.csv --scans outputs/argent --name argent

Prepare the scans first (prepare.py, any site and split). visits.csv has subject_id (the scan), person, scanner, visit
(1, 2, ... on that scanner) and reference (the scan all scans of that person are aligned to). The rigid alignment is always
estimated on the original scans and kept in <data>/transforms, so every method is moved alike. Needs SimpleITK.
"""

from __future__ import annotations

import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage


def read(path: Path) -> sitk.Image:
    return sitk.ReadImage(str(path), sitk.sitkFloat32)


def like(x: np.ndarray, image: sitk.Image) -> sitk.Image:
    out = sitk.GetImageFromArray(x.astype(np.float32))
    out.CopyInformation(image)
    return out


def rigid(fixed: sitk.Image, moving: sitk.Image) -> sitk.Transform:
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(32)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.1, 1)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=300,
                                               relaxationFactor=0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1])
    r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetInitialTransform(sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                                            sitk.CenteredTransformInitializerFilter.MOMENTS), inPlace=False)
    return r.Execute(fixed, moving)


def align(job: tuple) -> None:
    """Register an original scan to the person's reference scan, both cut to a slightly enlarged brain."""
    data, scan, reference = job
    out = data / "transforms" / f"{scan}.tfm"
    if out.exists():
        return
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)

    def brain(name: str) -> sitk.Image:
        image, mask = read(data / "scan" / f"{name}.nii.gz"), read(data / "mask" / f"{name}.nii.gz")
        around = ndimage.binary_dilation(sitk.GetArrayFromImage(mask) > 0, iterations=5)
        return like(sitk.GetArrayFromImage(image) * around, image)

    transform = sitk.Euler3DTransform() if scan == reference else rigid(brain(reference), brain(scan))
    sitk.WriteTransform(transform, str(out))


def ssim(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> float:
    """Mean structural similarity in 3D (Gaussian window, sigma 1.5 voxels) inside ``region``."""
    def blur(x: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(x, 1.5, truncate=3.5)

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    s = (2 * ma * mb + 0.01**2) * (2 * cov + 0.03**2) / ((ma**2 + mb**2 + 0.01**2) * (va + vb + 0.03**2))
    return float(s[region].mean())


def person(job: tuple) -> list[dict]:
    """Move all scans of one person onto their reference scan and compare every pair inside both brains."""
    data, scans, visits = job
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    fixed = read(data / "scan" / f"{visits['reference'].iloc[0]}.nii.gz")
    # the grid is shifted by half a voxel, so that the reference scan is interpolated like all the others
    grid = sitk.Image(fixed.GetSize(), sitk.sitkFloat32)
    grid.CopyInformation(fixed)
    grid.SetOrigin(fixed.TransformContinuousIndexToPhysicalPoint((0.5, 0.5, 0.5)))
    moved = {}
    for scan in visits["subject_id"]:
        image, mask = read(scans / f"{scan}.nii.gz"), read(data / "mask" / f"{scan}.nii.gz")
        inside = sitk.GetArrayFromImage(mask) > 0
        x = sitk.GetArrayFromImage(image) * inside
        transform = sitk.ReadTransform(str(data / "transforms" / f"{scan}.tfm"))
        moved[scan] = [sitk.GetArrayFromImage(sitk.Resample(v, grid, transform, sitk.sitkLinear, 0.0))
                       for v in (like(x / np.percentile(x[inside], 99), image), mask)]
    around = np.any([m > 0.5 for _, m in moved.values()], axis=0)
    box = tuple(slice(max(int(i.min()) - 8, 0), int(i.max()) + 9) for i in np.nonzero(around))
    pairs = [("scanner", a, b) for a, b in itertools.combinations(visits.loc[visits["visit"] == 1, "subject_id"], 2)]
    for _, same in visits.groupby("scanner"):
        pairs += [("rescan", a, b) for a, b in itertools.combinations(same["subject_id"], 2)]
    rows = []
    for kind, a, b in pairs:
        (x, m), (y, n) = moved[a], moved[b]
        region = ((m > 0.5) & (n > 0.5))[box]
        rows.append({"person": visits["person"].iloc[0], "kind": kind, "scan_a": a, "scan_b": b,
                     "ssim": ssim(x[box], y[box], region),
                     "squared error (x 1000)": 1000 * float(np.mean((x[box][region] - y[box][region]) ** 2))})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the folder prepare.py wrote")
    p.add_argument("--visits", required=True)
    p.add_argument("--scans", type=Path, required=True, help="folder of <id>.nii.gz (<data>/scan for the original scans)")
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    visits = pd.read_csv(args.visits)
    (args.data / "transforms").mkdir(exist_ok=True)
    with Pool(args.workers) as pool:
        pool.map(align, [(args.data, r.subject_id, r.reference) for r in visits.itertuples()])
        people = [(args.data, args.scans, v) for _, v in visits.groupby("person")]
        pairs = pd.DataFrame([r for rows in pool.imap_unordered(person, people) for r in rows])
    pairs.sort_values(["person", "kind", "scan_a", "scan_b"]).to_csv(args.data / f"pairs_{args.name}.csv", index=False)
    means = pairs.groupby(["kind", "person"]).mean(numeric_only=True)
    print(f"{args.name}: median over people of the mean over each person's pairs")
    print(means.groupby("kind").median().round(3).to_string())
    if "rescan" in means.index:
        excess = (means.loc["scanner"].loc[means.loc["rescan"].index] - means.loc["rescan"])
        draws = np.random.default_rng(0).integers(0, len(excess), (4000, len(excess)))
        for measure in excess:
            v = excess[measure].to_numpy()
            low, high = np.percentile(v[draws].mean(1), [2.5, 97.5])
            print(f"excess in {measure}: {v.mean():.3f} [{low:.3f}, {high:.3f}] over {len(v)} people")


if __name__ == "__main__":
    main()
