"""Is the anatomy still the same? AssemblyNet segments the original scan and a method's output into 133 structures, and the
two segmentations are compared inside the brain mask.

  1. python evaluation/anatomy.py heads --data data --name argent --scans outputs/argent
       AssemblyNet expects a whole head, so this puts the output's brain into the original scan's head, scaled by one factor
       to the original brain's median: data/heads/argent/<id>.nii.gz. Without --scans: the original scans (--name original).
  2. Segment both folders with AssemblyNet (https://github.com/volBrain-net/AssemblyNet), for example
       docker run --rm --gpus all -v $PWD/data/heads/argent:/data -v $PWD/data/assemblynet/argent:/data_out \\
           volbrain/assemblynet:1.0.0 -recursive -no-pdf-report /data/ /data_out/
  3. python evaluation/anatomy.py score --data data --names argent haca3
       For every method: the median over scans of the mean Dice over structures and over tissues, of the size of the volume
       change and of the change in cerebrospinal fluid, and the paired difference of the first method to the others.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

CSF = 1  # AssemblyNet's tissue label


def head(job: tuple) -> None:
    data, scans, name, subject = job
    image = nib.load(data / "scan" / f"{subject}.nii.gz")
    whole = np.asarray(image.dataobj, dtype=np.float32)
    if scans is not None:
        mask = np.asarray(nib.load(data / "mask" / f"{subject}.nii.gz").dataobj) > 0
        x = np.asarray(nib.load(scans / f"{subject}.nii.gz").dataobj, dtype=np.float32)
        if x.shape != whole.shape:
            raise ValueError(f"{subject}: the output is not on the scan's own 1 mm grid")
        whole = np.where(mask, x * (np.median(whole[mask]) / np.median(x[mask & (x > 0)])), whole)
    nib.save(nib.Nifti1Image(whole.astype(np.float32), image.affine), data / "heads" / name / f"{subject}.nii.gz")


def heads(args: argparse.Namespace) -> None:
    index = pd.read_csv(args.data / "index.csv")
    index = index[(index["split"] == args.split) & (index["site"] != args.target)]
    (args.data / "heads" / args.name).mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        pool.map(head, [(args.data, args.scans, args.name, s) for s in index["subject_id"]])
    print(f"{args.name}: {len(index)} heads")


def labels(folder: Path, kind: str, subject: str) -> np.ndarray:
    found = sorted(folder.rglob(f"native_{kind}_{subject}.nii*"))
    if not found:
        raise FileNotFoundError(f"no native_{kind}_{subject} in {folder}")
    return np.asarray(nib.load(found[0]).dataobj).astype(np.int64)


def agreement(reference: np.ndarray, output: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dice and signed relative volume change of every label in the reference, and those labels."""
    n = int(max(reference.max(), output.max())) + 1
    both = np.bincount(reference * n + output, minlength=n * n).reshape(n, n)
    here = np.unique(reference[reference > 0])
    a, b = both.sum(1)[here], both.sum(0)[here]
    return 2 * np.diag(both)[here] / (a + b), (b - a) / a, here


def one_scan(job: tuple) -> list[dict]:
    data, names, subject = job
    mask = np.asarray(nib.load(data / "mask" / f"{subject}.nii.gz").dataobj) > 0
    folder = data / "assemblynet"
    reference = {kind: labels(folder / "original", kind, subject)[mask] for kind in ("structures", "tissues")}
    rows = []
    for name in names:
        dice, volume, _ = agreement(reference["structures"], labels(folder / name, "structures", subject)[mask])
        tissues = labels(folder / name, "tissues", subject)[mask]
        tissue_dice, tissue_volume, which = agreement(reference["tissues"], tissues)
        rows.append({"name": name, "subject_id": subject,
                     "structure Dice": dice.mean(), "tissue Dice": tissue_dice.mean(),
                     "volume change (%)": 100 * np.median(np.abs(volume)),
                     "CSF change (%)": 100 * float(tissue_volume[which == CSF][0])})
    return rows


def score(args: argparse.Namespace) -> None:
    subjects = sorted(f.name.removesuffix(".gz").removesuffix(".nii").split("_", 2)[2]
                      for f in (args.data / "assemblynet/original").rglob("native_tissues_*.nii*"))
    with Pool(args.workers) as pool:
        table = pd.DataFrame([r for rows in pool.imap(one_scan, [(args.data, args.names, s) for s in subjects]) for r in rows])
    table.to_csv(args.data / "anatomy.csv", index=False)
    print(f"medians over {len(subjects)} scans")
    print(table.groupby("name", sort=False).median(numeric_only=True).round(3).to_string())
    dice = table.pivot(index="subject_id", columns="name", values="structure Dice")
    draws = np.random.default_rng(0).integers(0, len(dice), (2000, len(dice)))
    for name in args.names[1:]:
        d = (dice[args.names[0]] - dice[name]).to_numpy()
        low, high = np.percentile(np.median(d[draws], 1), [2.5, 97.5])
        print(f"structure Dice, {args.names[0]} minus {name}: {np.median(d):+.4f} [{low:+.4f}, {high:+.4f}]")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    a, b = (sub.add_parser(s) for s in ("heads", "score"))
    for q in (a, b):
        q.add_argument("--data", type=Path, required=True, help="the folder prepare.py wrote")
        q.add_argument("--workers", type=int, default=8)
    a.add_argument("--name", required=True)
    a.add_argument("--scans", type=Path, help="folder of <id>.nii.gz (leave out for the original scans)")
    a.add_argument("--split", default="test")
    a.add_argument("--target", default="NYU", help="the target site's own scans are left out")
    b.add_argument("--names", nargs="+", required=True)
    args = p.parse_args()
    {"heads": heads, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
