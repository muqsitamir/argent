"""From raw T1 scans to everything ARGENT is trained and evaluated on.

  1. python prepare.py scans --table scans.csv --data data
       scans.csv has one row per scan: subject_id, site, split (train, val or test) and t1 (the raw scan's path).
       Writes data/scan/<id>.nii.gz, the whole head at 1 mm in [0, 1], and data/index.csv.
  2. Segment every data/scan/<id>.nii.gz with FastSurfer:
       run_fastsurfer.sh --t1 $PWD/data/scan/<id>.nii.gz --sid <id> --sd $PWD/data/fastsurfer --seg_only --vox_size 1
  3. python prepare.py inputs --data data
       Writes data/mask/<id>.nii.gz  the brain mask, on the scan's 1 mm grid
              data/maps/<id>.npy     tissue maps, uint8 x 255, [10, 96, 112, 96]
              data/rank/<id>.npy     local rank, uint8 x 255, [192, 224, 192]
              data/latent/<id>.npy   the autoencoder's latent, float16, [4, 48, 56, 48]
       Harmonizing needs no latents: --no-latents skips them.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from argent.inputs import inputs_from, to_1mm
from argent.model import build_vae, encode, nvidia_vae

SEG = "mri/aparc.DKTatlas+aseg.deep.mgz"


def save(x: np.ndarray, affine: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(x, affine), path)


def one_scan(job: tuple[str, str, Path]) -> None:
    subject, t1, data = job
    torch.set_num_threads(1)
    save(*to_1mm(nib.load(t1)), data / "scan" / f"{subject}.nii.gz")


def scans(args: argparse.Namespace) -> None:
    table = pd.read_csv(args.table)
    names = sorted(table["site"].unique())
    table["site_id"] = table["site"].map(names.index)
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap(one_scan, [(r.subject_id, r.t1, args.data) for r in table.itertuples()]), 1):
            if i % 50 == 0 or i == len(table):
                print(f"{i}/{len(table)} scans", flush=True)
    table[["subject_id", "site", "site_id", "split"]].to_csv(args.data / "index.csv", index=False)


def inputs(args: argparse.Namespace) -> None:
    index = pd.read_csv(args.data / "index.csv")
    for kind in ("maps", "rank", "latent"):
        (args.data / kind).mkdir(exist_ok=True)
    vae = None
    if not args.no_latents:
        vae = build_vae(args.vae or nvidia_vae(), half_norm=args.device.startswith("cuda")).to(args.device)
        torch.manual_seed(0)
    for i, subject in enumerate(index["subject_id"], 1):
        image = nib.load(args.data / "scan" / f"{subject}.nii.gz")
        scan = inputs_from(image.get_fdata(dtype=np.float32), image.affine,
                           nib.load(args.data / "fastsurfer" / subject / SEG), args.device)
        save(scan.from_box(scan.mask.astype(np.uint8)), scan.affine, args.data / "mask" / f"{subject}.nii.gz")
        np.save(args.data / "maps" / f"{subject}.npy", scan.maps)
        np.save(args.data / "rank" / f"{subject}.npy", scan.rank)
        index.loc[i - 1, ["x0", "y0", "z0"]] = scan.offset
        if vae is not None:
            z = encode(vae, torch.from_numpy(scan.to_box(scan.t1)).to(args.device)[None])[0]
            np.save(args.data / "latent" / f"{subject}.npy", z.cpu().numpy().astype(np.float16))
        if i % 50 == 0 or i == len(index):
            print(f"{i}/{len(index)} scans", flush=True)
    index.astype({"x0": int, "y0": int, "z0": int}).to_csv(args.data / "index.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    a = sub.add_parser("scans", help="raw scans to 1 mm")
    a.add_argument("--table", required=True)
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--workers", type=int, default=8)
    b = sub.add_parser("inputs", help="tissue maps, local rank and latents")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--no-latents", action="store_true")
    b.add_argument("--vae", help="NVIDIA's autoencoder_v2.pt (default: downloaded from Hugging Face)")
    b.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    {"scans": scans, "inputs": inputs}[args.step](args)


if __name__ == "__main__":
    main()
