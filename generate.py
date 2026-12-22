"""Harmonize every scan of a prepared data set.

  python generate.py --data data --out outputs/argent                      the paper's weights
  python generate.py --data data --out outputs/mine --weights runs/argent/step_060000

Writes <out>/<id>.nii.gz: the brain in the target site's look, on the scan's own 1 mm grid. Every scan gets its own noise,
numbered by its row among the training and validation scans or among the test scans, as in the paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from argent import Argent
from argent.inputs import place
from argent.model import draw_noise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the folder prepare.py wrote")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="folder with argent.safetensors and config.json (default: the paper's)")
    p.add_argument("--vae", help="NVIDIA's autoencoder_v2.pt (default: downloaded from Hugging Face)")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    index = pd.read_csv(args.data / "index.csv")
    index["noise"] = args.seed * 100_000 + index.groupby(index["split"] == "test").cumcount()
    index = index[index["split"].isin(args.splits)]
    index = index[[not (args.out / f"{s}.nii.gz").exists() for s in index["subject_id"]]]  # a rerun continues
    args.out.mkdir(parents=True, exist_ok=True)
    model = Argent.load(args.weights, args.vae, args.device)
    for start in range(0, len(index), args.batch):
        rows = index.iloc[start:start + args.batch]
        maps, rank = (torch.from_numpy(np.stack([np.load(args.data / kind / f"{s}.npy") for s in rows["subject_id"]]))
                      for kind in ("maps", "rank"))
        z = model.generate(maps, rank, torch.stack([draw_noise(s) for s in rows["noise"]]), args.temperature)
        for row, latent in zip(rows.itertuples(), z):
            mask = nib.load(args.data / "mask" / f"{row.subject_id}.nii.gz")
            image = place(model.decode(latent[None])[0].cpu().numpy(), (row.x0, row.y0, row.z0), mask.shape)
            nib.save(nib.Nifti1Image(image * np.asarray(mask.dataobj), mask.affine), args.out / f"{row.subject_id}.nii.gz")
        print(f"{min(start + args.batch, len(index))}/{len(index)} scans", flush=True)


if __name__ == "__main__":
    main()
