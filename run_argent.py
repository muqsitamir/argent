"""Harmonize one T1-weighted brain scan with ARGENT.

  1. Segment it with FastSurfer (https://github.com/Deep-MI/FastSurfer):
       run_fastsurfer.sh --t1 scan.nii.gz --sid scan --sd segmentations --seg_only
  2. Redraw it:
       python run_argent.py --t1 scan.nii.gz --seg segmentations/scan/mri/aparc.DKTatlas+aseg.deep.mgz --out argent.nii.gz

The output is the brain at 1 mm in the style of ABIDE I's NYU site, in the scan's own space. Research use only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from argent import Argent, prepare_scan
from argent.model import draw_noise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t1", required=True, help="T1-weighted scan of the whole head (NIfTI or MGZ)")
    p.add_argument("--seg", required=True, help="FastSurfer's aparc.DKTatlas+aseg.deep.mgz for that scan")
    p.add_argument("--out", required=True, help="where to write the new scan (.nii.gz)")
    p.add_argument("--seed", type=int, default=0, help="another seed draws other fine detail; give every scan its own")
    p.add_argument("--temperature", type=float, default=1.0, help="the paper uses 1")
    p.add_argument("--weights", type=Path, help="folder with argent.safetensors and config.json (default: the paper's)")
    p.add_argument("--vae", help="NVIDIA's autoencoder_v2.pt (default: downloaded from Hugging Face)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    scan = prepare_scan(args.t1, args.seg)
    model = Argent.load(args.weights, args.vae, args.device)
    z = model.generate(torch.from_numpy(scan.maps)[None], torch.from_numpy(scan.rank)[None], draw_noise(args.seed)[None],
                       args.temperature)
    image = model.decode(z)[0].cpu().numpy() * scan.mask
    nib.save(nib.Nifti1Image(scan.from_box(image.astype(np.float32)), scan.affine), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
