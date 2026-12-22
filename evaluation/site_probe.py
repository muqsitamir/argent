"""How much of the scanning site is left in a method's outputs? A 3D ResNet-18 is trained to name the site from the outputs
and scored by its balanced accuracy on held-out scans. Lower is better; chance is 1 over the number of sites.

  1. python evaluation/site_probe.py volumes --data data --name argent --scans outputs/argent
       Writes data/probe/argent_2mm.npy (the brain at 2 mm) and data/probe/argent_1mm.npy (the 1 mm texture: the image minus
       its Gaussian blur, in the middle of the brain). Make --name original --scans data/scan first: every method is scaled
       to the originals' intensity by one factor. --name mask (without --scans) gives the brain mask alone, the floor.
  2. python evaluation/site_probe.py train --data data --name argent --size 1mm --seed 1
       Writes data/probe/argent_1mm_seed1.csv (each held-out scan's site and the probe's answer) and the probe's weights.
  3. python evaluation/site_probe.py compare --data data --names argent haca3 --size 1mm --split test
       The mean over the seeds with a 95% interval over scans, and the paired difference to the first method.

The outputs must cover all splits and lie on the scans' own 1 mm grid; everything outside the brain mask is set to zero.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

GRID, SMALL = (192, 224, 192), (96, 112, 96)
MIDDLE = tuple(slice((g - s) // 2, (g + s) // 2) for g, s in zip(GRID, SMALL))


# ---------------------------------------------------------------- the probe's inputs

def to_box(x: np.ndarray, offset) -> np.ndarray:
    out = np.zeros(GRID, x.dtype)
    whole = tuple(slice(max(o, 0), min(o + g, n)) for o, g, n in zip(offset, GRID, x.shape))
    out[tuple(slice(w.start - o, w.stop - o) for w, o in zip(whole, offset))] = x[whole]
    return out


def average_2mm(x: np.ndarray) -> np.ndarray:
    return x.reshape(96, 2, 112, 2, 96, 2).mean((1, 3, 5))


def texture(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The image minus its blur (sigma 1 voxel, taken inside the mask so the brain's edge adds nothing)."""
    m = mask.astype(np.float32)
    blur = ndimage.gaussian_filter(x * m, 1.0) / np.maximum(ndimage.gaussian_filter(m, 1.0), 1e-3)
    return ((x - blur) * m)[MIDDLE]


def one_scan(job: tuple) -> tuple:
    data, scans, subject, offset = job
    mask = np.asarray(nib.load(data / "mask" / f"{subject}.nii.gz").dataobj) > 0
    if scans is None:
        return average_2mm(to_box(mask.astype(np.float32), offset)), None, 1.0
    x = np.asarray(nib.load(scans / f"{subject}.nii.gz").dataobj, dtype=np.float32)
    if x.shape != mask.shape:
        raise ValueError(f"{subject}: the output is not on the scan's own 1 mm grid")
    level = float(np.percentile(x[mask], 99))
    x, mask = to_box(x, offset), to_box(mask, offset)
    return average_2mm(x * mask), texture(x, mask), level


def volumes(args: argparse.Namespace) -> None:
    index, out = pd.read_csv(args.data / "index.csv"), args.data / "probe"
    out.mkdir(exist_ok=True)
    jobs = [(args.data, args.scans, r.subject_id, (r.x0, r.y0, r.z0)) for r in index.itertuples()]
    with Pool(args.workers) as pool:
        coarse, fine, levels = zip(*pool.imap(one_scan, jobs, chunksize=4))
    scale = 1.0
    if args.scans is not None:
        level = float(np.median(np.array(levels)[index["split"] == "train"]))
        if args.name == "original":
            (out / "level.txt").write_text(f"{level}\n")
        scale = float((out / "level.txt").read_text()) / level
        np.save(out / f"{args.name}_1mm.npy", (np.stack(fine) * scale).astype(np.float16))
    np.save(out / f"{args.name}_2mm.npy", (np.stack(coarse) * scale).astype(np.float16))
    print(f"{args.name}: {len(index)} scans, scaled by {scale:.4g}")


# ---------------------------------------------------------------- the probe

def resnet18(outputs: int) -> nn.Module:
    """MONAI's 3D ResNet-18 with group normalization: batches of eight are too small for batch statistics."""
    from monai.networks.nets import resnet18 as build

    def swap(module: nn.Module) -> nn.Module:
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm3d):
                setattr(module, name, nn.GroupNorm(8, child.num_features))
            else:
                swap(child)
        return module

    return swap(build(spatial_dims=3, n_input_channels=1, num_classes=outputs))


def precision(device: torch.device) -> torch.dtype:
    """bfloat16 where the GPU has it, float16 on older ones."""
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def read(x: np.ndarray, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(x[rows].astype(np.float32))[:, None].to(device)


def augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """A random left-right flip and a shift of up to four voxels."""
    if rng.random() < 0.5:
        x = x.flip(2)
    return torch.roll(x, shifts=tuple(int(s) for s in rng.integers(-4, 5, 3)), dims=(2, 3, 4))


def fit(model: nn.Module, x: np.ndarray, draw, loss_of, steps: int, rng: np.random.Generator) -> None:
    """Train ``model`` on batches of the rows that ``draw()`` gives, with the loss ``loss_of(output, rows)``."""
    device = next(model.parameters()).device
    dtype = precision(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    model.train()
    losses, tic = [], time.time()
    for step in range(1, steps + 1):
        rows = np.sort(draw())
        batch = augment(read(x, rows, device), rng)
        with torch.autocast("cuda", dtype=dtype):
            output = model(batch)
        loss = loss_of(output.float(), rows)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        losses.append(loss.item())
        if step % 500 == 0 or step == steps:
            seconds = (time.time() - tic) / step
            print(f"step {step}/{steps} loss {np.mean(losses[-500:]):.3f} ({seconds:.2f} s a step)", flush=True)


@torch.no_grad()
def answers(model: nn.Module, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(rows), 8):
        with torch.autocast("cuda", dtype=precision(device)):
            out.append(model(read(x, rows[i:i + 8], device)).float().cpu().numpy())
    return np.concatenate(out)


def balanced_accuracy(truth: np.ndarray, answer: np.ndarray) -> float:
    return float(np.mean([np.mean(answer[truth == c] == c) for c in np.unique(truth)]))


def train(args: argparse.Namespace) -> None:
    index, name = pd.read_csv(args.data / "index.csv"), f"{args.name}_{args.size}"
    x, site = np.load(args.data / "probe" / f"{name}.npy", mmap_mode="r"), index["site_id"].to_numpy()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = resnet18(int(site.max()) + 1).cuda()
    of_site = {int(s): np.where((index["split"] == "train") & (site == s))[0] for s in np.unique(site)}
    # a random site first, then one of its scans, so that large sites do not dominate
    fit(model, x, lambda: np.array([rng.choice(of_site[int(s)]) for s in rng.choice(list(of_site), 8)]),
        lambda output, rows: F.cross_entropy(output, torch.from_numpy(site[rows]).cuda()), args.steps, rng)
    rows = np.where(index["split"] != "train")[0]
    table = index.loc[rows, ["subject_id", "site", "site_id", "split"]].assign(answer=answers(model, x, rows).argmax(1))
    table.to_csv(args.data / "probe" / f"{name}_seed{args.seed}.csv", index=False)
    torch.save(model.state_dict(), args.data / "probe" / f"{name}_seed{args.seed}.pt")
    for split, t in table.groupby("split"):
        print(f"{name} seed {args.seed}, {split}: balanced accuracy "
              f"{balanced_accuracy(t['site_id'].to_numpy(), t['answer'].to_numpy()):.3f}")


# ---------------------------------------------------------------- the comparison

def compare(args: argparse.Namespace) -> None:
    def load(name: str) -> tuple[np.ndarray, np.ndarray]:
        tables = [pd.read_csv(args.data / "probe" / f"{name}_{args.size}_seed{s}.csv") for s in args.seeds]
        tables = [t[t["split"] == args.split].sort_values("subject_id") for t in tables]
        return tables[0]["site_id"].to_numpy(), np.stack([t["answer"] for t in tables])

    def score(answer: np.ndarray, rows: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy(site[rows], a[rows]) for a in answer]))

    site, first = load(args.names[0])
    draws = np.random.default_rng(0).integers(0, len(site), (2000, len(site)))
    everyone = np.arange(len(site))
    first_draws = np.array([score(first, d) for d in draws])
    for name in args.names:
        _, answer = load(name)
        here = np.array([score(answer, d) for d in draws])
        low, high = np.percentile(here, [2.5, 97.5])
        line = f"{name:20s} {score(answer, everyone):.3f} [{low:.3f}, {high:.3f}]"
        if name != args.names[0]:
            low, high = np.percentile(here - first_draws, [2.5, 97.5])
            difference = score(answer, everyone) - score(first, everyone)
            line += f"   minus {args.names[0]} {difference:+.3f} [{low:+.3f}, {high:+.3f}]"
        print(line)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    a, b, c = (sub.add_parser(s) for s in ("volumes", "train", "compare"))
    for q in (a, b, c):
        q.add_argument("--data", type=Path, required=True, help="the folder prepare.py wrote")
    a.add_argument("--name", required=True)
    a.add_argument("--scans", type=Path, help="folder of <id>.nii.gz (leave out for the mask alone)")
    a.add_argument("--workers", type=int, default=8)
    b.add_argument("--name", required=True)
    b.add_argument("--size", choices=["2mm", "1mm"], default="2mm")
    b.add_argument("--seed", type=int, default=1, help="the paper averages seeds 1, 2 and 3")
    b.add_argument("--steps", type=int, default=15_000)
    c.add_argument("--names", nargs="+", required=True)
    c.add_argument("--size", choices=["2mm", "1mm"], default="2mm")
    c.add_argument("--split", choices=["val", "test"], default="test")
    c.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = p.parse_args()
    {"volumes": volumes, "train": train, "compare": compare}[args.step](args)


if __name__ == "__main__":
    main()
