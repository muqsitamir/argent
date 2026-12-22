"""Train ARGENT: conditional flow matching from noise to latents, given the tissue maps, the local rank and the site.

  python train.py --data data --out runs/argent

One step: draw four scans (the target site with probability 0.25, otherwise one of the other sites, all equally likely),
pair each with fresh noise, take a point on the straight line between them and regress the line's direction. The averaged
weights are saved every 10,000 steps as <out>/step_<n>/, ready for generate.py --weights. The paper's model is step 60,000
of seed 1: 8.5 hours on an RTX A5000 (24 GB). The GPU should support bfloat16.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from argent.model import LATENT, STEPS, build_unet, condition

CHANNELS, CONDITIONING = (64, 128, 256), 10 * 8 + 64
TIMES = 8  # the held-out loss is averaged over this many fixed times


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the folder prepare.py wrote")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", default="NYU", help="the site to harmonize to")
    p.add_argument("--target-share", type=float, default=0.25)
    p.add_argument("--unknown-site", type=float, default=0.1, help="share of scans trained without their site label")
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--validate-every", type=int, default=2_000)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    index = pd.read_csv(args.data / "index.csv")
    index = index[index["split"].isin(["train", "val"])].reset_index(drop=True)
    latents = np.stack([np.load(args.data / "latent" / f"{s}.npy") for s in index["subject_id"]])  # 1 MB a scan
    site, train = index["site_id"].to_numpy(), (index["split"] == "train").to_numpy()
    n_sites, target = int(site.max()) + 1, int(site[index["site"] == args.target][0])
    of_site = {int(s): np.where(train & (site == s))[0] for s in np.unique(site[train])}
    others = [s for s in of_site if s != target]
    z = torch.from_numpy(latents[train].astype(np.float32))
    mean, std = z.mean((0, 2, 3, 4)), z.std((0, 2, 3, 4))
    config = {"name": "ARGENT", "target_site": args.target, "target_site_id": target, "n_sites": n_sites,
              "channels": CHANNELS, "conditioning_channels": CONDITIONING, "steps": STEPS,
              "latent_mean": mean.tolist(), "latent_std": std.tolist(),
              "autoencoder": "nvidia/NV-Generate-MR models/autoencoder_v2.pt"}
    print(f"{train.sum()} training scans, {(~train).sum()} validation scans, {n_sites} sites", flush=True)

    def load(rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalized latents and the generator's conditioning channels."""
        x = torch.from_numpy(latents[rows].astype(np.float32)).to(device)
        x = (x - mean.to(device)[:, None, None, None]) / std.to(device)[:, None, None, None]
        maps, rank = (torch.from_numpy(np.stack([np.load(args.data / kind / f"{s}.npy") for s in index["subject_id"][rows]]))
                      for kind in ("maps", "rank"))
        return x, condition(maps.to(device), rank.to(device))

    def velocity(model, x, noise, t, labels, cond) -> tuple[torch.Tensor, torch.Tensor]:
        """What the network predicts on the line from the noise to the scan, and the line's direction."""
        at = t[:, None, None, None, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(torch.cat([(1 - at) * noise + at * x, cond], 1), timesteps=t * 1000, class_labels=labels)
        return v.float(), x - noise

    @torch.no_grad()
    def held_out() -> float:
        """The training loss on the validation scans, at fixed times and with fixed noise."""
        losses = []
        t = (torch.arange(TIMES, device=device) + 0.5) / TIMES
        for row in np.where(~train)[0]:
            x, cond = load(np.array([row]))
            noise = torch.randn((TIMES, *LATENT), generator=torch.Generator().manual_seed(int(row))).to(device)
            labels = torch.full((TIMES,), int(site[row]), device=device)
            losses.append(F.mse_loss(*velocity(average, x.expand(TIMES, -1, -1, -1, -1), noise, t, labels,
                                               cond.expand(TIMES, -1, -1, -1, -1))).item())
        return float(np.mean(losses)) if losses else float("nan")

    net = build_unet(n_sites, CHANNELS, CONDITIONING).to(device)
    average = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    args.out.mkdir(parents=True, exist_ok=True)
    log = csv.writer(open(args.out / "log.csv", "w", buffering=1, newline=""))
    log.writerow(["step", "loss", "validation_loss", "seconds_per_step"])
    losses, tic = [], time.time()
    for step in range(1, args.steps + 1):
        rows = np.array([rng.choice(of_site[target]) if rng.random() < args.target_share
                         else rng.choice(of_site[int(rng.choice(others))]) for _ in range(args.batch)])
        x, cond = load(rows)
        labels = torch.from_numpy(site[rows]).to(device)
        labels = torch.where(torch.rand(args.batch, device=device) < args.unknown_site, n_sites, labels)
        noise, t = torch.randn_like(x), torch.rand(args.batch, device=device)
        loss = F.mse_loss(*velocity(net, x, noise, t, labels, cond))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for a, b in zip(average.parameters(), net.parameters()):
                a.lerp_(b, 1 - args.ema)
        losses.append(loss.item())

        if step % args.save_every == 0 or step == args.steps:
            folder = args.out / f"step_{step:06d}"
            folder.mkdir(exist_ok=True)
            save_file({k: v.contiguous() for k, v in average.state_dict().items()}, folder / "argent.safetensors")
            (folder / "config.json").write_text(json.dumps({**config, "training_steps": step}, indent=1) + "\n")
        if step % args.validate_every == 0 or step == args.steps:
            row = [step, round(float(np.mean(losses)), 5), round(held_out(), 5), round((time.time() - tic) / len(losses), 3)]
            log.writerow(row)
            print("step {} loss {} validation {} ({} s a step)".format(*row), flush=True)
            losses, tic = [], time.time()


if __name__ == "__main__":
    main()
