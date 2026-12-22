"""Does the age of a person survive harmonization? The site probe's network learns age (and sex) from a method's outputs at
2 mm, and is scored on held-out scans by the correlation of true and predicted age within each site: some sites scanned only
children, so across sites a probe could guess the age from the site.

  python evaluation/age_probe.py --data data --name argent --people people.csv --seed 1

people.csv has subject_id, age and sex (1 male, 2 female, as in ABIDE's phenotype table). Run site_probe.py volumes first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from site_probe import answers, fit, resnet18


def within_site(truth: np.ndarray, answer: np.ndarray, site: np.ndarray) -> float:
    a, b = (pd.Series(v).groupby(site).transform(lambda s: s - s.mean()) for v in (truth, answer))
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="the folder prepare.py wrote")
    p.add_argument("--name", required=True)
    p.add_argument("--people", required=True)
    p.add_argument("--seed", type=int, default=1, help="the paper averages seeds 1, 2 and 3")
    p.add_argument("--steps", type=int, default=15_000)
    args = p.parse_args()
    index = pd.read_csv(args.data / "index.csv")
    people = pd.read_csv(args.people).set_index("subject_id").loc[index["subject_id"]]
    age, female = people["age"].to_numpy(float), (people["sex"].to_numpy() == 2).astype(np.int64)
    x = np.load(args.data / "probe" / f"{args.name}_2mm.npy", mmap_mode="r")
    train, rest = (np.where((index["split"] == "train") == t)[0] for t in (True, False))
    mean, std = age[train].mean(), age[train].std()
    weight = torch.tensor(len(train) / (2 * np.bincount(female[train], minlength=2)), dtype=torch.float32).cuda()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = resnet18(3).cuda()  # age, and one score for each sex

    def loss_of(output: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
        target = torch.from_numpy((age[rows] - mean) / std).float().cuda()
        sex = torch.from_numpy(female[rows]).cuda()
        return F.mse_loss(output[:, 0], target) + F.cross_entropy(output[:, 1:], sex, weight=weight)

    fit(model, x, lambda: rng.choice(train, 8), loss_of, args.steps, rng)
    out = answers(model, x, rest)
    table = index.loc[rest, ["subject_id", "site", "split"]].assign(age=age[rest], answer=out[:, 0] * std + mean)
    table.to_csv(args.data / "probe" / f"{args.name}_age_seed{args.seed}.csv", index=False)
    for split, t in table.groupby("split"):
        r = within_site(t["age"].to_numpy(), t["answer"].to_numpy(), t["site"].to_numpy())
        print(f"{args.name} seed {args.seed}, {split}: within-site correlation {r:.3f}, "
              f"mean error {np.abs(t['age'] - t['answer']).mean():.2f} years")


if __name__ == "__main__":
    main()
