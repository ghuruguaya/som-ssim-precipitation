#!/usr/bin/env python3
"""
Write runs_extra.tsv: the additional analyses agreed on 2026-12-01.

    python make_extra_plan.py --epochs 8      (or 100, after the 8-vs-100 decision)

All runs are 4x4, PCA initialization, presentation order shuffled by seed,
same training scheme as the main batches. DATA/ is replaced by ~/SOM/ by the
launcher.

  D1  window   sliding-window SSIM with smaller and larger windows
               (7x7, sigma 1 ~ 35 km; 21x21, sigma 3 ~ 105 km) vs 11x11, sigma 1.5
  D2  robust   the four rules on the robust (percentile 2-98) normalization
  A   null     the four rules on 5 surrogate datasets (random phases), 2 seeds each
  B   oos      the four rules trained on seasons 1980-2009 only (Jan 1981-Mar 2010,
               177 months); the 87 months of 2010-2024 are assigned without retraining

Run with:
    PLAN=runs_extra.tsv OUT=$HOME/SOM/runs_extra nohup bash run_local.sh 1 N 15 > extra.out 2>&1 &
"""
import argparse
from collections import Counter

SEEDS = [1, 10, 22, 50, 77, 123, 145, 200, 321, 444, 555, 999]
RULES = ["euclidean", "correlation", "ssim_global", "ssim_local"]

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, required=True)
ap.add_argument("--n-surrogates", type=int, default=5)
a = ap.parse_args()
E = a.epochs

runs = []


def add(group, purpose, metric, seed, extra=""):
    args = (f"--metric {metric} --grid 4 --init pca --order shuffle --seed {seed} "
            f"--epochs {E} --lr 0.4 --reference-bmus REFERENCE")
    if E > 20:
        args += " --diag-every 10"
    if metric == "ssim_local":
        args += " --avg land --engine fast"
    runs.append((group, purpose, (args + " " + extra).strip()))


# cheap rules first inside each group, sliding-window SSIM last
for w, sg in ((7, 1.0), (21, 3.0)):
    for s in SEEDS:
        add("D1_window", f"ssim_local window {w} sigma {sg:g} seed {s}", "ssim_local", s,
            f"--window {w} --ssim-sigma {sg:g}")
for m in RULES:
    for s in SEEDS:
        add("D2_robust", f"{m} robust normalization seed {s}", m, s,
            "--netcdf DATA/chirps_normalized_robust.nc --tag robust")
for m in RULES:
    for k in range(1, a.n_surrogates + 1):
        for s in (1, 10):
            add("A_null", f"{m} surrogate {k} seed {s}", m, s,
                f"--netcdf DATA/surrogates/chirps_normalized_surr{k}.nc --tag surr{k}")
for m in RULES:
    for s in SEEDS:
        add("B_oos", f"{m} trained 1980-2009 seed {s}", m, s, "--train-seasons 1980 2009")

with open("runs_extra.tsv", "w") as f:
    for i, (g, p, ar) in enumerate(runs, 1):
        f.write(f"{i}\t{g}\t{p}\t{ar}\n")

print(f"runs_extra.tsv: {len(runs)} runs, {E} epochs")
for g, n in Counter(r[0] for r in runs).items():
    first = next(i for i, r in enumerate(runs, 1) if r[0] == g)
    print(f"  {g:10s} {n:4d}   (lines {first}-{first + n - 1})")
print(f"  sliding-window SSIM runs: {sum('ssim_local' in r[2] for r in runs)}")
