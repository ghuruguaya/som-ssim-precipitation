#!/usr/bin/env python3
"""
Write runs.tsv: one line per SOM run for the revision.

Design agreed on 2026-11-26 (two batches: 8 epochs, as in the reference run, and 100 epochs): the four BMU metrics trained under exactly the
same conditions (epoch-based, Gaussian neighbourhood without cut-off, radius
starting at half the grid side, linear decay, 8 epochs, lr 0.4), with both
initializations (PCA as in the paper, and random in [0, 1]), 12 seeds that
change the presentation order of the months, and three grid sizes.

Columns: task_id, group, purpose, arguments for som_epoch_runs.py.
Already finished runs are skipped by som_epoch_runs.py, so the plan can be
re-run or extended without repeating work.
"""
SEEDS = [1, 10, 22, 50, 77, 123, 145, 200, 321, 444, 555, 999]   # same as the paper
METRICS = ["ssim_local", "ssim_global", "correlation", "euclidean"]
GRIDS = [4, 3, 6]          # 4x4 first: it is the configuration of the paper
INITS = ["pca", "random"]
AVG = "land"               # SSIM averaged over land pixels, as described in the manuscript

runs = []


def add(group, purpose, metric, grid=4, init="pca", order="shuffle", seed=145,
        avg=AVG, engine="fast", epochs=8):
    a = (f"--metric {metric} --grid {grid} --init {init} --order {order} "
         f"--seed {seed} --epochs {epochs} --lr 0.4")
    if epochs > 20:
        a += " --diag-every 10"     # diagnostics every 10 epochs keeps long runs cheap
    if metric == "ssim_local":
        a += f" --avg {avg} --engine {engine}"
    if grid == 4:
        a += " --reference-bmus REFERENCE"
    runs.append((group, purpose, a))


# 0. Validation: the new program must reproduce the reference classification
add("0_validation", "reference run, exact engine (must match 100%)",
    "ssim_local", order="fixed", avg="legacy", engine="exact")
add("0_validation", "reference run, fast engine (effect of rounding alone)",
    "ssim_local", order="fixed", avg="legacy")
add("0_validation", "reference run, SSIM averaged over land only",
    "ssim_local", order="fixed", avg="land")

# 1. Main design: 4 metrics x 2 initializations x 12 seeds x 3 grids.
#    Cheap metrics first within each grid, so their results arrive early.
for g in GRIDS:
    for m in ["euclidean", "correlation", "ssim_global", "ssim_local"]:
        for init in INITS:
            for s in SEEDS:
                add(f"1_main_{g}x{g}", f"{m} {init} seed {s}", m, grid=g, init=init, seed=s)

# 2. Same design with 100 epochs (Kohonen's rule of thumb: >= 500 steps per node;
#    100 epochs x 264 fields = 26 400 steps, above 500 x 36 = 18 000 for 6x6).
#    Longest runs first (6x6 sliding-window SSIM), so the batch finishes sooner.
for g in [6, 4, 3]:
    for m in ["ssim_local", "ssim_global", "correlation", "euclidean"]:
        for init in INITS:
            for s in SEEDS:
                add(f"2_ep100_{g}x{g}", f"{m} {init} seed {s}, 100 epochs", m,
                    grid=g, init=init, seed=s, epochs=100)

with open("runs.tsv", "w") as f:
    for i, (g, p, a) in enumerate(runs, 1):
        f.write(f"{i}\t{g}\t{p}\t{a}\n")

from collections import Counter
print(f"runs.tsv: {len(runs)} runs")
for g, n in sorted(Counter(r[0] for r in runs).items()):
    first = next(i for i, r in enumerate(runs, 1) if r[0] == g)
    print(f"  {g:16s} {n:4d}   (lines {first}-{first + n - 1})")
