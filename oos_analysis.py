#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B. Out-of-sample check (no training).

The B runs were trained on the seasons 1980-2009 only and then assigned every
month, including the held-out seasons 2010-2024. For each B run this script
answers three questions:

1. Do the held-out months fit the map as well as the training months?
   Quantization error of held-out months / training months (ratio; 1 = as well).
   Read from metrics.json, so it uses each rule's own distance.

2. Does a map that never saw 2010-2024 put those months where the map trained
   on all the data puts them?
   For the same rule and seed, compares the B run with the full-data run
   (runs_revision, 4x4, 8 epochs, PCA, shuffled order) month by month, up to the
   8 grid symmetries: same node / same or adjacent, and adjusted Rand index,
   separately for training and held-out months. Similar values for the two
   groups mean the held-out months are classified as consistently as the rest.

3. Do the patterns repeat in the new years?
   For every node with at least --min-months months in each period, the
   precipitation composite (mm) of its training months is correlated with the
   composite of its held-out months. "same node" is the mean of those
   correlations (weighted by held-out months); "other nodes" is the mean
   correlation of each held-out composite with the training composites of the
   other nodes, a chance baseline.

Outputs (in --out): oos_runs.csv (one row per B run), oos_summary.csv (per rule).

    python oos_analysis.py --extra-root ~/SOM/runs_extra --full-root ~/SOM/runs_revision \
        --anom ~/SOM/chirps_anom_oct_mar.nc --out oos8
"""
import os
import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_align import aligned_agreement          # noqa: E402
from post_analysis import load_anom, pattern_corr  # noqa: E402


def read_runs(root):
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not (os.path.exists(os.path.join(d, "metrics.json")) and os.path.exists(os.path.join(d, "config.json"))):
            continue
        c = json.load(open(os.path.join(d, "config.json")))
        m = json.load(open(os.path.join(d, "metrics.json")))
        out.append((name, d, c, m))
    return out


def is_default_full(c, grid, epochs):
    return (c["grid_size"][1] == grid and c.get("epochs") == epochs and c.get("initialization") == "pca"
            and c.get("order") == "shuffle" and not c.get("train_seasons") and not c.get("tag")
            and (c["bmu_metric"] != "ssim_local" or
                 (c.get("ssim_average") == "land" and c.get("ssim_window") == 11 and abs(c.get("ssim_sigma", 1.5) - 1.5) < 1e-9)))


def main():
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-root", required=True)
    ap.add_argument("--full-root", required=True)
    ap.add_argument("--anom", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--min-months", type=int, default=3)
    ap.add_argument("--out", default="oos")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    b_runs = [r for r in read_runs(a.extra_root) if r[2].get("train_seasons")]
    if not b_runs:
        raise SystemExit(f"no out-of-sample runs (train_seasons) found in {a.extra_root}")
    full = {}
    for name, d, c, m in read_runs(a.full_root):
        if is_default_full(c, 4, a.epochs):
            full[(c["bmu_metric"], c["seed"])] = d

    anom = None
    rows = []
    for name, d, c, m in b_runs:
        g = c["grid_size"][1]
        b = np.load(os.path.join(d, "BMUs.npy"), allow_pickle=False)
        lab = b[:, 0] * g + b[:, 1]
        tm = np.load(os.path.join(d, "train_mask.npy"))
        te = ~tm
        if anom is None:
            anom, _, _, _ = load_anom(a.anom, len(lab))
        row = {"run": name, "bmu_metric": c["bmu_metric"], "seed": c["seed"],
               "train_seasons": "-".join(map(str, c["train_seasons"])),
               "n_train": int(tm.sum()), "n_test": int(te.sum()),
               "qe_train": m.get("quantization_error_train"), "qe_test": m.get("quantization_error_test"),
               "nodes_occupied_test": m.get("nodes_occupied_test")}
        if row["qe_train"]:
            row["qe_ratio_test_over_train"] = row["qe_test"] / row["qe_train"]

        # 2. agreement with the full-data run of the same rule and seed
        fd = full.get((c["bmu_metric"], c["seed"]))
        if fd is not None:
            fb = np.load(os.path.join(fd, "BMUs.npy"), allow_pickle=False)
            flab = fb[:, 0] * g + fb[:, 1]
            for part, mask in (("train", tm), ("test", te)):
                sa, aa, _ = aligned_agreement(fb[mask], b[mask], g)
                row[f"vs_full_same_node_{part}"] = sa
                row[f"vs_full_same_or_adjacent_{part}"] = aa
                row[f"vs_full_ari_{part}"] = float(adjusted_rand_score(flab[mask], lab[mask]))

        # 3. pattern repetition: training composite vs held-out composite, node by node
        same, other, wts = [], [], []
        comp_tr = {k: np.nanmean(anom[tm & (lab == k)], axis=0) for k in range(g * g)
                   if (tm & (lab == k)).sum() >= a.min_months}
        for k in range(g * g):
            mk = te & (lab == k)
            if mk.sum() < a.min_months or k not in comp_tr:
                continue
            ct = np.nanmean(anom[mk], axis=0)
            same.append(pattern_corr(ct, comp_tr[k]))
            other.append(np.mean([pattern_corr(ct, comp_tr[j]) for j in comp_tr if j != k]))
            wts.append(mk.sum())
        if wts:
            w = np.array(wts, float)
            row["pattern_corr_same_node"] = float(np.average(same, weights=w))
            row["pattern_corr_other_nodes"] = float(np.average(other, weights=w))
            row["nodes_compared"] = len(wts)
            row["test_months_in_compared_nodes"] = int(w.sum())
        rows.append(row)
        print(f"{name}: done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "oos_runs.csv"), index=False)
    num = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in ("seed",)]
    summ = df.groupby("bmu_metric")[num].agg(["mean", "std"])
    summ.columns = [f"{x}_{y}" for x, y in summ.columns]
    summ.insert(0, "n_runs", df.groupby("bmu_metric").size())
    summ.to_csv(os.path.join(a.out, "oos_summary.csv"))
    show = ["qe_ratio_test_over_train", "vs_full_same_or_adjacent_train", "vs_full_same_or_adjacent_test",
            "vs_full_ari_train", "vs_full_ari_test", "pattern_corr_same_node", "pattern_corr_other_nodes"]
    print(df.groupby("bmu_metric")[[s for s in show if s in df]].mean().round(3).T.to_string())
    print(f"\nWritten {a.out}/oos_runs.csv and {a.out}/oos_summary.csv")


if __name__ == "__main__":
    main()
