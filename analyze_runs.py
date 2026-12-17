#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Summarize the revision runs written by som_epoch_runs.py.

For every run folder (config.json + metrics.json + BMUs.npy):
  occupancy, quantization and topographic error, node-mean / global SSIM
  (land and legacy averages), Silhouette under Euclidean AND correlation
  distance, Davies-Bouldin, Calinski-Harabasz, agreement with the reference
  run (same node, same-or-adjacent node, ARI) and the association between
  node assignment and ENSO phase (Cramer's V, with a permutation test that
  shuffles phases between whole seasons, so months of one season are not
  treated as independent).

Runs that differ only in the seed are then grouped: mean and SD of every
index, and the pairwise ARI / same-or-adjacent agreement between seeds,
which is the reference against which a change (epochs, metric, grid...) can
be judged.

    python analyze_runs.py --root runs_revision --netcdf chirps_normalized.nc \
        --enso-csv ENSO_ONI_DJF_1980_2023.csv --reference-bmus reference/BMUs.npy

Writes runs_summary.csv and groups_summary.csv.
"""
import os
import json
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_align import aligned_agreement
from sklearn.metrics import (adjusted_rand_score, silhouette_score,
                             davies_bouldin_score, calinski_harabasz_score)

GROUP_KEYS = ["bmu_metric", "grid", "initialization", "order", "epochs",
              "learning_rate", "sigma0", "ssim_average", "ssim_engine",
              "ssim_window", "ssim_sigma", "train_seasons", "tag"]


def load_X(netcdf, varname=None):
    import xarray as xr
    ds = xr.open_dataset(netcdf)
    v = varname or list(ds.data_vars)[0]
    data = ds[v].values
    mask = ~np.isnan(data[0])
    X = np.stack([data[t][mask] for t in range(data.shape[0])]).astype(np.float64)
    times = pd.to_datetime(ds["time"].values) if "time" in ds.coords else None
    return X, times


def cramers_v(a, b):
    ct = pd.crosstab(a, b).values.astype(float)
    n = ct.sum()
    exp = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / n
    chi2 = ((ct - exp) ** 2 / np.where(exp > 0, exp, 1)).sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan


def enso_test(labels, season, phase_by_season, n_perm=999, seed=0):
    ok = pd.Series(season).isin(phase_by_season.index).values & (labels >= 0)
    lab, sea = labels[ok], np.asarray(season)[ok]
    obs = cramers_v(lab, phase_by_season.loc[sea].values)
    rng = np.random.default_rng(seed)
    seasons = phase_by_season.index.values
    ge = 0
    for _ in range(n_perm):
        perm = pd.Series(rng.permutation(phase_by_season.values), index=seasons)
        ge += cramers_v(lab, perm.loc[sea].values) >= obs
    return obs, (ge + 1) / (n_perm + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--netcdf", default=None, help="needed for Silhouette/DB/CH and ENSO")
    ap.add_argument("--eval-own-data", action="store_true",
                    help="compute Silhouette/DB/CH on each run's own training file (config 'netcdf') "
                         "instead of --netcdf; use for surrogate runs")
    ap.add_argument("--varname", default=None)
    ap.add_argument("--enso-csv", default=None)
    ap.add_argument("--reference-bmus", default=None)
    ap.add_argument("--n-perm", type=int, default=999)
    ap.add_argument("--out-prefix", default="")
    a = ap.parse_args()

    X = times = None
    cache = {}
    if a.netcdf:
        X, times = load_X(a.netcdf, a.varname)
        Xc = X - X.mean(1, keepdims=True)
        cache[os.path.abspath(a.netcdf)] = (X, Xc)
    phase = season = None
    if a.enso_csv and times is not None:
        e = pd.read_csv(a.enso_csv)
        phase = e.set_index("season_year")["ENSO_phase"]
        season = np.where(times.month >= 10, times.year, times.year - 1)
    ref = None
    if a.reference_bmus:
        r = np.load(a.reference_bmus, allow_pickle=False)
        ref = r[:, 0] * 4 + r[:, 1]

    rows, labels = [], {}
    for name in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, name)
        if not os.path.exists(os.path.join(d, "metrics.json")):
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        met = json.load(open(os.path.join(d, "metrics.json")))
        g = cfg["grid_size"][1]
        b = np.load(os.path.join(d, "BMUs.npy"), allow_pickle=False)
        lab = b[:, 0] * g + b[:, 1]
        labels[name] = (lab, g)
        cfg["train_seasons"] = "-".join(map(str, cfg["train_seasons"])) if cfg.get("train_seasons") else ""
        cfg["tag"] = cfg.get("tag") or ""
        if cfg.get("bmu_metric") != "ssim_local":
            cfg["ssim_window"] = cfg["ssim_sigma"] = None
        Xr, Xcr = (X, Xc) if X is not None else (None, None)
        if a.eval_own_data and cfg.get("netcdf"):
            key = os.path.abspath(cfg["netcdf"])
            if key not in cache:
                Xo, _ = load_X(cfg["netcdf"], a.varname)
                cache[key] = (Xo, Xo - Xo.mean(1, keepdims=True))
            Xr, Xcr = cache[key]
        row = {"run": name, **{k: cfg.get(k) for k in GROUP_KEYS if k != "grid"},
               "grid": f"{g}x{g}", "seed": cfg["seed"], "minutes": cfg.get("minutes")}
        row.update({k: v for k, v in met.items() if k != "counts"})
        if Xr is not None and len(np.unique(lab)) > 1:
            row["silhouette_euclidean"] = silhouette_score(Xr, lab, metric="euclidean")
            row["silhouette_correlation"] = silhouette_score(Xcr, lab, metric="correlation")
            row["silhouette_range"] = abs(row["silhouette_euclidean"] - row["silhouette_correlation"])
            row["davies_bouldin"] = davies_bouldin_score(Xr, lab)
            row["calinski_harabasz"] = calinski_harabasz_score(Xr, lab)
        if phase is not None:
            row["enso_cramers_v"], row["enso_p_perm"] = enso_test(lab, season, phase, a.n_perm)
        rows.append(row)
        print(f"{name}: {met['nodes_occupied']}/{g*g} nodes", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(f"{a.out_prefix}runs_summary.csv", index=False)

    keys = [k for k in GROUP_KEYS if k in runs.columns]
    out = []
    for gk, sub in runs.groupby(keys, dropna=False):
        rec = dict(zip(keys, gk))
        rec["n_runs"] = len(sub)
        for c in sub.select_dtypes("number").columns:
            if c in ("seed", "learning_rate", "sigma0", "epochs"):
                continue
            rec[f"{c}_mean"] = sub[c].mean()
            rec[f"{c}_sd"] = sub[c].std() if len(sub) > 1 else np.nan
        if len(sub) > 1:
            pa, sn, sa = [], [], []
            for r1, r2 in itertools.combinations(sub["run"], 2):
                (l1, gg), (l2, _) = labels[r1], labels[r2]
                pa.append(adjusted_rand_score(l1, l2))
                ij1 = np.stack([l1 // gg, l1 % gg], 1)
                ij2 = np.stack([l2 // gg, l2 % gg], 1)
                s_, a_, _ = aligned_agreement(ij1, ij2, gg)   # up to rotation/reflection
                sn.append(s_)
                sa.append(a_)
            rec["pairwise_ari_mean"], rec["pairwise_ari_min"] = np.mean(pa), np.min(pa)
            rec["pairwise_aligned_same_node_mean"] = np.mean(sn)
            rec["pairwise_aligned_same_or_adjacent_mean"] = np.mean(sa)
        out.append(rec)
    pd.DataFrame(out).to_csv(f"{a.out_prefix}groups_summary.csv", index=False)

    # 8 vs 100 epochs: same metric, initialization, grid and seed, only the
    # number of epochs differs. How much does the classification move?
    pair_keys = [k for k in keys if k != "epochs"] + ["seed"]
    pairs = []
    if "epochs" in runs.columns and runs["epochs"].nunique() > 1:
        e_short, e_long = sorted(runs["epochs"].unique())[:2]
        for gk, sub in runs.groupby(pair_keys, dropna=False):
            s_ = sub[sub["epochs"] == e_short]
            l_ = sub[sub["epochs"] == e_long]
            if len(s_) != 1 or len(l_) != 1:
                continue
            (l1, gg), (l2, _) = labels[s_["run"].iloc[0]], labels[l_["run"].iloc[0]]
            ij1 = np.stack([l1 // gg, l1 % gg], 1)
            ij2 = np.stack([l2 // gg, l2 % gg], 1)
            sn, sa, _ = aligned_agreement(ij1, ij2, gg)
            rec = dict(zip(pair_keys, gk))
            rec.update(epochs_short=e_short, epochs_long=e_long,
                       ari=adjusted_rand_score(l1, l2),
                       aligned_same_node=sn, aligned_same_or_adjacent=sa)
            for c in ("nodes_occupied", "silhouette_euclidean", "silhouette_correlation",
                      "quantization_error", "topographic_error", "enso_cramers_v"):
                if c in runs.columns:
                    rec[f"{c}_short"] = s_[c].iloc[0]
                    rec[f"{c}_long"] = l_[c].iloc[0]
            pairs.append(rec)
    if pairs:
        pd.DataFrame(pairs).to_csv(f"{a.out_prefix}epochs_comparison.csv", index=False)
        print(f"{len(pairs)} pairs {e_short} vs {e_long} epochs -> {a.out_prefix}epochs_comparison.csv")
    print(f"\n{len(runs)} runs -> {a.out_prefix}runs_summary.csv, {len(out)} groups -> {a.out_prefix}groups_summary.csv")


if __name__ == "__main__":
    main()
