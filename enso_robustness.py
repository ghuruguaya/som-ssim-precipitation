#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ENSO robustness tests for the SOM classification (no training).

1. Continuous dry-wet index instead of the -1 / 0 / +1 node categories.
   Each month gets the mean precipitation anomaly (mm, land average) of the
   node it belongs to. The node mean is computed leaving out the month's own
   season, so a month never contributes to its own value. Averaged over the
   six months of each season, this index does not depend on deciding which
   nodes are "dry", "transitional" or "wet".
   For the reference classification the original -1/0/+1 index is computed
   too, so both can be compared on the same seasons.

2. ENSO phase month by month instead of one DJF value per season.
   Each month gets the ONI of the three-month window centred on it (Oct -> SON,
   Nov -> OND, Dec -> NDJ, Jan -> DJF, Feb -> JFM, Mar -> FMA) and its own phase
   (El Nino >= +0.5, La Nina <= -0.5). The association between node and phase is
   measured with Cramer's V and a permutation test that shuffles whole seasons,
   for the seasonal (DJF) and the monthly phase, and the monthly index is
   correlated with the monthly ONI, overall and per calendar month.

Reference ("ceiling"): the same tests with the observed domain-mean anomaly of
each month instead of the classification, i.e. how much ENSO signal the rainfall
itself carries.

Inputs
  --anom        chirps_anom_oct_mar.nc (mm)
  --enso-csv    ENSO_ONI_DJF_1980_2023.csv (season_year, ONI_DJF, ENSO_phase)
  --oni-monthly oni.ascii.txt from NOAA CPC (columns SEAS YR TOTAL ANOM);
                optional, needed only for test 2
  --root        runs folder; the 12 seeds of --metric/--grid/--epochs are used
  --reference-bmus  BMUs.npy of the reference (analyzed) 4x4 classification
  --reference-categories  use the paper's dry/wet node lists for the -1/0/+1 index

    python enso_robustness.py --root ~/SOM/runs_revision --anom ~/SOM/chirps_anom_oct_mar.nc \
        --enso-csv ENSO_ONI_DJF_1980_2023.csv --oni-monthly ~/SOM/oni.ascii.txt \
        --reference-bmus ~/SOM/reference/BMUs.npy --epochs 8 --out enso8
"""
import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy import stats

AUX = {"time_bnds", "time_bounds", "lat_bnds", "lon_bnds", "latitude_bnds",
       "longitude_bnds", "crs", "spatial_ref"}
REFERENCE_DRY = {(0, 0), (0, 1), (1, 0)}
REFERENCE_WET = {(2, 2), (2, 3), (3, 1), (3, 2), (3, 3)}
CENTRE = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6, "JJA": 7,
          "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def load_anom(path):
    import xarray as xr
    ds = xr.open_dataset(path)
    v = [k for k in ds.data_vars if k not in AUX][0]
    da = ds[v]
    da = da.sel(time=da["time"].dt.month.isin([10, 11, 12, 1, 2, 3]))
    vals = da.values
    land = ~np.isnan(vals).any(axis=0)
    t = pd.to_datetime(da["time"].values)
    return vals[:, land].mean(axis=1), t


def load_oni_monthly(path):
    o = pd.read_csv(path, sep=r"\s+")
    o["month"] = o["SEAS"].map(CENTRE)
    return o.set_index(["YR", "month"])["ANOM"]


def phase_of(x, thr=0.5):
    return np.where(x >= thr, "El Niño", np.where(x <= -thr, "La Niña", "Neutral"))


def cramers_v(a, b):
    ct = pd.crosstab(a, b).values.astype(float)
    n = ct.sum()
    exp = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / n
    chi2 = ((ct - exp) ** 2 / np.where(exp > 0, exp, 1)).sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan


def v_perm(labels, phase, season, n_perm, seed=0):
    """Cramer's V with a permutation that moves whole seasons (their six
    months keep their monthly phases together)."""
    obs = cramers_v(labels, phase)
    seasons = np.unique(season)
    blocks = {s: phase[season == s] for s in seasons}
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = dict(zip(seasons, rng.permutation(seasons)))
        # the permuted season must have the same number of months; seasons
        # with a different length (first and last, partial) keep their own
        ph = np.empty_like(phase)
        for s in seasons:
            src = perm[s] if len(blocks[perm[s]]) == len(blocks[s]) else s
            ph[season == s] = blocks[src]
        ge += cramers_v(labels, ph) >= obs
    return obs, (ge + 1) / (n_perm + 1)


def loso_index(labels, m, season):
    """Monthly continuous index: mean anomaly of the month's node, computed
    without the month's own season."""
    out = np.full(len(labels), np.nan)
    for s in np.unique(season):
        inside = season == s
        for k in np.unique(labels[inside]):
            pool = (labels == k) & ~inside
            if pool.any():
                out[inside & (labels == k)] = m[pool].mean()
    return out


def seasonal_tests(idx, season, oni_djf, phase_djf):
    df = pd.DataFrame({"season": season, "x": idx}).groupby("season")["x"].mean()
    common = df.index.intersection(oni_djf.index)
    x, o, p = df.loc[common].values, oni_djf.loc[common].values, phase_djf.loc[common].values
    ok = ~np.isnan(x)
    x, o, p = x[ok], o[ok], p[ok]
    groups = [x[p == g] for g in ("El Niño", "Neutral", "La Niña")]
    return {"n_seasons": int(len(x)),
            "pearson_r_DJF": stats.pearsonr(x, o)[0],
            "spearman_rho_DJF": stats.spearmanr(x, o)[0],
            "kruskal_H": stats.kruskal(*groups)[0],
            "kruskal_p": stats.kruskal(*groups)[1],
            "mean_nino": groups[0].mean(), "mean_neutral": groups[1].mean(), "mean_nina": groups[2].mean()}


def monthly_tests(idx, oni_m, times):
    out = {}
    ok = ~np.isnan(idx) & ~np.isnan(oni_m)
    out["spearman_rho_monthly_all"] = stats.spearmanr(idx[ok], oni_m[ok])[0]
    for mm, name in ((10, "Oct"), (11, "Nov"), (12, "Dec"), (1, "Jan"), (2, "Feb"), (3, "Mar")):
        sel = ok & (times.month == mm)
        out[f"spearman_rho_{name}"] = stats.spearmanr(idx[sel], oni_m[sel])[0]
    return out


def find_runs(root, metric, grid, epochs):
    runs = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.exists(os.path.join(d, "metrics.json")):
            continue
        c = json.load(open(os.path.join(d, "config.json")))
        if (c.get("bmu_metric") == metric and c["grid_size"][1] == grid and c.get("epochs") == epochs
                and c.get("initialization") == "pca" and c.get("order") == "shuffle"
                and (metric != "ssim_local" or c.get("ssim_average") == "land")
                and not c.get("tag") and not c.get("train_seasons")):
            b = np.load(os.path.join(d, "BMUs.npy"), allow_pickle=False)
            runs[f"seed{c['seed']}"] = b[:, 0] * grid + b[:, 1]
    return runs


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--anom", required=True)
    ap.add_argument("--enso-csv", required=True)
    ap.add_argument("--oni-monthly", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--metric", default="ssim_local")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--reference-bmus", default=None)
    ap.add_argument("--n-perm", type=int, default=499)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="enso_robustness")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    m, times = load_anom(a.anom)
    season = np.where(times.month >= 10, times.year, times.year - 1)
    e = pd.read_csv(a.enso_csv).set_index("season_year")
    oni_djf, phase_djf = e["ONI_DJF"], e["ENSO_phase"]
    ph_season = np.array([phase_djf.get(s, "NA") for s in season])

    oni_m = None
    if a.oni_monthly:
        om = load_oni_monthly(a.oni_monthly)
        oni_m = np.array([om.get((t.year, t.month), np.nan) for t in times], dtype=float)
        ph_month = phase_of(oni_m, a.threshold)
        changed = np.mean(ph_month != ph_season)
        print(f"Months whose own phase differs from the season's DJF phase: {changed:.0%}")
        pd.DataFrame({"date": times.strftime("%Y-%m"), "season": season, "phase_DJF": ph_season,
                      "oni_month": oni_m, "phase_month": ph_month}).to_csv(
            os.path.join(a.out, "monthly_phases.csv"), index=False)

    classifications = {}
    if a.reference_bmus:
        r = np.load(a.reference_bmus, allow_pickle=False)
        classifications["reference"] = r[:, 0] * 4 + r[:, 1]
    if a.root:
        classifications.update(find_runs(a.root, a.metric, a.grid, a.epochs))
    if not classifications:
        raise SystemExit("No classification found (give --reference-bmus and/or --root).")

    rows = []
    # ceiling: the observed rainfall itself
    base = {"classification": "observed_domain_mean", "index": "observed"}
    base.update(seasonal_tests(m, season, oni_djf, phase_djf))
    if oni_m is not None:
        base.update(monthly_tests(m, oni_m, times))
    rows.append(base)

    for name, lab in classifications.items():
        cont = loso_index(lab, m, season)
        row = {"classification": name, "index": "continuous_mm"}
        row.update(seasonal_tests(cont, season, oni_djf, phase_djf))
        ok = ph_season != "NA"
        row["cramers_v_DJF_phase"], row["p_DJF_phase"] = v_perm(lab[ok], ph_season[ok], season[ok], a.n_perm)
        if oni_m is not None:
            row.update(monthly_tests(cont, oni_m, times))
            okm = ~np.isnan(oni_m)
            row["cramers_v_month_phase"], row["p_month_phase"] = v_perm(lab[okm], ph_month[okm], season[okm], a.n_perm)
        rows.append(row)
        if name == "reference":
            cat = np.array([-1 if (k // 4, k % 4) in REFERENCE_DRY else 1 if (k // 4, k % 4) in REFERENCE_WET else 0
                            for k in lab], dtype=float)
            row2 = {"classification": name, "index": "categorical_-1_0_+1"}
            row2.update(seasonal_tests(cat, season, oni_djf, phase_djf))
            if oni_m is not None:
                row2.update(monthly_tests(cat, oni_m, times))
            rows.append(row2)
        print(f"{name}: done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "enso_robustness.csv"), index=False)
    seeds = df[df.classification.str.startswith("seed")]
    if len(seeds):
        summ = seeds.select_dtypes("number").agg(["mean", "std"]).T
        summ.to_csv(os.path.join(a.out, "enso_robustness_seeds_summary.csv"))
    pd.set_option("display.width", 220)
    keep = [c for c in ["classification", "index", "pearson_r_DJF", "spearman_rho_DJF", "kruskal_p",
                        "cramers_v_DJF_phase", "p_DJF_phase", "cramers_v_month_phase", "p_month_phase",
                        "spearman_rho_monthly_all", "spearman_rho_Oct", "spearman_rho_Nov", "spearman_rho_Dec",
                        "spearman_rho_Jan", "spearman_rho_Feb", "spearman_rho_Mar"] if c in df.columns]
    print(df[keep].round(3).to_string(index=False))
    print(f"\nWritten {a.out}/enso_robustness.csv")


if __name__ == "__main__":
    main()
