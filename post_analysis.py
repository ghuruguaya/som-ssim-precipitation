#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-analysis of the revision runs (no training).

C. Representative run and node robustness
   For one rule / grid / initialization / number of epochs, the 12 seeds give
   12 classifications. The representative ("medoid") run is the one most
   similar, on average, to the other 11 (adjusted Rand index). The reference
   classification is scored the same way, to see where it falls.
   Node robustness: for every pair of months, the fraction of the 12 runs in
   which both fall in the same node (co-association). A node is robust when
   its months stay together across seeds. Reported for the representative run
   and for the reference one.

F. 3x3 versus 4x4, and 4x4 versus 6x6
   Cross-tabulates the representative runs of two grid sizes month by month. For
   every node of the smaller grid whose months split into two or more nodes of
   the larger grid (each with at
   least --min-months months), compares the precipitation composites (mm) of
   the parts: pattern correlation, mean difference, and ENSO phase mix.
   A split into parts with low pattern correlation shows that 3x3 merges
   distinct patterns; a split into near-identical parts shows it does not.

Outputs (in --out):
   C_seed_ranking_<grid>.csv, C_node_robustness_<grid>.csv
   F_crosstab_<small>_<large>.csv, F_splits_<small>_<large>.csv / .png
   (3x3_4x4 and 4x4_6x6; also in vs_reference/ with the reference 4x4)

    python post_analysis.py --root ~/SOM/runs_revision \
        --anom ~/SOM/chirps_anom_oct_mar.nc \
        --reference-bmus ~/SOM/reference/BMUs.npy \
        --enso-csv ENSO_ONI_DJF_1980_2023.csv --out post8
"""
import os
import json
import warnings
import argparse
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

AUX = {"time_bnds", "time_bounds", "lat_bnds", "lon_bnds", "latitude_bnds",
       "longitude_bnds", "crs", "spatial_ref"}


def find_runs(root, metric, grid, init, epochs, order="shuffle"):
    out = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.exists(os.path.join(d, "metrics.json")):
            continue
        c = json.load(open(os.path.join(d, "config.json")))
        if (c.get("bmu_metric") == metric and c["grid_size"][1] == grid
                and c.get("initialization") == init and c.get("epochs") == epochs
                and c.get("order") == order
                and (metric != "ssim_local" or c.get("ssim_average") == "land")):
            b = np.load(os.path.join(d, "BMUs.npy"), allow_pickle=False)
            out[c["seed"]] = b[:, 0] * grid + b[:, 1]
    return out


def coassociation(labels_list):
    n = len(labels_list[0])
    C = np.zeros((n, n))
    for lab in labels_list:
        C += (lab[:, None] == lab[None, :])
    return C / len(labels_list)


def node_robustness(ref_labels, C, grid):
    rows = []
    for k in range(grid * grid):
        idx = np.where(ref_labels == k)[0]
        if len(idx) == 0:
            rows.append({"node": f"({k // grid},{k % grid})", "months": 0})
            continue
        sub = C[np.ix_(idx, idx)]
        if len(idx) > 1:
            off = sub[~np.eye(len(idx), dtype=bool)]
            rob = off.mean()
            per_month = (sub.sum(1) - 1) / (len(idx) - 1)
        else:
            rob, per_month = np.nan, np.array([np.nan])
        rows.append({"node": f"({k // grid},{k % grid})", "months": len(idx),
                     "robustness": rob,
                     "core_months_ge_0.5": int(np.sum(per_month >= 0.5)),
                     "core_fraction": float(np.mean(per_month >= 0.5))})
    return pd.DataFrame(rows)


def part_C(runs, grid, ref, outdir, tag):
    seeds = sorted(runs)
    labs = [runs[s] for s in seeds]
    A = np.ones((len(seeds), len(seeds)))
    for i, j in itertools.combinations(range(len(seeds)), 2):
        A[i, j] = A[j, i] = adjusted_rand_score(labs[i], labs[j])
    mean_ari = (A.sum(1) - 1) / (len(seeds) - 1)
    rank = pd.DataFrame({"seed": seeds, "mean_ari_to_others": mean_ari}).sort_values(
        "mean_ari_to_others", ascending=False)
    if ref is not None:
        ref_ari = np.mean([adjusted_rand_score(ref, l) for l in labs])
        rank = pd.concat([rank, pd.DataFrame([{"seed": "reference", "mean_ari_to_others": ref_ari}])])
        rank = rank.sort_values("mean_ari_to_others", ascending=False).reset_index(drop=True)
    rank.to_csv(os.path.join(outdir, f"C_seed_ranking_{tag}.csv"), index=False)
    medoid = int(rank[rank.seed != "reference"].iloc[0]["seed"])
    C = coassociation(labs)
    rob = node_robustness(runs[medoid], C, grid)
    rob.insert(0, "map", f"medoid_seed{medoid}")
    tables = [rob]
    if ref is not None:
        r2 = node_robustness(ref, C, grid)
        r2.insert(0, "map", "reference")
        tables.append(r2)
    pd.concat(tables).to_csv(os.path.join(outdir, f"C_node_robustness_{tag}.csv"), index=False)
    print(f"[C {tag}] medoid = seed {medoid}; ranking:")
    print(rank.round(3).to_string(index=False))
    for t in tables:
        print(t.round(2).to_string(index=False))
    return medoid


def load_anom(path, n_expected):
    import xarray as xr
    ds = xr.open_dataset(path)
    v = [k for k in ds.data_vars if k not in AUX][0]
    da = ds[v]
    da = da.sel(time=da["time"].dt.month.isin([10, 11, 12, 1, 2, 3]))
    if da.sizes["time"] != n_expected:
        raise SystemExit(f"{path}: {da.sizes['time']} months, expected {n_expected}")
    lat = [c for c in da.dims if c.lower().startswith("lat")][0]
    lon = [c for c in da.dims if c.lower().startswith("lon")][0]
    return da.values, da[lat].values, da[lon].values, pd.to_datetime(da["time"].values)


def pattern_corr(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def part_F(l3, l4, anom, lat, lon, phase_of_month, outdir, min_months, gs=3, gl=4):
    """Splits of the gs x gs nodes into gl x gl nodes (gs < gl)."""
    tag = f"{gs}x{gs}_{gl}x{gl}"
    ns, nl = f"node_{gs}x{gs}", f"node_{gl}x{gl}"
    ct = pd.crosstab(pd.Series([f"({k // gs},{k % gs})" for k in l3], name=ns),
                     pd.Series([f"({k // gl},{k % gl})" for k in l4], name=nl))
    ct.to_csv(os.path.join(outdir, f"F_crosstab_{tag}.csv"))
    rows, panels = [], []
    for k3 in range(gs * gs):
        m3 = l3 == k3
        if m3.sum() == 0:
            continue
        parts = pd.Series(l4[m3]).value_counts()
        parts = parts[parts >= min_months]
        comp3 = np.nanmean(anom[m3], axis=0)
        sub = {}
        for k4 in parts.index:
            mm = m3 & (l4 == k4)
            sub[k4] = np.nanmean(anom[mm], axis=0)
            ph = pd.Series(phase_of_month[mm]).value_counts(normalize=True)
            rows.append({ns: f"({k3 // gs},{k3 % gs})", f"months_{gs}x{gs}": int(m3.sum()),
                         nl: f"({k4 // gl},{k4 % gl})", "months_in_part": int(mm.sum()),
                         f"share_of_{gs}x{gs}_node": float(mm.sum() / m3.sum()),
                         "mean_anom_mm": float(np.nanmean(sub[k4])),
                         f"corr_with_{gs}x{gs}_composite": pattern_corr(sub[k4], comp3),
                         **{f"enso_{k}": float(ph.get(p, 0.0)) for k, p in
                            (("nino", "El Niño"), ("nina", "La Niña"), ("neutral", "Neutral"))}})
        keys = list(sub)
        for a, b in itertools.combinations(keys, 2):
            rows.append({ns: f"({k3 // gs},{k3 % gs})", nl: f"({a // gl},{a % gl}) vs ({b // gl},{b % gl})",
                         "pair_pattern_corr": pattern_corr(sub[a], sub[b]),
                         "pair_rms_diff_mm": float(np.sqrt(np.nanmean((sub[a] - sub[b]) ** 2)))})
        if len(keys) >= 2:
            panels.append((k3, comp3, [(k4, sub[k4], int((m3 & (l4 == k4)).sum())) for k4 in keys], int(m3.sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, f"F_splits_{tag}.csv"), index=False)
    print(f"[F] crosstab {gs}x{gs} (rows) vs {gl}x{gl} (columns):")
    print(ct.to_string())
    print(df.round(2).to_string(index=False))
    if panels:
        plot_splits(panels, lat, lon, os.path.join(outdir, f"F_splits_{tag}.png"), gs, gl)


def plot_splits(panels, lat, lon, path, gs=3, gl=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 1 + max(len(p[2]) for p in panels)
    allv = np.concatenate([np.ravel(p[1]) for p in panels] + [np.ravel(s[1]) for p in panels for s in p[2]])
    vmax = np.nanpercentile(np.abs(allv), 98)
    fig, axes = plt.subplots(len(panels), ncol, figsize=(2.2 * ncol, 3.0 * len(panels)),
                             squeeze=False, layout="constrained")
    for r, (k3, comp3, subs, n3) in enumerate(panels):
        items = [(f"{gs}×{gs} ({k3 // gs},{k3 % gs})\n{n3} months", comp3)] + \
                [(f"{gl}×{gl} ({k4 // gl},{k4 % gl})\n{n} months", c) for k4, c, n in subs]
        for c in range(ncol):
            ax = axes[r, c]
            if c < len(items):
                t, field = items[c]
                im = ax.pcolormesh(lon, lat, field, cmap="BrBG", vmin=-vmax, vmax=vmax, shading="auto")
                ax.set_title(t, fontsize=8)
                ax.set_aspect("equal")
                ax.tick_params(labelsize=6)
                ax.set_xticks([-65, -60, -55])
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):g}°W"))
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):g}°S"))
                if c > 0:
                    ax.set_yticklabels([])
            else:
                ax.axis("off")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.02, pad=0.01, shrink=0.6)
    cb.set_label("Precipitation anomaly (mm month$^{-1}$)")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"[F] figure -> {path}")


def main():
    warnings.filterwarnings("ignore", message="Mean of empty slice")   # ocean pixels
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--anom", required=True, help="anomalies in mm (chirps_anom_oct_mar.nc)")
    ap.add_argument("--reference-bmus", default=None)
    ap.add_argument("--enso-csv", required=True)
    ap.add_argument("--metric", default="ssim_local")
    ap.add_argument("--init", default="pca")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--min-months", type=int, default=5)
    ap.add_argument("--out", default="post")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ref = None
    if a.reference_bmus:
        r = np.load(a.reference_bmus, allow_pickle=False)
        ref = r[:, 0] * 4 + r[:, 1]

    medoids = {}
    for g in (3, 4, 6):
        runs = find_runs(a.root, a.metric, g, a.init, a.epochs)
        if len(runs) < 2:
            print(f"[C] {g}x{g}: {len(runs)} runs found, skipped")
            continue
        medoids[g] = runs[part_C(runs, g, ref if g == 4 else None, a.out, f"{g}x{g}")]

    if len(medoids) >= 2:
        n = len(next(iter(medoids.values())))
        anom, lat, lon, times = load_anom(a.anom, n)
        e = pd.read_csv(a.enso_csv).set_index("season_year")["ENSO_phase"]
        season = np.where(times.month >= 10, times.year, times.year - 1)
        phase = np.array([e.get(s, "NA") for s in season])
        pairs = [(3, 4), (4, 6)]
        for gs, gl in pairs:
            if gs in medoids and gl in medoids:
                part_F(medoids[gs], medoids[gl], anom, lat, lon, phase, a.out, a.min_months, gs, gl)
        # also with the reference (analyzed) 4x4 classification in place of the 4x4 medoid
        if ref is not None:
            sub = os.path.join(a.out, "vs_reference")
            os.makedirs(sub, exist_ok=True)
            if 3 in medoids:
                part_F(medoids[3], ref, anom, lat, lon, phase, sub, a.min_months, 3, 4)
            if 6 in medoids:
                part_F(ref, medoids[6], anom, lat, lon, phase, sub, a.min_months, 4, 6)


if __name__ == "__main__":
    main()
