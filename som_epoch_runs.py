#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Epoch-based SOM training used for every SOM in the paper.

Sequential, epoch-based training: all monthly fields are presented once per
epoch and the prototypes are updated after each field with a Gaussian
neighbourhood (no cut-off); the learning rate and the radius decay linearly
with the epoch, lr0*(1 - e/E) and sigma0*(1 - e/E).

  * four BMU metrics under the same scheme: L-SSIM (--metric ssim_local),
    G-SSIM (ssim_global), correlation-based distance and Euclidean distance;
  * presentation order: fixed (chronological) or shuffled every epoch with
    the seed.  With PCA initialization and fixed order the training is fully
    deterministic and the seed has no effect;
  * initialization: pca, random (uniform [0,1]) or sample (prototypes drawn
    from observed fields);
  * L-SSIM spatial average: "land" (mean of the local SSIM map over land
    pixels) or "legacy" (mean over every pixel of the rectangular grid).
    The 4x4 classification analyzed in the paper was trained with "legacy";
    all other runs use "land";
  * --train-seasons FIRST LAST trains on those seasons only and then assigns
    every month with the frozen prototypes (out-of-sample test);
  * per-epoch diagnostics (quantization error, topographic error, occupancy,
    months that changed node) and a checkpoint after every epoch (--resume).

The local SSIM uses an 11x11 Gaussian window (sigma 1.5) with a convolution
normalized by the land mask, computed with the separable form of the kernel.
"--engine exact" uses the full 2D kernel and gives bit-identical results.

Classification analyzed in the paper (4x4, L-SSIM, PCA, chronological order,
8 epochs)
-------------------------------------------------------------------------------
    python som_epoch_runs.py --netcdf chirps_normalized.nc --metric ssim_local \
        --grid 4 --init pca --order fixed --epochs 8 --avg legacy --out runs

One run of the main comparison (shuffled order, seed 10)
-------------------------------------------------------------------------------
    python som_epoch_runs.py --netcdf chirps_normalized.nc --metric euclidean \
        --grid 4 --init pca --order shuffle --seed 10 --epochs 8 --out runs
"""

import os
import sys
import json
import time
import argparse
import platform
import numpy as np
from scipy import ndimage

VERSION = "3.0"

# ------------------------------------------------------------------ data ----

def load_data(netcdf_file, varname=None):
    """Load the normalized fields (first data variable,
    land mask from the first time step)."""
    import xarray as xr
    ds = xr.open_dataset(netcdf_file)
    varname = varname or list(ds.data_vars)[0]
    data = ds[varname].values
    times = None
    if "time" in ds.coords:
        times = [str(t)[:10] for t in ds["time"].values]
    first = data[0]
    mask = ~np.isnan(first)
    X = np.stack([data[t][mask] for t in range(data.shape[0])]).astype(np.float32)
    return X, mask, times, varname


# -------------------------------------------------------- local SSIM --------

def gaussian_1d(size=11, sigma=1.5):
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


class LocalSSIM:
    """Sliding-window SSIM between one field and a stack of prototypes.

    Local SSIM with a Gaussian window,
    convolution normalized by the convolved land mask, reflect boundaries,
    c1=(0.01 L)^2, c2=(0.03 L)^2, +1e-12 in the denominator.
    """

    def __init__(self, mask, window=11, sigma=1.5, L=1.0, avg="land"):
        if window % 2 != 1:
            raise ValueError("window must be odd")
        self.mask = mask
        self.g = gaussian_1d(window, sigma)
        self.c1 = (0.01 * L) ** 2
        self.c2 = (0.03 * L) ** 2
        m = self._conv(mask.astype(np.float64))
        self.den = np.where(m > 0, m, 1.0)
        if avg == "land":
            self.sel = mask.copy()
        elif avg == "legacy":
            # legacy averages over every pixel whose SSIM is not NaN; with a
            # finite 11x11 kernel that is every pixel of the rectangle.
            self.sel = np.ones_like(mask, dtype=bool)
        else:
            raise ValueError("avg must be 'land' or 'legacy'")
        self.n_sel = int(self.sel.sum())

    def _conv(self, a):
        ax = a.ndim - 2
        a = ndimage.correlate1d(a, self.g, axis=ax, mode="reflect")
        return ndimage.correlate1d(a, self.g, axis=ax + 1, mode="reflect")

    def nc(self, a):
        return self._conv(a) / self.den

    def to2d(self, vecs):
        vecs = np.atleast_2d(vecs)
        out = np.zeros((vecs.shape[0],) + self.mask.shape, dtype=np.float64)
        out[:, self.mask] = vecs
        return out

    def stats(self, imgs):
        """Local mean and variance of a stack of 2D fields (zero off land)."""
        mu = self.nc(imgs)
        var = self.nc(imgs * imgs) - mu * mu
        return mu, var

    def scores(self, xvec, W2d, Wmu, Wvar, xstats=None):
        """Mean SSIM between field xvec and every prototype (k values)."""
        x = self.to2d(xvec)[0]
        mx, vx = xstats if xstats is not None else self.stats(x)
        cov = self.nc(W2d * x) - Wmu * mx
        num = (2 * mx * Wmu + self.c1) * (2 * cov + self.c2)
        den = (mx * mx + Wmu * Wmu + self.c1) * (vx + Wvar + self.c2)
        smap = num / (den + 1e-12)
        return smap[:, self.sel].mean(axis=1)


class LocalSSIMExact(LocalSSIM):
    """Bit-for-bit replica of ssim2d_masked() (same 2D kernel, same float32
    convolutions, same order of operations), vectorized over prototypes and
    reusing the convolved mask.  Slower than LocalSSIM (2D instead of
    separable convolution) but reproduces the original BMU choices, including
    near-ties decided by rounding.  Use it to reproduce the reference run."""

    def __init__(self, mask, window=11, sigma=1.5, L=1.0, avg="land"):
        super().__init__(mask, window, sigma, L, avg)
        ax = np.arange(window) - window // 2
        xx, yy = np.meshgrid(ax, ax, indexing="ij")
        ker = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        self.K = ker / ker.sum()
        m = ndimage.convolve(mask.astype(float), self.K, mode="reflect")
        self.den = np.where(m > 0, m, 1.0)
        if avg == "legacy":
            self.sel = np.ones_like(mask, dtype=bool)

    def nc(self, a):
        K = self.K if a.ndim == 2 else self.K[None]
        out = ndimage.convolve(a, K, mode="reflect") / self.den
        return np.where(self.den > 1e-10, out, np.nan)

    def to2d(self, vecs):
        vecs = np.atleast_2d(vecs).astype(np.float32)
        out = np.zeros((vecs.shape[0],) + self.mask.shape, dtype=np.float32)
        out[:, self.mask] = vecs
        return out

    def stats(self, imgs):
        mu = self.nc(imgs)
        return mu, self.nc(imgs * imgs) - mu * mu

    def scores(self, xvec, W2d, Wmu, Wvar, xstats=None):
        x = self.to2d(xvec)[0]
        mu1, s1 = xstats if xstats is not None else self.stats(x)
        mu1_mu2 = mu1 * Wmu
        s12 = self.nc(x * W2d) - mu1_mu2
        num = (2 * mu1_mu2 + self.c1) * (2 * s12 + self.c2)
        den = (mu1 * mu1 + Wmu * Wmu + self.c1) * (s1 + Wvar + self.c2)
        smap = num / (den + 1e-12)
        return np.array([float(np.mean(m[self.sel & ~np.isnan(m)])) for m in smap])


# ------------------------------------------- vector-space similarities ------

def sim_euclidean(x, W):          # higher = more similar
    return -np.sqrt(((W - x) ** 2).sum(axis=1))


def sim_correlation(x, W):        # 1 - correlation distance  = correlation
    xc = x - x.mean()
    Wc = W - W.mean(axis=1, keepdims=True)
    sx = np.sqrt((xc ** 2).sum())
    sw = np.sqrt((Wc ** 2).sum(axis=1))
    r = (Wc @ xc) / np.where(sx * sw > 0, sx * sw, np.inf)
    r[(sw == 0) | (sx == 0)] = 0.0  # distance 1.0 for constant fields
    return r


def sim_ssim_global(x, W):        # G-SSIM: SSIM with domain-wide statistics
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, mw = x.mean(), W.mean(axis=1)
    vx, vw = x.var(), W.var(axis=1)
    cov = ((W - mw[:, None]) * (x - mx)).mean(axis=1)
    return ((2 * mx * mw + c1) * (2 * cov + c2)) / ((mx ** 2 + mw ** 2 + c1) * (vx + vw + c2))


# ------------------------------------------------------------------ SOM -----

class EpochSOM:
    def __init__(self, X, mask, rows, cols, metric, init, seed, lr0, sigma0,
                 ssim_window=11, ssim_sigma=1.5, L=1.0, avg="land", engine="fast"):
        self.X = X.astype(np.float32)
        self.rows, self.cols = rows, cols
        self.k = rows * cols
        self.metric = metric
        self.lr0 = lr0
        self.sigma0 = sigma0 if sigma0 is not None else max(rows, cols) / 2.0
        self.coords = np.array([[i, j] for i in range(rows) for j in range(cols)], dtype=np.float32)
        cls = LocalSSIMExact if engine == "exact" else LocalSSIM
        self.lssim = cls(mask, ssim_window, ssim_sigma, L, avg) if metric == "ssim_local" else None
        # Same draw as the original code, made before (and overwritten by) PCA.
        rng = np.random.default_rng(seed)
        self.W = rng.random((self.k, X.shape[1]), dtype=np.float32)
        if init == "pca":
            self._init_pca()
        elif init == "sample":
            idx = np.random.default_rng([seed, 2]).choice(X.shape[0], self.k, replace=False)
            self.W = self.X[idx].copy()
        elif init != "random":
            raise ValueError(init)
        self.order_rng = np.random.default_rng([seed, 1])

    def _init_pca(self):
        """PCA initialization: prototypes spread along the first two principal components."""
        X = self.X[~np.isnan(self.X).any(axis=1)]
        Xc = X - X.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        Vt = Vt[:2]
        mean = X.mean(axis=0)
        p1 = np.linspace(-2, 2, self.rows)
        p2 = np.linspace(-2, 2, self.cols)
        for i in range(self.rows):
            for j in range(self.cols):
                recon = mean + p1[i] * Vt[0] + p2[j] * Vt[1]
                self.W[i * self.cols + j] = np.clip(recon, 0.0, 1.0).astype(np.float32)

    # -- similarity of one field to all prototypes (higher = better) --
    def _proto_cache(self):
        if self.metric != "ssim_local":
            return None
        W2d = self.lssim.to2d(self.W)
        mu, var = self.lssim.stats(W2d)
        return W2d, mu, var

    def similarities(self, x, cache=None):
        m = self.metric
        if m == "ssim_local":
            W2d, mu, var = cache if cache is not None else self._proto_cache()
            return self.lssim.scores(x, W2d, mu, var)
        if m == "ssim_global":
            return sim_ssim_global(x.astype(np.float64), self.W.astype(np.float64))
        if m == "correlation":
            return sim_correlation(x.astype(np.float64), self.W.astype(np.float64))
        if m == "euclidean":
            return sim_euclidean(x.astype(np.float64), self.W.astype(np.float64))
        raise ValueError(m)

    def neighbourhood(self, b, sig):
        d2 = ((self.coords - self.coords[b]) ** 2).sum(axis=1)
        return np.exp(-d2 / (2.0 * sig ** 2))

    def train_epoch(self, epoch, n_epochs, order):
        lr = self.lr0 * (1.0 - epoch / max(1, n_epochs))
        sig = self.sigma0 * (1.0 - epoch / max(1, n_epochs))
        idx = np.arange(self.X.shape[0])
        if order == "shuffle":
            idx = self.order_rng.permutation(idx)
        for t in idx:
            x = self.X[t]
            if np.isnan(x).any():
                continue
            # first minimum of 1 - similarity: same tie rule as the original
            b = int(np.argmin(1.0 - self.similarities(x)))
            h = (lr * self.neighbourhood(b, sig)).astype(np.float32)
            self.W += h[:, None] * (x[None, :] - self.W)
        return lr, sig

    def assign(self):
        """BMU, second BMU and similarity to BMU for every field (fixed W)."""
        cache = self._proto_cache()
        n = self.X.shape[0]
        b1 = np.full(n, -1)
        b2 = np.full(n, -1)
        s1 = np.full(n, np.nan)
        for t in range(n):
            x = self.X[t]
            if np.isnan(x).any():
                continue
            s = self.similarities(x, cache)
            o = np.argsort(-s, kind="stable")
            b1[t], b2[t], s1[t] = o[0], o[1], s[o[0]]
        return b1, b2, s1

    def qe_from(self, s1):
        if self.metric in ("ssim_local", "ssim_global"):
            return float(np.nanmean(1.0 - s1))
        if self.metric == "correlation":
            return float(np.nanmean(1.0 - s1))
        return float(np.nanmean(-s1))       # mean Euclidean distance

    def te_from(self, b1, b2):
        ok = b1 >= 0
        d = np.abs(self.coords[b1[ok]] - self.coords[b2[ok]]).max(axis=1)
        return float((d > 1).mean())        # 8-neighbourhood on the grid


# -------------------------------------------------------------- helpers -----

def run_name(a):
    sg = "def" if a.sigma0 is None else f"{a.sigma0:g}"
    avg = f"_{a.avg}" + ("_exact" if a.engine == "exact" else "") if a.metric == "ssim_local" else ""
    win = (f"_w{a.window}s{a.ssim_sigma:g}" if a.metric == "ssim_local"
           and (a.window, a.ssim_sigma) != (11, 1.5) else "")
    trn = f"_train{a.train_seasons[0]}-{a.train_seasons[1]}" if a.train_seasons else ""
    tag = f"_{a.tag}" if a.tag else ""
    return (f"som_{a.grid}x{a.grid}_{a.metric}_{a.init}_{a.order}_s{a.seed}"
            f"_ep{a.epochs}_lr{a.lr:g}_sg{sg}{avg}{win}{trn}{tag}")


def labels_to_ij(b, cols):
    return np.stack([b // cols, b % cols], axis=1).astype(int)


def atomic_save(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--netcdf", required=True)
    ap.add_argument("--varname", default=None)
    ap.add_argument("--metric", required=True, choices=["ssim_local", "ssim_global", "correlation", "euclidean"])
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--init", default="pca", choices=["pca", "random", "sample"])
    ap.add_argument("--order", default="fixed", choices=["fixed", "shuffle"])
    ap.add_argument("--seed", type=int, default=145)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.4)
    ap.add_argument("--sigma0", type=float, default=None, help="initial radius (default grid/2)")
    ap.add_argument("--window", type=int, default=11)
    ap.add_argument("--ssim-sigma", type=float, default=1.5)
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--avg", default="land", choices=["land", "legacy"],
                    help="SSIM spatial average: land pixels (as in the paper) or whole rectangle (original code)")
    ap.add_argument("--engine", default="fast", choices=["fast", "exact"],
                    help="ssim_local only: fast (separable, ~20x) or exact (bit-for-bit replica of the original code)")
    ap.add_argument("--tag", default="", help="free label added to the run name (e.g. robust, surr3)")
    ap.add_argument("--train-seasons", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                    help="train only on these seasons (Oct of FIRST .. Mar of LAST+1); all months are assigned at the end")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--reference-bmus", default=None, help="BMUs.npy to compare each epoch against")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--diag-every", type=int, default=1,
                    help="compute assignment diagnostics every N epochs (and always at the last one)")
    ap.add_argument("--no-epoch-diagnostics", action="store_true",
                    help="skip the per-epoch assignment pass (faster; final pass still done)")
    a = ap.parse_args()

    name = run_name(a)
    d = os.path.join(a.out, name)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "metrics.json")) and not a.resume:
        print(f"{name}: already finished, skipping.")
        return

    print(f"[{name}] loading {a.netcdf}", flush=True)
    X, mask, times, varname = load_data(a.netcdf, a.varname)
    print(f"  {X.shape[0]} fields x {X.shape[1]} land pixels; grid {mask.shape}", flush=True)
    X_all, train_mask = X, np.ones(X.shape[0], dtype=bool)
    if a.train_seasons:
        t = np.array(times, dtype="datetime64[D]").astype(object)
        season = np.array([d.year if d.month >= 10 else d.year - 1 for d in t])
        train_mask = (season >= a.train_seasons[0]) & (season <= a.train_seasons[1])
        X = X_all[train_mask]
        print(f"  training on {train_mask.sum()} months (seasons {a.train_seasons[0]}-{a.train_seasons[1]}), "
              f"{(~train_mask).sum()} held out", flush=True)

    som = EpochSOM(X, mask, a.grid, a.grid, a.metric, a.init, a.seed, a.lr, a.sigma0,
                   a.window, a.ssim_sigma, a.L, a.avg, a.engine)
    ref = None
    if a.reference_bmus:
        r = np.load(a.reference_bmus, allow_pickle=False)
        ref = r[:, 0] * a.grid + r[:, 1] if r.ndim == 2 else r
    ref_diag = ref[train_mask] if ref is not None else None   # per-epoch check uses trained months only

    ckpt = os.path.join(d, "checkpoint.npz")
    hist, start, prev = [], 0, None
    bmus_epochs = []
    if a.resume and os.path.exists(ckpt):
        c = np.load(ckpt, allow_pickle=False)
        som.W = c["W"]
        start = int(c["epoch_done"])
        som.order_rng.bit_generator.state = json.loads(str(c["rng_state"]))
        hist = json.loads(str(c["hist"]))
        bmus_epochs = list(c["bmus_epochs"]) if c["bmus_epochs"].size else []
        prev = bmus_epochs[-1] if bmus_epochs else None
        print(f"  resumed after epoch {start}", flush=True)

    t0 = time.time() - (hist[-1]["elapsed_minutes"] * 60 if hist else 0)
    for e in range(start, a.epochs):
        lr, sig = som.train_epoch(e, a.epochs, a.order)
        row = {"epoch": e + 1, "learning_rate": lr, "sigma": sig}
        last = e == a.epochs - 1
        if last or (not a.no_epoch_diagnostics and (e + 1) % max(1, a.diag_every) == 0):
            b1, b2, s1 = som.assign()
            row.update(quantization_error=som.qe_from(s1), topographic_error=som.te_from(b1, b2),
                       nodes_occupied=int(len(np.unique(b1[b1 >= 0]))),
                       fraction_changed_vs_previous_diag=float(np.mean(b1 != prev)) if prev is not None else np.nan,
                       fraction_changed_vs_reference=float(np.mean(b1 != ref_diag)) if ref is not None else np.nan)
            prev = b1
            bmus_epochs.append(b1)
        row["elapsed_minutes"] = round((time.time() - t0) / 60, 2)
        hist.append(row)
        print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        atomic_save(ckpt, W=som.W, epoch_done=e + 1,
                    rng_state=json.dumps(som.order_rng.bit_generator.state),
                    hist=json.dumps(hist), bmus_epochs=np.array(bmus_epochs))

    # ---------------- final outputs ----------------
    som.X = X_all.astype(np.float32)       # assign every month, trained or held out
    X = X_all
    b1, b2, s1 = som.assign()
    rows_ = [dict(r) for r in hist]
    import csv
    with open(os.path.join(d, "convergence.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows_ for k in r}, key=lambda k: list(rows_[-1].keys()).index(k) if k in rows_[-1] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows_)
    np.save(os.path.join(d, "BMUs.npy"), labels_to_ij(b1, a.grid))
    np.save(os.path.join(d, "weights.npy"), som.W.reshape(a.grid, a.grid, -1))
    np.save(os.path.join(d, "bmus_by_epoch.npy"), np.array(bmus_epochs))
    np.save(os.path.join(d, "valid_idx.npy"), np.array(np.where(mask)))   # for fig03_som_patterns.py

    # SSIM coherence of the final partition, under BOTH averages, for any metric
    final = {"quantization_error": som.qe_from(s1), "topographic_error": som.te_from(b1, b2),
             "nodes_occupied": int(len(np.unique(b1[b1 >= 0]))),
             "counts": np.bincount(b1[b1 >= 0], minlength=som.k).tolist()}
    if a.train_seasons:
        te = ~train_mask
        final.update(quantization_error_train=som.qe_from(s1[train_mask]),
                     quantization_error_test=som.qe_from(s1[te]),
                     nodes_occupied_train=int(len(np.unique(b1[train_mask]))),
                     nodes_occupied_test=int(len(np.unique(b1[te]))),
                     n_train=int(train_mask.sum()), n_test=int(te.sum()))
        np.save(os.path.join(d, "train_mask.npy"), train_mask)
    if ref is not None:
        rij, bij = labels_to_ij(ref, a.grid), labels_to_ij(b1, a.grid)
        final["fraction_same_node_vs_reference"] = float(np.mean(b1 == ref))
        final["fraction_same_or_adjacent_vs_reference"] = float(np.mean(np.abs(rij - bij).max(axis=1) <= 1))
        # the same map may come out rotated or mirrored: compare up to the 8 grid symmetries
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from grid_align import aligned_agreement
        sa, aa, k = aligned_agreement(rij, bij, a.grid)
        final.update(aligned_same_node_vs_reference=sa, aligned_same_or_adjacent_vs_reference=aa,
                     aligned_transform=k)
        try:
            from sklearn.metrics import adjusted_rand_score
            final["ari_vs_reference"] = float(adjusted_rand_score(ref, b1))
        except Exception:
            pass
    for avg in ("land", "legacy"):
        ls = LocalSSIM(mask, a.window, a.ssim_sigma, a.L, avg)
        W2d = ls.to2d(som.W)
        mu, var = ls.stats(W2d)
        per = np.array([ls.scores(X[t], W2d[b1[t]:b1[t] + 1], mu[b1[t]:b1[t] + 1], var[b1[t]:b1[t] + 1])[0]
                        for t in range(len(b1))])
        node_mean = [per[b1 == n].mean() for n in range(som.k) if (b1 == n).any()]
        final[f"node_mean_ssim_{avg}"] = float(np.mean(node_mean))
        final[f"global_ssim_{avg}"] = float(per.mean())
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump(final, f, indent=2)

    cfg = {"grid_size": [a.grid, a.grid], "bmu_metric": a.metric, "initialization": a.init,
           "order": a.order, "seed": a.seed, "epochs": a.epochs, "learning_rate": a.lr,
           "sigma0": som.sigma0, "ssim_window": a.window, "ssim_sigma": a.ssim_sigma, "L": a.L,
           "ssim_average": a.avg if a.metric == "ssim_local" else None,
           "tag": a.tag, "train_seasons": a.train_seasons,
           "ssim_engine": a.engine if a.metric == "ssim_local" else None,
           "schedule": "linear per epoch: lr0*(1-e/E), sigma0*(1-e/E); Gaussian neighbourhood, no cut-off",
           "spatial_shape": list(mask.shape), "n_valid_cells": int(mask.sum()),
           "n_time_steps": int(X.shape[0]), "netcdf": a.netcdf, "varname": varname,
           "first_time": times[0] if times else None, "last_time": times[-1] if times else None,
           "script": f"som_epoch_runs.py v{VERSION}", "numpy": np.__version__,
           "python": platform.python_version(), "host": platform.node(),
           "minutes": hist[-1]["elapsed_minutes"] if hist else None}
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"[{name}] done: {final['nodes_occupied']}/{som.k} nodes, QE={final['quantization_error']:.4f}, "
          f"node-mean SSIM land={final['node_mean_ssim_land']:.3f} legacy={final['node_mean_ssim_legacy']:.3f}", flush=True)


if __name__ == "__main__":
    main()
