#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Surrogate fields for the null-model test (A).

Question: do the SOM patterns reflect recurring spatial structure, or would a
SOM find comparable "patterns" in fields that only share the texture of the
real ones?

Each month is replaced by a field with the same spatial power spectrum (same
size and smoothness of the anomaly cores) and the same distribution of values,
but with the Fourier phases randomized, so the location and shape of the cores
are random and nothing recurs from month to month except by chance. Method:
iterative amplitude-adjusted Fourier transform (IAAFT), applied to each month
separately over the land rectangle (ocean filled with the month's land mean
before the transform and masked again after).

The months keep their dates, so the ENSO test runs unchanged on the surrogates
(it should then find no association).

Output: one file per surrogate, same grid, times, mask and variable name:
    <prefix>_surr<k>.nc   for k = 1..n

    python make_surrogates.py --netcdf ~/SOM/chirps_normalized.nc \
        --n 5 --prefix ~/SOM/surrogates/chirps_normalized
"""
import os
import argparse
import numpy as np
import xarray as xr

AUX = {"time_bnds", "time_bounds", "lat_bnds", "lon_bnds", "latitude_bnds",
       "longitude_bnds", "crs", "spatial_ref"}


def iaaft(field, land, rng, n_iter=50):
    f = field.copy()
    f[~land] = field[land].mean()
    target_amp = np.abs(np.fft.rfft2(f))
    sorted_vals = np.sort(f.ravel())
    s = rng.permutation(f.ravel()).reshape(f.shape)          # random start
    for _ in range(n_iter):
        S = np.fft.rfft2(s)
        s = np.fft.irfft2(target_amp * np.exp(1j * np.angle(S)), s=f.shape)
        ranks = np.argsort(np.argsort(s.ravel()))
        s = sorted_vals[ranks].reshape(f.shape)               # restore value distribution
    out = s.astype(np.float32)
    out[~land] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--netcdf", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    ds = xr.open_dataset(a.netcdf)
    v = [k for k in ds.data_vars if k not in AUX][0]
    X = ds[v].values
    land = ~np.isnan(X[0])
    os.makedirs(os.path.dirname(os.path.abspath(a.prefix)), exist_ok=True)
    for k in range(1, a.n + 1):
        rng = np.random.default_rng([a.seed, k])
        Y = np.stack([iaaft(X[t], land, rng) for t in range(X.shape[0])])
        out = ds[v].copy(data=Y).to_dataset(name=v)
        out[v].attrs["note"] = f"IAAFT surrogate {k} of {a.netcdf} (random phases, same spectrum and values)"
        path = f"{a.prefix}_surr{k}.nc"
        out.to_netcdf(path, encoding={v: {"zlib": True, "complevel": 4}})
        # spatial correlation between consecutive surrogate months vs real months
        rr = np.mean([np.corrcoef(X[t][land], X[t + 1][land])[0, 1] for t in range(X.shape[0] - 1)])
        rs = np.mean([np.corrcoef(Y[t][land], Y[t + 1][land])[0, 1] for t in range(Y.shape[0] - 1)])
        print(f"{path}: written. Mean correlation between consecutive months: real {rr:.2f}, surrogate {rs:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
