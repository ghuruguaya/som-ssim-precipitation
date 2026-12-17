#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust Min-Max normalization (sensitivity test D).

The standard normalization rescales each pixel with its own minimum and
maximum over the 264 October-March months, so a single extreme month sets the
scale of the whole record at that pixel. This version uses the 2nd and 98th
percentiles instead, clips the values outside them, and rescales to [0, 1].
The result keeps the [0, 1] range that the SSIM assumes (L = 1) while making
the scale insensitive to one or two extreme events.

Input : chirps_anom_oct_mar.nc  (anomalies in mm, October-March)
Output: chirps_normalized_robust.nc  (same grid, times and variable name)

    python make_robust_normalized.py --anom ~/SOM/chirps_anom_oct_mar.nc \
        --reference ~/SOM/chirps_normalized.nc --out ~/SOM/chirps_normalized_robust.nc
"""
import argparse
import numpy as np
import xarray as xr

AUX = {"time_bnds", "time_bounds", "lat_bnds", "lon_bnds", "latitude_bnds",
       "longitude_bnds", "crs", "spatial_ref"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anom", required=True)
    ap.add_argument("--reference", required=True, help="chirps_normalized.nc: checks times and mask")
    ap.add_argument("--out", required=True)
    ap.add_argument("--low", type=float, default=2.0)
    ap.add_argument("--high", type=float, default=98.0)
    a = ap.parse_args()

    ref = xr.open_dataset(a.reference)
    rv = [k for k in ref.data_vars if k not in AUX][0]
    R = ref[rv]

    ds = xr.open_dataset(a.anom)
    v = [k for k in ds.data_vars if k not in AUX][0]
    A = ds[v].sel(time=ds["time"].dt.month.isin([10, 11, 12, 1, 2, 3]))
    if A.sizes["time"] != R.sizes["time"] or not np.array_equal(A["time"].values, R["time"].values):
        raise SystemExit("Times of the anomaly file and the reference normalized file differ.")

    x = A.values.astype(np.float64)
    lo = np.nanpercentile(x, a.low, axis=0)
    hi = np.nanpercentile(x, a.high, axis=0)
    span = np.where(hi > lo, hi - lo, np.nan)
    y = (np.clip(x, lo, hi) - lo) / span
    land = ~np.isnan(R.values[0])
    y[:, ~land] = np.nan
    if np.isnan(y[:, land]).any():
        raise SystemExit("NaN inside the land mask after normalization (constant pixels?).")

    out = R.copy(data=y.astype(np.float32)).to_dataset(name=rv)
    out[rv].attrs.update(long_name="Robust Min-Max normalized precipitation anomaly",
                         method=f"per pixel, percentiles {a.low:g}-{a.high:g}, clipped, rescaled to [0, 1]")
    out.to_netcdf(a.out, encoding={rv: {"zlib": True, "complevel": 4}})

    old = R.values[:, land]
    new = y[:, land]
    print(f"Written {a.out}: {y.shape[0]} months x {land.sum()} land pixels")
    print(f"  clipped values: {np.mean((new == 0) | (new == 1)):.1%} of the data "
          f"(expected about {(a.low + 100 - a.high) / 100:.0%})")
    print(f"  mean value: standard {old.mean():.3f} -> robust {new.mean():.3f}")
    r = np.corrcoef(old.ravel(), new.ravel())[0, 1]
    print(f"  correlation with the standard normalization: {r:.3f}")


if __name__ == "__main__":
    main()
