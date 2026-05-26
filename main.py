import os
import math
from datetime import date

import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.features import rasterize
import osmnx as ox
from pyproj import CRS, Transformer
import ephem

# Tune GDAL for streaming COG tiles from S3
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", "tif")

SEARCH_RADIUS_M   = 1_000   # candidate viewpoint search radius
MAX_HORIZON_M     = 20_000  # how far to scan for the horizon
AOI_RADIUS_DEG    = 0.18    # area of interest around the input point
TOP_N             = 5       # number of ranked viewpoints to return
MIN_SEP_M         = 150     # minimum distance between returned viewpoints


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def get_user_input() -> tuple[float, float]:
    lat = float(input("Latitude  : "))
    lon = float(input("Longitude : "))
    return lat, lon


# ---------------------------------------------------------------------------
# Solar geometry  (ephem)
# ---------------------------------------------------------------------------

def sun_azimuths(lat: float, lon: float, d: date | None = None):
    """Return (sunrise_az_deg, sunset_az_deg) for the given date."""
    if d is None:
        d = date.today()

    obs = ephem.Observer()
    obs.lat      = str(lat)
    obs.lon      = str(lon)
    obs.pressure = 0        # no refraction – we'll handle the apparent horizon ourselves
    obs.horizon  = "0"
    obs.date     = d.strftime("%Y/%m/%d")

    sun = ephem.Sun()

    rise_t = obs.next_rising(sun)
    obs.date = rise_t
    sun.compute(obs)
    az_rise = math.degrees(sun.az)

    obs.date = d.strftime("%Y/%m/%d")
    set_t = obs.next_setting(sun)
    obs.date = set_t
    sun.compute(obs)
    az_set = math.degrees(sun.az)

    return az_rise, az_set


def sun_alignment_time(lat: float, lon: float,
                       target_az: float, target_alt: float,
                       d: date | None = None):
    """
    Scan through the day at 1-minute resolution, return UTC datetime when
    (azimuth, altitude) is closest to (target_az, target_alt).
    """
    if d is None:
        d = date.today()

    obs = ephem.Observer()
    obs.lat      = str(lat)
    obs.lon      = str(lon)
    obs.pressure = 0

    sun      = ephem.Sun()
    t0       = ephem.Date(d.strftime("%Y/%m/%d"))
    best_t   = None
    best_err = float("inf")

    for minute in range(24 * 60):
        obs.date = t0 + minute * ephem.minute
        sun.compute(obs)
        az  = math.degrees(sun.az)
        alt = math.degrees(sun.alt)
        # circular azimuth difference
        az_err  = abs((az - target_az + 180) % 360 - 180)
        alt_err = abs(alt - target_alt)
        err = az_err + alt_err
        if err < best_err:
            best_err = err
            best_t   = obs.date

    # refine to second resolution around best minute
    for second in range(-90, 91):
        obs.date = best_t + second * ephem.second
        sun.compute(obs)
        az  = math.degrees(sun.az)
        alt = math.degrees(sun.alt)
        az_err  = abs((az - target_az + 180) % 360 - 180)
        alt_err = abs(alt - target_alt)
        err = az_err + alt_err
        if err < best_err:
            best_err = err
            best_t   = obs.date

    return ephem.Date(best_t).datetime(), best_err


# ---------------------------------------------------------------------------
# Coordinate utilities
# ---------------------------------------------------------------------------

def utm_crs_for(lat: float, lon: float) -> CRS:
    zone = int((lon + 180) / 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)


def copernicus_url(lat: float, lon: float) -> str:
    lat_i = int(math.floor(lat))
    lon_i = int(math.floor(lon))
    ns    = "N" if lat_i >= 0 else "S"
    ew    = "E" if lon_i >= 0 else "W"
    stem  = (f"Copernicus_DSM_COG_10_{ns}{abs(lat_i):02d}_00"
             f"_{ew}{abs(lon_i):03d}_00_DEM")
    return f"https://copernicus-dem-30m.s3.amazonaws.com/{stem}/{stem}.tif"


# ---------------------------------------------------------------------------
# Elevation  (Copernicus DEM → UTM)
# ---------------------------------------------------------------------------

def load_dem(lat: float, lon: float, utm: CRS, radius_deg: float = AOI_RADIUS_DEG):
    url   = copernicus_url(lat, lon)
    vsurl = f"/vsicurl/{url}"
    print(f"  {url.split('/')[-1]}")

    bbox_wgs = (lon - radius_deg, lat - radius_deg,
                lon + radius_deg, lat + radius_deg)

    with rasterio.open(vsurl) as src:
        win = rasterio.windows.from_bounds(*bbox_wgs, transform=src.transform)
        win = win.round_lengths().round_offsets()
        data_wgs = src.read(1, window=win).astype(np.float32)
        t_wgs    = src.window_transform(win)
        crs_wgs  = src.crs

    h_wgs, w_wgs = data_wgs.shape
    t_utm, w_utm, h_utm = calculate_default_transform(
        crs_wgs, utm, w_wgs, h_wgs,
        left=bbox_wgs[0], bottom=bbox_wgs[1],
        right=bbox_wgs[2], top=bbox_wgs[3],
    )

    data_utm = np.zeros((h_utm, w_utm), dtype=np.float32)
    reproject(
        source=data_wgs, destination=data_utm,
        src_transform=t_wgs, src_crs=crs_wgs,
        dst_transform=t_utm, dst_crs=utm,
        resampling=Resampling.bilinear,
    )

    return data_utm, t_utm


# ---------------------------------------------------------------------------
# Buildings  (OSM → UTM, rasterized height above ground)
# ---------------------------------------------------------------------------

def _parse_height(row) -> float:
    h = row.get("building:height")
    if pd.notna(h):
        try:
            return float(str(h).replace("m", "").strip())
        except (ValueError, TypeError):
            pass
    lev = row.get("building:levels")
    if pd.notna(lev):
        try:
            return float(lev) * 3.0
        except (ValueError, TypeError):
            pass
    return 6.0   # 2-storey fallback


BUILDING_DIST_M = 2_500   # fetch buildings within this radius of the input point


def load_buildings(lat: float, lon: float, utm: CRS, dist_m: float = BUILDING_DIST_M):
    try:
        gdf = ox.features_from_point((lat, lon), tags={"building": True}, dist=dist_m)
    except Exception as exc:
        print(f"  Warning – OSM fetch failed: {exc}")
        return None

    if gdf is None or gdf.empty:
        return None

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["height"] = gdf.apply(_parse_height, axis=1)
    return gdf.to_crs(utm)


def add_buildings_to_dem(
    dem: np.ndarray, transform, buildings
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (dsm, building_mask).
    dsm          : DEM + rasterised building heights above ground.
    building_mask: bool array, True where a building footprint covers the pixel.
    """
    no_mask = np.zeros(dem.shape, dtype=bool)
    if buildings is None or buildings.empty:
        return dem, no_mask

    shapes = [
        (geom, h)
        for geom, h in zip(buildings.geometry, buildings["height"])
        if geom is not None and not geom.is_empty
    ]
    if not shapes:
        return dem, no_mask

    bld_raster = rasterize(
        shapes,
        out_shape=dem.shape,
        transform=transform,
        fill=0.0,
        dtype=np.float32,
    )
    return dem + bld_raster, bld_raster > 0


# ---------------------------------------------------------------------------
# Horizon computation  (vectorised over all observer pixels)
# ---------------------------------------------------------------------------

def horizon_map(dsm: np.ndarray, pixel_m: float,
                azimuth_deg: float, max_dist_m: float = MAX_HORIZON_M) -> np.ndarray:
    """
    For every pixel (treated as observer), compute the maximum elevation angle
    to any surface point along `azimuth_deg`.

    Azimuth convention: 0 = North, 90 = East (clockwise).
    Raster convention : row 0 = northernmost → drow = -cos(az).
    """
    az      = math.radians(azimuth_deg)
    drow_f  = -math.cos(az)
    dcol_f  =  math.sin(az)

    rows, cols = dsm.shape
    hmap   = np.full((rows, cols), -90.0, dtype=np.float32)
    seen   = set()

    for i in range(1, int(max_dist_m / pixel_m) + 1):
        dr = int(round(drow_f * i))
        dc = int(round(dcol_f * i))
        if (dr, dc) in seen:
            continue
        seen.add((dr, dc))

        dist_m = math.hypot(dr, dc) * pixel_m
        if dist_m > max_dist_m:
            break

        r0 = max(0, -dr);  r1 = min(rows, rows - dr)
        c0 = max(0, -dc);  c1 = min(cols,  cols - dc)
        if r0 >= r1 or c0 >= c1:
            continue

        obs = dsm[r0:r1,       c0:c1      ]
        tgt = dsm[r0+dr:r1+dr, c0+dc:c1+dc]
        ang = np.degrees(np.arctan2(tgt - obs, dist_m))
        np.maximum(hmap[r0:r1, c0:c1], ang, out=hmap[r0:r1, c0:c1])

    return hmap


# ---------------------------------------------------------------------------
# Optimal viewpoint search
# ---------------------------------------------------------------------------

def top_viewpoints(hmap: np.ndarray, transform,
                   center_lat: float, center_lon: float,
                   utm: CRS, building_mask: np.ndarray | None = None,
                   radius_m: float = SEARCH_RADIUS_M,
                   n: int = TOP_N, min_sep_m: float = MIN_SEP_M):
    """
    Return a list of up to `n` (lat, lon, horizon_angle_deg) tuples within
    `radius_m` of center, ranked by lowest horizon angle, with at least
    `min_sep_m` between any two results. Building rooftops are excluded.
    """
    fwd = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    cx, cy = fwd.transform(center_lon, center_lat)

    inv       = ~transform
    cc, cr    = inv * (cx, cy)
    cc, cr    = int(round(cc)), int(round(cr))
    pixel_m   = transform.a
    radius_px = int(radius_m / pixel_m)
    sep_px    = max(1, int(min_sep_m / pixel_m))

    rows, cols = hmap.shape
    r0 = max(0, cr - radius_px);  r1 = min(rows, cr + radius_px + 1)
    c0 = max(0, cc - radius_px);  c1 = min(cols, cc + radius_px + 1)

    sub = hmap[r0:r1, c0:c1].copy()

    rs = np.arange(r0, r1) - cr
    cs = np.arange(c0, c1) - cc
    RR, CC = np.meshgrid(rs, cs, indexing="ij")
    sub[RR**2 + CC**2 > radius_px**2] = np.inf

    if building_mask is not None:
        sub[building_mask[r0:r1, c0:c1]] = np.inf

    rev     = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    results = []

    LR = np.arange(sub.shape[0])[:, None]
    LC = np.arange(sub.shape[1])[None, :]

    for _ in range(n):
        if not np.isfinite(sub).any():
            break
        idx  = np.unravel_index(np.argmin(sub), sub.shape)
        br   = r0 + idx[0]
        bc   = c0 + idx[1]
        bang = float(hmap[br, bc])

        bx, by     = transform * (bc, br)
        blon, blat = rev.transform(bx, by)
        results.append((blat, blon, bang))

        sub[(LR - idx[0]) ** 2 + (LC - idx[1]) ** 2 <= sep_px ** 2] = np.inf

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lat, lon = get_user_input()
    today    = date.today()
    print(f"\nLocation : {lat:.5f}°, {lon:.5f}°")
    print(f"Date     : {today}\n")

    # --- solar geometry ---
    print("Computing sun geometry …")
    az_rise, az_set = sun_azimuths(lat, lon, today)
    print(f"  Sunrise azimuth : {az_rise:.2f}°")
    print(f"  Sunset  azimuth : {az_set:.2f}°")

    # --- coordinate system ---
    utm = utm_crs_for(lat, lon)
    print(f"\nProjection : EPSG:{utm.to_epsg()}")

    # --- elevation ---
    print("\nStreaming Copernicus DEM (30 m) …")
    dem, dem_t = load_dem(lat, lon, utm)
    px_m       = dem_t.a          # pixel size in metres
    print(f"  Grid    : {dem.shape[0]} × {dem.shape[1]}, pixel = {px_m:.1f} m")
    print(f"  Elev    : {dem.min():.0f} – {dem.max():.0f} m")

    # --- buildings ---
    print("\nFetching OSM buildings …")
    buildings = load_buildings(lat, lon, utm)
    n_bld     = len(buildings) if buildings is not None else 0
    print(f"  Buildings : {n_bld}")

    # --- surface model ---
    print("\nBuilding DSM …")
    dsm, bld_mask = add_buildings_to_dem(dem, dem_t, buildings)

    # --- horizon maps ---
    print(f"\nHorizon scan → sunrise  ({az_rise:.1f}°) …")
    hmap_rise = horizon_map(dsm, px_m, az_rise)

    print(f"Horizon scan → sunset   ({az_set:.1f}°) …")
    hmap_set  = horizon_map(dsm, px_m, az_set)

    # --- optimal viewpoints (building rooftops excluded) ---
    print(f"\nSearching for top-{TOP_N} viewpoints …")
    vp_rise = top_viewpoints(hmap_rise, dem_t, lat, lon, utm, bld_mask)
    vp_set  = top_viewpoints(hmap_set,  dem_t, lat, lon, utm, bld_mask)

    # --- exact alignment times ---
    print("Computing exact sun-alignment times …")
    rise_results = [
        (vlat, vlon, vh, *sun_alignment_time(vlat, vlon, az_rise, vh, today))
        for vlat, vlon, vh in vp_rise
    ]
    set_results = [
        (vlat, vlon, vh, *sun_alignment_time(vlat, vlon, az_set, vh, today))
        for vlat, vlon, vh in vp_set
    ]

    # --- results ---
    SEP  = "─" * 72
    SEP2 = "─" * 72
    HDR  = f"  {'#':<4} {'Latitude':>12} {'Longitude':>13} {'Horizon':>9} {'Time (UTC)':>12}  {'Fit err':>7}"

    print(f"\n{SEP}")
    print(" RESULTS")
    print(SEP)

    for label, az_deg, rows in [
        ("SUNRISE", az_rise, rise_results),
        ("SUNSET",  az_set,  set_results),
    ]:
        print(f"\n  {label}  (azimuth {az_deg:.2f}°)")
        print(f"  {SEP2}")
        print(HDR)
        print(f"  {'─'*4} {'─'*12} {'─'*13} {'─'*9} {'─'*12}  {'─'*7}")
        for rank, (vlat, vlon, vh, vtime, verr) in enumerate(rows, 1):
            ns = "N" if vlat >= 0 else "S"
            ew = "E" if vlon >= 0 else "W"
            print(f"  {rank:<4} {abs(vlat):>10.5f}°{ns} {abs(vlon):>11.5f}°{ew}"
                  f"  {vh:>7.2f}°  {vtime.strftime('%H:%M:%S'):>12}  {verr:>6.2f}°")

    print(f"\n{SEP}\n")


if __name__ == "__main__":
    main()
