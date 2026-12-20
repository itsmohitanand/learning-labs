#!/usr/bin/env python3
"""Parse NOAA CFSv2 archived monthly GRIB2 files (2022-04 -> 2026-12) and test
strict zero-lookahead skill vs ERA5, monthly IEX DAM DDR changes, and Strategy 3.

Uses pure Python + ctypes (libopenjp2) + Polars + NumPy + JAX (NO pandas, NO eccodes).
Bit-exactness verified against opj_decompress CLI (max abs diff = 0.0).

Outputs:
  - data/weather/noaa_cfsv2/cfsv2_rldc_monthly.parquet
  - data/weather/noaa_cfsv2/cfsv2_rldc_monthly.csv
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import re
import struct
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy import stats

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
BACKFILL_DIR = ROOT / "data" / "weather" / "noaa_cfsv2" / "backfill"
HUBS_CSV = ROOT / "data" / "weather" / "open_meteo_historical" / "rldc_hubs.csv"
PSP_WEIGHTS_JSON = ROOT / "data" / "fundamentals" / "grid_india_psp" / "psp_empirical_weights.json"
ERA5_DAILY = ROOT / "data" / "weather" / "open_meteo_historical" / "rldc_daily.parquet"
DAM_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"

OUT_PARQUET = ROOT / "data" / "weather" / "noaa_cfsv2" / "cfsv2_rldc_monthly.parquet"
OUT_CSV = ROOT / "data" / "weather" / "noaa_cfsv2" / "cfsv2_rldc_monthly.csv"

# GRIB2 Discipline 0 (Meteorological) parameter (category, number) map
PARAM_MAP = {
    (0, 0): "tmp_k",
    (0, 4): "tmax_k",
    (0, 5): "tmin_k",
    (1, 0): "spfh_kg_kg",
    (1, 7): "prate_kg_m2_s",
    (2, 2): "ugrd_10m",
    (2, 3): "vgrd_10m",
    (4, 192): "dswrf_w_m2",
    (6, 1): "tcdc_pct",
}

# Demand hub weights aligned to Grid-India PSP RLDC shares (wn3_dec2026_fair_ddr.py)
DEMAND_HUB_BASE = {
    "mumbai": 0.140, "pune": 0.060, "ahmedabad": 0.135,      # WR = 0.335
    "chennai": 0.105, "bengaluru": 0.085, "hyderabad": 0.081, # SR = 0.271
    "lucknow": 0.115, "delhi": 0.085, "chandigarh": 0.069,    # NR = 0.269
    "kolkata": 0.068, "patna": 0.045,                         # ER = 0.113
    "guwahati": 0.012,                                        # NER = 0.012
}

REGION_SHORT = {
    "WRLDC": "WR",
    "SRLDC": "SR",
    "NRLDC": "NR",
    "ERLDC": "ER",
    "NERLDC": "NER",
}

LOT_MWH = 50.0
FEE_RT = 1.804

# ---------------------------------------------------------------------------
# Minimal ctypes OpenJPEG 2.x J2K in-memory decoder
# ---------------------------------------------------------------------------
class _OpjImageComp(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_uint32), ("dy", ctypes.c_uint32),
        ("w", ctypes.c_uint32), ("h", ctypes.c_uint32),
        ("x0", ctypes.c_uint32), ("y0", ctypes.c_uint32),
        ("prec", ctypes.c_uint32), ("bpp", ctypes.c_uint32),
        ("sgnd", ctypes.c_uint32), ("resno_decoded", ctypes.c_uint32),
        ("factor", ctypes.c_uint32),
        ("data", ctypes.POINTER(ctypes.c_int32)),
        ("alpha", ctypes.c_uint16),
    ]


class _OpjImage(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_uint32), ("y0", ctypes.c_uint32),
        ("x1", ctypes.c_uint32), ("y1", ctypes.c_uint32),
        ("numcomps", ctypes.c_uint32),
        ("color_space", ctypes.c_int),
        ("comps", ctypes.POINTER(_OpjImageComp)),
        ("icc_profile_buf", ctypes.c_void_p),
        ("icc_profile_len", ctypes.c_uint32),
    ]


class _OpjDParameters(ctypes.Structure):
    _fields_ = [
        ("cp_reduce", ctypes.c_uint32), ("cp_layer", ctypes.c_uint32),
        ("infile", ctypes.c_char * 4096), ("outfile", ctypes.c_char * 4096),
        ("decod_format", ctypes.c_int), ("cod_format", ctypes.c_int),
        ("DA_x0", ctypes.c_uint32), ("DA_x1", ctypes.c_uint32),
        ("DA_y0", ctypes.c_uint32), ("DA_y1", ctypes.c_uint32),
        ("m_verbose", ctypes.c_int),
        ("tile_index", ctypes.c_uint32), ("nb_tile_to_decode", ctypes.c_uint32),
        ("jpwl_correct", ctypes.c_int), ("jpwl_exp_comps", ctypes.c_int),
        ("jpwl_max_tiles", ctypes.c_int),
        ("flags", ctypes.c_uint32),
    ]


_READ_FN = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
_SKIP_FN = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p)
_SEEK_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int64, ctypes.c_void_p)


def _load_openjpeg() -> ctypes.CDLL:
    candidates = [
        "/opt/homebrew/lib/libopenjp2.dylib",
        "/usr/local/lib/libopenjp2.dylib",
        "libopenjp2.dylib",
        "libopenjp2.so",
    ]
    lib = None
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            break
        except OSError:
            continue
    if lib is None:
        raise RuntimeError("Could not locate libopenjp2 shared library.")
    lib.opj_set_default_decoder_parameters.argtypes = [ctypes.POINTER(_OpjDParameters)]
    lib.opj_create_decompress.argtypes = [ctypes.c_int]
    lib.opj_create_decompress.restype = ctypes.c_void_p
    lib.opj_setup_decoder.argtypes = [ctypes.c_void_p, ctypes.POINTER(_OpjDParameters)]
    lib.opj_setup_decoder.restype = ctypes.c_int
    lib.opj_stream_default_create.argtypes = [ctypes.c_int]
    lib.opj_stream_default_create.restype = ctypes.c_void_p
    lib.opj_stream_set_user_data_length.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.opj_stream_set_read_function.argtypes = [ctypes.c_void_p, _READ_FN]
    lib.opj_stream_set_skip_function.argtypes = [ctypes.c_void_p, _SKIP_FN]
    lib.opj_stream_set_seek_function.argtypes = [ctypes.c_void_p, _SEEK_FN]
    lib.opj_read_header.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(_OpjImage))]
    lib.opj_read_header.restype = ctypes.c_int
    lib.opj_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_OpjImage)]
    lib.opj_decode.restype = ctypes.c_int
    lib.opj_end_decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.opj_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.opj_destroy_codec.argtypes = [ctypes.c_void_p]
    lib.opj_image_destroy.argtypes = [ctypes.POINTER(_OpjImage)]
    return lib


_OPJ = _load_openjpeg()
_DEFAULT_PARAMS = _OpjDParameters()
_OPJ.opj_set_default_decoder_parameters(ctypes.byref(_DEFAULT_PARAMS))


def decode_j2k(buf: bytes) -> np.ndarray:
    """Decode raw JPEG2000 codestream bytes to int32 (H, W) array."""
    length = len(buf)
    pos_box = [0]

    def on_read(p_buf, nb, _ud):
        rem = length - pos_box[0]
        if rem <= 0:
            return ctypes.c_size_t(-1).value
        n = nb if nb < rem else rem
        ctypes.memmove(p_buf, buf[pos_box[0] : pos_box[0] + n], n)
        pos_box[0] += n
        return n

    def on_skip(nb, _ud):
        new_pos = pos_box[0] + nb
        if new_pos < 0 or new_pos > length:
            return -1
        pos_box[0] = new_pos
        return nb

    def on_seek(pos, _ud):
        if pos < 0 or pos > length:
            return 0
        pos_box[0] = pos
        return 1

    rf = _READ_FN(on_read)
    sf = _SKIP_FN(on_skip)
    kf = _SEEK_FN(on_seek)

    stream = _OPJ.opj_stream_default_create(1)
    codec = _OPJ.opj_create_decompress(0)  # OPJ_CODEC_J2K
    img_ptr = ctypes.POINTER(_OpjImage)()
    try:
        _OPJ.opj_stream_set_read_function(stream, rf)
        _OPJ.opj_stream_set_skip_function(stream, sf)
        _OPJ.opj_stream_set_seek_function(stream, kf)
        _OPJ.opj_stream_set_user_data_length(stream, length)
        if not _OPJ.opj_setup_decoder(codec, ctypes.byref(_DEFAULT_PARAMS)):
            raise RuntimeError("opj_setup_decoder failed")
        if not _OPJ.opj_read_header(stream, codec, ctypes.byref(img_ptr)):
            raise RuntimeError("opj_read_header failed")
        if not _OPJ.opj_decode(codec, stream, img_ptr):
            raise RuntimeError("opj_decode failed")
        _OPJ.opj_end_decompress(codec, stream)
        comp = img_ptr.contents.comps[0]
        arr = np.ctypeslib.as_array(comp.data, shape=(comp.h * comp.w,)).copy().reshape(comp.h, comp.w)
        return arr
    finally:
        if img_ptr:
            _OPJ.opj_image_destroy(img_ptr)
        _OPJ.opj_stream_destroy(stream)
        _OPJ.opj_destroy_codec(codec)


def parse_grib2_file(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Parse all fields (including multi-field messages like UGRD/VGRD) from a CFSv2 GRIB2 file."""
    data = path.read_bytes()
    off = 0
    total = len(data)
    fields: dict[str, np.ndarray] = {}
    meta: dict[str, str] = {}

    while off < total:
        if data[off : off + 4] != b"GRIB":
            raise ValueError(f"Bad GRIB magic at offset {off} in {path}")
        mlen = struct.unpack(">Q", data[off + 8 : off + 16])[0]
        pos = off + 16
        end = off + mlen
        prod_name = None
        drs = None
        while pos < end - 4:
            if data[pos : pos + 4] == b"7777":
                break
            slen = struct.unpack(">I", data[pos : pos + 4])[0]
            snum = data[pos + 4]
            sec = data[pos : pos + slen]
            if snum == 1 and "ref_time" not in meta:
                yr, mo, dy, hr = struct.unpack(">HBBB", sec[12:17])
                meta["ref_time"] = f"{yr:04d}-{mo:02d}-{dy:02d}T{hr:02d}:00:00Z"
            elif snum == 3:
                ni, nj = struct.unpack(">II", sec[30:38])
                if (ni, nj) != (384, 190):
                    raise ValueError(f"Unexpected grid {(ni, nj)} in {path}")
            elif snum == 4:
                pcat, pnum = sec[9], sec[10]
                prod_name = PARAM_MAP.get((pcat, pnum))
            elif snum == 5:
                tmpl = struct.unpack(">H", sec[9:11])[0]
                if tmpl != 40:
                    raise ValueError(f"Unsupported DRS template 5.{tmpl} in {path}")
                ref_val = struct.unpack(">f", sec[11:15])[0]
                bs_raw = struct.unpack(">H", sec[15:17])[0]
                bs = -(bs_raw & 0x7FFF) if (bs_raw & 0x8000) else bs_raw
                ds_raw = struct.unpack(">H", sec[17:19])[0]
                ds = -(ds_raw & 0x7FFF) if (ds_raw & 0x8000) else ds_raw
                drs = (ref_val, bs, ds)
            elif snum == 6:
                if sec[5] != 255:
                    raise ValueError(f"Unexpected bitmap indicator {sec[5]} in {path}")
            elif snum == 7:
                if prod_name is not None:
                    raw = decode_j2k(sec[5:])
                    r, e, d = drs
                    fields[prod_name] = (r + raw.astype(np.float64) * (2.0**e)) / (10.0**d)
            pos += slen
        off = end
    return fields, meta


def make_bilinear_weights(hub_lats: np.ndarray, hub_lons: np.ndarray) -> tuple[np.ndarray, ...]:
    """Precompute bilinear interpolation indices and weights on T126 Gaussian grid (384 x 190)."""
    x_gl, _ = np.polynomial.legendre.leggauss(190)
    grid_lats = np.degrees(np.arcsin(x_gl))[::-1]  # strictly descending (+89.28 -> -89.28)
    dlon = 360.0 / 384.0

    # Latitude indices (descending array)
    asc_lats = grid_lats[::-1]
    iy_hi_asc = np.clip(np.searchsorted(asc_lats, hub_lats), 1, 189)
    iy_lo_asc = iy_hi_asc - 1
    wy = (hub_lats - asc_lats[iy_lo_asc]) / (asc_lats[iy_hi_asc] - asc_lats[iy_lo_asc])
    # Map back to descending indices: idx_desc = 189 - idx_asc
    y0 = 189 - iy_hi_asc  # northern point (larger lat)
    y1 = 189 - iy_lo_asc  # southern point (smaller lat)
    w_south = 1.0 - wy
    w_north = wy

    # Longitude indices (uniform 0..359.0625 with periodic wrap)
    lon_f = (hub_lons % 360.0) / dlon
    x0 = np.floor(lon_f).astype(np.int64) % 384
    x1 = (x0 + 1) % 384
    wx = lon_f - np.floor(lon_f)
    return y0, y1, x0, x1, w_north, w_south, wx


def interp_grid(arr: np.ndarray, y0, y1, x0, x1, w_north, w_south, wx) -> np.ndarray:
    v00 = arr[y0, x0]
    v01 = arr[y0, x1]
    v10 = arr[y1, x0]
    v11 = arr[y1, x1]
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * w_north + bot * w_south


def spfh_to_dewpoint_c(spfh: np.ndarray, p_hpa: float = 1013.25) -> np.ndarray:
    """Convert specific humidity (kg/kg) to dew point (°C) via Bolton/Magnus inversion."""
    q = np.clip(spfh, 1e-7, 0.05)
    e_hpa = (q * p_hpa) / (0.622 + 0.378 * q)
    ln_r = np.log(np.clip(e_hpa / 6.112, 1e-7, None))
    return (243.5 * ln_r) / (17.67 - ln_r)


def build_hub_weights(hubs: pl.DataFrame) -> pl.DataFrame:
    """Compute exact Grid-India PSP empirical demand, solar, and wind hub weights."""
    psp = json.loads(PSP_WEIGHTS_JSON.read_text())
    sol_share = psp["rldc_solar_share"]
    wnd_share = psp["rldc_wind_share"]

    # Demand weights: normalize exact DEMAND_HUB_BASE per region to PSP rldc_load_share
    d_weights: dict[str, float] = {}
    reg_raw: dict[str, float] = {}
    for h, w in DEMAND_HUB_BASE.items():
        reg = REGION_SHORT[hubs.filter(pl.col("hub") == h)["region"][0]]
        reg_raw[reg] = reg_raw.get(reg, 0.0) + w
    load_share = psp["rldc_load_share"]
    for h, w in DEMAND_HUB_BASE.items():
        reg = REGION_SHORT[hubs.filter(pl.col("hub") == h)["region"][0]]
        d_weights[h] = w * (load_share[reg] / reg_raw[reg])

    # Solar weights across solar / solar_wind hubs, scaled by PSP RLDC solar share
    sol_rows = hubs.filter(pl.col("type").is_in(["solar", "solar_wind"]))
    sol_counts = sol_rows.group_by("region").len()
    sol_cnt_map = {r["region"]: r["len"] for r in sol_counts.iter_rows(named=True)}
    s_weights_raw = {
        r["hub"]: sol_share[REGION_SHORT[r["region"]]] / sol_cnt_map[r["region"]]
        for r in sol_rows.iter_rows(named=True)
    }
    s_tot = sum(s_weights_raw.values())
    s_weights = {k: v / s_tot for k, v in s_weights_raw.items()}

    # Wind weights across wind / solar_wind hubs, scaled by PSP RLDC wind share
    wnd_rows = hubs.filter(pl.col("type").is_in(["wind", "solar_wind"]))
    wnd_counts = wnd_rows.group_by("region").len()
    wnd_cnt_map = {r["region"]: r["len"] for r in wnd_counts.iter_rows(named=True)}
    w_weights_raw = {
        r["hub"]: wnd_share[REGION_SHORT[r["region"]]] / wnd_cnt_map[r["region"]]
        for r in wnd_rows.iter_rows(named=True)
    }
    w_tot = sum(w_weights_raw.values())
    w_weights = {k: v / w_tot for k, v in w_weights_raw.items()}

    return hubs.with_columns(
        pl.col("hub").replace_strict(d_weights, default=0.0).cast(pl.Float64).alias("demand_weight"),
        pl.col("hub").replace_strict(s_weights, default=0.0).cast(pl.Float64).alias("solar_weight"),
        pl.col("hub").replace_strict(w_weights, default=0.0).cast(pl.Float64).alias("wind_weight"),
    )


def ym_diff(target_ym: str, init_ym: str) -> int:
    ty, tm = map(int, target_ym.split("-"))
    iy, im = map(int, init_ym.split("-"))
    return (ty - iy) * 12 + (tm - im)


def ym_add(ym: str, k: int) -> str:
    y, m = map(int, ym.split("-"))
    tot = y * 12 + (m - 1) + k
    return f"{tot // 12:04d}-{tot % 12 + 1:02d}"


def extract_all_files() -> pl.DataFrame:
    hubs = build_hub_weights(pl.read_csv(HUBS_CSV))
    hub_names = hubs["hub"].to_list()
    hub_regions = hubs["region"].to_list()
    hub_types = hubs["type"].to_list()
    hub_lats = hubs["lat"].to_numpy()
    hub_lons = hubs["lon"].to_numpy()
    w_dem = hubs["demand_weight"].to_numpy()
    w_sol = hubs["solar_weight"].to_numpy()
    w_wnd = hubs["wind_weight"].to_numpy()

    interp_params = make_bilinear_weights(hub_lats, hub_lons)
    files = sorted(BACKFILL_DIR.glob("*/*.grb2"))
    print(f"Found {len(files)} GRIB2 files under {BACKFILL_DIR}")
    if not files:
        raise FileNotFoundError("No .grb2 files found!")

    pat = re.compile(r"flxf\.01\.(\d{8})(\d{2})\.(\d{6})\.avrg\.grib(?:\.(\d{2}Z))?\.india_vars\.grb2")
    t0 = time.time()
    records: list[dict] = []
    for idx, fp in enumerate(files, 1):
        m = pat.match(fp.name)
        if not m:
            raise ValueError(f"Unexpected filename format: {fp.name}")
        init_ymd, init_hr, target_ym_raw, cycle_tag = m.groups()
        cycle_tag = cycle_tag or "24H"
        init_month = f"{init_ymd[:4]}-{init_ymd[4:6]}"
        init_date = f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]}"
        target_month = f"{target_ym_raw[:4]}-{target_ym_raw[4:6]}"
        lead_months = ym_diff(target_month, init_month)

        fields, _meta = parse_grib2_file(fp)
        missing = set(PARAM_MAP.values()) - set(fields.keys())
        if missing:
            raise ValueError(f"Missing fields {missing} in {fp}")

        tmp_c = interp_grid(fields["tmp_k"], *interp_params) - 273.15
        tmax_c = interp_grid(fields["tmax_k"], *interp_params) - 273.15
        tmin_c = interp_grid(fields["tmin_k"], *interp_params) - 273.15
        spfh = interp_grid(fields["spfh_kg_kg"], *interp_params)
        td_c = spfh_to_dewpoint_c(spfh)
        prate_mm_day = interp_grid(fields["prate_kg_m2_s"], *interp_params) * 86400.0
        dswrf_w_m2 = np.maximum(interp_grid(fields["dswrf_w_m2"], *interp_params), 0.0)
        u10 = interp_grid(fields["ugrd_10m"], *interp_params)
        v10 = interp_grid(fields["vgrd_10m"], *interp_params)
        wind_ms = np.hypot(u10, v10)
        tcdc_pct = interp_grid(fields["tcdc_pct"], *interp_params)
        cdd_24 = np.maximum(tmp_c - 24.0, 0.0)
        hdd_18 = np.maximum(18.0 - tmp_c, 0.0)
        # Also compute CDD/HDD from midpoint(TMAX,TMIN) for diagnostic comparison
        tmid_c = 0.5 * (tmax_c + tmin_c)

        for i in range(len(hub_names)):
            records.append(
                {
                    "init_month": init_month,
                    "init_date": init_date,
                    "init_cycle": cycle_tag,
                    "target_month": target_month,
                    "target_cal_month": int(target_month[5:7]),
                    "lead_months": lead_months,
                    "hub": hub_names[i],
                    "region": hub_regions[i],
                    "hub_type": hub_types[i],
                    "lat": float(hub_lats[i]),
                    "lon": float(hub_lons[i]),
                    "demand_weight": float(w_dem[i]),
                    "solar_weight": float(w_sol[i]),
                    "wind_weight": float(w_wnd[i]),
                    "tmp_c": float(tmp_c[i]),
                    "tmax_c": float(tmax_c[i]),
                    "tmin_c": float(tmin_c[i]),
                    "tmid_c": float(tmid_c[i]),
                    "spfh_kg_kg": float(spfh[i]),
                    "td_c": float(td_c[i]),
                    "dew_dep_c": float(tmp_c[i] - td_c[i]),
                    "prate_mm_day": float(prate_mm_day[i]),
                    "dswrf_w_m2": float(dswrf_w_m2[i]),
                    "dswrf_mj_m2_day": float(dswrf_w_m2[i] * 0.0864),
                    "ugrd_10m": float(u10[i]),
                    "vgrd_10m": float(v10[i]),
                    "wind_10m_ms": float(wind_ms[i]),
                    "wind_10m_kmh": float(wind_ms[i] * 3.6),
                    "tcdc_pct": float(tcdc_pct[i]),
                    "cdd_24": float(cdd_24[i]),
                    "hdd_18": float(hdd_18[i]),
                    "source_file": fp.name,
                }
            )
        if idx % 60 == 0 or idx == len(files):
            print(f"  parsed {idx}/{len(files)} files ({time.time()-t0:.1f}s)", flush=True)

    df = pl.DataFrame(records).sort(["init_month", "target_month", "hub"])
    df.write_parquet(OUT_PARQUET)
    df.write_csv(OUT_CSV)
    print(f"Saved {df.shape} -> {OUT_PARQUET} and {OUT_CSV} in {time.time()-t0:.1f}s")
    return df


def aggregate_psp_monthly(df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate 18 hubs -> Grid-India PSP empirical weighted national + key regional metrics."""
    return (
        df.group_by(["init_month", "init_date", "target_month", "target_cal_month", "lead_months"])
        .agg(
            (pl.col("tmp_c") * pl.col("demand_weight")).sum().alias("dem_tmp_c"),
            (pl.col("tmax_c") * pl.col("demand_weight")).sum().alias("dem_tmax_c"),
            (pl.col("tmin_c") * pl.col("demand_weight")).sum().alias("dem_tmin_c"),
            (pl.col("tmid_c") * pl.col("demand_weight")).sum().alias("dem_tmid_c"),
            (pl.col("td_c") * pl.col("demand_weight")).sum().alias("dem_td_c"),
            (pl.col("dew_dep_c") * pl.col("demand_weight")).sum().alias("dem_dew_dep_c"),
            (pl.col("cdd_24") * pl.col("demand_weight")).sum().alias("dem_cdd_24"),
            (pl.col("hdd_18") * pl.col("demand_weight")).sum().alias("dem_hdd_18"),
            (pl.col("prate_mm_day") * pl.col("demand_weight")).sum().alias("dem_prate_mm_day"),
            (pl.col("tcdc_pct") * pl.col("demand_weight")).sum().alias("dem_tcdc_pct"),
            (pl.col("dswrf_mj_m2_day") * pl.col("solar_weight")).sum().alias("sol_dswrf_mj_day"),
            (pl.col("tcdc_pct") * pl.col("solar_weight")).sum().alias("sol_tcdc_pct"),
            (pl.col("wind_10m_kmh") * pl.col("wind_weight")).sum().alias("wnd_speed_10m_kmh"),
            (pl.col("prate_mm_day") * pl.col("solar_weight")).sum().alias("sol_prate_mm_day"),
            pl.col("tmp_c").filter(pl.col("region") == "NRLDC").mean().alias("nr_tmp_c"),
            pl.col("hdd_18").filter(pl.col("region") == "NRLDC").mean().alias("nr_hdd_18"),
            pl.col("cdd_24").filter(pl.col("region") == "NRLDC").mean().alias("nr_cdd_24"),
        )
        .sort(["init_month", "target_month"])
    )


def aggregate_era5_monthly() -> pl.DataFrame:
    hubs = build_hub_weights(pl.read_csv(HUBS_CSV)).select(["hub", "demand_weight", "solar_weight", "wind_weight"])
    era5 = (
        pl.read_parquet(ERA5_DAILY)
        .join(hubs, on="hub", how="inner")
        .with_columns(pl.col("date").dt.strftime("%Y-%m").alias("target_month"))
    )
    # Require full or near-full months (>= 25 days) so Dec 2026 (19 days) is flagged separately
    n_days = era5.group_by("target_month").agg(pl.col("date").n_unique().alias("n_days"))
    hub_mo = (
        era5.group_by(["target_month", "hub", "region"])
        .agg(
            pl.col("temperature_2m_mean").mean().alias("era_t2m_mean"),
            pl.col("temperature_2m_max").mean().alias("era_t2m_max"),
            pl.col("temperature_2m_min").mean().alias("era_t2m_min"),
            pl.col("dew_point_2m_mean").mean().alias("era_td2m_mean"),
            pl.col("precipitation_sum").mean().alias("era_prate_mm_day"),
            pl.col("shortwave_radiation_sum").mean().alias("era_dswrf_mj_day"),
            pl.col("wind_speed_10m_mean").mean().alias("era_wind_10m_kmh"),
            pl.col("cloud_cover_mean").mean().alias("era_tcdc_pct"),
            pl.col("cdd_24").mean().alias("era_cdd_24_dailymean"),
            pl.col("hdd_18").mean().alias("era_hdd_18_dailymean"),
            pl.col("demand_weight").first(),
            pl.col("solar_weight").first(),
            pl.col("wind_weight").first(),
        )
        .with_columns(
            (pl.col("era_t2m_mean") - 24.0).clip(lower_bound=0.0).alias("era_cdd_24_momean"),
            (18.0 - pl.col("era_t2m_mean")).clip(lower_bound=0.0).alias("era_hdd_18_momean"),
        )
    )
    nat = (
        hub_mo.group_by("target_month")
        .agg(
            (pl.col("era_t2m_mean") * pl.col("demand_weight")).sum().alias("era_dem_t2m_mean"),
            (pl.col("era_t2m_max") * pl.col("demand_weight")).sum().alias("era_dem_t2m_max"),
            (pl.col("era_t2m_min") * pl.col("demand_weight")).sum().alias("era_dem_t2m_min"),
            (pl.col("era_td2m_mean") * pl.col("demand_weight")).sum().alias("era_dem_td2m_mean"),
            (pl.col("era_prate_mm_day") * pl.col("demand_weight")).sum().alias("era_dem_prate_mm_day"),
            (pl.col("era_tcdc_pct") * pl.col("demand_weight")).sum().alias("era_dem_tcdc_pct"),
            (pl.col("era_cdd_24_dailymean") * pl.col("demand_weight")).sum().alias("era_dem_cdd_24"),
            (pl.col("era_hdd_18_dailymean") * pl.col("demand_weight")).sum().alias("era_dem_hdd_18"),
            (pl.col("era_dswrf_mj_day") * pl.col("solar_weight")).sum().alias("era_sol_dswrf_mj_day"),
            (pl.col("era_tcdc_pct") * pl.col("solar_weight")).sum().alias("era_sol_tcdc_pct"),
            (pl.col("era_wind_10m_kmh") * pl.col("wind_weight")).sum().alias("era_wnd_speed_10m_kmh"),
            pl.col("era_t2m_mean").filter(pl.col("region") == "NRLDC").mean().alias("era_nr_t2m_mean"),
            pl.col("era_t2m_min").filter(pl.col("region") == "NRLDC").mean().alias("era_nr_t2m_min"),
            pl.col("era_cdd_24_dailymean").filter(pl.col("region") == "NRLDC").mean().alias("era_nr_cdd_24"),
            pl.col("era_hdd_18_dailymean").filter(pl.col("region") == "NRLDC").mean().alias("era_nr_hdd_18"),
        )
        .join(n_days, on="target_month", how="inner")
        .sort("target_month")
    )
    return nat


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def causal_bias_correct(joined: pl.DataFrame, fc_col: str, obs_col: str, out_col: str) -> pl.DataFrame:
    """Strictly causal expanding prior-year bias correction per (lead_months, target_cal_month).
    Uses ONLY target_month strictly BEFORE init_month (zero look-ahead!).
    Falls back to overall lead-level prior bias when <1 prior same-calendar-month obs exists.
    """
    rows = joined.sort(["init_month", "target_month"]).to_dicts()
    bc_vals = np.full(len(rows), np.nan)
    anom_fc = np.full(len(rows), np.nan)
    anom_obs = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        init_m = r["init_month"]
        lead = r["lead_months"]
        cal_m = r["target_cal_month"]
        # Strictly known before init_month! (target_month < init_month)
        hist_same = [
            x for x in rows[:i]
            if x["lead_months"] == lead and x["target_cal_month"] == cal_m and x["target_month"] < init_m
        ]
        if hist_same:
            bias = float(np.mean([x[fc_col] - x[obs_col] for x in hist_same]))
            bc_vals[i] = r[fc_col] - bias
            anom_fc[i] = r[fc_col] - float(np.mean([x[fc_col] for x in hist_same]))
            anom_obs[i] = r[obs_col] - float(np.mean([x[obs_col] for x in hist_same]))
        else:
            hist_lead = [x for x in rows[:i] if x["lead_months"] == lead and x["target_month"] < init_m]
            if hist_lead:
                bias = float(np.mean([x[fc_col] - x[obs_col] for x in hist_lead]))
                bc_vals[i] = r[fc_col] - bias
    return joined.sort(["init_month", "target_month"]).with_columns(
        pl.Series(out_col, bc_vals),
        pl.Series(f"{out_col}_anom_fc", anom_fc),
        pl.Series(f"{out_col}_anom_obs", anom_obs),
    )


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan")
    ra = np.argsort(np.argsort(a[m])).astype(float)
    rb = np.argsort(np.argsort(b[m])).astype(float)
    return safe_corr(ra, rb)


def fit_ridge_jax(X: jnp.ndarray, y: jnp.ndarray, lam: float) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    mu = jnp.mean(X, axis=0)
    sd = jnp.std(X, axis=0) + 1e-8
    Xs = (X - mu) / sd
    w = jnp.linalg.solve(Xs.T @ Xs + lam * jnp.eye(Xs.shape[1]), Xs.T @ y)
    return mu, sd, w


def run_validation(cfs_df: pl.DataFrame) -> None:
    psp_mo = aggregate_psp_monthly(cfs_df)
    era_mo = aggregate_era5_monthly().filter(pl.col("n_days") >= 25)  # completed months: 2022-04 -> 2026-11

    print("\n=== CRITICAL DATA-PRODUCT PHASE CHECK (00Z = 05:30 IST!) ===")
    april_check = (
        cfs_df.filter((pl.col("hub") == "delhi") & (pl.col("lead_months") == 0) & (pl.col("target_cal_month") == 4))
        .select(["init_month", "target_month", "tmp_c", "tmax_c", "tmin_c", "dswrf_w_m2", "prate_mm_day", "wind_10m_kmh", "tcdc_pct"])
    )
    print("Delhi April lead-0 CFSv2 (00Z synoptic-hour monthly avg):")
    print(april_check)
    era_apr = (
        pl.read_parquet(ERA5_DAILY)
        .filter((pl.col("hub") == "delhi") & (pl.col("date").dt.month() == 4) & (pl.col("date").dt.year() <= 2026))
        .group_by(pl.col("date").dt.year().alias("year"))
        .agg(
            pl.col("temperature_2m_mean").mean().alias("era_tmean"),
            pl.col("temperature_2m_max").mean().alias("era_tmax"),
            pl.col("temperature_2m_min").mean().alias("era_tmin"),
            pl.col("shortwave_radiation_sum").mean().alias("era_sw_mj"),
            pl.col("wind_speed_10m_mean").mean().alias("era_w10_kmh"),
            pl.col("cloud_cover_mean").mean().alias("era_tcdc"),
        )
        .sort("year")
    )
    print("Delhi April ERA5 full 24h daily means:")
    print(era_apr)

    joined = psp_mo.join(era_mo, on="target_month", how="inner").sort(["init_month", "target_month"])
    print(f"\nJoined completed target months: {joined['target_month'].min()} -> {joined['target_month'].max()} (rows={joined.height})")

    # 1. Raw & Causal Bias-Corrected Skill vs ERA5 by Lead Month (0..4)
    pairs = [
        ("dem_tmp_c", "era_dem_t2m_mean", "Demand TMP_00Z vs ERA5 T2m_mean (°C)"),
        ("dem_tmp_c", "era_dem_t2m_min", "Demand TMP_00Z vs ERA5 T2m_min (°C) [phase-matched!]"),
        ("dem_tmax_c", "era_dem_t2m_mean", "Demand TMAX_00Z vs ERA5 T2m_mean (°C)"),
        ("dem_prate_mm_day", "era_dem_prate_mm_day", "Demand PRATE vs ERA5 precip (mm/day)"),
        ("wnd_speed_10m_kmh", "era_wnd_speed_10m_kmh", "Wind-hub 10m speed vs ERA5 (km/h)"),
        ("dem_tcdc_pct", "era_dem_tcdc_pct", "Demand TCDC vs ERA5 cloud (%)"),
        ("sol_dswrf_mj_day", "era_sol_dswrf_mj_day", "Solar-hub DSWRF_00Z vs ERA5 SW (MJ/m²/d)"),
        ("dem_cdd_24", "era_dem_cdd_24", "Demand CDD_24_00Z vs ERA5 CDD_24"),
        ("dem_hdd_18", "era_dem_hdd_18", "Demand HDD_18_00Z vs ERA5 HDD_18"),
        ("nr_tmp_c", "era_nr_t2m_min", "NRLDC TMP_00Z vs ERA5 NRLDC T2m_min (°C)"),
    ]
    print("\n=== 1. FORECAST SKILL VS ERA5 BY LEAD MONTH (RAW + STRICT CAUSAL BIAS-CORRECTED + ANOMALY CORR) ===")
    for fc_col, obs_col, label in pairs:
        j_bc = causal_bias_correct(joined, fc_col, obs_col, "fc_bc")
        print(f"\n--- {label} ---")
        print(f"{'Lead':>4s} {'N_all':>5s} {'r_raw':>7s} {'bias_raw':>9s} {'RMSE_raw':>9s} | {'N_bc':>4s} {'r_bc':>7s} {'RMSE_bc':>8s} {'r_anom':>7s}")
        for lead in range(5):
            sub = j_bc.filter(pl.col("lead_months") == lead)
            fc = sub[fc_col].to_numpy()
            obs = sub[obs_col].to_numpy()
            r_raw = safe_corr(fc, obs)
            bias_raw = float(np.mean(fc - obs))
            rmse_raw = float(np.sqrt(np.mean((fc - obs) ** 2)))
            bc = sub["fc_bc"].to_numpy()
            m_bc = np.isfinite(bc)
            n_bc = int(m_bc.sum())
            r_bc = safe_corr(bc, obs)
            rmse_bc = float(np.sqrt(np.mean((bc[m_bc] - obs[m_bc]) ** 2))) if n_bc > 0 else float("nan")
            r_anom = safe_corr(sub["fc_bc_anom_fc"].to_numpy(), sub["fc_bc_anom_obs"].to_numpy())
            print(
                f"{lead:4d} {sub.height:5d} {r_raw:+7.3f} {bias_raw:+9.3f} {rmse_raw:9.3f} | "
                f"{n_bc:4d} {r_bc:+7.3f} {rmse_bc:8.3f} {r_anom:+7.3f}"
            )

    # Also print ALL-TIME climatology-anomaly correlation (diagnostic upper bound with full-sample clim)
    print("\n=== 1B. FULL-SAMPLE CLIMATOLOGY ANOMALY CORRELATION (DIAGNOSTIC — NOT CAUSAL, FOR COMPARISON) ===")
    for fc_col, obs_col, label in [
        ("dem_tmp_c", "era_dem_t2m_mean", "Demand TMP_00Z vs ERA5 T2m_mean"),
        ("dem_tmp_c", "era_dem_t2m_min", "Demand TMP_00Z vs ERA5 T2m_min"),
        ("dem_prate_mm_day", "era_dem_prate_mm_day", "Demand PRATE vs ERA5 precip"),
        ("wnd_speed_10m_kmh", "era_wnd_speed_10m_kmh", "Wind-hub 10m speed vs ERA5"),
        ("dem_tcdc_pct", "era_dem_tcdc_pct", "Demand TCDC vs ERA5 cloud"),
        ("nr_tmp_c", "era_nr_t2m_min", "NRLDC TMP_00Z vs ERA5 NRLDC T2m_min"),
    ]:
        vals = []
        for lead in range(5):
            sub = (
                joined.filter(pl.col("lead_months") == lead)
                .with_columns(
                    (pl.col(fc_col) - pl.col(fc_col).mean().over("target_cal_month")).alias("fa"),
                    (pl.col(obs_col) - pl.col(obs_col).mean().over("target_cal_month")).alias("oa"),
                )
            )
            vals.append(f"L{lead}={safe_corr(sub['fa'].to_numpy(), sub['oa'].to_numpy()):+.3f} (n={sub.height})")
        print(f"  {label:38s}: " + " | ".join(vals))

    # 2. Monthly IEX DAM DDR change: DDR(target) - DDR(init-1)
    dam = pl.read_parquet(DAM_DAILY).sort("date").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("num"),
    )
    ddr_mo = (
        dam.group_by("ym")
        .agg(
            (pl.col("num").sum() / pl.col("mcv_mwh").sum()).alias("ddr"),
            pl.col("date").count().alias("n_days"),
        )
        .filter(pl.col("n_days") >= 25)
        .sort("ym")
    )
    ddr_map = {r["ym"]: float(r["ddr"]) for r in ddr_mo.iter_rows(named=True)}

    # Add prev_ym = init_month - 1 and compute realized d_ddr = DDR(target) - DDR(init - 1)
    cfs_ddr = psp_mo.with_columns(
        pl.col("init_month").map_elements(lambda s: ym_add(s, -1), return_dtype=pl.Utf8).alias("ref_month"),
    ).with_columns(
        pl.col("target_month").replace_strict(ddr_map, default=None).cast(pl.Float64).alias("target_ddr"),
        pl.col("ref_month").replace_strict(ddr_map, default=None).cast(pl.Float64).alias("ref_ddr"),
    ).filter(pl.col("target_ddr").is_finite() & pl.col("ref_ddr").is_finite()).with_columns(
        (pl.col("target_ddr") - pl.col("ref_ddr")).alias("d_ddr"),
    )

    # Strict causal weather forecast delta: CFSv2(target) - ERA5_realized(init - 1)!
    # Note: ERA5(init - 1) is 100% realized and known at start of init_month!
    era_ref = era_mo.select([
        pl.col("target_month").alias("ref_month"),
        pl.col("era_dem_t2m_min").alias("ref_t2m_min"),
        pl.col("era_dem_t2m_mean").alias("ref_t2m_mean"),
        pl.col("era_dem_cdd_24").alias("ref_cdd_24"),
        pl.col("era_dem_hdd_18").alias("ref_hdd_18"),
        pl.col("era_dem_prate_mm_day").alias("ref_prate"),
        pl.col("era_wnd_speed_10m_kmh").alias("ref_wnd"),
        pl.col("era_nr_t2m_min").alias("ref_nr_t2m_min"),
    ])
    # Causal BC CFSv2 first against ERA5 target_month (strictly target_month < init_month)
    cfs_era = cfs_ddr.join(era_mo, on="target_month", how="inner").join(era_ref, on="ref_month", how="inner")
    cfs_era = causal_bias_correct(cfs_era, "dem_tmp_c", "era_dem_t2m_min", "bc_tmin")
    cfs_era = causal_bias_correct(cfs_era, "dem_tmp_c", "era_dem_t2m_mean", "bc_tmean")
    cfs_era = causal_bias_correct(cfs_era, "dem_prate_mm_day", "era_dem_prate_mm_day", "bc_prate")
    cfs_era = causal_bias_correct(cfs_era, "wnd_speed_10m_kmh", "era_wnd_speed_10m_kmh", "bc_wnd")
    cfs_era = cfs_era.with_columns(
        (pl.col("bc_tmin") - pl.col("ref_t2m_min")).alias("fc_dtmin"),
        (pl.col("bc_tmean") - pl.col("ref_t2m_mean")).alias("fc_dtmean"),
        ((pl.col("bc_tmean") - 24.0).clip(lower_bound=0.0) - (pl.col("ref_t2m_mean") - 24.0).clip(lower_bound=0.0)).alias("fc_dcdd"),
        ((18.0 - pl.col("bc_tmean")).clip(lower_bound=0.0) - (18.0 - pl.col("ref_t2m_mean")).clip(lower_bound=0.0)).alias("fc_dhdd"),
        (pl.col("bc_prate") - pl.col("ref_prate")).alias("fc_dprate"),
        (pl.col("bc_wnd") - pl.col("ref_wnd")).alias("fc_dwnd"),
        # Also anomaly-based (vs prior-year same cal month!) — completely removes seasonal cycle!
        pl.col("bc_tmin_anom_fc").alias("anom_tmin"),
        pl.col("bc_prate_anom_fc").alias("anom_prate"),
        pl.col("bc_wnd_anom_fc").alias("anom_wnd"),
        # Realized ERA5 delta (diagnostic oracle comparison!)
        (pl.col("era_dem_t2m_min") - pl.col("ref_t2m_min")).alias("real_dtmin"),
        (pl.col("era_dem_t2m_mean") - pl.col("ref_t2m_mean")).alias("real_dtmean"),
        (pl.col("era_dem_prate_mm_day") - pl.col("ref_prate")).alias("real_dprate"),
    )

    print("\n=== 2. ZERO-LOOKAHEAD PREDICTIVE VALUE FOR MONTHLY DDR CHANGE: DDR(target) - DDR(init-1) ===")
    print("   (Strictly causal BC CFSv2 forecast delta vs ERA5(init-1) — AND vs realized ERA5 oracle delta!)")
    for lead in (0, 1, 2):
        sub = cfs_era.filter(pl.col("lead_months") == lead)
        y = sub["d_ddr"].to_numpy()
        print(f"\n  Lead {lead} (total n={sub.height}, months {sub['target_month'].min()} -> {sub['target_month'].max()}):")
        for col, lbl in [
            ("fc_dtmin", "CFSv2 BC dTmin (seasonal+anom)"),
            ("fc_dtmean", "CFSv2 BC dTmean (seasonal+anom)"),
            ("fc_dcdd", "CFSv2 BC dCDD24"),
            ("fc_dhdd", "CFSv2 BC dHDD18"),
            ("fc_dprate", "CFSv2 BC dPRATE"),
            ("fc_dwnd", "CFSv2 BC dWind"),
            ("anom_tmin", "CFSv2 Tmin ANOMALY (deseason!)"),
            ("anom_prate", "CFSv2 PRATE ANOMALY (deseason!)"),
            ("anom_wnd", "CFSv2 Wind ANOMALY (deseason!)"),
            ("real_dtmin", "[ORACLE] ERA5 dTmin"),
            ("real_dtmean", "[ORACLE] ERA5 dTmean"),
            ("real_dprate", "[ORACLE] ERA5 dPRATE"),
        ]:
            x = sub[col].to_numpy()
            m = np.isfinite(x) & np.isfinite(y)
            print(
                f"    {lbl:34s}: n={int(m.sum()):2d} | Pearson r={safe_corr(x,y):+.3f} | "
                f"Spearman ρ={spearman_corr(x,y):+.3f}"
            )

    # Also test deseasonalized DDR anomaly: (DDR(target) - prior_mean_DDR_same_cal_month) vs CFSv2 anomaly!
    print("\n=== 2B. DESEASONALIZED DDR: DDR(target) - expanding prior DDR(cal_month) vs CFSv2 ===")
    for lead in (0, 1, 2):
        sub_b = (
            psp_mo.filter(pl.col("lead_months") == lead)
            .join(era_mo, on="target_month", how="inner")
            .with_columns(
                pl.col("target_month").replace_strict(ddr_map, default=None).cast(pl.Float64).alias("ddr")
            )
            .filter(pl.col("ddr").is_finite())
            .sort("init_month")
        )
        b_rows = sub_b.to_dicts()
        d_an, t_an, p_an, w_an, et_an, ep_an, ew_an, tms = [], [], [], [], [], [], [], []
        for i, r in enumerate(b_rows):
            h = [
                x for x in b_rows[:i]
                if x["target_cal_month"] == r["target_cal_month"] and x["target_month"] < r["init_month"]
            ]
            if not h:
                continue
            tms.append(r["target_month"])
            d_an.append(r["ddr"] - float(np.mean([x["ddr"] for x in h])))
            t_an.append(r["dem_tmp_c"] - float(np.mean([x["dem_tmp_c"] for x in h])))
            p_an.append(r["dem_prate_mm_day"] - float(np.mean([x["dem_prate_mm_day"] for x in h])))
            w_an.append(r["wnd_speed_10m_kmh"] - float(np.mean([x["wnd_speed_10m_kmh"] for x in h])))
            et_an.append(r["era_dem_t2m_mean"] - float(np.mean([x["era_dem_t2m_mean"] for x in h])))
            ep_an.append(r["era_dem_prate_mm_day"] - float(np.mean([x["era_dem_prate_mm_day"] for x in h])))
            ew_an.append(r["era_wnd_speed_10m_kmh"] - float(np.mean([x["era_wnd_speed_10m_kmh"] for x in h])))
        d_arr = np.array(d_an)
        keep_ex = np.array([m != "2026-09" for m in tms])
        print(f"  Lead {lead} (n={len(d_arr)}):")
        for arr, nm in [
            (t_an, "CFS TMP_anom"),
            (p_an, "CFS PRATE_anom"),
            (w_an, "CFS Wind_anom"),
            (et_an, "[ORA] ERA T2m"),
            (ep_an, "[ORA] ERA Precip"),
            (ew_an, "[ORA] ERA Wind"),
        ]:
            a = np.array(arr)
            pr, pp = stats.pearsonr(a, d_arr)
            sr, sp = stats.spearmanr(a, d_arr)
            pr_ex, _ = stats.pearsonr(a[keep_ex], d_arr[keep_ex])
            print(f"    {nm:16s}: r={pr:+.3f} (p={pp:.4f}) | ρ={sr:+.3f} (p={sp:.4f}) | ex-Sep26 r={pr_ex:+.3f}")

    # Expanding OOS Ridge model for d_ddr using CFSv2 lead-0/1/2 vs pure historical climatology/persistence!
    print("\n=== 2C. EXPANDING OOS RIDGE FOR DDR(target) - DDR(init-1) (2023-05 -> 2026-11) ===")
    for lead in (0, 1, 2):
        sub = cfs_era.filter(pl.col("lead_months") == lead).sort("init_month")
        y_all = sub["d_ddr"].to_numpy()
        # Add simple prior-year seasonal DDR change (strictly causal: same cal_month from prior years!)
        s_rows = sub.to_dicts()
        seas_dddr = np.full(len(s_rows), np.nan)
        for i, r in enumerate(s_rows):
            hs = [x["d_ddr"] for x in s_rows[:i] if x["target_cal_month"] == r["target_cal_month"] and x["target_month"] < r["init_month"]]
            if hs:
                seas_dddr[i] = float(np.mean(hs))
        # Features strictly known on init_month day 1!
        X_wx_all = sub.select(["fc_dtmean", "fc_dcdd", "fc_dhdd", "fc_dprate", "fc_dwnd"]).to_numpy()
        preds_zero, preds_seas, preds_wx, preds_both, trues = [], [], [], [], []
        for i, r in enumerate(s_rows):
            if r["init_month"] < "2023-05":
                continue
            tr_idx = [j for j in range(i) if s_rows[j]["target_month"] < r["init_month"] and np.all(np.isfinite(X_wx_all[j]))]
            if len(tr_idx) < 10 or not np.all(np.isfinite(X_wx_all[i])) or not np.isfinite(seas_dddr[i]):
                continue
            Xtr = jnp.asarray(X_wx_all[tr_idx], dtype=jnp.float64)
            ytr = jnp.asarray(y_all[tr_idx], dtype=jnp.float64)
            mu_w, sd_w, w_w = fit_ridge_jax(Xtr, ytr - jnp.mean(ytr), 10.0)
            p_wx = float(jnp.mean(ytr) + ((jnp.asarray(X_wx_all[i]) - mu_w) / sd_w) @ w_w)

            # Seasonal baseline + residual CFSv2 anomaly!
            tr_s = [j for j in tr_idx if np.isfinite(seas_dddr[j])]
            if len(tr_s) >= 6:
                Xtr_s = jnp.asarray(X_wx_all[tr_s], dtype=jnp.float64)
                rtr_s = jnp.asarray(y_all[tr_s] - seas_dddr[tr_s], dtype=jnp.float64)
                mu_s, sd_s, w_s = fit_ridge_jax(Xtr_s, rtr_s, 15.0)
                p_both = float(seas_dddr[i] + ((jnp.asarray(X_wx_all[i]) - mu_s) / sd_s) @ w_s)
            else:
                p_both = float(seas_dddr[i])

            preds_zero.append(0.0)
            preds_seas.append(float(seas_dddr[i]))
            preds_wx.append(p_wx)
            preds_both.append(p_both)
            trues.append(float(y_all[i]))

        trues_a = np.array(trues)
        def _stat(p, name):
            pa = np.array(p)
            mae = float(np.mean(np.abs(trues_a - pa)))
            dir_acc = float(np.mean(np.sign(pa) == np.sign(trues_a)) * 100) if np.any(pa != 0) else 0.0
            ic = safe_corr(pa, trues_a)
            return f"{name:18s}: MAE=₹{mae:6.1f} | IC={ic:+.3f} | DirAcc={dir_acc:5.1f}%"
        print(f"\n  Lead {lead} OOS (n={len(trues_a)}):")
        print("    " + _stat(preds_zero, "Zero (flat DDR)"))
        print("    " + _stat(preds_seas, "Prior-yr seasonal"))
        print("    " + _stat(preds_wx, "CFSv2 wx only"))
        print("    " + _stat(preds_both, "Seasonal + CFSv2"))

    # 3. Strategy 3 Lift Test (2025-08 -> 2026-11, 16 completed months, Day 1 of delivery month!)
    run_strategy3_lift(psp_mo, era_mo, dam)


def run_strategy3_lift(psp_mo: pl.DataFrame, era_mo: pl.DataFrame, dam: pl.DataFrame) -> None:
    print("\n=== 3. STRATEGY 3 LIFT TEST (DAY 1 OF DELIVERY MONTH, 2025-08 -> 2026-11, 16 MONTHS) ===")
    # Load MCX Rank-1 close on first trading day of each delivery month (exact same universe as backtest_weather_ddr.py!)
    mcx = (
        pl.read_parquet(MCX_DAILY)
        .filter(pl.col("contract_rank") == 1)
        .with_columns(pl.col("expiry").dt.strftime("%Y-%m").alias("ym"))
        .filter((pl.col("ym") >= "2025-08") & (pl.col("ym") <= "2026-11") & (pl.col("date").dt.strftime("%Y-%m") == pl.col("ym")))
        .sort("date")
        .group_by("ym")
        .first()
        .sort("ym")
    )
    print(f"MCX Day-1 Rank-1 contracts: {mcx.height} ({mcx['ym'].min()} -> {mcx['ym'].max()})")

    # Build daily weather panel using ERA5 for smooth elasticity fit (strictly pre-month!)
    hubs = build_hub_weights(pl.read_csv(HUBS_CSV)).select(["hub", "demand_weight"])
    era_d = (
        pl.read_parquet(ERA5_DAILY)
        .join(hubs, on="hub", how="inner")
        .with_columns(
            (pl.col("temperature_2m_mean") - 24.0).clip(lower_bound=0.0).alias("cdd24"),
            (18.0 - pl.col("temperature_2m_mean")).clip(lower_bound=0.0).alias("hdd18"),
        )
        .group_by("date")
        .agg(
            (pl.col("temperature_2m_mean") * pl.col("demand_weight")).sum().alias("nat_t2m"),
            (pl.col("temperature_2m_min") * pl.col("demand_weight")).sum().alias("nat_tmin"),
            (pl.col("cdd24") * pl.col("demand_weight")).sum().alias("nat_cdd24"),
            (pl.col("hdd18") * pl.col("demand_weight")).sum().alias("nat_hdd18"),
            (pl.col("precipitation_sum") * pl.col("demand_weight")).sum().alias("nat_prate"),
        )
        .sort("date")
    )
    dam_s = dam.sort("date").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("num"),
    )
    final_ddr_map = {
        r["ym"]: float(r["final_ddr"])
        for r in dam_s.group_by("ym").agg((pl.col("num").sum() / pl.col("mcv_mwh").sum()).alias("final_ddr")).iter_rows(named=True)
    }

    # Build monthly target-month level elasticity table:
    # (MCP_month - MA14_entering_month) ~ (CDD24_mo - CDD24_14d), (HDD18_mo - HDD18_14d), (PRATE_mo - PRATE_14d)
    # ALSO build daily elasticity model (exact Strategy 3 formula!) to test plugging in CFSv2 lead-0 BC forecast!
    wx_panel = (
        dam_s.join(era_d, on="date", how="inner")
        .sort("date")
        .with_columns(
            pl.col("mcp_rs_mwh").rolling_mean(14).shift(1).alias("mcp_b14"),
            pl.col("nat_cdd24").rolling_mean(14).shift(1).alias("cdd_b14"),
            pl.col("nat_hdd18").rolling_mean(14).shift(1).alias("hdd_b14"),
            pl.col("nat_t2m").rolling_mean(14).shift(1).alias("t2m_b14"),
            pl.col("nat_prate").rolling_mean(14).shift(1).alias("prate_b14"),
        )
        .filter(pl.col("mcp_b14").is_finite() & pl.col("t2m_b14").is_finite())
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_b14")).alias("y_mcp"),
            (pl.col("nat_cdd24") - pl.col("cdd_b14")).alias("d_cdd24"),
            (pl.col("nat_hdd18") - pl.col("hdd_b14")).alias("d_hdd18"),
            (pl.col("nat_t2m") - pl.col("t2m_b14")).alias("d_t2m"),
            (pl.col("nat_prate") - pl.col("prate_b14")).alias("d_prate"),
        )
    )
    yms_p = np.array(wx_panel["ym"].to_list())
    X_d_wx = jnp.asarray(wx_panel.select(["d_cdd24", "d_hdd18", "d_prate"]).to_numpy(), dtype=jnp.float64)
    y_d_mcp = jnp.asarray(wx_panel["y_mcp"].to_numpy(), dtype=jnp.float64)

    # Lead-0 CFSv2 paired with ERA5 for strictly causal bias correction per calendar month
    # Bias-correct CDD_24 and HDD_18 directly (avoids Jensen's inequality mismatch!)
    l0 = (
        psp_mo.filter(pl.col("lead_months") == 0)
        .join(era_mo, on="target_month", how="inner")
        .sort("target_month")
    )
    l0 = causal_bias_correct(l0, "dem_tmp_c", "era_dem_t2m_mean", "bc_tmean")
    l0 = causal_bias_correct(l0, "dem_tmp_c", "era_dem_t2m_min", "bc_tmin")
    l0 = causal_bias_correct(l0, "dem_cdd_24", "era_dem_cdd_24", "bc_cdd24")
    l0 = causal_bias_correct(l0, "dem_hdd_18", "era_dem_hdd_18", "bc_hdd18")
    l0 = causal_bias_correct(l0, "dem_prate_mm_day", "era_dem_prate_mm_day", "bc_prate")
    l0_map = {r["target_month"]: r for r in l0.iter_rows(named=True)}

    dam_map = {r["date"]: r for r in dam_s.iter_rows(named=True)}
    era_map = {r["date"]: r for r in era_d.iter_rows(named=True)}

    # Monthly expanding residual table: (DDR(m) - pre-month MA14) ~ (PRATE_anom, TMP_anom)
    mo_rows = []
    for r in (
        dam_s.group_by("ym")
        .agg((pl.col("num").sum() / pl.col("mcv_mwh").sum()).alias("ddr"), pl.len().alias("n_days"))
        .filter(pl.col("n_days") >= 25)
        .sort("ym")
        .iter_rows(named=True)
    ):
        ym_k = r["ym"]
        if ym_k not in l0_map:
            continue
        d1 = dt.date(int(ym_k[:4]), int(ym_k[5:7]), 1)
        anch_k = [d1 - dt.timedelta(days=k) for k in range(1, 15)]
        if not all(d in dam_map for d in anch_k):
            continue
        cr_k = l0_map[ym_k]
        if not np.isfinite(cr_k["bc_prate_anom_fc"]) or not np.isfinite(cr_k["bc_tmean_anom_fc"]):
            continue
        ma14_k = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in anch_k]))
        mo_rows.append(
            {
                "ym": ym_k,
                "y_res": float(r["ddr"]) - ma14_k,
                "pr_anom": float(cr_k["bc_prate_anom_fc"]),
                "tm_anom": float(cr_k["bc_tmean_anom_fc"]),
            }
        )
    mo_df = pl.DataFrame(mo_rows).sort("ym")

    X_d_pr = jnp.asarray(wx_panel.select(["d_t2m", "d_prate"]).to_numpy(), dtype=jnp.float64)

    rows_out = []
    for r in mcx.iter_rows(named=True):
        ym = r["ym"]
        tdate = r["date"]
        month_end = (tdate.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        known_end = min(tdate + dt.timedelta(days=1), month_end)
        r_num = r_mcv = 0.0
        cur = tdate.replace(day=1)
        while cur <= known_end:
            dr = dam_map[cur]
            r_num += dr["mcp_rs_mwh"] * dr["mcv_mwh"]
            r_mcv += dr["mcv_mwh"]
            cur += dt.timedelta(days=1)
        rem_days = (month_end - known_end).days

        anch = [known_end - dt.timedelta(days=k) for k in range(14)]
        ma14 = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in anch]))
        mcv14 = float(np.mean([dam_map[d]["mcv_mwh"] for d in anch]))
        cdd14 = float(np.mean([era_map[d]["nat_cdd24"] for d in anch if d in era_map]))
        hdd14 = float(np.mean([era_map[d]["nat_hdd18"] for d in anch if d in era_map]))
        pr14 = float(np.mean([era_map[d]["nat_prate"] for d in anch if d in era_map]))
        t2m14 = float(np.mean([era_map[d]["nat_t2m"] for d in anch if d in era_map]))

        pre_anch = [tdate.replace(day=1) - dt.timedelta(days=k) for k in range(1, 15)]
        ma14_pre = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in pre_anch]))

        tr = yms_p < ym
        mu_w, sd_w, w_w = fit_ridge_jax(X_d_wx[tr], y_d_mcp[tr], 40.0)
        mu_p, sd_p, w_p = fit_ridge_jax(X_d_pr[tr], y_d_mcp[tr], 40.0)

        cr = l0_map[ym]
        # 1) Direct bias-corrected CDD24/HDD18/PRATE (Jensen-free!)
        dx_bc = jnp.asarray([float(cr["bc_cdd24"]) - cdd14, float(cr["bc_hdd18"]) - hdd14, float(cr["bc_prate"]) - pr14], dtype=jnp.float64)
        adj_bc = float(((dx_bc - mu_w) / sd_w) @ w_w)
        # 2) Causal BC PRATE only (zero T2m drift risk!)
        dx_pr = jnp.asarray([0.0, float(cr["bc_prate"]) - pr14], dtype=jnp.float64)
        adj_pr = float(((dx_pr - mu_p) / sd_p) @ w_p)
        # 3) Expanding monthly Ridge on (DDR - MA14) ~ (PRATE_anom, TMP_anom)
        tr_m = mo_df.filter(pl.col("ym") < ym)
        cur_m = mo_df.filter(pl.col("ym") == ym)
        Xm_tp = jnp.asarray(tr_m.select(["pr_anom", "tm_anom"]).to_numpy(), dtype=jnp.float64)
        ym_r = jnp.asarray(tr_m["y_res"].to_numpy(), dtype=jnp.float64)
        mut, sdt, wt = fit_ridge_jax(Xm_tp, ym_r - jnp.mean(ym_r), 15.0)
        adj_mtp = float(jnp.mean(ym_r) + ((jnp.asarray(cur_m.select(["pr_anom", "tm_anom"]).to_numpy()[0]) - mut) / sdt) @ wt)
        # 4) ORACLE ERA5 full-month weather
        dx_or = jnp.asarray([float(cr["era_dem_cdd_24"]) - cdd14, float(cr["era_dem_hdd_18"]) - hdd14, float(cr["era_dem_prate_mm_day"]) - pr14], dtype=jnp.float64)
        adj_or = float(((dx_or - mu_w) / sd_w) @ w_w)

        def _fair(adj: float) -> float:
            return (r_num + rem_days * (ma14 + adj) * mcv14) / (r_mcv + rem_days * mcv14)

        rows_out.append(
            {
                "ym": ym,
                "date": str(tdate),
                "close": float(r["close"]),
                "spread_med": float(r["spread_rs_med"]),
                "final_ddr": final_ddr_map[ym],
                "ma14_pre": ma14_pre,
                "fair_ma14": _fair(0.0),
                "fair_cfs_bc": _fair(adj_bc),
                "fair_cfs_pr": _fair(adj_pr),
                "fair_cfs_ridge": _fair(adj_mtp),
                "fair_oracle": _fair(adj_or),
                "adj_bc": adj_bc,
                "adj_ridge": adj_mtp,
                "adj_oracle": adj_or,
                "t2m_14d": t2m14,
                "cfs_bc_tmean": float(cr["bc_tmean"]),
                "era_tmean": float(cr["era_dem_t2m_mean"]),
            }
        )

    res = pl.DataFrame(rows_out)
    print("\nMonth-by-month comparison (₹/MWh, Jensen-free):")
    print(
        f"{'YM':7s} {'Close':>6s} {'DDR':>6s} | {'MA14':>6s} {'BC_all':>6s} {'PR_onl':>6s} {'RdgTP':>6s} {'Oracl':>6s} | "
        f"{'T_14d':>5s} {'CFSbc':>5s} {'ERA':>5s}"
    )
    for r in res.iter_rows(named=True):
        print(
            f"{r['ym']:7s} {r['close']:6.0f} {r['final_ddr']:6.0f} | "
            f"{r['fair_ma14']:6.0f} {r['fair_cfs_bc']:6.0f} {r['fair_cfs_pr']:6.0f} {r['fair_cfs_ridge']:6.0f} {r['fair_oracle']:6.0f} | "
            f"{r['t2m_14d']:5.1f} {r['cfs_bc_tmean']:5.1f} {r['era_tmean']:5.1f}"
        )

    ddr = res["final_ddr"].to_numpy()
    close = res["close"].to_numpy()
    cost = 0.5 * res["spread_med"].to_numpy() + FEE_RT
    print("\nSummary (16 completed delivery months: 2025-08 -> 2026-11):")
    print(f"  MCX Close Day-1         : MAE=₹{np.mean(np.abs(ddr-close)):6.1f} RMSE=₹{np.sqrt(np.mean((ddr-close)**2)):6.1f}")
    for col, lbl in [
        ("ma14_pre", "Pre-mo MA14 (no MTD)"),
        ("fair_ma14", "Day-1 MA14 + MTD (Base)"),
        ("fair_cfs_bc", "MA14 + BC(CDD,HDD,PR)"),
        ("fair_cfs_pr", "MA14 + BC(PRATE only)"),
        ("fair_cfs_ridge", "MA14 + Ridge(PR,T anom)"),
        ("fair_oracle", "[ORACLE] MA14 + ERA5"),
    ]:
        fv = res[col].to_numpy()
        mae = float(np.mean(np.abs(ddr - fv)))
        rmse = float(np.sqrt(np.mean((ddr - fv) ** 2)))
        edge = fv - close
        pnl_m = ddr - close
        ic = safe_corr(edge, pnl_m)
        net_mwh = np.sign(edge) * pnl_m - cost
        tot_rs = float(np.sum(net_mwh * LOT_MWH))
        wr = float(np.mean(net_mwh > 0) * 100)
        tstat = float(np.mean(net_mwh) / (np.std(net_mwh, ddof=1) / np.sqrt(len(net_mwh)) + 1e-9))
        print(
            f"  {lbl:24s}: MAE=₹{mae:6.1f} RMSE=₹{rmse:6.1f} | Edge IC={ic:+.3f} | "
            f"1-lot Net=₹{tot_rs:+9,.0f} WR={wr:4.1f}% t={tstat:+4.2f}"
        )


def main() -> int:
    import sys
    global BACKFILL_DIR, OUT_PARQUET, OUT_CSV
    if "--daily-mean" in sys.argv:
        BACKFILL_DIR = ROOT / "data" / "weather" / "noaa_cfsv2" / "backfill_24h"
        OUT_PARQUET = ROOT / "data" / "weather" / "noaa_cfsv2" / "cfsv2_24h_rldc_monthly.parquet"
        OUT_CSV = ROOT / "data" / "weather" / "noaa_cfsv2" / "cfsv2_24h_rldc_monthly.csv"
    if "--validate-only" in sys.argv and OUT_PARQUET.exists():
        cfs_df = pl.read_parquet(OUT_PARQUET)
        print(f"Loaded cached {cfs_df.shape} from {OUT_PARQUET}")
    else:
        cfs_df = extract_all_files()
    run_validation(cfs_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
