"""
44_views_forecast.py -- VIEWS conflict forecast for Ethiopia on the PRIO-GRID (0.5 deg cells), for the web map.

VIEWS (Violence & Impacts Early-Warning System; Uppsala University and PRIO) publishes a monthly forecast of state-based
armed conflict for every 0.5 deg cell and each of the next 36 months (https://viewsforecasting.org/data/#api):
  main_mean   predicted battle-related deaths in the cell-month (UCDP state-based definition)
  main_dich   predicted probability of at least 1 battle-related death in the cell-month
Run names give the last month of input data (fatalities003_2026_10_t01 = data to October 2026, forecast November 2026
to October 2029). The same API serves the observed UCDP GED deaths per cell-month (predictors run, ucdp_ged_sb_best_sum),
used here for the 36 months up to the forecast start, so the map can show predicted change against recent history.

The newest fatalities run is used; nothing is fetched again until VIEWS publishes a new one (monthly).

Outputs
  data/raw/views/<run>_eth.json          forecast + observed rows as fetched (cache)
  webmap/data/views.json                 {"src", "run", "fc0", "ob0", "c": [[pg_id, lon, lat, zone, region, [obs], [deaths], [prob %]]]}
  webmap/data/views.geojson              cell squares clipped to Ethiopia, property i = row in c

    python scripts\\44_views_forecast.py [--refresh]
"""
import argparse, importlib.util, json, os, re, sys, warnings
warnings.filterwarnings("ignore", "Geometry is in a geographic CRS")   # overlap areas in degrees: only compared within a cell
import numpy as np, pandas as pd, geopandas as gpd, requests, shapely

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "views"); os.makedirs(RAW, exist_ok=True)
WEB = os.path.join(ROOT, "webmap", "data")
API = "https://api.viewsforecasting.org"
PRED = "predictors_fatalities003_0000_00"
HDR = {"User-Agent": "data-client/1.0"}
N_OBS = 36                                        # months of observed deaths before the forecast


def get(url):
    r = requests.get(url, timeout=300, headers=HDR); r.raise_for_status(); return r.json()


def rows(url):
    """All rows of a paged API query."""
    out = []
    while url:
        d = get(url); out += d.get("data") or []; url = d.get("next_page") or None
    return out


def latest_run():
    runs = get(API + "/")["runs"]
    fr = [(int(m[2]), int(m[3]), int(m[1]), int(m[4]), r) for r in runs
          if (m := re.fullmatch(r"fatalities(\d+)_(\d{4})_(\d{2})_t(\d+)", r)) and 1 <= int(m[3]) <= 12]
    return max(fr)[-1]


def month_id(y, m): return (y - 1980) * 12 + m          # month_id 1 = January 1980
def ym(mid): return f"{1980 + (mid - 1) // 12}-{(mid - 1) % 12 + 1:02d}"


def cell(pg):
    """PRIO-GRID cell centre: 720 columns from 180 W, rows from 90 S, 0.5 deg."""
    r, c = (pg - 1) // 720, (pg - 1) % 720
    return -180 + (c + 0.5) * 0.5, -90 + (r + 0.5) * 0.5


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--refresh", action="store_true"); a = ap.parse_args()
    run = latest_run(); y, m = map(int, re.search(r"_(\d{4})_(\d{2})_", run).groups())
    last = month_id(y, m)                                 # last month of input data
    cache = os.path.join(RAW, f"{run}_eth.json")
    if a.refresh or not os.path.exists(cache):
        fc = rows(f"{API}/{run}/pgm/sb?iso=ETH&pagesize=20000")
        y0, m0 = divmod(last - N_OBS, 12); d0 = f"{1980 + y0}-{m0 + 1:02d}-01"
        d1 = (pd.Timestamp(f"{y}-{m:02d}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
        ob = rows(f"{API}/{PRED}/pgm/px?iso=ETH&date_start={d0}&date_end={d1}&pagesize=20000")
        json.dump({"run": run, "fc": fc, "ob": ob}, open(cache, "w"))
        print(f"fetched VIEWS {run}: {len(fc):,} forecast rows, {len(ob):,} observed rows")
    D = json.load(open(cache))
    F = pd.DataFrame(D["fc"]); O = pd.DataFrame(D["ob"])
    fm = sorted(F.month_id.unique()); om = list(range(last - N_OBS + 1, last + 1))
    assert fm[0] == last + 1, f"forecast starts {ym(fm[0])}, expected {ym(last + 1)}"
    fmean = F.pivot(index="pg_id", columns="month_id", values="main_mean").reindex(columns=fm)
    fprob = F.pivot(index="pg_id", columns="month_id", values="main_dich").reindex(columns=fm)
    obs = O.pivot_table(index="pg_id", columns="month_id", values="ucdp_ged_sb_best_sum", aggfunc="sum").reindex(index=fmean.index, columns=om).fillna(0)
    # zone of each cell (largest overlap) and the cell squares clipped to Ethiopia
    spec = importlib.util.spec_from_file_location("w", os.path.join(ROOT, "scripts", "40_woreda_population.py"))
    w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
    Z = gpd.read_file(w.gdb_path(), layer="eth_admin2", engine="pyogrio").to_crs(4326)
    Z["geometry"] = shapely.make_valid(Z.geometry.values)
    eth = shapely.union_all(Z.geometry.values)
    cells, feats = [], []
    for pg in fmean.index:
        lon, lat = cell(int(pg)); sq = shapely.box(lon - 0.25, lat - 0.25, lon + 0.25, lat + 0.25)
        g = sq.intersection(eth)
        if g.is_empty: continue
        ov = Z.geometry.intersection(sq).area; z = Z.iloc[int(np.argmax(ov.values))]
        i = len(cells)
        cells.append([int(pg), lon, lat, z.adm2_name, z.adm1_name,
                      [int(round(v)) for v in obs.loc[pg].values],
                      [round(float(v), 1) for v in fmean.loc[pg].values],
                      [int(round(100 * float(v))) for v in fprob.loc[pg].values]])
        feats.append({"i": i, "geometry": g})
    G = gpd.GeoDataFrame(feats, crs=4326)
    G["geometry"] = shapely.set_precision(shapely.simplify(G.geometry.values, 0.002), 1e-4)
    G.to_file(os.path.join(WEB, "views.geojson"), driver="GeoJSON", engine="pyogrio")
    out = {"src": "VIEWS (Violence & Impacts Early-Warning System, Uppsala University and PRIO), state-based conflict forecast "
                  "by PRIO-GRID cell; observed deaths UCDP GED via the VIEWS API",
           "run": run, "fc0": ym(fm[0]), "ob0": ym(om[0]), "nf": len(fm), "no": len(om), "c": cells}
    json.dump(out, open(os.path.join(WEB, "views.json"), "w", encoding="utf-8"), separators=(",", ":"), ensure_ascii=False)
    f12 = sum(sum(c[6][:12]) for c in cells); o12 = sum(sum(c[5][-12:]) for c in cells)
    print(f"VIEWS {run}: {len(cells)} cells; forecast {ym(fm[0])}..{ym(fm[-1])}; next 12 months {f12:,.0f} predicted deaths "
          f"vs {o12:,} observed in the last 12 ({ym(om[-12])}..{ym(om[-1])}); "
          f"{os.path.getsize(os.path.join(WEB, 'views.json')) / 1e3:.0f} KB + {os.path.getsize(os.path.join(WEB, 'views.geojson')) / 1e3:.0f} KB")
