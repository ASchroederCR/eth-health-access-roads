"""
20_friction_access.py -- rerun the health-facility referral analysis on the Malaria Atlas Project travel model
(transport-framework 1.16.0, Ethiopia build of 3 Dec 2026) and compare it with the road + slope model (17_health_access.py).

Inputs (MAP_DIR, default ../Travel Friction/Malaria Atlas Project/ethiopia_test next to this project)
  output/edges.csv        MAP's road network: OSM edges (Geofabrik extract of 1 Dec 2026) with GraphHopper car speeds
                          (fwdSpeed / bwdSpeed, km/h) and length (m)
  data/ETH_walking_only_friction_surface_100m_align_ndv.tif
                          MAP walking friction, minutes per metre, 3 arc-seconds (~93 m): ESA WorldCover speeds adjusted
                          for elevation and slope (Copernicus GLO-30)
  data/processed/roads/eth_roads_scored_<init>.parquet   our roads with slowdown tiers (14_)
  data/processed/tables/eth_health_access_<init>.csv     road-model results per facility (17_)

Method (MAP's hybrid model: drive on the road network, walk off it)
  * Graph: MAP's road edges, nodes matched by coordinates; minutes = length / speed (the faster direction).
  * Forecast: each MAP edge takes the slowdown tier of our scored road at its midpoint (within ~30 m; both come from
    OSM) and its speed is multiplied by that tier's factor, overall and per forecast window. Edges with no scored road
    (paths, footways, ways missing from our network) keep MAP's speed. Off-road walking is not slowed.
  * Facilities join the nearest MAP road node; the walk costs MAP's walking friction along the straight line to it.
  * As in 17_: each facility is assigned the hospital it reaches first at normal speeds (health posts also their
    nearest health centre), and the forecast time is measured to that same facility.

Outputs
  data/processed/tables/eth_health_access_friction_<init>.csv   per facility: road-model and MAP-model times
  data/processed/tables/eth_health_access_friction_summary_<init>.csv
  charts/ETH_friction_vs_road_access.png    normal times and forecast added minutes, road vs MAP, counts
  charts/ETH_friction_vs_road_map.png       health centres' added minutes under each model, side by side
  charts/ETH_friction_vs_road_hospitals.png hospital rankings under each model

    python scripts\\20_friction_access.py [--init 2026-11-17]
"""
import argparse, glob, importlib.util, os
import numpy as np, pandas as pd, geopandas as gpd, rasterio, shapely
from scipy import sparse
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("ha", os.path.join(ROOT, "scripts", "17_health_access.py"))
ha = importlib.util.module_from_spec(spec); spec.loader.exec_module(ha)
wn = ha.wn
INK, INK2, MUTED, SURF = wn.INK, wn.INK2, wn.MUTED, wn.SURF
MAP_DIR = os.environ.get("MAP_DIR", os.path.join(os.path.dirname(ROOT), "Travel Friction", "Malaria Atlas Project", "ethiopia_test"))
EDGES = os.path.join(MAP_DIR, "output", "edges.csv")
WALKF = os.path.join(MAP_DIR, "data", "ETH_walking_only_friction_surface_100m_align_ndv.tif")
C_ROAD, C_FRIC = "#2a78d6", "#c95a1c"
MATCH_M = 30                                                      # MAP edge midpoint -> our road, metres


def map_graph():
    """MAP road edges -> node coordinates, endpoints, minutes, midpoints."""
    e = pd.read_csv(EDGES, usecols=["origin_lat", "origin_lon", "destination_lat", "destination_lon", "fwdSpeed", "bwdSpeed", "distance"])
    v = np.maximum(e.fwdSpeed.values, e.bwdSpeed.values)
    e = e[(v > 0) & (e.distance.values > 0)].reset_index(drop=True); v = np.maximum(e.fwdSpeed.values, e.bwdSpeed.values)
    k = lambda la, lo: np.round(lo.values * 1e7).astype(np.int64) * 2_000_000_000 + np.round(la.values * 1e7).astype(np.int64)
    ka, kb = k(e.origin_lat, e.origin_lon), k(e.destination_lat, e.destination_lon)
    keys, inv = np.unique(np.r_[ka, kb], return_inverse=True)
    a, b = inv[:len(e)], inv[len(e):]
    xy = np.zeros((len(keys), 2)); xy[a] = np.c_[e.origin_lon, e.origin_lat]; xy[b] = np.c_[e.destination_lon, e.destination_lat]
    mins = e.distance.values / 1000 / v * 60
    mid = np.c_[(e.origin_lon + e.destination_lon) / 2, (e.origin_lat + e.destination_lat) / 2]
    return xy, a, b, mins, mid


def walk_minutes(F, tr, x0, y0, x1, y1, fill):
    """Minutes to walk the straight line (x0,y0)->(x1,y1) on the friction grid, sampled every ~25 m."""
    out = np.zeros(len(x0))
    dist = np.hypot((x1 - x0) * 111320 * np.cos(np.deg2rad(y0)), (y1 - y0) * 110574)
    n = np.maximum(1, np.ceil(dist / 25).astype(int))
    for k in np.unique(n):
        s = np.nonzero(n == k)[0]
        t = (np.arange(k) + 0.5) / k
        xs = x0[s, None] + (x1 - x0)[s, None] * t; ys = y0[s, None] + (y1 - y0)[s, None] * t
        c = np.clip(((xs - tr.c) / tr.a).astype(int), 0, F.shape[1] - 1); r = np.clip(((ys - tr.f) / tr.e).astype(int), 0, F.shape[0] - 1)
        f = F[r, c]; f = np.where(np.isfinite(f) & (f > 0), f, fill)
        out[s] = f.mean(axis=1) * dist[s]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--init"); a_ = ap.parse_args()
    PROC = os.path.join(ROOT, "data", "processed", "roads")
    f = (os.path.join(PROC, f"eth_roads_scored_{pd.Timestamp(a_.init):%Y%m%d}.parquet") if a_.init else
         sorted(glob.glob(os.path.join(PROC, "eth_roads_scored_*.parquet")))[-1])
    tag = os.path.basename(f).split("_")[-1].split(".")[0]

    xy, A, B, M0, mid = map_graph()
    N = len(xy)
    print(f"MAP road graph: {N:,} nodes, {len(A):,} edges")

    # --- forecast: our tier on each MAP edge -------------------------------------------------------
    g = gpd.read_parquet(f)
    dens = shapely.segmentize(g.geometry.values, 0.0002)            # ~20 m between points
    pts, idx = shapely.get_coordinates(dens, return_index=True)
    tree = cKDTree(np.c_[pts[:, 0] * ha.COSLAT, pts[:, 1]])
    # MAP edges run junction to junction along curving roads, so match on the road both ends lie on: the scored
    # segment found within MATCH_M of both end nodes; otherwise the segment nearest the edge's chord midpoint.
    near = tree.query_ball_point(np.c_[xy[:, 0] * ha.COSLAT, xy[:, 1]], MATCH_M / 111320)
    nseg = [set(idx[p].tolist()) for p in near]
    seg = np.full(len(A), -1)
    for k_, (p, q) in enumerate(zip(A, B)):
        c_ = nseg[p] & nseg[q]
        if c_: seg[k_] = min(c_)
    rest = seg < 0
    dd, j = tree.query(np.c_[mid[rest, 0] * ha.COSLAT, mid[rest, 1]], distance_upper_bound=MATCH_M / 111320)
    seg[np.nonzero(rest)[0][np.isfinite(dd)]] = idx[j[np.isfinite(dd)]]
    hit = seg >= 0
    print(f"matched on both end nodes: {(~rest).mean():.0%} of edges, by midpoint: {(hit & rest).mean():.0%}")
    def factor(col):
        fac = np.ones(len(A))
        vals = g[col].map(ha.SPEED_F).fillna(1.0).values if col.startswith("tier") else g[col].values
        fac[hit] = vals[seg[hit]]; return fac
    F1 = factor("speed_factor"); FW = [factor(f"tier_w{w}") for w in ha.WINS]
    print(f"MAP edges matched to a scored road: {hit.mean():.0%}; slowed by the forecast (worst window): {(F1 < 1).mean():.0%}")
    mk = lambda w: sparse.coo_matrix((w + 1e-6, (A, B)), shape=(N, N)).tocsr()
    G0, G1, GW = mk(M0), mk(M0 / F1), [mk(M0 / fw) for fw in FW]

    # --- facilities: walk to the nearest MAP road node on the walking friction ------------------------
    hf = pd.read_csv(os.path.join(ROOT, "data", "health_facilities", "ethiopian-health-facilities.csv"))
    hf = hf[(hf.Status == "Approved") & hf.Type.isin(ha.KEEP)].dropna(subset=["Longitude", "Latitude"]).reset_index(drop=True)
    ntree = cKDTree(np.c_[xy[:, 0] * ha.COSLAT, xy[:, 1]])
    _, node = ntree.query(np.c_[hf.Longitude.values * ha.COSLAT, hf.Latitude.values])
    with rasterio.open(WALKF) as d:
        W = d.read(1); wtr = d.transform; W[W <= 0] = np.nan
    fill = float(np.nanmedian(W[::50, ::50]))
    walk = walk_minutes(W, wtr, hf.Longitude.values, hf.Latitude.values, xy[node, 0], xy[node, 1], fill)
    del W
    print(f"{len(hf):,} facilities; walk to the road: median {np.median(walk):.1f} min, 90th percentile {np.percentile(walk, 90):.0f} min")

    res = hf[["Id", "Name", "Type", "admin1Name", "admin2Name", "admin3Name", "Latitude", "Longitude"]].copy()
    res["fr_walk_min"] = walk.round(1)
    for tgt, label in [("Hospital", "hosp"), ("Health Center", "hc")]:
        s = (hf.Type == tgt).values
        t0, t1s, tid = ha.own_target(G0, [G1] + GW, node, walk, node[s], walk[s], hf.index.values[s])
        res[f"fr_to_{label}_min"], res[f"fr_to_{label}_fc_min"], res[f"fr_{label}_idx"] = t0.round(1), t1s[0].round(1), tid
        for w, t1w in zip(ha.WINS, t1s[1:]): res[f"fr_to_{label}_added_w{w}_min"] = (t1w - t0).round(1)
        print(f"{tgt}: done")
    res["fr_nearest_hospital"] = res.Name.reindex(res.fr_hosp_idx.values).str.strip().values
    res["fr_nearest_hospital_id"] = res.Id.reindex(res.fr_hosp_idx.values).values
    for l in ["hosp", "hc"]:
        res[f"fr_to_{l}_added_min"] = (res[f"fr_to_{l}_fc_min"] - res[f"fr_to_{l}_min"]).round(1)
    res.loc[res.Type != "Health Post", ["fr_to_hc_min", "fr_to_hc_fc_min", "fr_to_hc_added_min"] + [f"fr_to_hc_added_w{w}_min" for w in ha.WINS]] = np.nan

    road = pd.read_csv(os.path.join(wn.TB, f"eth_health_access_{tag}.csv"))
    road = road[["Id", "off_network", "to_hosp_min", "to_hosp_fc_min", "to_hosp_added_min", "to_hc_min", "to_hc_fc_min",
                 "to_hc_added_min", "nearest_hospital"]]
    X = res.merge(road, on="Id", how="left")
    X.drop(columns=["fr_hosp_idx", "fr_hc_idx"]).to_csv(os.path.join(wn.TB, f"eth_health_access_friction_{tag}.csv"), index=False)

    # --- comparisons -------------------------------------------------------------------------------
    hc = X[(X.Type == "Health Center") & ~X.off_network.fillna(False).astype(bool)].dropna(subset=["to_hosp_min", "fr_to_hosp_min"])
    hp = X[(X.Type == "Health Post") & ~X.off_network.fillna(False).astype(bool)].dropna(subset=["to_hc_min", "fr_to_hc_min"])
    rl = lambda a, b: np.corrcoef(np.log1p(a), np.log1p(b))[0, 1]
    sp = lambda a, b: pd.Series(a).rank().corr(pd.Series(b).rank())
    top_r = set(hc.nlargest(25, "to_hosp_added_min").Id); top_f = set(hc.nlargest(25, "fr_to_hosp_added_min").Id)
    same_h = (hc.nearest_hospital.str.strip() == hc.fr_nearest_hospital).mean()
    both = X[X.Type.isin(["Health Center", "Health Post"]) & ~X.off_network.fillna(False).astype(bool)]
    road_link = both.groupby("nearest_hospital").agg(n=("Id", "size"), hit=("to_hosp_added_min", lambda s: (s >= 30).sum()))
    fr_link = both.groupby("fr_nearest_hospital").agg(n=("Id", "size"), hit=("fr_to_hosp_added_min", lambda s: (s >= 30).sum()))
    L = road_link.join(fr_link, lsuffix="_road", rsuffix="_fric", how="outer").fillna(0)
    top10_r = set(L.nlargest(10, "hit_road").index); top10_f = set(L.nlargest(10, "hit_fric").index)

    S = pd.DataFrame([
        ("health centres compared", len(hc), len(hc)),
        ("median normal minutes, health centre to its hospital", round(hc.to_hosp_min.median(), 1), round(hc.fr_to_hosp_min.median(), 1)),
        ("health centres over 2 h to their hospital (normal)", int((hc.to_hosp_min > 120).sum()), int((hc.fr_to_hosp_min > 120).sum())),
        ("health centres 30+ min longer under the forecast", int((hc.to_hosp_added_min >= 30).sum()), int((hc.fr_to_hosp_added_min >= 30).sum())),
        ("health centres 60+ min longer under the forecast", int((hc.to_hosp_added_min >= 60).sum()), int((hc.fr_to_hosp_added_min >= 60).sum())),
        ("health posts 30+ min longer to their health centre", int((hp.to_hc_added_min >= 30).sum()), int((hp.fr_to_hc_added_min >= 30).sum())),
        ("median added minutes, health centres with any added time",
         round(hc.to_hosp_added_min[hc.to_hosp_added_min > 0.5].median(), 1), round(hc.fr_to_hosp_added_min[hc.fr_to_hosp_added_min > 0.5].median(), 1)),
    ], columns=["measure", "road_model", "friction_model"])
    extra = {"log-time correlation, health centre normal times": round(rl(hc.to_hosp_min, hc.fr_to_hosp_min), 2),
             "rank correlation, health centre added minutes": round(sp(hc.to_hosp_added_min.values, hc.fr_to_hosp_added_min.values), 2),
             "top-25 health centres in common": len(top_r & top_f),
             "health centres assigned the same nearest hospital": f"{same_h:.0%}",
             "rank correlation, hospitals by linked facilities 30+": round(sp(L.hit_road.values, L.hit_fric.values), 2),
             "top-10 hospitals in common": len(top10_r & top10_f),
             "MAP road edges matched to a scored road": f"{hit.mean():.0%}"}
    S = pd.concat([S, pd.DataFrame([(k, v, "") for k, v in extra.items()], columns=S.columns)])
    S.to_csv(os.path.join(wn.TB, f"eth_health_access_friction_summary_{tag}.csv"), index=False)
    print(S.to_string(index=False))

    MAPNAME = "MAP travel model"
    FOOT_MAP = ("MAP travel model: Malaria Atlas Project transport-framework 1.16.0 (Ethiopia build, Dec 2026): OSM roads at GraphHopper car speeds, "
                "walking off-road on MAP's ~100 m friction surface (land cover, elevation, slope); roads slowed by our forecast tiers.")
    # --- chart 1: road vs MAP --------------------------------------------------------------------------
    fig, (c1, c2, c3) = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.1], "wspace": 0.32})
    lo, hi = 3, 1500
    c1.scatter(np.clip(hc.to_hosp_min, lo, hi), np.clip(hc.fr_to_hosp_min, lo, hi), s=5, alpha=0.35, color=INK2, linewidths=0)
    c1.plot([lo, hi], [lo, hi], color=INK2, ls="--", lw=1); c1.set_xscale("log"); c1.set_yscale("log")
    c1.set_xlim(lo, hi); c1.set_ylim(lo, hi)
    c1.set_xlabel("road model, minutes (log)"); c1.set_ylabel("MAP travel model, minutes (log)")
    wn.title(c1, "Health centre to its hospital, normal", f"{len(hc):,} health centres · log r = {extra['log-time correlation, health centre normal times']}")
    m_ = 400
    c2.scatter(np.clip(hc.to_hosp_added_min, 0, m_), np.clip(hc.fr_to_hosp_added_min, 0, m_), s=6, alpha=0.4, color=INK2, linewidths=0)
    c2.plot([0, m_], [0, m_], color=INK2, ls="--", lw=1); c2.set_xlim(-5, m_); c2.set_ylim(-5, m_)
    c2.axvline(30, color="#c3c2b7", lw=0.8); c2.axhline(30, color="#c3c2b7", lw=0.8)
    c2.set_xlabel("road model, added minutes"); c2.set_ylabel("MAP travel model, added minutes")
    wn.title(c2, "Added by the forecast", f"rank r = {extra['rank correlation, health centre added minutes']} · "
             f"{extra['top-25 health centres in common']} of the top 25 in common")
    labs = ["Centre → hospital\n30+ min longer", "Centre → hospital\n60+ min longer", "Post → centre\n30+ min longer"]
    rv = [S.iloc[3, 1], S.iloc[4, 1], S.iloc[5, 1]]; fv = [S.iloc[3, 2], S.iloc[4, 2], S.iloc[5, 2]]
    xs = np.arange(3)
    c3.bar(xs - 0.2, rv, 0.38, color=C_ROAD, label="road + slope model"); c3.bar(xs + 0.2, fv, 0.38, color=C_FRIC, label=MAPNAME)
    for x_, v_ in zip(np.r_[xs - 0.2, xs + 0.2], rv + fv):
        c3.text(x_, v_, f"{int(v_):,}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    c3.axvline(1.5, color=MUTED, lw=0.8, ls=":")
    c3.set_xticks(xs, labs, fontsize=8.5); c3.grid(axis="x", visible=False); c3.legend(frameon=False, fontsize=9, loc="upper right")
    wn.title(c3, "Facilities losing access under the forecast", "count, on two separate trips")
    wn.foot(fig, "Road model: OSM roads (HeiGIT surfaces) with class speeds, 5 km/h walking to the road. " + FOOT_MAP + "\n"
                 "Both: approved facilities from the Ethiopian register, each trip to the facility's own nearest hospital (health posts: health centre) "
                 f"at normal speeds; WeatherNext 3 run {pd.Timestamp(tag):%d %b %Y}.")
    wn.save(fig, os.path.join(wn.OUT, "ETH_friction_vs_road_access.png"))

    # --- chart 2: maps -----------------------------------------------------------------------------------
    DLV = [0, 5, 15, 30, 60, 1e9]; DCOL = ["#d9d8d2", "#f6cf7a", "#ec9a3b", "#c95a1c", "#7d2a0c"]
    cmap = ListedColormap(DCOL); norm = BoundaryNorm(DLV, cmap.N)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw={"wspace": 0.04})
    for ax, col, ttl in [(axs[0], "to_hosp_added_min", "Road + slope model"), (axs[1], "fr_to_hosp_added_min", MAPNAME)]:
        d_ = hc.sort_values(col)
        wn.draw_outline(ax); wn.mapax(ax)
        ax.scatter(d_.Longitude, d_.Latitude, c=d_[col].clip(lower=0), cmap=cmap, norm=norm, s=10, linewidths=0, zorder=3)
        big = d_[d_[col] >= 30]
        ax.scatter(big.Longitude, big.Latitude, c=big[col], cmap=cmap, norm=norm, s=26, edgecolors=SURF, linewidths=0.4, zorder=4)
        ax.set_title(ttl, loc="left", fontsize=11, color=INK, pad=4)
        ax.text(0.02, 0.02, f"{int((d_[col] >= 30).sum()):,} health centres at 30+ added minutes", transform=ax.transAxes, fontsize=9, color=INK2)
    hd = [Line2D([], [], marker="o", ls="", color=c_, markersize=7, label=l_) for c_, l_ in
          zip(DCOL, ["< 5 min", "5–15", "15–30", "30–60", "60+ min"])]
    fig.legend(handles=hd, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Health centres: added minutes to their hospital under the forecast, two travel models", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK, y=1.0)
    fig.text(0.01, 0.935, "Same facilities, same hospital assignment rule and same road slowdown tiers; the road network, speeds and off-road travel differ",
             fontsize=9.5, color=INK2)
    wn.save(fig, os.path.join(wn.OUT, "ETH_friction_vs_road_map.png"))

    # --- chart 3: hospitals ------------------------------------------------------------------------------
    T = L.assign(name=L.index).sort_values("hit_road", ascending=False).head(15).iloc[::-1]
    T2 = L.assign(name=L.index).sort_values("hit_fric", ascending=False).head(15).iloc[::-1]
    fig, (h1, h2) = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"wspace": 0.75})
    for ax, D, main, other, ttl in [(h1, T, "hit_road", "hit_fric", "Top 15 under the road model"),
                                    (h2, T2, "hit_fric", "hit_road", "Top 15 under the MAP travel model")]:
        y = np.arange(len(D))
        ax.barh(y + 0.19, D[main], 0.36, color=C_ROAD if main == "hit_road" else C_FRIC,
                label="road model" if main == "hit_road" else MAPNAME)
        ax.barh(y - 0.19, D[other], 0.36, color=C_FRIC if main == "hit_road" else C_ROAD,
                label=MAPNAME if main == "hit_road" else "road model")
        ax.set_yticks(y, [n[:34] for n in D.name], fontsize=8.5); ax.grid(axis="y", visible=False)
        ax.set_xlabel("linked health centres + posts taking 30+ min longer")
        ax.legend(frameon=False, fontsize=9, loc="lower right"); wn.title(ax, ttl, "hospitals that become hardest to reach")
    wn.foot(fig, f"Linked = facilities for which this is the nearest hospital at normal speeds under that model. "
                 f"Top-10 hospitals in common: {extra['top-10 hospitals in common']}; rank correlation {extra['rank correlation, hospitals by linked facilities 30+']}.")
    wn.save(fig, os.path.join(wn.OUT, "ETH_friction_vs_road_hospitals.png"))
