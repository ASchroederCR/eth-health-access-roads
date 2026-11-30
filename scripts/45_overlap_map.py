"""
45_overlap_map.py -- one image of where three things overlap in the current run:
  heavy forecast rain    the road model's 15-day rain level 2-3 (the levels behind Elevated / Severe slowdowns)
  reduced access         0.1 deg cells holding a health centre or post 30+ min further from its hospital
                         (posts: or from their health centre), worst forecast window
  conflict forecast      VIEWS cells (0.5 deg) with >= 1 predicted conflict death in the month covering most of the run
All on the web map's 0.1 deg rain grid (webmap/data, written by 16_ and 44_).

    python scripts\\45_overlap_map.py            -> charts/ethiopia_rain_access_conflict_overlap_<YYYYMMDD>.png
                                                   + charts/ETH_rain_access_conflict_overlap.png (latest, for the repo)
"""
import collections, importlib.util, json, math, os, shutil, warnings
import numpy as np, geopandas as gpd, shapely, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore", "Geometry is in a geographic CRS")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WD = os.path.join(ROOT, "webmap", "data")
INK, INK2, MUTED, RULE = "#1d211f", "#4a504c", "#737a75", "#cfd3cd"
RAIN, ACC, VW, HOT = "#cfe0f3", "#e0701f", "#b8405f", "#d7191c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": RULE})

key = lambda x, y: (math.floor((x - 0.05) * 10 + 1e-6), math.floor((y - 0.05) * 10 + 1e-6))   # rain cells run x.x5 .. +0.1
ll = lambda k: ((k[0] + 0.5) / 10, (k[1] + 0.5) / 10)                                         # lower-left corner
area = lambda k: 111.32 ** 2 * 0.01 * math.cos(math.radians(ll(k)[1] + 0.05))

S = json.load(open(os.path.join(WD, "summary.json")))
cells = {}
for f in json.load(open(os.path.join(WD, "rain.geojson")))["features"]:
    cells[key(*f["geometry"]["coordinates"][0][0])] = f["properties"]
acc = collections.defaultdict(list)
for f in json.load(open(os.path.join(WD, "facilities.geojson"), encoding="utf-8"))["features"]:
    q = f["properties"]
    if q["ty"] != 2 and not q.get("off") and ((q.get("d") or 0) >= 30 or (q.get("dc") or 0) >= 30):
        q["x"], q["y"] = f["geometry"]["coordinates"]; acc[key(q["x"], q["y"])].append(q)
V = json.load(open(os.path.join(WD, "views.json"), encoding="utf-8"))
# VIEWS month covering most of the 15 days
import datetime as _dt
start = np.datetime64(_dt.datetime.strptime(S["init"], "%d %b %Y").date())          # run date, e.g. "30 Nov 2026"
y0, m0 = map(int, V["fc0"].split("-"))
mid = start + np.timedelta64(7, "D"); ym = str(mid.astype("datetime64[M]"))
yk, mk = map(int, ym.split("-")); k_m = (yk - y0) * 12 + (mk - m0)
assert 0 <= k_m < V["nf"], f"forecast month {ym} not in the VIEWS run"
vc = {(math.floor(c[1] * 2), math.floor(c[2] * 2)): c for c in V["c"]}
vview = lambda k: vc.get((math.floor((ll(k)[0] + 0.05) * 2), math.floor((ll(k)[1] + 0.05) * 2)))

R = {k for k, p in cells.items() if p["h"] >= 2}
Acc = {k for k in acc if k in cells}
Vv = {k for k in cells if (c := vview(k)) and c[6][k_m] >= 1}
A = lambda s: sum(area(k) for k in s)
all3 = R & Acc & Vv
tot = A(cells)
fac3 = [q for k in all3 for q in acc[k]]
print(f"rain {A(R):,.0f} | access {A(Acc):,.0f} | VIEWS {A(Vv):,.0f} | all three {A(all3):,.0f} km2, {len(fac3)} facilities")

# boundaries
spec = importlib.util.spec_from_file_location("w", os.path.join(ROOT, "scripts", "40_woreda_population.py"))
w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
Z = gpd.read_file(w.gdb_path(), layer="eth_admin2", engine="pyogrio").to_crs(4326)
Z["geometry"] = shapely.make_valid(Z.geometry.values)
A1 = Z.dissolve("adm1_name").reset_index()
W3 = gpd.read_file(w.gdb_path(), layer="eth_admin3", engine="pyogrio").to_crs(4326) if "eth_admin3" in __import__("pyogrio").list_layers(w.gdb_path())[:, 0] else None

def squares(ax, ks, **kw):
    for k in ks:
        x, y = ll(k); ax.add_patch(Rectangle((x, y), 0.1, 0.1, **kw))

def vw_cells(ax, **kw):
    for c in V["c"]:
        if c[6][k_m] >= 1: ax.add_patch(Rectangle((c[1] - 0.25, c[2] - 0.25), 0.5, 0.5, **kw))

def base(ax, ext, zoom=False):
    squares(ax, R, facecolor=RAIN, edgecolor="none", zorder=1)
    vw_cells(ax, facecolor="none", edgecolor=VW, hatch="////", linewidth=0, alpha=0.55, zorder=2)
    vw_cells(ax, facecolor="none", edgecolor=VW, linewidth=0.5 if not zoom else 0.9, alpha=0.8, zorder=2)
    if zoom:
        Z.boundary.plot(ax=ax, color=INK2, linewidth=0.6, zorder=3)
        if W3 is not None: W3.boundary.plot(ax=ax, color=RULE, linewidth=0.4, zorder=3)
        squares(ax, Acc, facecolor=ACC, edgecolor="none", alpha=0.85, zorder=4)
    else:
        A1.boundary.plot(ax=ax, color=INK2, linewidth=0.5, zorder=3)
        for k in Acc:
            x, y = ll(k); ax.add_patch(Rectangle((x + 0.01, y + 0.01), 0.08, 0.08, facecolor=ACC, edgecolor="none", zorder=4))
    squares(ax, all3, facecolor=HOT, edgecolor=INK, linewidth=1.2 if zoom else 0.6, zorder=6)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect(1 / math.cos(math.radians((ext[2] + ext[3]) / 2)))
    ax.set_xticks([]); ax.set_yticks([])

# group the overlap cells into spots (zones)
spots = collections.defaultdict(list)
for k in all3: spots[acc[k][0]["a2"] + ", " + acc[k][0]["a1"]].append(k)
mname = np.datetime64(ym).astype(object).strftime("%B %Y")
spots = sorted(spots.items(), key=lambda s: -A(s[1]))[:3]

fig = plt.figure(figsize=(13, 8.6), dpi=170)
gs = fig.add_gridspec(len(spots) or 1, 2, width_ratios=[1.75, 1], left=0.02, right=0.98, top=0.86, bottom=0.12, wspace=0.05, hspace=0.18)
ax = fig.add_subplot(gs[:, 0]); base(ax, (32.9, 48.1, 3.3, 15.1))
for n in A1.itertuples():
    p = n.geometry.representative_point()
    ax.text(p.x, p.y, n.adm1_name, fontsize=7.5, color=MUTED, ha="center", va="center", zorder=7)
for i, (zn, ks) in enumerate(spots):
    xs = [ll(k)[0] for k in ks]; ys = [ll(k)[1] for k in ks]
    cx, cy = np.mean(xs) + 0.05, np.mean(ys) + 0.05
    ax.add_patch(plt.Circle((cx, cy), 0.45, fill=False, edgecolor=HOT, linewidth=1.4, zorder=8))
    ax.annotate(f"{chr(65 + i)}", (cx + 0.32, cy + 0.32), fontsize=11, fontweight="bold", color=HOT, zorder=9)
    # close-up
    az = fig.add_subplot(gs[i, 1])
    pad = 0.75; ext = (min(xs) - pad, max(xs) + 0.1 + pad, min(ys) - pad * 0.8, max(ys) + 0.1 + pad * 0.8)
    base(az, ext, zoom=True)
    fq = [q for k in ks for q in acc[k]]
    for q in fq:
        az.plot(q["x"], q["y"], marker="s" if q["ty"] == 1 else "o", ms=5 if q["ty"] == 1 else 3.6, mfc="white", mec=INK, mew=0.9, zorder=8)
    for z in Z[Z.intersects(shapely.box(ext[0], ext[2], ext[1], ext[3]))].itertuples():
        p = z.geometry.intersection(shapely.box(ext[0], ext[2], ext[1], ext[3])).representative_point()
        if ext[0] + 0.25 < p.x < ext[1] - 0.25 and ext[2] + 0.15 < p.y < ext[3] - 0.15:      # only zones well inside the frame
            az.text(p.x, p.y, z.adm2_name, fontsize=7, color=MUTED, ha="center", style="italic", zorder=7, clip_on=True)
    c = vview(ks[0])
    worst = max(fq, key=lambda q: max(q.get("d") or 0, q.get("dc") or 0))
    pl = lambda n, one, many: f"{n} {one if n == 1 else many}"
    az.set_title(f"{chr(65 + i)}  {zn}: {A(ks):,.0f} km², {pl(len(fq), 'facility', 'facilities')}", loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=4)
    az.text(0.01, 0.015, f"{pl(sum(q['ty'] == 1 for q in fq), 'health centre', 'health centres')}, {pl(sum(q['ty'] == 0 for q in fq), 'health post', 'health posts')}; up to +{max(worst.get('d') or 0, worst.get('dc') or 0)} min "
                         f"(e.g. {worst['n'].strip()})\nVIEWS, {mname}: {c[7][k_m]}% chance of ≥ 1 death, {c[6][k_m]:.0f} predicted in the 0.5° cell",
            transform=az.transAxes, fontsize=7.3, color=INK2, va="bottom", zorder=10, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

if not spots:                                         # no three-way overlap this run: say so where the close-ups go
    fig.text(0.80, 0.5, "No area where all three overlap\nin this run", fontsize=12, color=INK2, ha="center", va="center")

fig.text(0.02, 0.955, "Where heavy rain, reduced health access and forecast conflict overlap", fontsize=16, fontweight="bold", color=INK)
fig.text(0.02, 0.915, f"Ethiopia · rain forecast {S['start']} – {S['end']} (WeatherNext 3, run {S['init']}) · VIEWS conflict forecast for {mname} (run {V['run']})",
         fontsize=10, color=INK2)
fig.text(0.02, 0.885, f"All three overlap on {A(all3):,.0f} km² ({len(all3)} cells of 0.1°, {len(fac3)} facilities). Pairs: rain + access {A(R & Acc):,.0f} km² · rain + conflict {A(R & Vv):,.0f} km² · "
                      f"access + conflict {A(Acc & Vv):,.0f} km²", fontsize=10, color=INK)
fig.legend(handles=[Patch(facecolor=RAIN, label=f"Heavy rain forecast (road model rain level 2–3): {A(R):,.0f} km²"),
                    Patch(facecolor=ACC, label=f"Reduced access: a health centre or post 30+ min further from care: {A(Acc):,.0f} km²"),
                    Patch(facecolor="none", edgecolor=VW, hatch="////", label=f"VIEWS: ≥ 1 conflict death predicted in {mname}: {A(Vv):,.0f} km²"),
                    Patch(facecolor=HOT, edgecolor=INK, label="All three"),
                    Line2D([], [], marker="s", ls="", mfc="white", mec=INK, label="health centre"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.5, label="health post")],
           loc="lower left", bbox_to_anchor=(0.02, 0.035), ncol=3, frameon=False, fontsize=8.3, handlelength=1.6, columnspacing=1.4)
fig.text(0.02, 0.012, "Reduced access: added travel time to the nearest hospital (posts: or to their health centre) in the worst forecast window, road + slope model; marked by the 0.1° cell the facility is in. "
                      "Sources: Google WeatherNext 3 (bias-corrected to PARDIG); OpenStreetMap; Ethiopian health facility register; VIEWS (Uppsala University and PRIO); OCHA COD-AB 2025.",
         fontsize=6.8, color=MUTED, wrap=True)
out = os.path.join(ROOT, "charts", f"ethiopia_rain_access_conflict_overlap_{str(start).replace('-', '')}.png")
fig.savefig(out, dpi=170, facecolor="white"); print("wrote", out)
shutil.copyfile(out, os.path.join(ROOT, "charts", "ETH_rain_access_conflict_overlap.png"))   # fixed name: the daily push syncs charts/ETH_*.png
