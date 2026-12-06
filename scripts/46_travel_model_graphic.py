"""
46_travel_model_graphic.py -- one graphic of the travel model: its inputs, how each road segment gets a slowdown tier,
and how facility trips are timed under normal and forecast speeds. Static: the numbers are the model's settings
(14_roads_rain_risk.py, 17_health_access.py); facility counts are read from the latest access table when present.

    python scripts\\46_travel_model_graphic.py      -> charts/ETH_travel_model_method.png
"""
import glob, os, textwrap
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for f in glob.glob(os.path.join(ROOT, "assets", "fonts", "roboto", "*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Roboto", "DejaVu Sans"]})

INK, INK2, MUTED, RULE, CARD, SURF = "#0b0b0b", "#52514e", "#898781", "#d9d7cf", "#f3f2ee", "#fcfcfb"
RAIN, ROAD, TERR, FAC = "#2f6db5", "#3d3c39", "#8a6a3f", "#1f7a5a"
TIER = [("Normal", "#c9c8c2", "× 1.0"), ("Minor", "#f2b33d", "× 0.9"), ("Elevated", "#e0701f", "× 0.75"), ("Severe", "#a8320f", "× 0.5")]

# facility counts from the latest access table (fallback: the 3 Dec 2026 run)
n = {"Hospital": 471, "Health Center": 3652, "Health Post": 15595}
t = sorted(g for g in glob.glob(os.path.join(ROOT, "data", "processed", "tables", "eth_health_access_20*.csv")) if os.path.basename(g)[18:26].isdigit())
if t: n.update(pd.read_csv(t[-1], usecols=["Type"])["Type"].value_counts().to_dict())

W, H = 160, 114
fig = plt.figure(figsize=(16, 11.4), dpi=170, facecolor=SURF)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, fc=CARD, ec="none", lw=0, r=1.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def txt(x, y, s, size=10, color=INK, weight="normal", width=None, ha="left", va="top", z=5, ls=1.3, style="normal"):
    if width: s = "\n".join(textwrap.fill(p, width) for p in s.split("\n"))
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, linespacing=ls, fontstyle=style)


def arrow(x0, y0, x1, y1, color=MUTED, lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=3, shrinkA=0, shrinkB=0))


def step(x, y, num, title):
    ax.add_patch(Circle((x + 1.6, y - 1.5), 1.6, fc=INK, ec="none", zorder=5))
    txt(x + 1.6, y - 1.5, str(num), 11, SURF, "bold", ha="center", va="center", z=6)
    txt(x + 4.3, y - 0.2, title, 14, INK, "bold")


# ---------------------------------------------------------------- header
txt(4, 110.6, "How the travel model works", 24, INK, "bold")
txt(4, 105.8, "Each day the 15-day rain forecast, the road network and the terrain give every road segment a slowdown tier. Every health facility's "
              "referral trip is then timed at normal and at forecast speeds; the difference is the added time.", 11.5, INK2, width=170)

# ---------------------------------------------------------------- 1 inputs
step(4, 98.6, 1, "Inputs")
cards = [
    (RAIN, "Forecast rain", "Google WeatherNext 3 · 0.1° · 15 days, new run daily",
     "Bias-corrected to Google PARDIG observed rain (quantile mapping by lead time and region). PARDIG's observed rain for the days before the run is added."),
    (ROAD, "Roads", "OpenStreetMap (Geofabrik) · ~334,000 km of vehicle roads",
     "Surface from HeiGIT's Mapillary model, else the OSM tag, else inferred from road class. Roads under construction, closed to vehicles or impassable are dropped."),
    (TERR, "Terrain", "Google GEM-15 bare-earth elevation · ~110 m grid",
     "Ground slope beside each road and the road's own grade (climb + descent ÷ length)."),
    (FAC, "Health facilities", "Ethiopian health facility register (approved)",
     f"{n['Hospital']:,} hospitals, {n['Health Center']:,} health centres, {n['Health Post']:,} health posts. Each joins the nearest road."),
]
cw, cy, chh = 36.5, 76.0, 18.0
for i, (col, title, src, body) in enumerate(cards):
    x = 4 + i * (cw + 2.5)
    box(x, cy, cw, chh)
    ax.add_patch(Rectangle((x, cy + chh - 0.9), cw, 0.9, fc=col, ec="none", zorder=2))
    ix, iy = x + cw - 8.5, cy + chh - 8.2                     # small pictogram, top right
    if i == 0:
        for k, v in enumerate([1.2, 3.4, 2.2, 5.6, 4.1, 2.8]): ax.add_patch(Rectangle((ix + k * 1.15, iy), 0.8, v, fc=col, ec="none", zorder=4, alpha=0.85))
    elif i == 1:
        ax.plot([ix, ix + 3, ix + 4.5, ix + 7], [iy + 0.5, iy + 3.5, iy + 3, iy + 6], color=col, lw=2.6, solid_capstyle="round", zorder=4)
        ax.plot([ix + 1, ix + 3.2, ix + 7], [iy + 5.5, iy + 3.4, iy + 1.2], color=col, lw=1.4, ls=(0, (2, 1.4)), zorder=4)
    elif i == 2:
        ax.add_patch(Polygon([[ix, iy], [ix + 2.4, iy + 4.2], [ix + 3.6, iy + 2.8], [ix + 5.4, iy + 6], [ix + 7.4, iy], ], fc=col, ec="none", alpha=0.8, zorder=4))
    else:
        ax.plot(ix + 1, iy + 4.6, marker="P", ms=11, mfc=col, mec="none", zorder=4)
        ax.plot(ix + 4.3, iy + 4.6, marker="s", ms=7, mfc="white", mec=col, mew=1.6, zorder=4)
        ax.plot(ix + 6.6, iy + 4.6, marker="o", ms=5.5, mfc="white", mec=col, mew=1.4, zorder=4)
        txt(ix + 3.8, iy + 3.0, "hospital · centre · post", 6.6, MUTED, ha="center")
    txt(x + 1.6, cy + chh - 2.2, title, 13, INK, "bold")
    txt(x + 1.6, cy + chh - 5.6, src, 8.8, INK2, width=40)
    txt(x + 1.6, cy + chh - 10.9, body, 9.2, INK, width=60)

# ---------------------------------------------------------------- 2 tier
y2 = 72.5
step(4, y2, 2, "Score every road segment, for each forecast window")
txt(8.3, y2 - 3.9, "Windows: days 1–3 · days 4–7 · days 8–15, sampled every ~110 m along the road; the worst window gives the headline numbers", 9.5, MUTED)
fy, fh, fw = 40.5, 24.5, 30
factors = [
    (RAIN, "A", "Rain accumulation", "0–3", "Wettest 10-day running total in the window, observed + forecast",
     [("0", "under 25 mm"), ("1", "≥ 25 mm"), ("2", "≥ 50 mm"), ("3", "≥ 100 mm")]),
    (ROAD, "S", "Surface", "0–2", "From HeiGIT / OSM; most roads are unpaved",
     [("0", "paved"), ("1", "unpaved"), ("+1", "mapped as bad, very bad or impassable")]),
    (TERR, "T", "Steepness", "0–2", "Ethiopian Roads Authority terrain classes, plus the road's grade",
     [("0", "flat / rolling"), ("1", "mountainous: slope ≥ 14° or grade ≥ 5%"), ("2", "escarpment: slope ≥ 26.6° or grade ≥ 10%")]),
]
for i, (col, letter, name, rng, sub, lv) in enumerate(factors):
    x = 4 + i * (fw + 7.5)
    box(x, fy, fw, fh)
    ax.add_patch(Rectangle((x, fy), 0.9, fh, fc=col, ec="none", zorder=2))
    txt(x + 2.4, fy + fh - 1.6, letter, 22, col, "bold")
    txt(x + 7.2, fy + fh - 2.0, name, 12, INK, "bold")
    txt(x + 7.2, fy + fh - 5.0, f"score {rng}", 9, MUTED)
    txt(x + 2.4, fy + fh - 8.4, sub, 8.8, INK2, width=50, style="italic")
    yy = fy + fh - 13.6
    for a, b in lv:
        txt(x + 2.6, yy, a, 10, col, "bold", ha="center")
        txt(x + 4.8, yy, b, 9.3, INK, width=40)
        yy -= 2.6 if len(b) < 40 else 4.6
    if i < 2: txt(x + fw + 3.75, fy + fh / 2, "+", 24, MUTED, "bold", ha="center", va="center")

# formula + tiers
x5 = 4 + 3 * (fw + 7.5) - 2.5
txt(x5 - 2.4, fy + fh / 2, "=", 24, MUTED, "bold", ha="center", va="center")
box(x5, fy, W - 4 - x5, fh, fc="white", ec=RULE, lw=1)
txt(x5 + 2, fy + fh - 1.6, "Slowdown tier = A + S + T − 1", 14, INK, "bold")
txt(x5 + 2, fy + fh - 5.2, "kept between 0 and 3, and at most one tier above A, so light rain alone can't make a road Severe. No rain (A = 0) means Normal.",
    9, INK2, width=74)
tw = (W - 4 - x5 - 4 - 3 * 1.2) / 4
for k, (nm, col, f) in enumerate(TIER):
    tx = x5 + 2 + k * (tw + 1.2)
    box(tx, fy + 7.6, tw, 6.6, fc=col, r=0.8, z=3)
    tc = INK if k < 2 else "white"
    txt(tx + tw / 2, fy + 13.2, nm, 10, tc, "bold", ha="center", z=6)
    txt(tx + tw / 2, fy + 10.2, f"speed {f}", 9, tc, ha="center", z=6)
txt(x5 + 2, fy + 5.6, "Example: an unpaved (S 1) mountain road (T 1) with 60 mm\nin 10 days (A 2): 2 + 1 + 1 − 1 = 3 → Severe, half its normal speed.", 8.8, INK2, ls=1.35)

# ---------------------------------------------------------------- 3 routing
y3 = 35.5
step(4, y3, 3, "Time every facility's trip at normal and forecast speeds")
ry, rh = 9.5, 21.5
# speeds
box(4, ry, 44, rh)
txt(6, ry + rh - 1.6, "Normal speed by road class (km/h)", 11, INK, "bold")
sp = [("trunk", 70), ("primary", 60), ("secondary", 50), ("tertiary", 40), ("minor road", 30), ("residential", 20), ("track", 15)]
for k, (nm, v) in enumerate(sp):
    yy = ry + rh - 5.4 - k * 1.65
    txt(15.5, yy + 0.75, nm, 8.6, INK2, ha="right", va="center")
    ax.add_patch(Rectangle((16.5, yy + 0.05), v * 0.28, 1.35, fc=ROAD, ec="none", zorder=4, alpha=0.85))
    txt(16.5 + v * 0.28 + 0.7, yy + 0.75, str(v), 8.6, INK, va="center")
txt(6, ry + 4.6, "Unpaved × 0.7 · roughest (track grade 5, sand, mud) a further × 0.6.\nForecast speed = normal speed × the tier's factor.", 8.8, INK2, ls=1.35)

# trips schematic
bx = 52; bw = 54
box(bx, ry, bw, rh)
txt(bx + 2, ry + rh - 1.6, "Two trips, timed separately", 11, INK, "bold")
ytrip = [ry + 12.6, ry + 6.0]
lbl = [("health centre or post", "s", "nearest hospital", "P", "1"), ("health post", "o", "nearest health centre", "s", "2")]
for (a, ma, b, mb, nn), yy in zip(lbl, ytrip):
    x0, x1 = bx + 5, bx + bw - 6
    ax.plot([x0, x0 + 3], [yy, yy], color=FAC, lw=1.4, ls=(0, (1.5, 1.2)), zorder=3)
    ax.plot([x0 + 3, x0 + 12, x0 + 20, x0 + 30, x1 - 2], [yy, yy + 1.2, yy - 0.8, yy + 1.0, yy], color=ROAD, lw=2.4, zorder=3, solid_capstyle="round")
    for xs, col in [(x0 + 10, TIER[1][1]), (x0 + 22, TIER[3][1]), (x0 + 30, TIER[2][1])]:
        ax.plot([xs - 2.2, xs + 2.2], [yy + (0.7 if xs < x0 + 20 else 0.3), yy + (0.3 if xs < x0 + 20 else 0.9)], color=col, lw=4.2, zorder=4, solid_capstyle="butt")
    if ma == "s": ax.plot(x0, yy, marker="s", ms=8, mfc="white", mec=FAC, mew=1.6, zorder=6)
    else: ax.plot(x0, yy, marker="o", ms=6.5, mfc="white", mec=FAC, mew=1.5, zorder=6)
    if mb == "P": ax.plot(x1, yy, marker="P", ms=12, mfc=FAC, mec="none", zorder=6)
    else: ax.plot(x1, yy, marker="s", ms=8, mfc="white", mec=FAC, mew=1.6, zorder=6)
    txt(x0, yy + 2.2, a, 8.6, INK2, ha="left", va="bottom")
    txt(x1, yy + 2.2, b, 8.6, INK2, ha="right", va="bottom")
txt(bx + 2, ry + 4.4, "Dotted: walk from the facility to the nearest road at 5 km/h. The destination is the one fastest at\nnormal speeds and stays fixed under the forecast. Dead ends within 30 m of another road are joined.", 8.1, MUTED, ls=1.35)

# output
ox = bx + bw + 2.5; ow = W - 4 - ox
arrow(bx + bw + 0.2, ry + rh / 2, ox - 0.2, ry + rh / 2)
box(ox, ry, ow, rh, fc="white", ec=RULE, lw=1)
txt(ox + 2, ry + rh - 1.8, "Added minutes = forecast time − normal time,\non the same trip", 13, INK, "bold", ls=1.3)
txt(ox + 2, ry + rh - 8.2, "Timed for each window (days 1–3, 4–7, 8–15) with that window's tiers, and for all 15 days with each road's worst tier. "
                          "A facility is flagged when a trip takes 30+ minutes longer. The two trips are never pooled.", 9, INK2, width=76)
txt(ox + 2, ry + 4.4, "Shortest paths (Dijkstra) on the road graph, for 5 speed sets: normal, all 15 days and each window.", 8.1, MUTED, width=82)


# ---------------------------------------------------------------- footer
txt(4, 7.4, "Checked against other routers: OSRM normal times rank the trips the same way (rank correlation 0.98; ours run ~1.3× slower, mostly unpaved roads). "
            "GraphHopper with the same tiers gives the same added-time ranking (0.99). The Malaria Atlas Project travel model (Dec 2026 build) ranks "
            "health centres' added time the same way (0.95).Thresholds and speed factors are illustrative, not calibrated against observed travel times. Flood and slip flags are reported separately "
            "and don't change travel times.", 8.6, MUTED, width=205, ls=1.4)

out = os.path.join(ROOT, "charts", "ETH_travel_model_method.png")
fig.savefig(out, dpi=170, facecolor=SURF); print("wrote", out)
