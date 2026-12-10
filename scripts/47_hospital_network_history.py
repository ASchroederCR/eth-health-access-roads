"""
47_hospital_network_history.py -- which hospitals' health-centre networks have been slowed most by forecast rain, run by run.

For every saved daily run (data/processed/tables/eth_health_access_<YYYYMMDD>.csv, written by 17_) and every hospital:
the median added minutes, over the health centres whose nearest hospital it is, to drive from the health centre to the
hospital under the forecast (worst window of the run's 15 days, road + slope model). Health posts are left out.

  - Runs before FIRST use an older version of the travel model (normal trips about 1.6x longer) and are skipped.
  - Hospitals with fewer than MIN_HC health centres are left out: one centre's delay is not a network's.
  - Health-centre -> hospital links come from the latest run (they are the same in every run since FIRST: the normal
    road network is unchanged, only the forecast slowdowns differ).
  - "Most affected" = highest mean, over all runs, of the network median (a run with no slowdown counts as 0).

    python scripts\\47_hospital_network_history.py
      -> data/processed/tables/eth_hospital_network_history.csv   (hospital x run, all hospitals)
         charts/ETH_hospital_network_history.png                  (top 10, small multiples)
"""
import glob, os, re, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "data", "processed", "tables")
FIRST, MIN_HC, TOP = "20261119", 3, 10
INK, INK2, MUTED, RULE, LINE, FILL = "#1d211f", "#4a504c", "#737a75", "#dfe2dc", "#b5532a", "#f3dccd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": RULE,
                     "xtick.color": MUTED, "ytick.color": MUTED})

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    files = {re.search(r"_(\d{8})\.csv$", f).group(1): f for f in glob.glob(os.path.join(TAB, "eth_health_access_2*.csv"))}
    runs = sorted(d for d in files if d >= FIRST)
    print(f"{len(runs)} runs {runs[0]}..{runs[-1]} (skipped: {', '.join(sorted(d for d in files if d < FIRST)) or 'none'})")

    last = pd.read_csv(files[runs[-1]])
    hosp = last[last.Type == "Hospital"].set_index("Id")[["Name", "admin1Name", "admin2Name"]]
    hc = last[(last.Type == "Health Center") & ~last.off_network & last.nearest_hospital_id.notna()][["Id", "nearest_hospital_id"]]
    hc = hc.astype({"nearest_hospital_id": "int64"}).rename(columns={"nearest_hospital_id": "hid"})
    n_hc = hc.groupby("hid").size()

    rows = []
    for d in runs:
        t = pd.read_csv(files[d], usecols=["Id", "Type", "nearest_hospital_id", "to_hosp_min", "to_hosp_added_min"])
        t = hc.merge(t, on="Id", how="left")
        moved = (t.nearest_hospital_id.notna() & (t.nearest_hospital_id != t.hid)).sum()
        if moved: print(f"  {d}: {moved} health centres linked to a different hospital than in {runs[-1]}")
        g = t.groupby("hid").agg(median_added_min=("to_hosp_added_min", "median"), median_normal_min=("to_hosp_min", "median"),
                                 hc_30plus=("to_hosp_added_min", lambda s: int((s >= 30).sum())))
        rows.append(g.assign(run=pd.Timestamp(d)))
    H = pd.concat(rows).reset_index().merge(n_hc.rename("health_centres"), left_on="hid", right_index=True)
    H = H.merge(hosp, left_on="hid", right_index=True)
    H["median_added_pct"] = (100 * H.median_added_min / H.median_normal_min).round(1)
    out = os.path.join(TAB, "eth_hospital_network_history.csv")
    H.sort_values(["hid", "run"]).to_csv(out, index=False); print("wrote", out, len(H))

    E = H[H.health_centres >= MIN_HC]
    rank = (E.groupby("hid").agg(mean=("median_added_min", "mean"), peak=("median_added_min", "max"),
                                 runs_10=("median_added_min", lambda s: int((s >= 10).sum())))
              .sort_values("mean", ascending=False))
    top = rank.head(TOP)
    print(f"\n{(n_hc >= MIN_HC).sum()} hospitals with >= {MIN_HC} health centres; top {TOP} by mean network median:")
    print(top.join(hosp).join(n_hc.rename("hcs")).round(1).to_string())

    # ---- chart: small multiples, shared y
    fig, axs = plt.subplots(2, 5, figsize=(16, 8.6), sharex=True, sharey=True)
    ymax = max(10, E[E.hid.isin(top.index)].median_added_min.max()) * 1.32
    x0, x1 = H.run.min() - pd.Timedelta(days=1), H.run.max() + pd.Timedelta(days=1)
    allday = pd.date_range(H.run.min(), H.run.max())
    for k, (ax, hid) in enumerate(zip(axs.flat, top.index)):
        s = E[E.hid == hid].set_index("run").sort_index()
        full = s.median_added_min.reindex(allday)          # gaps (no run) stay gaps
        ax.fill_between(full.index, 0, full.values, color=FILL, lw=0, step=None)
        ax.plot(full.index, full.values, color=LINE, lw=2)
        ax.plot(s.index, s.median_added_min, "o", ms=3.2, color=LINE)
        p = s.median_added_min.idxmax(); pv = s.median_added_min.max()
        ax.text(0.98, 0.97, f"peak {pv:.0f} min, {p.day} {p:%b}\n= {s.loc[p, 'median_added_pct']:.0f}% of the normal trip\n"
                            f"mean {s.median_added_min.mean():.0f} min",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.6, color=INK2, linespacing=1.35)
        h = hosp.loc[hid]
        ax.set_title(f"{k + 1}. {h.Name.replace(' Hospital', '').replace('primary', 'Primary')}", loc="left", fontsize=9.5, fontweight="bold", pad=27)
        ax.text(0, 1.03, f"{h.admin2Name}, {h.admin1Name}\n{n_hc[hid]} health centres · normal trip median {s.median_normal_min.iloc[-1]:.0f} min",
                transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom", linespacing=1.3)
        ax.set_ylim(0, ymax); ax.set_xlim(x0, x1)
        ax.grid(axis="y", color=RULE, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b" if os.name != "nt" else "%#d %b"))
    for ax in axs[:, 0]: ax.set_ylabel("median added minutes")
    n = len(runs); gaps = [d.strftime("%#d %b" if os.name == "nt" else "%-d %b") for d in allday if d not in set(H.run)]
    fig.suptitle("Hospitals whose health-centre networks were slowed most by forecast rain", x=0.01, ha="left", fontsize=14, fontweight="bold", y=0.985)
    fig.text(0.01, 0.948,
             f"Median extra minutes to drive from each health centre to this hospital, worst window of each day's 15-day WeatherNext 3 forecast "
             f"(road + slope model). {n} daily runs, {pd.Timestamp(runs[0]):%#d %b} – {pd.Timestamp(runs[-1]):%#d %b %Y}.\n"
             f"Top {TOP} of {(n_hc >= MIN_HC).sum()} hospitals with {MIN_HC}+ health centres, ranked by the mean over all runs. "
             f"Label: peak run, with the share of the normal trip. No run on {', '.join(gaps) if gaps else '-'} (line broken).",
             fontsize=8.6, color=INK2, va="top")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.81, bottom=0.05, hspace=0.55, wspace=0.12)
    png = os.path.join(ROOT, "charts", "ETH_hospital_network_history.png")
    fig.savefig(png, dpi=150); print("wrote", png)
