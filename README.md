# Ethiopia rain, flooding and healthcare access forecast

**Interactive map:** https://aschroedercr.github.io/eth-health-access-roads/

This is an example of using a 15-day rainfall forecast to flag Ethiopian roads likely to slow down or become blocked. It also flags the health facilities whose referral trips get longest as a result. Each road segment is scored on three factors:

1. **Forecast rain:** Google WeatherNext 3 at 0.1°, via Earth Engine. Daily rain is bias-corrected against Google PARDIG observations, because the raw forecast gave only about half the rain that fell in a check against PARDIG.
2. **Roads and surface:** the road network is today's OpenStreetMap extract for Ethiopia (Geofabrik). Each road's surface (paved or unpaved, plus mapped condition) comes from HeiGIT's Mapillary-based road surface dataset, joined by OSM way id, or from the road's own OSM tag where HeiGIT doesn't have it.
3. **Terrain steepness:** Google GEM-15 bare-earth elevation, as road grade and ground slope.

The road network is then used to route every hospital, health centre and health post (about 19,700 approved facilities) under normal and forecast speeds. The same trips are also timed on the Malaria Atlas Project's travel model (transport-framework 1.16.0, Ethiopia build of Dec 2026: OSM roads at GraphHopper car speeds plus walking on MAP's ~100 m friction surface), and the web map can switch between the two travel models.

The current outputs are for the **19 Nov 2026 00Z** WeatherNext 3 run, covering 19 Nov – 3 Dec 2026.

![Road slowdown map](charts/ETH_roads_rain_risk_map.png)
![Health facility access](charts/ETH_health_access_map.png)
![Most affected facilities](charts/ETH_health_access_top.png)
![Forecast rain at hospitals in the wettest zones](charts/ETH_hospital_rain_forecast.png)
![Where heavy rain, reduced health access and forecast conflict overlap](charts/ETH_rain_access_conflict_overlap.png)
![Hospitals whose health-centre networks were slowed most, run by run](charts/ETH_hospital_network_history.png)

## Headline results (19 Nov 2026 run)

| | |
|---|---|
| Vehicle road network scored | ~334,000 km |
| Severe / Elevated / Minor slowdown, worst window | 58,513 / 62,375 / 51,760 km |
| Road stretches exposed to slips / rock fall, any window | ~890 km |
| **Trip to the nearest hospital:** health centres taking 30+ min longer | 579 of ~3,600 (224 take an hour or more) |
| **Trip to the nearest hospital:** health posts taking 30+ min longer | 2,776 of ~15,500 |
| **Trip from a health post to its nearest health centre:** posts taking 30+ min longer | 389 of ~15,500 |

The two trips are timed separately and their minutes aren't comparable: a health post's trip to its health centre is usually much shorter than a trip to a hospital. The web map colours one trip at a time (*Health facility access → Map colours show added minutes on one trip*).

The hardest-hit areas are the south-west highlands (Buno Bedele, Kefa, Sheka, Bench Sheko, Jimma, South Omo) and the Amhara highlands (North Gondar, West and East Gojam, South Gondar).

## Method

![How the travel model works](charts/ETH_travel_model_method.png)

### Rain: accumulation and intensity, by forecast window
Rain is judged two ways, each for days 1–3, 4–7 and 8–15 (`charts/ETH_roads_rain_risk_windows.png`):
- **Accumulation** drives the slowdown tier. It is the wettest 10-day running total in the window, counting rain PARDIG observed before the forecast plus the bias-corrected forecast. Low ≥ 25 mm, moderate ≥ 50 mm, high ≥ 100 mm.
- **Intense rain** marks where a downpour is possible. It is the wettest hour of WeatherNext 3's hourly 90th percentile (`27_wn3_hourly.py`), with thresholds set so it flags as often as PARDIG observed ≥ 10 mm, or ≥ 20 mm, in an hour (1–18 Nov 2026; `28_pardig_hourly.py`, `29_calibrate_intensity.py`). Exact cell-days are hard to hit: about 15% hit rate, 86% false alarms, though still 8–10× better than random. At the scale the map uses it (per window, ~20 km tolerance), flags are rarely false: 6–14% false alarms. It catches 23% (days 1–3), 53% (4–7) and 67% (8–15) of observed downpour areas.
- The **overall** tier is the worst window, and drives routing. Slip / rock-fall exposure needs intense rain or high accumulation on steep, landslide-prone ground.

### Rain bias correction
**Why.** WeatherNext 3's rain forecast is the average of its ensemble runs, and averaging smooths rain out. Checked against PARDIG, Google's observed rainfall (`23_verify_wn3_pardig.py`), it gives 0.6–0.9 of the rain that falls and rarely forecasts a day ≥ 10 mm. The hazard rules use thresholds like "a day ≥ 10 mm", so the raw forecast would almost never trigger them.

**Method: quantile mapping.** Instead of scaling every value by one factor, the correction matches rankings: the forecast's 90th-percentile day is made equal to PARDIG's 90th-percentile day, and so on.
1. **Pairs.** For every cached WeatherNext 3 00 UTC run, each forecast day's rain in each 0.1° cell is paired with PARDIG's observed rain for that day and cell.
2. **Groups.** Bias depends on lead time and place, so pairs are split by forecast range (days 1–3, 4–7, 8–15) and by region (ADM1). A region with fewer than 3,000 observed wet cell-days (≥ 1 mm) in a group uses the all-Ethiopia mapping, because thin samples give unstable tails.
3. **Lookup table.** In each group the forecast values and the observed values are sorted separately and read off at the same 201 percentile levels, spaced more densely at the wet end. Each row pairs a forecast amount with the observed amount at the same percentile.
4. **Applying it.** Each forecast value is looked up in its group's table, interpolating between rows, and replaced by the matching observed amount. For example, if WeatherNext 3's top 5% of days run around 6 mm and PARDIG's around 18 mm, a 6 mm forecast becomes about 18 mm. Values above the table's top are scaled by the ratio at the top, and corrected rain is never negative.

**Two mappings, each used where it tested best** (`25_test_biascorr_seasons.py`, across Bega, Belg, Kiremt and the short rains of 2024–2026):

| | Hazard mapping (`24_bias_correct_wn3.py`) | Amounts mapping (`26_monthly_biascorr_wn3.py`) |
|---|---|---|
| Trained on | short-rains runs only: Oct–Dec 2025 (every third day) and Nov 2026 | every cached run, all years, with one table per calendar month that pools month M − 1, M and M + 1 (a month with too few pairs uses the all-months table) |
| Used for | the rain hazard classes that set road slowdown tiers | rain amounts: map layer, totals, road details, hospital charts, % of normal |
| Why | caught the most observed hazard in every season: 73–83% of the moderate-or-higher area in Belg and Kiremt, with 8–15% false alarms, including the dry Kiremt of 2026 | the hazard mapping overstates amounts 1.5–2.5× outside the short rains; this one is closer on totals in most seasons |

**Testing.** The amounts mapping was tested leave-one-year-out: for each year, tables were fitted on the other years and scored on that one. The hazard mapping was trained partly on this year's short rains, so its scores for those runs are in-sample and flattering.

**Limits.**
- About 2–3 years of WeatherNext 3 runs. Its bias varies by year, so amounts can be off by tens of per cent in a given season (Kiremt 2025: 1.9×, Kiremt 2026: 0.56× after correction).
- It corrects the distribution of rain, not its timing or location: a storm forecast in the wrong place stays in the wrong place, with more realistic amounts.
- Everything is corrected toward PARDIG, not CHIRPS. That matters mostly for counts of heavy-rain days, not for the 10-day totals behind the slowdown tiers (see *Rain compared with normal*).
- The intense-rain flag (≥ 10 / 20 mm in an hour) does not use this correction; its thresholds are set so WeatherNext 3's hourly forecast flags downpours as often as PARDIG observed them.

### Rain compared with normal
The web map can show rain as **% of normal** (switch under *Forecast rain*). It follows the forecast window, and the hospital card shows the same comparison at each hospital (`charts/ETH_rain_percent_of_normal.png`, `33_percent_of_normal.py`).
- **Normal:** CHIRPS v3 daily, 1991–2020, for the same calendar days (`31_chirps_normal.py`).
- **Same terms:** the forecast and the observed rain are both scaled to PARDIG, which runs drier than CHIRPS in these weeks. Each is divided by its region's PARDIG ÷ CHIRPS ratio for 4 Nov – 19 Dec 2023–25 (0.71–0.97) before comparing. Regions drier than 0.5 mm/day in those weeks use the national 0.81.
- **Not compared:** cells with a 15-day normal under 5 mm are dry season, and a few mm there swings the percentage wildly.
- **Terciles:** below / near / above normal is where the total falls among the 30 years. The forecast is an ensemble mean, which smooths away extremes, so "above normal" is if anything understated.
- **19 Nov 2026 run:** the last 10 days had 269% of normal. The next 15 days are forecast at 117%: dry for a week (days 1–3 35%, days 4–7 41%), then wet (days 8–15 236%).

### Forecast spread
The *Forecast rain* switch also offers **Spread**: how far apart the wetter and drier WeatherNext 3 forecasts are, as the ensemble's 90th minus 10th percentile of rain over the selected window, in mm on the same bias-corrected scale as the totals (each cell's raw percentiles are scaled by its corrected ÷ raw ensemble mean for the window). Wide spread means the members disagree, so the mean there deserves less weight. The hospital card adds the 15-day range at the hospital (10th–90th and 25th–75th percentile) and a dry-end line (hourly 10th percentile) to its chart; `charts/ETH_hospital_rain_forecast.png` shows the dry end too.
- **Not a variance:** WeatherNext 3 on Earth Engine publishes the hourly ensemble mean and 10th/25th/50th/75th/90th percentiles, not the members, so a true variance can't be computed.
- **Outer bound:** a sum of hourly percentiles is not the percentile of the multi-day total. The summed 90th is higher, and the summed 10th lower, than the true ones, so the spread shown is wider than the real spread of the total. The hour-by-hour lines in the hospital chart have no such issue.
- From the 14 Dec 2026 run on; earlier runs have no spread (the switch is hidden for them).

**PARDIG vs CHIRPS for the short rains** (`32_pardig_vs_chirps_short_rains.py`, `charts/ETH_pardig_chirps_short_rains.png`). The forecast is corrected to PARDIG, not CHIRPS. Over Oct–Dec 2023–2025 the two agree on total rain (PARDIG 0.92× CHIRPS) and on 10-day totals ≥ 50 mm (0.95×), the accumulation classes that set the slowdown tier. They differ on heavy days: PARDIG has 0.80× CHIRPS's days ≥ 20 mm overall, 0.54× in Somali, and 1.37× in Amhara and Tigray. Correcting to CHIRPS would add heavy-rain days in the south-east and remove some in the north; the slowdown tiers would change little.

### Road slowdown tier
Each road segment's tier, per window, is **accumulation (0–3) + surface (0–2) + steepness (0–2) − 1**, kept between 0 and 3. A road can be at most one tier above its accumulation score, and a road with no forecast rain is always Normal.

| Factor | Levels |
|---|---|
| Rain accumulation (bias-corrected) | the wettest 10-day running total in the window, observed rain before the run plus the forecast:<br>**high (3):** ≥ 100 mm<br>**moderate (2):** ≥ 50 mm<br>**low (1):** ≥ 25 mm |
| Surface | paved 0, unpaved 1, plus 1 if OSM tags the condition as bad / very bad / horrible / impassable. Surface is mapped for about 20% of road length; the rest is inferred from road class. |
| Steepness | Based on the Ethiopian Roads Authority terrain classes:<br>**mountainous:** ground slope ≥ 14° or road grade ≥ 5%<br>**escarpment:** ground slope ≥ 26.6° or road grade ≥ 10% |

- **Rain bias correction:** forecast rain is corrected toward observed rain before any of these levels are applied; see *Rain bias correction* above.
- **Tiers and assumed speeds:** Normal, Minor (~10% slower), Elevated (~25% slower), Severe (~50% slower).
- **Slip / rock-fall exposure:** judged on each ~110 m piece of road, not the whole segment. A piece is exposed when the forecast rain over it is moderate or high, and either the ground is ≥ 26.6° where NASA's global landslide susceptibility map rates it moderate or higher, or susceptibility is very high on ground ≥ 14°. Only the exposed stretches are counted (km) and drawn on the maps. The flag is reported separately and doesn't change the slowdown tier.
- **Flood exposure** (`38_flood_exposure.py` once, then `14_` each run; `charts/ETH_roads_flood_windows.png`): two kinds of place, each flagged per forecast window and reported separately (not used in travel times).
  - *Low-lying stretches:* a ~110 m piece of road no more than 3 m above the nearest drainage with a river draining ≥ 100 km² within 1 km (MERIT Hydro height above nearest drainage and upstream area), or ground JRC Global Surface Water saw under water ≥ 10% of the time (1984–2021) and ≤ 5 m above drainage. About 7% of road length qualifies; it is flagged when the window's 10-day running rain reaches 50 mm or very intense rain is possible.
  - *River crossings:* every place a vehicle road meets an OSM river, stream, canal or drain (14,377), plus crossings of MERIT channels draining ≥ 50 km² where OSM maps no waterway (18,108). Each is classed by what OSM maps: bridge, culvert, ford (way tag or ford node within 30 m), or nothing; on trunk, primary and secondary roads nothing mapped is assumed to be a bridge. Only crossings with a flood risk in the window are shown:
    - *Rivers GloFAS resolves* (`39_glofas_crossings.py`): each crossing on a river draining ≥ 250 km² is matched to a GloFAS river cell (within ~11 km, upstream area within a factor of 2 of MERIT's; 8,033 of 8,047 match, median area difference 2%). The day's GloFAS 51-member river-flow forecast (Copernicus Emergency Management Service) gives, for each window, the share of members above the GloFAS v4 2-, 5- and 20-year flood on the worst day. A ford, unbridged crossing or culvert is shown when ≥ 30% exceed the 2-year flood (graded 5- and 20-year); a bridge only when ≥ 30% exceed the 20-year flood. This counts rain falling anywhere upstream. Rivers whose GloFAS 2-year flood is under 10 m³/s (dry beds in the model, mostly in the Somali region, where any flow counts as a "flood") are left to the next rule.
    - *River flow forecast points:* the web map's "River flow forecast (GloFAS)" layer marks 549 points along rivers draining ≥ 2,000 km² (one per 0.25°, on the largest river there; named from the nearest OSM river), hollow when there is no flood signal and filled by the likeliest flood level (≥ 30% of members above the 2-, 5- or 20-year flood) in the selected window. Clicking one opens a card with the chance of each flood level by window and the 15-day hydrograph: ensemble median, middle 80% of the 51 members, and the flood levels. Flood-risk crossings on GloFAS rivers show the same hydrograph.
    - *Smaller streams:* fords and unbridged crossings only where very intense rain is possible and the 10-day rain reaches 100 mm (flash floods).
    - If GloFAS is unavailable for a run, every crossing falls back to the flash-flood rule and the daily report says so. Forecast access needs the CEMS Early Warning Data Store terms and the CEMS-FLOODS licence accepted on the Copernicus account.
  - On the 23 Nov run: 1,164 km of low-lying road flagged in at least one window, most in days 8–15. GloFAS shows no river near flood level (dry season: the median river peaks at under a tenth of its 2-year flood), so the 36 crossings shown are flash-flood setups in days 8–15.
  - Limits: thresholds are first guesses, not yet checked against observed road floods; rain is taken at the road, not over the catchment upstream, for low-lying stretches (GloFAS covers upstream rain at river crossings only); many unmapped crossings will in fact have a bridge or culvert. Observed flood extents are the next step for checking the thresholds.
- **Population profile of a hospital's network** (`40_woreda_population.py` once, then `16_`): clicking a hospital adds a profile to its card and outlines the network's footprint on the map: a rectangle on the mean centre of the hospital and its linked health centres and posts, with half-widths of 2 standard deviations of their east–west and north–south positions, plus about 2 km; any side a facility lies beyond is pushed out to that facility plus the margin, so every linked facility is inside. The card lists the woredas the footprint overlaps (OCHA COD-AB 2025, 1,148 woredas) with WorldPop 2020 population and children under 5 (ages 0 and 1–4; constrained 100 m grid, summed per woreda on Earth Engine), their totals, the population inside the footprint itself (WorldPop's 100 m cells within the footprint, split by woreda, summed on Earth Engine and cached per footprint so daily runs only compute new or changed footprints; area share is the fallback if Earth Engine fails), and the flood flags (low-lying road km, river crossings at risk) inside it for the selected window — a network with any is marked flood-affected. WorldPop's constrained 2020 counts are not adjusted to UN totals (98.8 million nationally against UN estimates near 120 million), so the figures are best read relative to one another. The profile is computed when a hospital is clicked; it is not a map layer. Table: `tables/eth_woreda_population_2020.csv`.
- **Political violence by zone** (`43_acled_zones.py`, daily; the HDX file is refreshed weekly): an optional layer, off by default, shading each zone by ACLED's political violence events (or fatalities) for a chosen month since January 2026, or the whole period, with a monthly bar chart for the country and for each clicked zone. The counts are ACLED's aggregated monthly figures on HDX, which use an older zone set; they are drawn on the OCHA COD-AB 2025 zones (West Gojam includes North Gojam and Bahir Dar town, Sidama is one unit, Western Tigray is contested Area 1). Central and South Ethiopia are hatched as not covered: the file's former-SNNP zones carry no events in any year, so events there are missing, not zero. Contested Areas 2 and 3, East Borena and Afar's Mahi/Zone 6 are not covered either (their events sit in neighbouring or former parent zones).
- **Conflict forecast by grid cell** (`44_views_forecast.py`, checked daily, fetched when VIEWS publishes a new monthly run): an optional layer, off by default, shading each 0.5° PRIO-GRID cell by the VIEWS forecast of deaths in state-based armed conflict over the next 12 months or a chosen forecast month, by the chance of at least one death, or by the change against deaths observed (UCDP) in the last 12 months. A bar chart for the country, and for each clicked cell, sets the 36 forecast months against the 36 observed months before them. VIEWS's single-month forecasts swing a lot, so the map defaults to 12-month totals.
- **Where rain, access and conflict overlap** (`45_overlap_map.py`, daily; `charts/ETH_rain_access_conflict_overlap.png`): one image of the 0.1° cells where three things meet in the current run: heavy forecast rain (the road model's 15-day rain level 2–3), reduced access (a health centre or post 30+ minutes further from its hospital, or a post from its health centre, in the worst window), and a VIEWS forecast of at least one conflict death in the month covering most of the run. The country map rings each overlap; close-ups (up to three) list the facilities affected and VIEWS's figures for the cell. The header gives the area of each pair as well.
- **Hospital networks over time** (`47_hospital_network_history.py`, daily; `charts/ETH_hospital_network_history.png`, `tables/eth_hospital_network_history.csv`): for every daily run since 19 Nov 2026 and every hospital, the median added minutes (worst window) from the health centres whose nearest hospital it is, with the same as a share of the normal trip and the number of centres 30+ minutes slower. Health posts are left out. The chart shows the 10 hospitals with the highest mean over all runs, among those with at least 3 health centres. Runs before 19 Nov used an earlier road network (trips about 1.5× too long) and are left out; days with no run show as a gap. The script reads every run's `eth_health_access_<date>.csv`: this repository keeps only the latest, and earlier ones are in its git history.
- **Removed:** about 4,700 km of seismic survey cut-lines in the Ogaden that OSM maps as tracks, and 361 ways (246 km) that OSM tags as under construction, no access, no motor vehicles or impassable.
- **Road network history:** until 19 Nov 2026 the network was the HeiGIT file itself. That file repeats about 90,000 rows verbatim, which counted ~28% of road length twice and made trips about 1.5× too long; it stops at July 2024 and lacks about 8% of today's OSM road length, including stretches of the A10 and B90; and it carries no construction or access tags. The per-facility OSRM check (below) traced its worst outliers to these gaps, so the network now comes from the current OSM extract, with HeiGIT used for surface only.

### Health facility access
- **Road graph:** every road vertex is a node. Dead ends within 30 m of another road are linked to it.
- **Normal speeds:** trunk 70, primary 60, secondary 50, tertiary 40, minor roads 30, residential 20, tracks 15 km/h. Unpaved roads run at 70% of that, and the roughest roads (track grade 5, or a sand or mud surface; about 2,600 km) at a further 60%.
- **Forecast speeds:** normal speed × the road's tier factor.
- **Joining the network:** facilities connect to the nearest road vertex, covering the gap at 5 km/h. Those more than 10 km from a mapped road are flagged and left out of the rankings.
- **Assignment:** each facility is assigned its nearest hospital by road at normal speeds. Health posts are also assigned their nearest health centre.
- **Two trips:** every health centre and health post is timed to its nearest hospital. Health posts are also timed, separately, to their nearest health centre. Results are always reported per trip, never pooled.
- **Added minutes:** the forecast time minus the normal time for that same trip.
- **By forecast window:** every trip is timed for each window (days 1–3, 4–7, 8–15) with that window's own road tiers, and for "all 15 days", which uses each road's worst tier and gives the headline numbers. The web map's window switch changes the facility colours, the counts, the lists and the cards. Health centres 30+ min longer to reach their hospital: 485 (days 1–3), 129 (days 4–7), 265 (days 8–15), 579 (worst window).
- **15-day mean, by region** (`36_region_access_charts.py`): the day-weighted mean of a health centre's added minutes to its hospital over the 15 days, (3 × days 1–3 + 4 × days 4–7 + 8 × days 8–15) ÷ 15. `charts/ETH_hc_access_regions.png` compares the regions (OCHA COD-AB 2025: 14 regions plus the contested area, health centres assigned by location); `charts/regions/ETH_hc_access_<region>.png` gives each region a map, the windows and its most affected centres. South West Ethiopia stands out (mean +40 min; 58 of 127 centres 30+ min longer), then Amhara (+12 min; 107 of 844). Tables: `tables/eth_hc_access_by_region_20261119.csv`, `tables/eth_hc_access_15day_mean_20261119.csv`.
- **Linked facilities:** a hospital's linked facilities are the health centres and posts for which it is the nearest hospital, each counted on its own trip to that hospital. This is a road-network grouping, not a population catchment or the official referral pathway.
- **Check against a standard router** (`34_ors_check.py --router osrm`, `charts/ETH_osrm_check.png`): 200 health centre / post → hospital trips, stratified by region and trip length, routed on the public OSRM car profile with our walking legs removed. Routes come out the same length and rank the same way (rank correlation 0.98). Our normal times run about 1.3× OSRM's (middle half 1.18–1.40), as expected: we slow unpaved roads to 70%, and about three-quarters of route length is unpaved, while OSRM drives untagged roads at full speed. The same script runs against openrouteservice with `--router ors` and an API key in `ORS_API_KEY` or `~/.ors_key`.
- **Every facility against OSRM** (`35_osrm_facility_check.py`, `charts/ETH_osrm_facility_check.png`, `tables/eth_osrm_facility_check_20261119.csv`): all 18,957 hospital trips and 15,373 health post → health centre trips, timed with OSRM's table service (~540 batched requests). 87% of hospital trips and 85% of post → centre trips fall within 25% of the typical ratio (1.27 and 1.26), rank correlation 0.97–0.98. Flagged for review: 9 + 15 trips where ours is far slower (ratio > 2.5× typical and 30+ min more) and 51 + 98 where OSRM is far slower (< 0.4× typical and 30+ min less). On the old HeiGIT network the flags were 83 + 28 and 83 + 149; the clusters around Karamara (Jijiga), Warder, Urmadag, Chilaloshed, Bokoji and Tegede are gone. The largest left is 16 posts going to Macha Health Center (Konta): their road, "Feleke Selam – Amaya", is tagged *dry weather* and *track grade 5* and stops about 18 m short of the network in OSM. Our 30 m gap-closing links join it; OSRM cannot.
- **The forecast slowdowns on an independent router** (`37_graphhopper_rain_check.py`, `charts/ETH_graphhopper_rain_check.png`, `tables/eth_graphhopper_rain_check_20261120.csv`): OSRM only checks normal times, so this gives the same forecast road tiers to GraphHopper 11.1 (run locally on the same OSM extract, with its own car speeds and no slope) and times every health centre → hospital and health post → health centre trip normally and under each forecast window. Each road's tier travels in its OSM `hgv` tag, which the car profile never reads; GraphHopper's speeds are then multiplied by 0.9 / 0.75 / 0.5 on Minor / Elevated / Severe roads, as in our model. On the 20 Nov run:
  - The same trips are hit, in the same order: rank correlation of added minutes 0.99 for both trips in every window; 82% of hospital trips and 93% of post → centre trips agree within 5 min or 25%.
  - The slowdown as a share of the normal trip is the same: median 15% on both routers for centre → hospital, 12% (ours) vs 14% for post → centre.
  - GraphHopper's added minutes are smaller because its normal trips are faster (ours are 1.47× its time for centre → hospital, 1.75× for post → centre: it drives unpaved roads faster and has no slope). So it counts fewer facilities over 30 min: 366 health centres to 524, and 91 health posts to 261; nearly all of its 30+ centres (359 of 366) are also ours. The regional ranking holds (Amhara, Oromia, SNNP, South West Ethiopia).
  - The 30-minute counts therefore carry the uncertainty of the base speeds; which facilities are hit, and by how much relative to their normal trip, does not depend on the router. Not compared: 1,693 trips (mostly health posts) whose facility lies several km from any road, which GraphHopper will not snap to (median 2.7 km).
  - Runs with each daily update (a failure there is logged as a warning and does not hold back the rest). Needs Java 17+ and the GraphHopper web jar (`GH_HOME`, default `~/tools`); its tagged extracts and graphs (~1.2 GB, only the latest run kept) go to `GH_WORK` (default `~/tools/graphhopper/work`). Tagging, four graph builds and routing take about 10 minutes.

### Caveats
- Thresholds and speed factors are illustrative and haven't been checked against observed travel times or closures.
- Road grades come from a ~110 m elevation grid, so they run high where roads cut across hillsides.
- The bias corrections rest on 2–3 years of WeatherNext 3 runs; Bega (dry-season) hazard is caught poorly by any version (about a third, with 40–55% false alarms). PARDIG itself ran about 11% wetter than CHIRPS over the past year, but about 8% drier in the short rains (see *Rain compared with normal*).
- Absolute delays depend on the travel model. The same trips are timed on the Malaria Atlas Project travel model (`20_friction_access.py`, `charts/ETH_friction_vs_road_*.png`): MAP's own OSM road network at GraphHopper car speeds, with the walk to the road costed on MAP's ~100 m walking friction surface (ESA WorldCover land cover, adjusted for elevation and slope from Copernicus GLO-30), and MAP's road edges slowed by our forecast tier on the matching road (93% of edges matched). On the 6 Dec 2026 run, normal trips from a health centre to its hospital are about as long on both (median 40.5 vs 39.4 min; log correlation 0.89) and 90% of health centres get the same nearest hospital. The forecast ranks health centres the same way (rank correlation of added minutes 0.95; 17 of the top 25 in common), but MAP adds fewer minutes: 91 health centres 30+ min longer to their hospital against 146, and 32 health posts 30+ min longer to their health centre against 81. Part of each MAP trip is walking (a median 12% for health centres), which the forecast doesn't slow.
- Compared cell by cell with MAP's own national travel-time raster (`19_travel_surface_compare.py`, ~1 km; time to the nearest facility of any type, clinics included), our model's times are shorter: half the population is within 14 min of a health post, centre or hospital on ours and within 28 min of any facility on MAP's, mostly because MAP walks at land-cover and slope speeds (about 2 km/h on most ground) where we walk at 5 km/h. The two maps agree on where access is poor (log correlation 0.85).
- The landslide susceptibility map is ~1 km, so it describes the hillside setting, not the road cut itself.
- Routing is by road only. Seasonal river crossings, ferries and closures aren't modelled.

## Repository layout
```
docs/                 GitHub Pages site (index.html + data/)
scripts/
  11_weathernext_forecast.py   shared helpers (grid, boundaries, chart style); WeatherNext 2 fetch
  21_weathernext3_forecast.py  WeatherNext 3 15-day run for Ethiopia as daily mean / p50 / p90 (Earth Engine)
  22_calibrate_wn3_hazard.py   wet-end thresholds matched to the WeatherNext 2 member rule (fallback)
  23_verify_wn3_pardig.py      WeatherNext 3 vs PARDIG, early November 2026
  24_bias_correct_wn3.py       quantile-mapping bias correction; short-rains mapping used for hazard classes
  27_wn3_hourly.py             hourly WeatherNext 3 mean / p90 for intense-rain hazard
  28_pardig_hourly.py          observed wettest hour per day from PARDIG 15-min frames
  29_calibrate_intensity.py    intense-rain thresholds and their skill
  25_test_biascorr_seasons.py  test across Belg / Kiremt seasons, incl. the dry 2026 Kiremt
  26_monthly_biascorr_wn3.py   year-round monthly mapping (leave-one-year-out test) used for rain amounts
  14_roads_rain_risk.py        score road segments; static maps and charts
  15_fetch_gem15_dem.py        GEM-15 elevation + 15 m slope on a ~110 m grid (Earth Engine)
  16_export_webmap.py          compact web-map data files
  17_health_access.py          routing, facility rankings, charts
  18_build_webmap.py           build webmap/index.html (artifact) and docs/index.html (Pages)
  08_fetch_pardig_chirps.py    PARDIG and CHIRPS v3 daily on one 0.1° grid (Earth Engine)
  31_chirps_normal.py          CHIRPS 1991–2020 daily for the run's calendar days (Earth Engine)
  32_pardig_vs_chirps_short_rains.py  PARDIG vs CHIRPS over the short rains; PARDIG ÷ CHIRPS ratios
  33_percent_of_normal.py      forecast and observed rain as % of normal, with terciles
  30_hospital_rain_charts.py   forecast rain charts for hospitals in the wettest zones, with intense-rain periods
  19_travel_surface_compare.py compare with MAP's national travel time to the nearest facility (transport-framework, Dec 2026)
  20_friction_access.py        rerun facility routing on MAP's travel model (its road network + walking friction)
  34_ors_check.py              normal-speed trip times vs a standard router (OSRM demo server or openrouteservice)
  35_osrm_facility_check.py    every facility's trips vs OSRM, with outlier flags
  36_region_access_charts.py   per-region charts and maps: health centre → hospital added time by window and 15-day mean
  37_graphhopper_rain_check.py the forecast slowdowns on GraphHopper with the same road tiers, against our added minutes
  38_flood_exposure.py         static flood exposure: MERIT Hydro / JRC surface water grid, river crossings and fords (run once)
  39_glofas_crossings.py       GloFAS river-flow ensemble at the crossings: chance of a 2-, 5- and 20-year flood per window
  40_woreda_population.py      woreda boundaries (OCHA COD-AB) with WorldPop 2020 population and under-5 counts (run once)
  41_local_roads.py            local road network (below tertiary) as 1-degree tiles for the web map (static)
  43_acled_zones.py            ACLED political violence by zone and month since Jan 2026 (via HDX), for the web map
  44_views_forecast.py         VIEWS conflict forecast by 0.5° grid cell, next 36 months, with observed UCDP deaths, for the web map
  45_overlap_map.py            daily image of where heavy forecast rain, reduced health access and the VIEWS forecast overlap
  46_travel_model_graphic.py   one graphic of the travel model: inputs, road slowdown tier, trip timing
  47_hospital_network_history.py  each hospital's health-centre network slowdown, run by run since 19 Nov; top 10 chart
webmap/index.src.html  web map source (MapLibre GL)
charts/               PNG outputs
tables/               CSV outputs (per region, per facility, top lists, woredas)
assets/fonts/roboto/  Roboto (Apache 2.0), registered by the chart scripts so charts render the same everywhere
```

## Reproducing
Requires Python 3.12 with the packages in `requirements.txt` and an Earth Engine project (`earthengine authenticate`).

```bash
set EE_PROJECT=your-ee-project
python scripts/21_weathernext3_forecast.py        # latest 00Z WeatherNext 3 run
python scripts/24_bias_correct_wn3.py              # one-off; needs WN3 runs for the training dates and PARDIG (10_)
python scripts/15_fetch_gem15_dem.py               # one-off, ~1,600 tiles
python scripts/27_wn3_hourly.py --init YYYY-MM-DD    # hourly fields for the run being scored
python scripts/14_roads_rain_risk.py
python scripts/17_health_access.py
python scripts/20_friction_access.py               # optional: MAP travel model for the web map switch
python scripts/16_export_webmap.py
python scripts/18_build_webmap.py
```

These inputs aren't included; place them under `data/` first:
- `data/raw/osm/ethiopia-<yymmdd>.osm.pbf`: current [Geofabrik extract for Ethiopia](https://download.geofabrik.de/africa/ethiopia.html) (~140 MB). The newest file in the folder is used.
- `data/raw/roads/heigit_eth_roadsurface_lines.geojson`: [HeiGIT road surface, Ethiopia](https://downloads.ohsome.org/hdx/mapillary_road_surface/heigit_eth_roadsurface_lines.geojson) (HDX).
- Region and woreda boundaries: [OCHA COD-AB for Ethiopia](https://data.humdata.org/dataset/cod-ab-eth) (2025), downloaded by `40_woreda_population.py` to `data/raw/boundaries/cod_ab_eth/`; the regions are cached as `eth_adm1.geojson` there.
- `data/raw/boundaries/geoboundaries_adm1/ETH_ADM1.geojson`: [geoBoundaries](https://www.geoboundaries.org/) Ethiopia ADM1, only for the one-off elevation download (15_) and older scripts.
- `data/raw/landslide/global-landslide-susceptibility-map-2-27-23.tif`: [NASA global landslide susceptibility map](https://gpm.nasa.gov/sites/default/files/downloads/global-landslide-susceptibility-map-2-27-23.tif) (2023 version).
- MAP travel model outputs (optional, for 19_, 20_ and the web map's MAP layer), in `MAP_DIR` (default `../Travel Friction/Malaria Atlas Project/ethiopia_test` beside this repository): `output/edges.csv` (road network with car speeds), `data/ETH_walking_only_friction_surface_100m_align_ndv.tif` (walking friction) and `output/travel_times_minutes_to_closest_health_facility.tif`, built with MAP's transport-framework 1.16.0 from the Geofabrik OSM extract of 1 Dec 2026, ESA WorldCover 2021 and Copernicus GLO-30.
- `data/health_facilities/ethiopian-health-facilities.csv`: Ethiopian health facility register, with columns `Id, Name, Latitude, Longitude, Type, Status, admin1Name, admin2Name, admin3Name, …`.

## Data sources and attribution
- Roads: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the ODbL. Road network from the Geofabrik OpenStreetMap extract of 19 Nov 2026. The road surface model is by HeiGIT (Heidelberg Institute for Geoinformation Technology). The road data in `docs/data/` is derived from OSM and is under the ODbL.
- Elevation: Google GEM-15 (Earth Engine, `projects/climate-and-sustainability/assets/gem-15_v1`).
- Landslide susceptibility: NASA Goddard Space Flight Center global landslide susceptibility map (Stanley & Kirschbaum, 2017, *Natural Hazards*; 2023 update), from the [GPM landslides page](https://gpm.nasa.gov/landslides/projects.html).
- Rain forecast: Google WeatherNext 3 (Earth Engine, `projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p1deg`). WeatherNext 2 (`weathernext_2_0_0`) was used for calibration.
- Travel model: Malaria Atlas Project transport-framework 1.16.0 (Ethiopia build, Dec 2026), for the alternative travel model, the MAP travel-time layer and comparisons. Its walking friction uses ESA WorldCover 10 m 2021 v200 (© ESA WorldCover project, CC BY 4.0) and the Copernicus GLO-30 DEM (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA).
- Observed rainfall: Google PARDIG (Earth Engine `PARDIG_1_NRT` and `gs://pardig_1`), for verification and bias correction.
- Region and woreda boundaries: OCHA common operational dataset (COD-AB) for Ethiopia, 2025 (CC BY-IGO): 14 regions plus a contested area, and 1,148 woredas. The rain bias correction keeps the region grid it was fitted on (geoBoundaries, CC BY 4.0, 11 regions); the elevation tiles were selected with geoBoundaries too.
- Health facilities: Ethiopian health facility register.
- Political violence: Armed Conflict Location & Event Data (ACLED), [www.acleddata.com](https://acleddata.com), aggregated monthly counts by zone via [HDX](https://data.humdata.org/dataset/ethiopia-acled-conflict-data). Used under ACLED's [Terms of Use and Attribution Policy](https://acleddata.com/terms-of-use/); the full event data is available from ACLED on registration.
- Conflict forecast: VIEWS, the Violence & Impacts Early-Warning System (Uppsala University and Peace Research Institute Oslo), [viewsforecasting.org](https://viewsforecasting.org), state-based conflict forecasts by PRIO-GRID cell from the [VIEWS API](https://viewsforecasting.org/data/#api); observed deaths are UCDP Georeferenced Event Dataset counts served by the same API.
- Map rendering: [MapLibre GL JS](https://maplibre.org/) (BSD-3-Clause).
