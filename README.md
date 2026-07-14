---
title: EV Charging Demand Forecasting
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: false
license: mit
short_description: Spatio-temporal traffic forecasting for EV charging demand (GraphWaveNet + GRU + LSTM, Caltrans PeMS)
---

# Spatio-Temporal Prediction of EV Charging Demand

Interactive companion to the thesis *Spatio-Temporal Prediction and Coordination of EV Charging
Demand for Power System Resilience*.

A **GraphWaveNet + GRU + LSTM** model forecasts traffic flow across the Caltrans **PeMS District 3**
loop-detector network (1,821 sensor nodes), and that flow is mapped to EV charging load. The
dashboard compares the model against a Random Forest baseline, shows the resulting charging demand
curves, and stress-tests both models under sensor outage.

![Dashboard screenshot](screenshot.png)

## Try it live

**▶ [richelcode.github.io/ev-charging-demand-demo](https://richelcode.github.io/ev-charging-demand-demo/)**

Free, permanent, and always on. Because the model does no inference at run time, the dashboard is
shipped as a single self-contained page: the cached results are embedded as JSON and Plotly.js
draws the charts entirely in your browser. No server, no cold start, nothing to wake up.

## What the dashboard shows

**Headline bar.** Four stat cards summarising the result, all computed from the bundle at load
time (nothing hardcoded).

**Controls (left).** Pick one of 6 showcase stations, ordered by mean flow (default `313114`, the
high-volume station), a forecast horizon (12 / 24 / 48 / 72 h), and a sensor-outage rate
(0 / 10 / 20 / 30 %).

**Forecast explorer.** Ground truth vs GraphWaveNet-GRU-LSTM vs Random Forest for the selected
station and horizon, in vehicles/hour, with MAE and RMSE for both models at that selection.

**Traffic to EV charging demand.** The charging load implied by the flow, both as a time series and
as a mean daily profile:

```
P_EV(t) = P_max · q(t) / max(q),   P_max = 200 kW
```

Each curve is normalised by its own maximum on the 24 h forecast grid, so both peak at 200 kW; the
comparison is about *shape and timing* of the charging peak, not amplitude.

**Sensor-outage robustness.** 72 h forecasts with a random share of network nodes masked at
inference. GraphWaveNet propagates information across the road graph, so a dark node is
reconstructed from its neighbours; the baseline sees only the dead channel. At 30 % outage the
Random Forest's MAE degrades several times faster than the graph model's at every station. The
graph model is not always the more accurate one with all sensors online, but it is consistently the
more *resilient* one.

## Data

The app runs **no inference**. It loads two pre-computed files:

| File | Contents |
| --- | --- |
| `bundle.npz` | 35 arrays: timestamps, ground truth, GWN and RF forecasts at 12/24/48/72 h, MAE/RMSE per station × horizon, EV load curves (kW), and 72 h forecasts at 0/10/20/30 % outage |
| `metadata.json` | Station list, model/training config, units, and the metric tables |

All arrays cover 673 hourly test windows (Dec 2024). Flow is in vehicles/hour; power in kW.

## Run locally

Needs Python 3.10+. No GPU, no model weights, no inference: everything is read from `bundle.npz`.

```bash
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:7860>. To expose a temporary public link of your own, run
`EV_SHARE=1 python app.py`.

## The two builds

| | What it is | Where it runs |
| --- | --- | --- |
| `app.py` | The Gradio app | Locally, or any host that runs Python |
| `docs/index.html` | Static build of the same dashboard, data embedded | GitHub Pages (the live link above) |

The static page is generated from the same bundle, so the two never drift:

```bash
python build_static.py     # regenerate docs/index.html
```

Metric values are embedded at full precision and only rounded for display; the traffic-flow series
are rounded to whole vehicles/hour to keep the payload small (109 KB gzipped).

## Links

- Thesis repository: <https://github.com/RichelCode/Spatio-Temporal-Prediction-and-Coordination-of-EV-Charging-Demand-for-Power-System-Resilience>
- Author: <https://richelcode.github.io>
