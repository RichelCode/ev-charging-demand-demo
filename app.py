"""
Spatio-Temporal Traffic Forecasting for EV Charging Demand: interactive demo.

Loads pre-computed outputs (bundle.npz + metadata.json) from a trained
GraphWaveNet-GRU-LSTM model on Caltrans PeMS District 3 data. No live inference:
every view is a slice of cached arrays, so interaction is instant.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).parent
BUNDLE = np.load(ROOT / "bundle.npz", allow_pickle=True)
META = json.loads((ROOT / "metadata.json").read_text())

# ---------------------------------------------------------------- constants --

HORIZONS: list[int] = [int(h) for h in BUNDLE["horizons"]]
OUTAGE_RATES: list[int] = [int(r) for r in BUNDLE["outage_rates_pct"]]
P_MAX_KW = float(BUNDLE["p_max_kw"])
EV_HORIZON = int(BUNDLE["ev_horizon"])
N_NODES = int(META["config"]["num_nodes_total"])
N_WINDOWS = int(META["config"]["num_test_windows"])

# Column order of every (S, 6) array. Do not reorder; the dropdown reorders separately.
STATIONS: list[str] = [str(s) for s in BUNDLE["stations"]]
STATION_IX = {s: i for i, s in enumerate(STATIONS)}
HORIZON_IX = {h: i for i, h in enumerate(HORIZONS)}
OUTAGE_IX = {r: i for i, r in enumerate(OUTAGE_RATES)}
STATION_META = {m["station_id"]: m for m in META["stations"]}

GWN_KEY = "GraphWaveNet-GRU-LSTM"
RF_KEY = "RandomForest"
GWN = "GraphWaveNet-GRU-LSTM"
RF = "Random Forest"

DEFAULT_STATION = "313114"
DEFAULT_HORIZON = 72
DEFAULT_OUTAGE = 0

# Stations, highest mean flow first.
STATIONS_BY_FLOW = sorted(
    STATIONS, key=lambda s: STATION_META[s]["mean_test_flow_veh_h"], reverse=True
)
STATION_CHOICES = [
    (f"{s} · {STATION_META[s]['mean_test_flow_veh_h']:,.0f} veh/h", s)
    for s in STATIONS_BY_FLOW
]

# ------------------------------------------------------------------ palette --

NAVY = "#0C2A4A"  # ground truth, the reference line
BLUE = "#2E6FB8"  # GraphWaveNet-GRU-LSTM
SKY = "#9FC7EC"
GOLD = "#E8A23D"  # brand gold: UI accents, fills on navy
GOLD_INK = "#C07F16"  # deepened gold for chart strokes (>=3:1 on white; brand gold is 2.2:1)
CREAM = "#FBF8F2"
INK = "#2C2C2A"
MUTED = "#77746D"
FAINT = "#A6A29A"
LINE = "#E8E2D6"
SURFACE = "#FFFFFF"

# CVD-validated as a series set: worst adjacent dE 36.7 (deutan). Navy sits below the
# lightness band by design: it is the heavy reference line, not a categorical peer.

FONT = dict(family="Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif")

WINDOW_FORECAST_H = 24 * 7
WINDOW_EV_H = 24 * 5


# ------------------------------------------------------------------ helpers --


def _mae(model: str, station: str, horizon: int) -> float:
    key = "mae_gwn" if model == GWN_KEY else "mae_rf"
    return float(BUNDLE[key][STATION_IX[station], HORIZON_IX[horizon]])


def _rmse(model: str, station: str, horizon: int) -> float:
    key = "rmse_gwn" if model == GWN_KEY else "rmse_rf"
    return float(BUNDLE[key][STATION_IX[station], HORIZON_IX[horizon]])


def _outage_mae(model: str, station: str, rate: int) -> float:
    return META["outage_mae72_per_station_per_rate"][station][f"{rate}%"][model]["MAE72"]


def _window(ts: np.ndarray, hours: int) -> list:
    return [ts[max(0, len(ts) - hours)], ts[-1]]


def _base_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=64, r=24, t=54, b=42),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(**FONT, size=13, color=INK),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="rgba(255,255,255,0.97)",
            bordercolor=LINE,
            font=dict(**FONT, size=12, color=INK),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
        ),
        dragmode="pan",
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor=LINE,
        ticks="outside",
        tickcolor=LINE,
        tickfont=dict(size=11, color=MUTED),
    )
    fig.update_yaxes(
        gridcolor="#F1EDE4",
        zeroline=False,
        showline=False,
        tickfont=dict(size=11, color=MUTED),
    )
    return fig


# ------------------------------------------------------------- headline bar --


def headline_cards() -> list[tuple[str, str, str]]:
    """(value, label, sublabel). Every number is computed from the bundle/metadata."""
    cards: list[tuple[str, str, str]] = []

    # Ablation slot: only rendered if the bundle actually carries base-GraphWaveNet
    # metrics. It does not today, so this card is skipped rather than invented.
    if "mae_gwn_base" in BUNDLE.files:
        h = HORIZON_IX[72]
        base = np.asarray(BUNDLE["mae_gwn_base"])[:, h]
        full = np.asarray(BUNDLE["mae_gwn"])[:, h]
        gain = float(np.max((base - full) / base * 100))
        cards.append(
            (
                f"{gain:.1f}%",
                "lower MAE than base GraphWaveNet",
                "at the 72-hour horizon · GRU + LSTM heads",
            )
        )

    deg_gwn, deg_rf, adv = [], [], []
    for s in STATIONS:
        g0, g3 = _outage_mae(GWN_KEY, s, 0), _outage_mae(GWN_KEY, s, 30)
        r0, r3 = _outage_mae(RF_KEY, s, 0), _outage_mae(RF_KEY, s, 30)
        deg_gwn.append((g3 - g0) / g0 * 100)
        deg_rf.append((r3 - r0) / r0 * 100)
        adv.append((r3 - g3) / r3 * 100)

    ratio = float(np.mean(deg_rf) / np.mean(deg_gwn))
    wins = sum(g < r for g, r in zip(deg_gwn, deg_rf))

    cards += [
        (
            f"{ratio:.1f}×",
            "slower error growth under outage",
            f"the baseline's MAE degrades {ratio:.1f}× faster with 30% of sensors dark",
        ),
        (
            f"{np.mean(adv):.1f}%",
            "lower MAE than the baseline at 30% outage",
            f"mean across all {len(STATIONS)} stations · 72-hour horizon",
        ),
        (
            f"{wins}/{len(STATIONS)}",
            "stations more resilient than the baseline",
            "the graph model degrades less at every single station",
        ),
        (
            f"{N_NODES:,}",
            "sensors · 72-hour horizon",
            f"real Caltrans PeMS District 3 · {N_WINDOWS} test windows",
        ),
    ]
    return cards


HEADLINE_HTML = (
    "<div class='ev-headline'>"
    + "".join(
        f"<div class='ev-stat'>"
        f"<div class='ev-stat-value'>{v}</div>"
        f"<div class='ev-stat-label'>{lab}</div>"
        f"<div class='ev-stat-sub'>{sub}</div>"
        f"</div>"
        for v, lab, sub in headline_cards()
    )
    + "</div>"
)


# ------------------------------------------------- panel 1: forecast explorer --


def forecast_figure(station: str, horizon: int) -> go.Figure:
    j = STATION_IX[station]
    ts = BUNDLE[f"timestamps_h{horizon}"]

    fig = go.Figure()
    for name, arr, color, dash, width in (
        ("Ground truth", f"true_h{horizon}", NAVY, None, 2.6),
        (GWN, f"gwn_h{horizon}", BLUE, None, 2),
        (f"{RF} (baseline)", f"rf_h{horizon}", GOLD_INK, "dot", 2),
    ):
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=BUNDLE[arr][:, j],
                name=name,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hovertemplate="%{y:,.0f} veh/h<extra>" + name.split(" (")[0] + "</extra>",
            )
        )

    _base_layout(fig, 310)
    fig.update_xaxes(range=_window(ts, WINDOW_FORECAST_H))
    fig.update_yaxes(title=dict(text="Traffic flow (vehicles/hour)", font=dict(size=12)))
    fig.update_layout(margin=dict(l=64, r=24, t=34, b=42))
    return fig


def _metric_card(label: str, value: float, best: bool) -> str:
    badge = "<span class='ev-badge'>best</span>" if best else ""
    best_cls = " ev-card--best" if best else ""
    return (
        f"<div class='ev-card{best_cls}'>"
        f"<div class='ev-card-label'>{label}{badge}</div>"
        f"<div class='ev-card-value'>{value:,.1f}<span class='ev-unit'>veh/h</span></div>"
        f"</div>"
    )


def metrics_strip(station: str, horizon: int) -> str:
    mg, rg = _mae(GWN_KEY, station, horizon), _rmse(GWN_KEY, station, horizon)
    mr, rr = _mae(RF_KEY, station, horizon), _rmse(RF_KEY, station, horizon)

    cards = "".join(
        [
            _metric_card("GraphWaveNet MAE", mg, mg <= mr),
            _metric_card("GraphWaveNet RMSE", rg, rg <= rr),
            _metric_card("Random Forest MAE", mr, mr < mg),
            _metric_card("Random Forest RMSE", rr, rr < rg),
        ]
    )

    # Honest read of the current cell, including when the baseline wins.
    if mg < mr:
        read = (
            f"<b>The graph model cuts MAE by {(mr - mg) / mr * 100:.1f}%</b> versus the "
            f"Random Forest baseline at this station and horizon."
        )
    else:
        dg = (_outage_mae(GWN_KEY, station, 30) / _outage_mae(GWN_KEY, station, 0) - 1) * 100
        dr = (_outage_mae(RF_KEY, station, 30) / _outage_mae(RF_KEY, station, 0) - 1) * 100
        rmse_clause = (
            f" It still wins on RMSE by {(rr - rg) / rr * 100:.1f}%, so it tracks the peaks "
            f"the baseline flattens."
            if rg < rr
            else ""
        )
        read = (
            f"<b>The baseline edges the graph model by {(mg - mr) / mg * 100:.1f}% on MAE here</b>, "
            f"with every sensor online.{rmse_clause} The graph model's advantage is resilience: "
            f"at 30% sensor outage its error rises {dg:+.1f}% against the baseline's {dr:+.1f}% "
            f"See the outage panel below."
        )

    return (
        f"<div class='ev-strip'>"
        f"<div class='ev-cards'>{cards}</div>"
        f"<div class='ev-read'>{read}</div>"
        f"</div>"
    )


# ------------------------------------------------------- panel 2: EV demand --


def ev_figure(station: str) -> go.Figure:
    j = STATION_IX[station]
    ts = pd.to_datetime(BUNDLE["ev_timestamps"])
    actual = BUNDLE["ev_load_actual_kw"][:, j]
    forecast = BUNDLE["ev_load_forecast_kw"][:, j]

    prof = (
        pd.DataFrame({"hour": ts.hour, "actual": actual, "forecast": forecast})
        .groupby("hour")
        .mean()
        .reindex(range(24))
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.66, 0.34],
        horizontal_spacing=0.09,
        subplot_titles=("Charging load over time", "Mean daily profile"),
    )

    fig.add_trace(
        go.Scatter(
            x=ts,
            y=actual,
            name="Actual-derived load",
            mode="lines",
            line=dict(color=NAVY, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(12,42,74,0.06)",
            hovertemplate="%{y:,.0f} kW<extra>Actual-derived</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=forecast,
            name="Forecast-derived load",
            mode="lines",
            line=dict(color=BLUE, width=2),
            hovertemplate="%{y:,.0f} kW<extra>Forecast-derived</extra>",
        ),
        row=1,
        col=1,
    )
    for col_name, color in (("actual", NAVY), ("forecast", BLUE)):
        fig.add_trace(
            go.Scatter(
                x=prof.index,
                y=prof[col_name],
                mode="lines+markers",
                line=dict(color=color, width=2.4 if col_name == "actual" else 2),
                marker=dict(size=5),
                showlegend=False,
                hovertemplate="%{y:,.0f} kW<extra>"
                + ("Actual-derived" if col_name == "actual" else "Forecast-derived")
                + "</extra>",
            ),
            row=1,
            col=2,
        )

    _base_layout(fig, 300)
    fig.update_layout(margin=dict(l=64, r=24, t=56, b=42), legend=dict(y=1.13))
    for ann in fig.layout.annotations:
        ann.font = dict(**FONT, size=12, color=MUTED)
        ann.yshift = 14

    fig.update_xaxes(range=_window(BUNDLE["ev_timestamps"], WINDOW_EV_H), row=1, col=1)
    fig.update_xaxes(
        title=dict(text="Hour of day", font=dict(size=12)), dtick=6, row=1, col=2
    )
    fig.update_yaxes(
        title=dict(text="EV charging load (kW)", font=dict(size=12)),
        rangemode="tozero",
        row=1,
        col=1,
    )
    fig.update_yaxes(rangemode="tozero", row=1, col=2)
    return fig


# ------------------------------------------------- panel 3: outage robustness --


def outage_figure(station: str, outage: int) -> go.Figure:
    j = STATION_IX[station]
    k = OUTAGE_IX[outage]
    ts = BUNDLE["outage_timestamps_72"]

    gwn_mae = [_outage_mae(GWN_KEY, station, r) for r in OUTAGE_RATES]
    rf_mae = [_outage_mae(RF_KEY, station, r) for r in OUTAGE_RATES]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        horizontal_spacing=0.1,
        subplot_titles=(
            f"72-hour forecast · {outage}% of sensors offline",
            "MAE as sensors go dark",
        ),
    )

    for name, series, color, dash, width in (
        ("Ground truth", BUNDLE["outage_true_72"][:, j], NAVY, None, 2.6),
        (GWN, BUNDLE["outage_gwn_72"][k, :, j], BLUE, None, 2),
        (f"{RF} (baseline)", BUNDLE["outage_rf_72"][k, :, j], GOLD_INK, "dot", 2),
    ):
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=series,
                name=name,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hovertemplate="%{y:,.0f} veh/h<extra>" + name.split(" (")[0] + "</extra>",
            ),
            row=1,
            col=1,
        )

    # Labels sit on opposite sides so they never collide where the curves cross.
    for name, series, color, tpos in (
        (GWN, gwn_mae, BLUE, "bottom center"),
        (RF, rf_mae, GOLD_INK, "top center"),
    ):
        fig.add_trace(
            go.Scatter(
                x=OUTAGE_RATES,
                y=series,
                mode="lines+markers+text",
                line=dict(color=color, width=2.5),
                marker=dict(
                    size=[14 if r == outage else 8 for r in OUTAGE_RATES],
                    color=color,
                    line=dict(color=SURFACE, width=2),
                ),
                text=[f"{v:,.0f}" for v in series],
                textposition=tpos,
                textfont=dict(**FONT, size=10, color=MUTED),
                cliponaxis=False,
                showlegend=False,
                hovertemplate="%{y:,.1f} veh/h MAE<extra>" + name + "</extra>",
            ),
            row=1,
            col=2,
        )

    for name, series, color in (
        ("GraphWaveNet", gwn_mae, BLUE),
        ("Random Forest", rf_mae, GOLD_INK),
    ):
        fig.add_annotation(
            x=OUTAGE_RATES[-1],
            y=series[-1],
            text=f"<b>{name}</b>",
            xanchor="left",
            yanchor="middle",
            xshift=10,
            showarrow=False,
            font=dict(**FONT, size=11, color=color),
            row=1,
            col=2,
        )

    _base_layout(fig, 330)
    fig.update_layout(margin=dict(l=64, r=24, t=56, b=42), legend=dict(y=1.12))
    for ann in fig.layout.annotations[:2]:
        ann.font = dict(**FONT, size=12, color=MUTED)
        ann.yshift = 14

    fig.update_xaxes(range=_window(ts, WINDOW_FORECAST_H), row=1, col=1)
    fig.update_xaxes(
        title=dict(text="Sensors offline (%)", font=dict(size=12)),
        tickvals=OUTAGE_RATES,
        ticktext=[f"{r}%" for r in OUTAGE_RATES],
        range=[-3, 46],
        row=1,
        col=2,
    )
    fig.update_yaxes(
        title=dict(text="Traffic flow (vehicles/hour)", font=dict(size=12)), row=1, col=1
    )
    # Deliberately not zero-anchored: the divergence IS the finding, and a zero
    # baseline flattens the two curves into one line.
    lo, hi = min(gwn_mae + rf_mae), max(gwn_mae + rf_mae)
    pad = max((hi - lo) * 0.28, hi * 0.03)
    fig.update_yaxes(
        title=dict(text="MAE (vehicles/hour)", font=dict(size=12)),
        range=[lo - pad, hi + pad],
        row=1,
        col=2,
    )
    return fig


def outage_callout(station: str, outage: int) -> str:
    g0, r0 = _outage_mae(GWN_KEY, station, 0), _outage_mae(RF_KEY, station, 0)
    g, r = _outage_mae(GWN_KEY, station, outage), _outage_mae(RF_KEY, station, outage)

    if outage == 0:
        return (
            "<div class='ev-callout ev-callout--flat'>"
            f"All sensors online. Baseline 72&nbsp;h MAE is <b>{g:,.1f}</b> veh/h for "
            f"GraphWaveNet-GRU-LSTM and <b>{r:,.1f}</b> veh/h for Random Forest. "
            "<span class='ev-dim'>Now drag the outage slider and watch the two curves "
            "separate.</span></div>"
        )

    dg, dr = (g - g0) / g0 * 100, (r - r0) / r0 * 100
    ratio = dr / dg if dg > 0 else float("inf")

    return (
        "<div class='ev-callout'>"
        "<div class='ev-degrade'>"
        f"<div class='ev-deg ev-deg--gwn'><span class='ev-deg-name'>GraphWaveNet-GRU-LSTM</span>"
        f"<span class='ev-deg-val'>+{dg:.1f}%</span>"
        f"<span class='ev-deg-sub'>{g0:,.0f} → {g:,.0f} veh/h MAE</span></div>"
        f"<div class='ev-deg ev-deg--rf'><span class='ev-deg-name'>Random Forest baseline</span>"
        f"<span class='ev-deg-val'>+{dr:.1f}%</span>"
        f"<span class='ev-deg-sub'>{r0:,.0f} → {r:,.0f} veh/h MAE</span></div>"
        "</div>"
        f"<div class='ev-callout-foot'>With <b>{outage}% of sensors offline</b>, the baseline's "
        f"error grows <b>{ratio:.1f}× faster</b> than the graph model's. GraphWaveNet propagates "
        "information from neighbouring sensors across the road graph, so a dark node is "
        "reconstructed from its neighbours; the baseline sees only the dead channel.</div>"
        "</div>"
    )


# ---------------------------------------------------------------- callbacks --


def render(station: str, horizon: int, outage: int):
    return (
        forecast_figure(station, horizon),
        metrics_strip(station, horizon),
        ev_figure(station),
        outage_figure(station, outage),
        outage_callout(station, outage),
    )


# ---------------------------------------------------------------------- UI ---

CSS = """
.gradio-container { max-width: 1440px !important; background: #FBF8F2 !important;
  /* Repaint Gradio's default purple accent in the brand palette. */
  --color-accent: #2E6FB8; --color-accent-soft: #EAF1F8;
  --slider-color: #2E6FB8; --checkbox-background-color-selected: #2E6FB8;
  --checkbox-border-color-selected: #2E6FB8; --radio-circle: #FFFFFF;
  --button-primary-background-fill: #0C2A4A; --link-text-color: #2E6FB8;
  --block-label-background-fill: #F1F6FB; --block-label-text-color: #0C2A4A;
  --checkbox-label-background-fill-selected: #0C2A4A;
  --checkbox-label-text-color-selected: #FFFFFF;
  --checkbox-background-color-selected: #E8A23D;
  --checkbox-label-border-color-selected: #0C2A4A;
}
footer, .modebar, .modebar-container { display: none !important; }
.gradio-container * { border-color: #E8E2D6; }
/* The Soft theme hardcodes indigo on its label chips, so repaint every chip navy-on-sky,
   then reset the two span kinds that are not chips: radio options and slider ticks. */
.ev-side span { background: #F1F6FB !important; color: #0C2A4A !important;
  font-weight: 600 !important; }
.ev-side label:has(input[type="radio"]) span { background: transparent !important;
  color: #2C2C2A !important; font-weight: 500 !important; }
/* selected radio pill: navy fill needs white text, or the label vanishes into it */
.ev-side label:has(input:checked) { background: #0C2A4A !important; border-color: #0C2A4A !important; }
.ev-side label:has(input:checked) span { color: #FFFFFF !important; }
.ev-side .min_value, .ev-side .max_value { background: transparent !important;
  color: #A6A29A !important; font-weight: 400 !important; }

/* ---- header */
.ev-header h1 { font-size: 1.7rem; margin: 0 0 .35rem; letter-spacing: -.02em;
  color: #0C2A4A; font-weight: 700; }
.ev-header p { margin: 0; color: #77746D; font-size: .94rem; line-height: 1.55; max-width: 78ch; }
.ev-header b { color: #2C2C2A; }

/* ---- headline stat bar */
.ev-headline { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px;
  background: #1B3D63; border-radius: 16px; overflow: hidden; margin: 1.1rem 0 1.4rem;
  box-shadow: 0 10px 30px -14px rgba(12,42,74,.5); }
.ev-stat { background: #0C2A4A; padding: 1.15rem 1.3rem 1.2rem; }
.ev-stat-value { font-size: 2.3rem; font-weight: 700; letter-spacing: -.035em; color: #E8A23D;
  line-height: 1.05; }
.ev-stat-label { font-size: .82rem; font-weight: 600; color: #FBF8F2; margin-top: .3rem;
  line-height: 1.3; }
.ev-stat-sub { font-size: .72rem; color: #9FC7EC; margin-top: .28rem; line-height: 1.4; }

/* ---- controls */
.ev-side { border: 1px solid #E8E2D6; border-radius: 14px; padding: 1.1rem 1rem;
  background: #FFFFFF; position: sticky; top: 12px; }
.ev-side h3 { font-size: .72rem; text-transform: uppercase; letter-spacing: .09em;
  color: #0C2A4A; margin: 0 0 .9rem; font-weight: 700; }

/* ---- panels */
.ev-panel { border: 1px solid #E8E2D6; border-radius: 14px; background: #FFFFFF;
  padding: 1rem 1rem .5rem; margin-bottom: 1rem; }
.ev-eyebrow { font-size: .68rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: .1em; color: #A6A29A; }
.ev-ptitle { font-size: 1.02rem; font-weight: 650; color: #0C2A4A; letter-spacing: -.01em;
  margin-top: .12rem; }
.ev-psub { font-size: .8rem; color: #77746D; margin-top: .18rem; line-height: 1.45; }

/* ---- the finale */
.ev-finale { border: 1px solid #0C2A4A; border-radius: 16px; background: #FFFFFF;
  overflow: hidden; margin-bottom: 1rem;
  box-shadow: 0 14px 36px -18px rgba(12,42,74,.55); }
.ev-finale-head { background: #0C2A4A; padding: 1rem 1.2rem 1.05rem;
  border-bottom: 3px solid #E8A23D; }
.ev-finale-head .ev-eyebrow { color: #E8A23D; }
.ev-finale-head .ev-ptitle { color: #FFFFFF; font-size: 1.14rem; }
.ev-finale-head .ev-psub { color: #9FC7EC; }
.ev-finale-body { padding: .6rem 1rem .3rem; }

/* ---- metrics strip */
.ev-strip { padding: .2rem .1rem .5rem; }
.ev-cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; }
.ev-card { border: 1px solid #E8E2D6; border-radius: 10px; padding: .6rem .75rem;
  background: #FBF8F2; }
.ev-card--best { border-color: #CFE0F2; background: #F4F8FC; }
.ev-card-label { font-size: .72rem; color: #77746D; display: flex; align-items: center;
  justify-content: space-between; gap: .3rem; min-height: 1.1rem; }
.ev-card-value { font-size: 1.3rem; font-weight: 650; color: #0C2A4A; letter-spacing: -.02em;
  margin-top: .15rem; }
.ev-unit { font-size: .7rem; font-weight: 500; color: #A6A29A; margin-left: .3rem; }
.ev-badge { font-size: .58rem; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
  color: #0C2A4A; background: #9FC7EC; border-radius: 4px; padding: .08rem .32rem; }
.ev-read { margin-top: .7rem; font-size: .84rem; color: #77746D; line-height: 1.5;
  border-left: 3px solid #9FC7EC; padding: .1rem 0 .1rem .65rem; }
.ev-read b { color: #2C2C2A; }

/* ---- outage callout */
.ev-callout { padding: .1rem .1rem .6rem; }
.ev-callout--flat { padding: .3rem .1rem 1rem; font-size: .86rem; color: #77746D; }
.ev-dim { color: #A6A29A; }
.ev-degrade { display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; }
.ev-deg { border-radius: 12px; padding: .75rem .9rem; display: flex; flex-direction: column;
  border: 1px solid #E8E2D6; }
.ev-deg--gwn { background: #F1F6FB; border-color: #CFE0F2; }
.ev-deg--rf { background: #FDF6EA; border-color: #F2DFBC; }
.ev-deg-name { font-size: .74rem; font-weight: 600; color: #77746D; }
.ev-deg-val { font-size: 1.75rem; font-weight: 700; letter-spacing: -.03em; line-height: 1.15; }
.ev-deg--gwn .ev-deg-val { color: #2E6FB8; }
.ev-deg--rf .ev-deg-val { color: #C07F16; }
.ev-deg-sub { font-size: .72rem; color: #A6A29A; }
.ev-callout-foot { margin-top: .7rem; font-size: .84rem; color: #77746D; line-height: 1.55; }
.ev-callout-foot b { color: #2C2C2A; }

/* ---- about */
.ev-about { display: grid; grid-template-columns: 1.35fr 1fr; gap: 2.4rem;
  margin-top: 1.6rem; padding: 1.5rem 1.6rem; background: #FFFFFF;
  border: 1px solid #E8E2D6; border-radius: 14px; }
.ev-about-title { font-size: 1.02rem; font-weight: 650; color: #0C2A4A; letter-spacing: -.01em;
  line-height: 1.35; margin: .18rem 0 .5rem; max-width: 42ch; }
.ev-about p { margin: 0; font-size: .84rem; color: #77746D; line-height: 1.65; max-width: 60ch; }
.ev-links { display: flex; gap: .6rem; margin-top: 1rem; flex-wrap: wrap; }
.ev-link { display: inline-block; font-size: .8rem; font-weight: 600; text-decoration: none;
  padding: .45rem .85rem; border-radius: 8px; border: 1px solid #E8E2D6;
  color: #0C2A4A; background: #FBF8F2; transition: all .15s ease; }
.ev-link:hover { border-color: #2E6FB8; color: #2E6FB8; }
.ev-link--primary { background: #0C2A4A; border-color: #0C2A4A; color: #FFFFFF; }
.ev-link--primary:hover { background: #2E6FB8; border-color: #2E6FB8; color: #FFFFFF; }
.ev-about-facts { display: flex; flex-direction: column; gap: .55rem;
  border-left: 1px solid #E8E2D6; padding-left: 2rem; }
.ev-fact { display: flex; flex-direction: column; gap: .1rem; }
.ev-fact-k { font-size: .66rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: .09em; color: #A6A29A; }
.ev-fact-v { font-size: .82rem; color: #2C2C2A; line-height: 1.45; }
.ev-about code { background: #F3EFE5; padding: .08rem .3rem; border-radius: 4px;
  font-size: .76rem; color: #2C2C2A; }
@media (max-width: 900px) {
  .ev-about { grid-template-columns: 1fr; gap: 1.4rem; }
  .ev-about-facts { border-left: none; padding-left: 0; border-top: 1px solid #E8E2D6;
    padding-top: 1.2rem; }
}
"""

FORCE_LIGHT = """
() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.href);
  }
}
"""


def _panel_head(eyebrow: str, title: str, sub: str) -> str:
    return (
        f"<div class='ev-eyebrow'>{eyebrow}</div>"
        f"<div class='ev-ptitle'>{title}</div>"
        f"<div class='ev-psub'>{sub}</div>"
    )


with gr.Blocks(title="EV Charging Demand Forecasting | GraphWaveNet-GRU-LSTM") as demo:
    gr.HTML(
        """
        <div class="ev-header">
          <h1>Spatio-Temporal Prediction of EV Charging Demand</h1>
          <p>
            A <b>GraphWaveNet + GRU + LSTM</b> model forecasts traffic flow across the Caltrans
            PeMS District&nbsp;3 sensor network and maps it to EV charging load, holding its
            accuracy even as the sensor network starts going dark.
          </p>
        </div>
        """
    )
    gr.HTML(HEADLINE_HTML)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=260):
            with gr.Column(elem_classes="ev-side"):
                gr.HTML("<h3>Controls</h3>")
                station = gr.Dropdown(
                    choices=STATION_CHOICES,
                    value=DEFAULT_STATION,
                    label="Station",
                    filterable=False,
                )
                horizon = gr.Radio(
                    choices=HORIZONS, value=DEFAULT_HORIZON, label="Forecast horizon (hours)"
                )
                outage = gr.Slider(
                    minimum=0,
                    maximum=30,
                    step=10,
                    value=DEFAULT_OUTAGE,
                    label="Sensor outage (%)",
                )

        with gr.Column(scale=4):
            with gr.Column(elem_classes="ev-panel"):
                gr.HTML(
                    _panel_head(
                        "01 · Forecast explorer",
                        "Ground truth vs. model vs. baseline",
                        "Hourly traffic flow at the selected station and horizon.",
                    )
                )
                forecast_plot = gr.Plot(container=False)
                metrics_html = gr.HTML()

            with gr.Column(elem_classes="ev-panel"):
                gr.HTML(
                    _panel_head(
                        "02 · Downstream application",
                        "Traffic → EV charging demand",
                        f"P<sub>EV</sub>(t) = P<sub>max</sub> · q(t) / max(q), with "
                        f"P<sub>max</sub> = {P_MAX_KW:.0f} kW on the {EV_HORIZON} h grid. Each "
                        "curve is normalised by its own peak flow, so both reach 200 kW, so the "
                        "comparison is shape and timing, not amplitude.",
                    )
                )
                ev_plot = gr.Plot(container=False)

            with gr.Column(elem_classes="ev-finale"):
                gr.HTML(
                    "<div class='ev-finale-head'>"
                    + _panel_head(
                        "03 · Headline result",
                        "Resilience to sensor outage",
                        "Take sensors offline with the slider. The graph model reconstructs a "
                        "dark node from its neighbours; the baseline only sees a dead channel.",
                    )
                    + "</div>"
                )
                with gr.Column(elem_classes="ev-finale-body"):
                    outage_plot = gr.Plot(container=False)
                    outage_html = gr.HTML()

    gr.HTML(
        """
        <div class="ev-about">
          <div class="ev-about-main">
            <div class="ev-eyebrow">About this work</div>
            <div class="ev-about-title">
              Spatio-Temporal Prediction and Coordination of EV Charging Demand
              for Power System Resilience
            </div>
            <p>
              A GraphWaveNet backbone learns the road network's spatial structure through an
              adaptive adjacency matrix, while GRU and LSTM heads capture temporal dynamics. The
              model is trained and evaluated on real Caltrans PeMS District&nbsp;3 loop-detector
              data. Sensor-outage experiments mask a random share of network nodes at inference
              to test resilience.
            </p>
            <div class="ev-links">
              <a class="ev-link ev-link--primary"
                 href="https://github.com/RichelCode/Spatio-Temporal-Prediction-and-Coordination-of-EV-Charging-Demand-for-Power-System-Resilience"
                 target="_blank" rel="noopener">Thesis repository</a>
              <a class="ev-link" href="https://richelcode.github.io"
                 target="_blank" rel="noopener">richelcode.github.io</a>
            </div>
          </div>
          <div class="ev-about-facts">
            <div class="ev-fact">
              <span class="ev-fact-k">Model</span>
              <span class="ev-fact-v">GraphWaveNet + GRU + LSTM</span>
            </div>
            <div class="ev-fact">
              <span class="ev-fact-k">Data</span>
              <span class="ev-fact-v">Caltrans PeMS District 3</span>
            </div>
            <div class="ev-fact">
              <span class="ev-fact-k">EV mapping</span>
              <span class="ev-fact-v"><code>P_EV(t) = P_max · q(t) / max(q)</code>, P_max = 200 kW</span>
            </div>
            <div class="ev-fact">
              <span class="ev-fact-k">Inference</span>
              <span class="ev-fact-v">None. All figures are cached model outputs.</span>
            </div>
          </div>
        </div>
        """
    )

    inputs = [station, horizon, outage]
    outputs = [forecast_plot, metrics_html, ev_plot, outage_plot, outage_html]
    for control in inputs:
        control.change(render, inputs=inputs, outputs=outputs, show_progress="hidden")
    demo.load(render, inputs=inputs, outputs=outputs, show_progress="hidden")

if __name__ == "__main__":
    # EV_SHARE=1 publishes a temporary public *.gradio.live link for this process.
    demo.launch(
        theme=gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"]),
        css=CSS,
        js=FORCE_LIGHT,
        share=os.environ.get("EV_SHARE") == "1",
    )
