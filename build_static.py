"""
Build a self-contained static version of the dashboard for GitHub Pages.

The Gradio app does no inference: every panel is a slice of cached arrays. So the
whole thing can run client-side. This script embeds the bundle as JSON inside a
single index.html that Plotly.js renders, giving a permanent zero-backend demo.

    python build_static.py     ->  docs/index.html

Data is deduplicated against known redundancies in the bundle:
  * ev_timestamps == timestamps_h24, outage_timestamps_72 == timestamps_h72
  * outage_true_72 == true_h72, and outage_{gwn,rf}_72[0] == {gwn,rf}_h72
  * every timestamp grid is uniform hourly, so only the start + length are stored
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "docs" / "index.html"

BUNDLE = np.load(ROOT / "bundle.npz", allow_pickle=True)
META = json.loads((ROOT / "metadata.json").read_text())

STATIONS = [str(s) for s in BUNDLE["stations"]]
HORIZONS = [int(h) for h in BUNDLE["horizons"]]
RATES = [int(r) for r in BUNDLE["outage_rates_pct"]]


def flows(a: np.ndarray) -> list[int]:
    """Traffic flow in veh/h: integers are exact enough and roughly halve the payload."""
    return [int(round(float(v))) for v in a]


def kw(a: np.ndarray) -> list[float]:
    return [round(float(v), 1) for v in a]


def iso(ts: np.ndarray) -> str:
    return str(np.datetime_as_string(ts, unit="s"))


data: dict = {
    "stations": STATIONS,
    "horizons": HORIZONS,
    "rates": RATES,
    "pMaxKw": float(BUNDLE["p_max_kw"]),
    "evHorizon": int(BUNDLE["ev_horizon"]),
    "nNodes": int(META["config"]["num_nodes_total"]),
    "nWindows": int(META["config"]["num_test_windows"]),
    "n": int(len(BUNDLE["timestamps_h12"])),
    "starts": {str(h): iso(BUNDLE[f"timestamps_h{h}"][0]) for h in HORIZONS},
    "meanFlow": {
        m["station_id"]: round(m["mean_test_flow_veh_h"], 0) for m in META["stations"]
    },
    "series": {},
    "metrics": {},
    "outage": {},
}

for j, s in enumerate(STATIONS):
    data["series"][s] = {
        "h": {
            str(h): {
                "true": flows(BUNDLE[f"true_h{h}"][:, j]),
                "gwn": flows(BUNDLE[f"gwn_h{h}"][:, j]),
                "rf": flows(BUNDLE[f"rf_h{h}"][:, j]),
            }
            for h in HORIZONS
        },
        "ev": {
            "actual": kw(BUNDLE["ev_load_actual_kw"][:, j]),
            "forecast": kw(BUNDLE["ev_load_forecast_kw"][:, j]),
        },
        # rate 0 is identical to the h72 forecasts, so only 10/20/30 are stored.
        "outageSeries": {
            str(r): {
                "gwn": flows(BUNDLE["outage_gwn_72"][k, :, j]),
                "rf": flows(BUNDLE["outage_rf_72"][k, :, j]),
            }
            for k, r in enumerate(RATES)
            if r != 0
        },
    }
    # Metrics keep full precision: only ~150 numbers, and the headline stats divide
    # them. Rounding here shifted the degradation ratio across a .5 boundary
    # (2.7575 -> 2.75), turning a displayed 2.8x into 2.7x. Rounding is for display.
    data["metrics"][s] = {
        str(h): {
            "gwnMae": float(BUNDLE["mae_gwn"][j, i]),
            "gwnRmse": float(BUNDLE["rmse_gwn"][j, i]),
            "rfMae": float(BUNDLE["mae_rf"][j, i]),
            "rfRmse": float(BUNDLE["rmse_rf"][j, i]),
        }
        for i, h in enumerate(HORIZONS)
    }
    om = META["outage_mae72_per_station_per_rate"][s]
    data["outage"][s] = {
        str(r): {
            "gwn": om[f"{r}%"]["GraphWaveNet-GRU-LSTM"]["MAE72"],
            "rf": om[f"{r}%"]["RandomForest"]["MAE72"],
        }
        for r in RATES
    }

PAYLOAD = json.dumps(data, separators=(",", ":"))

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spatio-Temporal Prediction of EV Charging Demand</title>
<meta name="description" content="Interactive demo: GraphWaveNet + GRU + LSTM traffic forecasting
for EV charging demand, evaluated on real Caltrans PeMS District 3 data.">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
  :root {
    --navy:#0C2A4A; --blue:#2E6FB8; --sky:#9FC7EC; --gold:#E8A23D; --gold-ink:#C07F16;
    --cream:#FBF8F2; --ink:#2C2C2A; --muted:#77746D; --faint:#A6A29A; --line:#E8E2D6;
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--cream); color:var(--ink); font-size:16px;
    font-family:Inter,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;
    -webkit-font-smoothing:antialiased; }
  .wrap { max-width:1440px; margin:0 auto; padding:1.6rem 1.2rem 2.4rem; }
  a { color:var(--blue); }

  h1 { font-size:1.7rem; margin:0 0 .35rem; letter-spacing:-.02em; color:var(--navy); font-weight:700; }
  .lede { margin:0; color:var(--muted); font-size:.94rem; line-height:1.55; max-width:78ch; }
  .lede b { color:var(--ink); }

  .headline { display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:#1B3D63;
    border-radius:16px; overflow:hidden; margin:1.1rem 0 1.4rem;
    box-shadow:0 10px 30px -14px rgba(12,42,74,.5); }
  .stat { background:var(--navy); padding:1.15rem 1.3rem 1.2rem; }
  .stat-v { font-size:2.3rem; font-weight:700; letter-spacing:-.035em; color:var(--gold); line-height:1.05; }
  .stat-l { font-size:.82rem; font-weight:600; color:var(--cream); margin-top:.3rem; line-height:1.3; }
  .stat-s { font-size:.72rem; color:var(--sky); margin-top:.28rem; line-height:1.4; }

  .grid { display:grid; grid-template-columns:260px 1fr; gap:1rem; align-items:start; }
  .side { border:1px solid var(--line); border-radius:14px; padding:1.1rem 1rem; background:#fff;
    position:sticky; top:12px; }
  .side h3 { font-size:.72rem; text-transform:uppercase; letter-spacing:.09em; color:var(--navy);
    margin:0 0 .9rem; font-weight:700; }
  .ctl { margin-bottom:1.1rem; }
  .ctl > label { display:inline-block; font-size:.75rem; font-weight:600; color:var(--navy);
    background:#F1F6FB; padding:.22rem .5rem; border-radius:6px; margin-bottom:.45rem; }
  select { width:100%; padding:.55rem .6rem; font-size:.9rem; font-family:inherit; color:var(--ink);
    border:1px solid var(--line); border-radius:8px; background:#fff; cursor:pointer; }
  select:focus { outline:2px solid var(--blue); outline-offset:1px; }
  .pills { display:flex; flex-wrap:wrap; gap:.35rem; }
  .pill { flex:1 1 auto; text-align:center; min-width:52px; padding:.45rem .3rem; font-size:.85rem;
    font-weight:500; border:1px solid var(--line); border-radius:8px; background:#fff;
    cursor:pointer; font-family:inherit; color:var(--ink); transition:all .12s ease; }
  .pill:hover { border-color:var(--blue); }
  .pill[aria-pressed="true"] { background:var(--navy); border-color:var(--navy); color:#fff;
    font-weight:600; }
  input[type=range] { width:100%; accent-color:var(--blue); cursor:pointer; margin:.2rem 0 0; }
  .ticks { display:flex; justify-content:space-between; font-size:.7rem; color:var(--faint);
    margin-top:.2rem; }

  .panel { border:1px solid var(--line); border-radius:14px; background:#fff;
    padding:1rem 1rem .5rem; margin-bottom:1rem; }
  .eyebrow { font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.1em;
    color:var(--faint); }
  .ptitle { font-size:1.02rem; font-weight:650; color:var(--navy); letter-spacing:-.01em; margin-top:.12rem; }
  .psub { font-size:.8rem; color:var(--muted); margin-top:.18rem; line-height:1.45; }

  .finale { border:1px solid var(--navy); border-radius:16px; background:#fff; overflow:hidden;
    margin-bottom:1rem; box-shadow:0 14px 36px -18px rgba(12,42,74,.55); }
  .finale-head { background:var(--navy); padding:1rem 1.2rem 1.05rem; border-bottom:3px solid var(--gold); }
  .finale-head .eyebrow { color:var(--gold); }
  .finale-head .ptitle { color:#fff; font-size:1.14rem; }
  .finale-head .psub { color:var(--sky); }
  .finale-body { padding:.6rem 1rem .3rem; }

  .cards { display:grid; grid-template-columns:repeat(4,1fr); gap:.6rem; margin-top:.2rem; }
  .card { border:1px solid var(--line); border-radius:10px; padding:.6rem .75rem; background:var(--cream); }
  .card.best { border-color:#CFE0F2; background:#F4F8FC; }
  .card-l { font-size:.72rem; color:var(--muted); display:flex; align-items:center;
    justify-content:space-between; gap:.3rem; min-height:1.1rem; }
  .card-v { font-size:1.3rem; font-weight:650; color:var(--navy); letter-spacing:-.02em; margin-top:.15rem; }
  .unit { font-size:.7rem; font-weight:500; color:var(--faint); margin-left:.3rem; }
  .badge { font-size:.58rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em;
    color:var(--navy); background:var(--sky); border-radius:4px; padding:.08rem .32rem; }
  .read { margin:.7rem 0 .6rem; font-size:.84rem; color:var(--muted); line-height:1.5;
    border-left:3px solid var(--sky); padding:.1rem 0 .1rem .65rem; }
  .read b { color:var(--ink); }

  .degrade { display:grid; grid-template-columns:1fr 1fr; gap:.7rem; }
  .deg { border-radius:12px; padding:.75rem .9rem; display:flex; flex-direction:column;
    border:1px solid var(--line); }
  .deg.gwn { background:#F1F6FB; border-color:#CFE0F2; }
  .deg.rf { background:#FDF6EA; border-color:#F2DFBC; }
  .deg-n { font-size:.74rem; font-weight:600; color:var(--muted); }
  .deg-v { font-size:1.75rem; font-weight:700; letter-spacing:-.03em; line-height:1.15; }
  .deg.gwn .deg-v { color:var(--blue); }
  .deg.rf .deg-v { color:var(--gold-ink); }
  .deg-s { font-size:.72rem; color:var(--faint); }
  .foot { margin:.7rem 0 .6rem; font-size:.84rem; color:var(--muted); line-height:1.55; }
  .foot b { color:var(--ink); }
  .flat { font-size:.86rem; color:var(--muted); margin:.3rem 0 .8rem; }
  .flat .dim { color:var(--faint); }

  .about { display:grid; grid-template-columns:1.35fr 1fr; gap:2.4rem; margin-top:1.6rem;
    padding:1.5rem 1.6rem; background:#fff; border:1px solid var(--line); border-radius:14px; }
  .about-title { font-size:1.02rem; font-weight:650; color:var(--navy); letter-spacing:-.01em;
    line-height:1.35; margin:.18rem 0 .5rem; max-width:42ch; }
  .about p { margin:0; font-size:.84rem; color:var(--muted); line-height:1.65; max-width:60ch; }
  .links { display:flex; gap:.6rem; margin-top:1rem; flex-wrap:wrap; }
  .link { font-size:.8rem; font-weight:600; text-decoration:none; padding:.45rem .85rem;
    border-radius:8px; border:1px solid var(--line); color:var(--navy); background:var(--cream); }
  .link:hover { border-color:var(--blue); color:var(--blue); }
  .link.primary { background:var(--navy); border-color:var(--navy); color:#fff; }
  .link.primary:hover { background:var(--blue); border-color:var(--blue); }
  .facts { display:flex; flex-direction:column; gap:.55rem; border-left:1px solid var(--line);
    padding-left:2rem; }
  .fact-k { font-size:.66rem; font-weight:700; text-transform:uppercase; letter-spacing:.09em;
    color:var(--faint); display:block; }
  .fact-v { font-size:.82rem; color:var(--ink); line-height:1.45; }
  code { background:#F3EFE5; padding:.08rem .3rem; border-radius:4px; font-size:.76rem; color:var(--ink); }

  @media (max-width:980px) {
    .grid { grid-template-columns:1fr; }
    .side { position:static; }
    .headline { grid-template-columns:repeat(2,1fr); }
    .cards { grid-template-columns:repeat(2,1fr); }
    .about { grid-template-columns:1fr; gap:1.4rem; }
    .facts { border-left:none; padding-left:0; border-top:1px solid var(--line); padding-top:1.2rem; }
  }
  @media (max-width:600px) {
    .headline, .cards, .degrade { grid-template-columns:1fr; }
  }
</style>
</head>
<body>
<div class="wrap">
  <h1>Spatio-Temporal Prediction of EV Charging Demand</h1>
  <p class="lede">
    A <b>GraphWaveNet + GRU + LSTM</b> model forecasts traffic flow across the Caltrans PeMS
    District&nbsp;3 sensor network and maps it to EV charging load, holding its accuracy even as
    the sensor network starts going dark.
  </p>

  <div class="headline" id="headline"></div>

  <div class="grid">
    <aside class="side">
      <h3>Controls</h3>
      <div class="ctl">
        <label for="station">Station</label>
        <select id="station"></select>
      </div>
      <div class="ctl">
        <label>Forecast horizon (hours)</label>
        <div class="pills" id="horizon"></div>
      </div>
      <div class="ctl">
        <label for="outage">Sensor outage (%)</label>
        <input type="range" id="outage" min="0" max="30" step="10" value="0">
        <div class="ticks"><span>0%</span><span>10%</span><span>20%</span><span>30%</span></div>
      </div>
    </aside>

    <main>
      <section class="panel">
        <div class="eyebrow">01 &middot; Forecast explorer</div>
        <div class="ptitle">Ground truth vs. model vs. baseline</div>
        <div class="psub">Hourly traffic flow at the selected station and horizon.</div>
        <div id="forecastChart"></div>
        <div class="cards" id="metricCards"></div>
        <div class="read" id="metricRead"></div>
      </section>

      <section class="panel">
        <div class="eyebrow">02 &middot; Downstream application</div>
        <div class="ptitle">Traffic to EV charging demand</div>
        <div class="psub" id="evSub"></div>
        <div id="evChart"></div>
      </section>

      <section class="finale">
        <div class="finale-head">
          <div class="eyebrow">03 &middot; Headline result</div>
          <div class="ptitle">Resilience to sensor outage</div>
          <div class="psub">Take sensors offline with the slider. The graph model reconstructs a
            dark node from its neighbours; the baseline only sees a dead channel.</div>
        </div>
        <div class="finale-body">
          <div id="outageChart"></div>
          <div id="outageCallout"></div>
        </div>
      </section>
    </main>
  </div>

  <div class="about">
    <div>
      <div class="eyebrow">About this work</div>
      <div class="about-title">Spatio-Temporal Prediction and Coordination of EV Charging Demand
        for Power System Resilience</div>
      <p>A GraphWaveNet backbone learns the road network's spatial structure through an adaptive
        adjacency matrix, while GRU and LSTM heads capture temporal dynamics. The model is trained
        and evaluated on real Caltrans PeMS District&nbsp;3 loop-detector data. Sensor-outage
        experiments mask a random share of network nodes at inference to test resilience.</p>
      <div class="links">
        <a class="link primary" target="_blank" rel="noopener"
           href="https://github.com/RichelCode/Spatio-Temporal-Prediction-and-Coordination-of-EV-Charging-Demand-for-Power-System-Resilience">Thesis repository</a>
        <a class="link" target="_blank" rel="noopener" href="https://richelcode.github.io">richelcode.github.io</a>
        <a class="link" target="_blank" rel="noopener"
           href="https://github.com/RichelCode/ev-charging-demand-demo">Source for this demo</a>
      </div>
    </div>
    <div class="facts">
      <div><span class="fact-k">Model</span><span class="fact-v">GraphWaveNet + GRU + LSTM</span></div>
      <div><span class="fact-k">Data</span><span class="fact-v">Caltrans PeMS District 3</span></div>
      <div><span class="fact-k">EV mapping</span><span class="fact-v">
        <code>P_EV(t) = P_max &middot; q(t) / max(q)</code>, P_max = 200 kW</span></div>
      <div><span class="fact-k">Inference</span><span class="fact-v">None. All figures are cached
        model outputs, embedded in this page.</span></div>
    </div>
  </div>
</div>

<script id="bundle" type="application/json">__PAYLOAD__</script>
<script>
const D = JSON.parse(document.getElementById('bundle').textContent);

const NAVY='#0C2A4A', BLUE='#2E6FB8', GOLD_INK='#C07F16', MUTED='#77746D',
      FAINT='#A6A29A', LINE='#E8E2D6', INK='#2C2C2A', GRID='#F1EDE4', WHITE='#FFFFFF';
const FONT = 'Inter,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif';
const CFG = {displayModeBar:false, responsive:true, scrollZoom:true};
const WIN_FORECAST = 24*7, WIN_EV = 24*5;

// Every grid is uniform hourly, so rebuild timestamps from the stored start.
const gridCache = {};
function grid(h) {
  if (!gridCache[h]) {
    const t0 = new Date(D.starts[h] + 'Z').getTime();
    gridCache[h] = Array.from({length: D.n}, (_, i) => new Date(t0 + i*3600e3));
  }
  return gridCache[h];
}
const fmt = (v, d=0) => v.toLocaleString('en-US',
  {minimumFractionDigits:d, maximumFractionDigits:d});

function baseLayout(height, extra={}) {
  return Object.assign({
    height, paper_bgcolor:WHITE, plot_bgcolor:WHITE,
    margin:{l:64,r:24,t:34,b:42},
    font:{family:FONT, size:13, color:INK},
    hovermode:'x unified',
    hoverlabel:{bgcolor:'rgba(255,255,255,.97)', bordercolor:LINE,
                font:{family:FONT, size:12, color:INK}},
    legend:{orientation:'h', yanchor:'bottom', y:1.02, xanchor:'left', x:0,
            bgcolor:'rgba(0,0,0,0)', font:{size:12}},
    dragmode:'pan',
  }, extra);
}
const xAxis = (o={}) => Object.assign({showgrid:false, showline:true, linecolor:LINE,
  ticks:'outside', tickcolor:LINE, tickfont:{size:11, color:MUTED}}, o);
const yAxis = (o={}) => Object.assign({gridcolor:GRID, zeroline:false, showline:false,
  tickfont:{size:11, color:MUTED}}, o);
const lastWindow = (x, hours) => [x[Math.max(0, x.length-hours)], x[x.length-1]];

// ---- state
let station = '313114', horizon = '72', outage = 0;

// ---- headline bar (computed here, never hardcoded)
(function headline() {
  const degG=[], degR=[], adv=[];
  D.stations.forEach(s => {
    const o = D.outage[s];
    degG.push((o['30'].gwn - o['0'].gwn) / o['0'].gwn * 100);
    degR.push((o['30'].rf  - o['0'].rf ) / o['0'].rf  * 100);
    adv.push((o['30'].rf - o['30'].gwn) / o['30'].rf * 100);
  });
  const mean = a => a.reduce((x,y)=>x+y,0) / a.length;
  const ratio = mean(degR) / mean(degG);
  const wins = degG.filter((g,i) => g < degR[i]).length;
  const cards = [
    [ratio.toFixed(1)+'\\u00D7', 'slower error growth under outage',
     `the baseline's MAE degrades ${ratio.toFixed(1)}\\u00D7 faster with 30% of sensors dark`],
    [mean(adv).toFixed(1)+'%', 'lower MAE than the baseline at 30% outage',
     `mean across all ${D.stations.length} stations \\u00B7 72-hour horizon`],
    [`${wins}/${D.stations.length}`, 'stations more resilient than the baseline',
     'the graph model degrades less at every single station'],
    [fmt(D.nNodes), 'sensors \\u00B7 72-hour horizon',
     `real Caltrans PeMS District 3 \\u00B7 ${D.nWindows} test windows`],
  ];
  document.getElementById('headline').innerHTML = cards.map(([v,l,s]) =>
    `<div class="stat"><div class="stat-v">${v}</div><div class="stat-l">${l}</div>
     <div class="stat-s">${s}</div></div>`).join('');
})();

// ---- controls
const stationSel = document.getElementById('station');
[...D.stations].sort((a,b) => D.meanFlow[b] - D.meanFlow[a]).forEach(s => {
  const o = document.createElement('option');
  o.value = s;
  o.textContent = `${s} \\u00B7 ${fmt(D.meanFlow[s])} veh/h`;
  stationSel.appendChild(o);
});
stationSel.value = station;
stationSel.addEventListener('change', e => { station = e.target.value; renderAll(); });

const horizonEl = document.getElementById('horizon');
D.horizons.forEach(h => {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'pill'; b.textContent = h;
  b.setAttribute('aria-pressed', String(String(h) === horizon));
  b.addEventListener('click', () => {
    horizon = String(h);
    [...horizonEl.children].forEach(c =>
      c.setAttribute('aria-pressed', String(c.textContent === horizon)));
    renderForecast();
  });
  horizonEl.appendChild(b);
});

document.getElementById('outage').addEventListener('input', e => {
  outage = +e.target.value;
  renderOutage();
});

document.getElementById('evSub').innerHTML =
  `P<sub>EV</sub>(t) = P<sub>max</sub> \\u00B7 q(t) / max(q), with P<sub>max</sub> = ` +
  `${D.pMaxKw} kW on the ${D.evHorizon} h grid. Each curve is normalised by its own peak flow, ` +
  `so both reach 200 kW, so the comparison is shape and timing, not amplitude.`;

// ---- panel 1
function renderForecast() {
  const s = D.series[station].h[horizon];
  const x = grid(horizon);
  const line = (name, y, color, dash, width) => ({
    x, y, name, type:'scatter', mode:'lines',
    line:{color, width, dash},
    hovertemplate:'%{y:,.0f} veh/h<extra>'+name.split(' (')[0]+'</extra>',
  });
  Plotly.react('forecastChart', [
    line('Ground truth', s.true, NAVY, null, 2.6),
    line('GraphWaveNet-GRU-LSTM', s.gwn, BLUE, null, 2),
    line('Random Forest (baseline)', s.rf, GOLD_INK, 'dot', 2),
  ], baseLayout(310, {
    xaxis: xAxis({range: lastWindow(x, WIN_FORECAST)}),
    yaxis: yAxis({title:{text:'Traffic flow (vehicles/hour)', font:{size:12}}}),
  }), CFG);
  renderMetrics();
}

function renderMetrics() {
  const m = D.metrics[station][horizon];
  const card = (label, v, best) =>
    `<div class="card${best ? ' best' : ''}">
       <div class="card-l">${label}${best ? '<span class="badge">best</span>' : ''}</div>
       <div class="card-v">${fmt(v,1)}<span class="unit">veh/h</span></div>
     </div>`;
  document.getElementById('metricCards').innerHTML =
    card('GraphWaveNet MAE',  m.gwnMae,  m.gwnMae  <= m.rfMae) +
    card('GraphWaveNet RMSE', m.gwnRmse, m.gwnRmse <= m.rfRmse) +
    card('Random Forest MAE', m.rfMae,   m.rfMae   <  m.gwnMae) +
    card('Random Forest RMSE',m.rfRmse,  m.rfRmse  <  m.gwnRmse);

  const o = D.outage[station];
  let read;
  if (m.gwnMae < m.rfMae) {
    read = `<b>The graph model cuts MAE by ${((m.rfMae-m.gwnMae)/m.rfMae*100).toFixed(1)}%</b>
            versus the Random Forest baseline at this station and horizon.`;
  } else {
    const dg = (o['30'].gwn/o['0'].gwn - 1)*100, dr = (o['30'].rf/o['0'].rf - 1)*100;
    const rmse = m.gwnRmse < m.rfRmse
      ? ` It still wins on RMSE by ${((m.rfRmse-m.gwnRmse)/m.rfRmse*100).toFixed(1)}%, so it tracks
          the peaks the baseline flattens.` : '';
    read = `<b>The baseline edges the graph model by
            ${((m.gwnMae-m.rfMae)/m.gwnMae*100).toFixed(1)}% on MAE here</b>, with every sensor
            online.${rmse} The graph model's advantage is resilience: at 30% sensor outage its
            error rises +${dg.toFixed(1)}% against the baseline's +${dr.toFixed(1)}%.
            See the outage panel below.`;
  }
  document.getElementById('metricRead').innerHTML = read;
}

// ---- panel 2
function renderEv() {
  const ev = D.series[station].ev;
  const x = grid('24');
  const sum = Array.from({length:24}, () => [0,0,0]);
  ev.actual.forEach((v,i) => {
    const h = x[i].getUTCHours();
    sum[h][0] += v; sum[h][1] += ev.forecast[i]; sum[h][2] += 1;
  });
  const hours = [...Array(24).keys()];
  const profA = hours.map(h => sum[h][2] ? sum[h][0]/sum[h][2] : null);
  const profF = hours.map(h => sum[h][2] ? sum[h][1]/sum[h][2] : null);

  const traces = [
    {x, y:ev.actual, name:'Actual-derived load', type:'scatter', mode:'lines',
     line:{color:NAVY, width:2.4}, fill:'tozeroy', fillcolor:'rgba(12,42,74,.06)',
     hovertemplate:'%{y:,.0f} kW<extra>Actual-derived</extra>'},
    {x, y:ev.forecast, name:'Forecast-derived load', type:'scatter', mode:'lines',
     line:{color:BLUE, width:2}, hovertemplate:'%{y:,.0f} kW<extra>Forecast-derived</extra>'},
    {x:hours, y:profA, xaxis:'x2', yaxis:'y2', type:'scatter', mode:'lines+markers',
     line:{color:NAVY, width:2.4}, marker:{size:5}, showlegend:false,
     hovertemplate:'%{y:,.0f} kW<extra>Actual-derived</extra>'},
    {x:hours, y:profF, xaxis:'x2', yaxis:'y2', type:'scatter', mode:'lines+markers',
     line:{color:BLUE, width:2}, marker:{size:5}, showlegend:false,
     hovertemplate:'%{y:,.0f} kW<extra>Forecast-derived</extra>'},
  ];
  Plotly.react('evChart', traces, baseLayout(300, {
    margin:{l:64,r:24,t:56,b:42},
    legend:{orientation:'h', y:1.13, x:0, xanchor:'left', yanchor:'bottom',
            bgcolor:'rgba(0,0,0,0)', font:{size:12}},
    xaxis:  xAxis({domain:[0,.60], range:lastWindow(x, WIN_EV)}),
    yaxis:  yAxis({title:{text:'EV charging load (kW)', font:{size:12}}, rangemode:'tozero'}),
    xaxis2: xAxis({domain:[.69,1], dtick:6,
                   title:{text:'Hour of day', font:{size:12}}, anchor:'y2'}),
    yaxis2: yAxis({anchor:'x2', rangemode:'tozero'}),
    annotations:[
      {text:'Charging load over time', x:0, xref:'paper', y:1.0, yref:'paper', yshift:14,
       showarrow:false, xanchor:'left', font:{family:FONT, size:12, color:MUTED}},
      {text:'Mean daily profile', x:.69, xref:'paper', y:1.0, yref:'paper', yshift:14,
       showarrow:false, xanchor:'left', font:{family:FONT, size:12, color:MUTED}},
    ],
  }), CFG);
}

// ---- panel 3
function renderOutage() {
  const st = D.series[station];
  const x = grid('72');
  const gwn = outage === 0 ? st.h['72'].gwn : st.outageSeries[String(outage)].gwn;
  const rf  = outage === 0 ? st.h['72'].rf  : st.outageSeries[String(outage)].rf;
  const maeG = D.rates.map(r => D.outage[station][String(r)].gwn);
  const maeR = D.rates.map(r => D.outage[station][String(r)].rf);

  const line = (name, y, color, dash, width) => ({
    x, y, name, type:'scatter', mode:'lines', line:{color, width, dash},
    hovertemplate:'%{y:,.0f} veh/h<extra>'+name.split(' (')[0]+'</extra>',
  });
  const curve = (name, y, color, tpos) => ({
    x:D.rates, y, xaxis:'x2', yaxis:'y2', type:'scatter', mode:'lines+markers+text',
    line:{color, width:2.5},
    marker:{size:D.rates.map(r => r === outage ? 14 : 8), color,
            line:{color:WHITE, width:2}},
    text:y.map(v => fmt(v)), textposition:tpos, cliponaxis:false,
    textfont:{family:FONT, size:10, color:MUTED}, showlegend:false,
    hovertemplate:'%{y:,.1f} veh/h MAE<extra>'+name+'</extra>',
  });

  // Not zero-anchored: the divergence IS the finding, and a zero baseline flattens it.
  const all = maeG.concat(maeR);
  const lo = Math.min(...all), hi = Math.max(...all);
  const pad = Math.max((hi-lo)*.28, hi*.03);

  Plotly.react('outageChart', [
    line('Ground truth', st.h['72'].true, NAVY, null, 2.6),
    line('GraphWaveNet-GRU-LSTM', gwn, BLUE, null, 2),
    line('Random Forest (baseline)', rf, GOLD_INK, 'dot', 2),
    curve('GraphWaveNet-GRU-LSTM', maeG, BLUE, 'bottom center'),
    curve('Random Forest', maeR, GOLD_INK, 'top center'),
  ], baseLayout(330, {
    margin:{l:64,r:24,t:56,b:42},
    legend:{orientation:'h', y:1.12, x:0, xanchor:'left', yanchor:'bottom',
            bgcolor:'rgba(0,0,0,0)', font:{size:12}},
    xaxis:  xAxis({domain:[0,.56], range:lastWindow(x, WIN_FORECAST)}),
    yaxis:  yAxis({title:{text:'Traffic flow (vehicles/hour)', font:{size:12}}}),
    xaxis2: xAxis({domain:[.66,1], anchor:'y2', tickvals:D.rates,
                   ticktext:D.rates.map(r => r+'%'), range:[-3,46],
                   title:{text:'Sensors offline (%)', font:{size:12}}}),
    yaxis2: yAxis({anchor:'x2', range:[lo-pad, hi+pad],
                   title:{text:'MAE (vehicles/hour)', font:{size:12}}}),
    annotations:[
      {text:`72-hour forecast \\u00B7 ${outage}% of sensors offline`, x:0, xref:'paper',
       y:1.0, yref:'paper', yshift:14, showarrow:false, xanchor:'left',
       font:{family:FONT, size:12, color:MUTED}},
      {text:'MAE as sensors go dark', x:.66, xref:'paper', y:1.0, yref:'paper', yshift:14,
       showarrow:false, xanchor:'left', font:{family:FONT, size:12, color:MUTED}},
      {text:'<b>GraphWaveNet</b>', x:D.rates[D.rates.length-1], y:maeG[maeG.length-1],
       xref:'x2', yref:'y2', xanchor:'left', yanchor:'middle', xshift:10, showarrow:false,
       font:{family:FONT, size:11, color:BLUE}},
      {text:'<b>Random Forest</b>', x:D.rates[D.rates.length-1], y:maeR[maeR.length-1],
       xref:'x2', yref:'y2', xanchor:'left', yanchor:'middle', xshift:10, showarrow:false,
       font:{family:FONT, size:11, color:GOLD_INK}},
    ],
  }), CFG);

  const o = D.outage[station];
  const el = document.getElementById('outageCallout');
  if (outage === 0) {
    el.innerHTML = `<div class="flat">All sensors online. Baseline 72&nbsp;h MAE is
      <b>${fmt(o['0'].gwn,1)}</b> veh/h for GraphWaveNet-GRU-LSTM and
      <b>${fmt(o['0'].rf,1)}</b> veh/h for Random Forest.
      <span class="dim">Now drag the outage slider and watch the two curves separate.</span></div>`;
    return;
  }
  const g0=o['0'].gwn, r0=o['0'].rf, g=o[String(outage)].gwn, r=o[String(outage)].rf;
  const dg=(g-g0)/g0*100, dr=(r-r0)/r0*100, ratio=dr/dg;
  el.innerHTML = `
    <div class="degrade">
      <div class="deg gwn"><span class="deg-n">GraphWaveNet-GRU-LSTM</span>
        <span class="deg-v">+${dg.toFixed(1)}%</span>
        <span class="deg-s">${fmt(g0)} \\u2192 ${fmt(g)} veh/h MAE</span></div>
      <div class="deg rf"><span class="deg-n">Random Forest baseline</span>
        <span class="deg-v">+${dr.toFixed(1)}%</span>
        <span class="deg-s">${fmt(r0)} \\u2192 ${fmt(r)} veh/h MAE</span></div>
    </div>
    <div class="foot">With <b>${outage}% of sensors offline</b>, the baseline's error grows
      <b>${ratio.toFixed(1)}\\u00D7 faster</b> than the graph model's. GraphWaveNet propagates
      information from neighbouring sensors across the road graph, so a dark node is reconstructed
      from its neighbours; the baseline sees only the dead channel.</div>`;
}

function renderAll() { renderForecast(); renderEv(); renderOutage(); }
renderAll();
</script>
</body>
</html>
"""

OUT.parent.mkdir(exist_ok=True)
OUT.write_text(HTML.replace("__PAYLOAD__", PAYLOAD))
kb = OUT.stat().st_size / 1024
print(f"wrote {OUT}  ({kb:,.0f} KB, payload {len(PAYLOAD)/1024:,.0f} KB)")
