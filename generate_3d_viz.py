"""
Advanced 3D Monte Carlo Visualizations — NIFTY 50
Generates dashboard_3d_advanced.html with four charts:
  1. 3D Tornado Path Chart
  2. 3D Probability Density Surface (Ocean Wave)
  3. 3D Scatter Cloud
  4. 2D Simulation Density Heatmap (Thermal Scan)
"""

import numpy as np
import plotly.graph_objects as go
import json
from datetime import datetime
import base64

import yfinance as yf

def fetch_price(sym, fallback):
    try:
        hist = yf.Ticker(sym).history(period="1d")
        if not hist.empty:
            return float(hist['Close'].iloc[-1])
    except:
        pass
    return fallback

# ============================================================
# CONFIGURATION
# ============================================================
INSTRUMENT   = "NIFTY 50"
START_PRICE  = fetch_price("^NSEI", 24158.0)
ANNUAL_MU    = 0.12        # 12% drift
ANNUAL_SIGMA = 0.22        # 22% annualised vol
NUM_SIMS     = 10_000
NUM_DAYS     = 30
SEED         = 42
OUTPUT_FILE  = "dashboard_3d_advanced.html"

BG_COLOR     = "#030610"
GRID_COLOR   = "rgba(0,255,255,0.12)"

# ============================================================
# GBM ENGINE
# ============================================================
def run_gbm() -> np.ndarray:
    """Returns shape (NUM_DAYS+1, NUM_SIMS) price matrix."""
    np.random.seed(SEED)
    dt        = 1.0 / 252
    drift     = (ANNUAL_MU - 0.5 * ANNUAL_SIGMA ** 2) * dt
    diffusion = ANNUAL_SIGMA * np.sqrt(dt)

    Z        = np.random.standard_normal((NUM_DAYS, NUM_SIMS))
    log_ret  = drift + diffusion * Z            # (30, 10000)
    cum_ret  = np.cumsum(log_ret, axis=0)       # cumulative log return

    prices           = np.empty((NUM_DAYS + 1, NUM_SIMS))
    prices[0]        = START_PRICE
    prices[1:]       = START_PRICE * np.exp(cum_ret)
    return prices


print(f"Running {NUM_SIMS:,} GBM simulations × {NUM_DAYS} days …")
PRICES = run_gbm()

DAYS   = np.arange(NUM_DAYS + 1)
MEAN   = PRICES.mean(axis=1)
P5     = np.percentile(PRICES,  5, axis=1)
P95    = np.percentile(PRICES, 95, axis=1)
FINAL  = PRICES[-1]

# ============================================================
# CHART 1 — 3D TORNADO PATH VIEW
# ============================================================
def chart_tornado() -> go.Figure:
    N_PATHS = 500
    rng     = np.random.default_rng(0)
    idx_sel = rng.choice(NUM_SIMS, N_PATHS, replace=False)
    paths   = PRICES[:, idx_sel]           # (31, 500)

    fig = go.Figure()
    days_arr = DAYS.astype(float)

    # Individual paths
    for i in range(N_PATHS):
        final  = paths[-1, i]
        colour = "rgba(0,255,100,0.06)" if final > START_PRICE else "rgba(255,50,50,0.06)"
        fig.add_trace(go.Scatter3d(
            x=days_arr,
            y=np.full(NUM_DAYS + 1, float(i)),
            z=paths[:, i],
            mode="lines",
            line=dict(color=colour, width=0.8),
            opacity=0.08,
            showlegend=False,
            hoverinfo="skip",
        ))

    # ── Mean path @ Y = 250 ──
    fig.add_trace(go.Scatter3d(
        x=days_arr, y=np.full(NUM_DAYS + 1, 250.0), z=MEAN,
        mode="lines",
        line=dict(color="cyan", width=6),
        name="Mean",
    ))
    # ── P95 @ Y = 490 ──
    fig.add_trace(go.Scatter3d(
        x=days_arr, y=np.full(NUM_DAYS + 1, 490.0), z=P95,
        mode="lines",
        line=dict(color="#00FF88", width=3, dash="dash"),
        name="P95",
    ))
    # ── P5 @ Y = 10 ──
    fig.add_trace(go.Scatter3d(
        x=days_arr, y=np.full(NUM_DAYS + 1, 10.0), z=P5,
        mode="lines",
        line=dict(color="#FF3232", width=3, dash="dash"),
        name="P5",
    ))

    axis_style = dict(
        gridcolor=GRID_COLOR,
        backgroundcolor=BG_COLOR,
        showbackground=True,
        linecolor=GRID_COLOR,
        tickfont=dict(color="#aaa"),
    )

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{INSTRUMENT} — 10,000 GBM Simulations · 30 Trading Days</b><br>"
                "<span style='font-size:12px;color:#607090;'>Drag to rotate · Scroll to zoom</span>"
            ),
            x=0.5, xanchor="center",
            font=dict(color="#C8E0FF", size=18),
        ),
        paper_bgcolor=BG_COLOR,
        scene=dict(
            xaxis=dict(title="Trading Day", **axis_style),
            yaxis=dict(title="Simulation Index", **axis_style),
            zaxis=dict(title="Simulated Price (₹)", **axis_style),
            camera=dict(eye=dict(x=1.8, y=1.2, z=0.9)),
            bgcolor=BG_COLOR,
        ),
        margin=dict(l=0, r=0, t=90, b=0),
        height=820,
        legend=dict(font=dict(color="#ddd")),
    )
    return fig


# ============================================================
# CHART 2 — 3D PROBABILITY DENSITY SURFACE (Ocean Wave)
# ============================================================
def chart_density_surface() -> go.Figure:
    N_BINS = 40

    p1_all  = np.percentile(FINAL, 1)
    p99_all = np.percentile(FINAL, 99)
    edges   = np.linspace(p1_all, p99_all, N_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])   # 40 bin centres

    # Build density matrix  (N_BINS × NUM_DAYS+1)
    Z_surf = np.zeros((N_BINS, NUM_DAYS + 1))
    for t in range(NUM_DAYS + 1):
        hist, _ = np.histogram(PRICES[t], bins=edges, density=True)
        Z_surf[:, t] = hist

    X_surf = np.tile(DAYS, (N_BINS, 1))          # (40, 31)
    Y_surf = np.tile(centres[:, None], (1, NUM_DAYS + 1))  # (40, 31)

    colorscale = [
        [0.00, "#030610"],
        [0.20, "#003060"],
        [0.50, "#006090"],
        [0.75, "#00C0D0"],
        [0.90, "#00FF88"],
        [1.00, "#FFFF00"],
    ]

    surf = go.Surface(
        x=X_surf, y=Y_surf, z=Z_surf,
        colorscale=colorscale,
        contours=dict(
            z=dict(
                show=True,
                usecolormap=True,
                highlightcolor="white",
                project=dict(z=True),
            )
        ),
        showscale=True,
        colorbar=dict(title="Density", tickfont=dict(color="#aaa")),
    )

    # Transparent base plane
    base = go.Surface(
        x=X_surf, y=Y_surf,
        z=np.zeros_like(Z_surf),
        showscale=False,
        opacity=0.0,
    )

    axis_style = dict(
        gridcolor=GRID_COLOR,
        backgroundcolor=BG_COLOR,
        showbackground=True,
        linecolor=GRID_COLOR,
        tickfont=dict(color="#aaa"),
    )

    fig = go.Figure(data=[surf, base])
    fig.update_layout(
        title=dict(
            text=f"<b>{INSTRUMENT} — Probability Density Surface</b><br>"
                 "<span style='font-size:12px;color:#607090;'>Ocean-wave shape: narrow at Day 0, spreading by Day 30</span>",
            x=0.5, xanchor="center",
            font=dict(color="#C8E0FF", size=18),
        ),
        paper_bgcolor=BG_COLOR,
        scene=dict(
            xaxis=dict(title="Trading Day", **axis_style),
            yaxis=dict(title="Price (₹)", **axis_style),
            zaxis=dict(title="Probability Density", **axis_style),
            camera=dict(eye=dict(x=1.8, y=-1.5, z=1.2)),
            bgcolor=BG_COLOR,
        ),
        margin=dict(l=0, r=0, t=90, b=0),
        height=820,
    )
    return fig


# ============================================================
# CHART 3 — 3D SCATTER CLOUD
# ============================================================
def chart_scatter_cloud() -> go.Figure:
    N_PATHS   = 500
    DAY_STEP  = 3

    rng     = np.random.default_rng(1)
    idx_sel = rng.choice(NUM_SIMS, N_PATHS, replace=False)
    days_sampled = np.arange(0, NUM_DAYS + 1, DAY_STEP)

    xs, ys, zs = [], [], []
    for sim_pos, sim_idx in enumerate(idx_sel):
        for d in days_sampled:
            xs.append(sim_pos)
            ys.append(int(d))
            zs.append(float(PRICES[d, sim_idx]))

    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    zs = np.array(zs, dtype=float)

    # Diverging colour scale: red→gold→cyan→green
    cscale = [
        [0.00, "#FF2D55"],
        [0.33, "#FFCC00"],
        [0.66, "#00F5FF"],
        [1.00, "#00FF88"],
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode="markers",
        marker=dict(
            size=1.5,
            color=zs,
            colorscale=cscale,
            opacity=0.65,
            showscale=True,
            colorbar=dict(title="Price (₹)", tickfont=dict(color="#aaa")),
        ),
        showlegend=False,
    ))

    # Vertical reference planes at P5, Mean, P95 (final day value)
    for label, price, plane_col in [
        ("P5",   float(P5[-1]),   "#FF2D55"),
        ("Mean", float(MEAN[-1]), "#00F5FF"),
        ("P95",  float(P95[-1]),  "#00FF88"),
    ]:
        # Mesh3d quad
        fig.add_trace(go.Mesh3d(
            x=[0, N_PATHS - 1, N_PATHS - 1, 0],
            y=[0, 0, NUM_DAYS, NUM_DAYS],
            z=[price, price, price, price],
            i=[0], j=[1], k=[2],   # one face
            opacity=0.12,
            color=plane_col,
            name=label,
            showlegend=True,
        ))

    axis_style = dict(
        gridcolor=GRID_COLOR,
        backgroundcolor=BG_COLOR,
        showbackground=True,
        linecolor=GRID_COLOR,
        tickfont=dict(color="#aaa"),
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{INSTRUMENT} — Monte Carlo Outcome Cloud</b><br>"
                 "<span style='font-size:12px;color:#607090;'>"
                 "500 paths · every 3rd day · ~2,500 pts · planes at P5 / Mean / P95</span>",
            x=0.5, xanchor="center",
            font=dict(color="#C8E0FF", size=18),
        ),
        paper_bgcolor=BG_COLOR,
        scene=dict(
            xaxis=dict(title="Simulation Index", **axis_style),
            yaxis=dict(title="Trading Day",       **axis_style),
            zaxis=dict(title="Price (₹)",          **axis_style),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
            bgcolor=BG_COLOR,
        ),
        margin=dict(l=0, r=0, t=90, b=0),
        height=820,
        legend=dict(font=dict(color="#ddd")),
    )
    return fig


# ============================================================
# CHART 4 — 2D SIMULATION DENSITY HEATMAP (Thermal Scan)
# ============================================================
def chart_heatmap() -> go.Figure:
    N_BINS = 50

    p1_all  = np.percentile(FINAL, 1)
    p99_all = np.percentile(FINAL, 99)
    edges   = np.linspace(p1_all, p99_all, N_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])    # 50 price labels

    # Density matrix: rows=price, cols=day  (shape: N_BINS × NUM_DAYS+1)
    Z_hm = np.zeros((N_BINS, NUM_DAYS + 1))
    for t in range(NUM_DAYS + 1):
        hist, _ = np.histogram(PRICES[t], bins=edges)
        col_sum  = hist.sum()
        Z_hm[:, t] = hist / col_sum if col_sum > 0 else 0.0

    # Dark-blue → cyan → green → yellow colour scale
    hm_colorscale = [
        [0.00, "#020B18"],
        [0.25, "#003060"],
        [0.50, "#006A8A"],
        [0.70, "#00C8C8"],
        [0.85, "#00FF88"],
        [1.00, "#FFFF00"],
    ]

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        z=Z_hm,
        x=DAYS,
        y=centres,
        colorscale=hm_colorscale,
        zsmooth="best",
        xgap=0, ygap=0,
        showscale=True,
        colorbar=dict(title="Conditional<br>Density", tickfont=dict(color="#aaa")),
        hovertemplate="Day %{x}<br>Price ₹%{y:,.0f}<br>Density %{z:.4f}<extra></extra>",
    ))

    days_line = DAYS.astype(float)

    # White dashed — current price
    fig.add_trace(go.Scatter(
        x=days_line, y=np.full(NUM_DAYS + 1, START_PRICE),
        mode="lines",
        line=dict(color="white", dash="dash", width=1.5),
        name=f"Current ₹{START_PRICE:,.0f}",
    ))
    # Cyan — mean path
    fig.add_trace(go.Scatter(
        x=days_line, y=MEAN,
        mode="lines",
        line=dict(color="cyan", width=2.5),
        name="Mean Path",
    ))
    # Red dashed — P5
    fig.add_trace(go.Scatter(
        x=days_line, y=P5,
        mode="lines",
        line=dict(color="#FF4444", dash="dash", width=1.8),
        name="P5 Path",
    ))
    # Green dashed — P95
    fig.add_trace(go.Scatter(
        x=days_line, y=P95,
        mode="lines",
        line=dict(color="#00FF88", dash="dash", width=1.8),
        name="P95 Path",
    ))

    # Annotation at day 30 — expected price
    exp_price = float(MEAN[-1])
    fig.add_annotation(
        x=NUM_DAYS, y=exp_price,
        text=f"<b>Expected<br>₹{exp_price:,.0f}</b>",
        showarrow=True, arrowhead=2, arrowcolor="cyan",
        ax=50, ay=-50,
        bgcolor="rgba(0,0,0,0.85)",
        bordercolor="cyan", borderwidth=1,
        font=dict(color="cyan", size=11),
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{INSTRUMENT} — Simulation Density Heatmap</b><br>"
                 "<span style='font-size:12px;color:#607090;'>Thermal imaging view · column-normalised density at each day</span>",
            x=0.5, xanchor="center",
            font=dict(color="#C8E0FF", size=18),
        ),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        xaxis=dict(
            title="Trading Day",
            gridcolor=GRID_COLOR,
            tickfont=dict(color="#aaa"),
            zerolinecolor=GRID_COLOR,
        ),
        yaxis=dict(
            title="Price (₹)",
            gridcolor=GRID_COLOR,
            tickfont=dict(color="#aaa"),
            zerolinecolor=GRID_COLOR,
            tickformat=",",
        ),
        legend=dict(
            orientation="h", x=0.5, xanchor="center",
            y=1.07, yanchor="bottom",
            font=dict(color="#ddd"),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=70, r=20, t=110, b=60),
        height=640,
    )
    return fig


# ============================================================
# DASHBOARD ASSEMBLY
# ============================================================
def remove_bdata(d):
    """
    Plotly's `to_dict()` recursively casts Numpy arrays into Base64 "bdata" objects.
    We strip this WebGL-only typed formatting so generic Plotly.js renders gracefully.
    """
    if isinstance(d, dict):
        if "bdata" in d and "dtype" in d:
            bnd = base64.b64decode(d["bdata"])
            dt = np.dtype(d["dtype"])
            arr = np.frombuffer(bnd, dtype=dt)
            # Reshape 2D grids (like Z surfaces) if Plotly serialized the shape
            if "shape" in d:
                sh = d["shape"]
                if isinstance(sh, str):
                    sh = sh.replace(",", "*")
                    sh = [int(x) for x in sh.split("*") if x.strip()]
                if hasattr(sh, "__len__") and len(sh) > 1:
                    try: arr = arr.reshape(sh)
                    except: pass
            return arr.tolist()
        return {k: remove_bdata(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [remove_bdata(v) for v in d]
    elif isinstance(d, tuple):
        return tuple(remove_bdata(v) for v in d)
    return d

def build_html(figs: dict) -> str:
    # Use to_dict() intercept to strip Plotly bdata wrapper entirely
    serialised = {k: remove_bdata(v.to_dict()) for k, v in figs.items()}

    meta_line = (
        f"Spot: ₹{START_PRICE:,.0f} &nbsp;|&nbsp; "
        f"Drift: {ANNUAL_MU*100:.0f}% p.a. &nbsp;|&nbsp; "
        f"Vol: {ANNUAL_SIGMA*100:.0f}% p.a. &nbsp;|&nbsp; "
        f"Simulations: {NUM_SIMS:,} &nbsp;|&nbsp; "
        f"Horizon: {NUM_DAYS} trading days"
    )
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    chart_sections = [
        (
            "1",
            "tornado",
            "The Tornado View",
            "3D Path Visualisation — 500 sampled GBM paths. "
            "<span style='color:#00FF64'>Green</span> = ended above spot · "
            "<span style='color:#FF5050'>Red</span> = below. "
            "Cyan ribbon = Mean · Dashed green = P95 · Dashed red = P5.",
        ),
        (
            "2",
            "density",
            "Probability Density Surface",
            "Ocean-wave view of the simulation distribution. "
            "At each day the histogram is normalised to a probability density. "
            "The surface widens as time-uncertainty compounds.",
        ),
        (
            "3",
            "cloud",
            "Monte Carlo Outcome Cloud",
            "Every dot is one (simulation, day, price) observation. "
            "Colour encodes price magnitude. "
            "Translucent planes mark the P5, Mean, and P95 final-price levels.",
        ),
        (
            "4",
            "heatmap",
            "Simulation Density Heatmap",
            "Thermal-scan view. Each column is the price distribution on that day, "
            "normalised so columns sum to 1. "
            "Overlaid lines show the mean, P5, P95, and the current spot price.",
        ),
    ]

    sections_html = ""
    for num, key, title, desc in chart_sections:
        sections_html += f"""
        <div class="chart-section" id="section-{key}">
          <div class="section-header">
            <span class="section-num">{num}</span>
            <div class="section-title-block">
              <h2 class="section-title">{title}</h2>
              <p class="section-desc">{desc}</p>
            </div>
          </div>
          <div id="chart-{key}" class="chart-container"></div>
        </div>
        """

    scripts = ""
    for _, key, _, _ in chart_sections:
        d   = json.dumps(serialised[key]["data"])
        lay = json.dumps(serialised[key]["layout"])
        scripts += f"  Plotly.newPlot('chart-{key}', {d}, {lay}, {{responsive:true}});\n"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{INSTRUMENT} — Advanced 3D Monte Carlo Dashboard</title>
  <meta name="description" content="Advanced 3D Monte Carlo simulation visualisations for {INSTRUMENT}"/>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap"/>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    :root {{
      --bg:       {BG_COLOR};
      --surface:  #08101e;
      --border:   #162040;
      --cyan:     #00E5FF;
      --green:    #00FF88;
      --red:      #FF3366;
      --gold:     #FFD700;
      --text:     #C5D8F0;
      --muted:    #607090;
    }}

    html {{ scroll-behavior: smooth; }}

    body {{
      background: var(--bg);
      color: var(--text);
      font-family: "Inter", system-ui, sans-serif;
      min-height: 100vh;
    }}

    /* ─── TOP NAV ─── */
    .topbar {{
      position: sticky; top: 0; z-index: 100;
      background: rgba(3,6,16,0.92);
      backdrop-filter: blur(16px);
      border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between;
      padding: 0 32px; height: 56px;
    }}
    .topbar-brand {{
      font-size: 13px; font-weight: 700; letter-spacing: 0.12em;
      text-transform: uppercase; color: var(--cyan);
    }}
    .topbar-nav {{ display: flex; gap: 6px; }}
    .topbar-nav a {{
      font-size: 12px; font-weight: 600; text-decoration: none;
      color: var(--muted); padding: 5px 12px; border-radius: 4px;
      transition: color .2s, background .2s;
    }}
    .topbar-nav a:hover {{ color: var(--cyan); background: rgba(0,229,255,0.06); }}

    /* ─── HERO ─── */
    .hero {{
      text-align: center;
      padding: 72px 32px 48px;
      background: radial-gradient(ellipse 80% 60% at 50% -10%, rgba(0,100,160,.35), transparent);
      border-bottom: 1px solid var(--border);
    }}
    .hero-eyebrow {{
      display: inline-flex; align-items: center; gap: 8px;
      font-size: 11px; font-weight: 700; letter-spacing: 0.15em;
      text-transform: uppercase; color: var(--cyan);
      border: 1px solid rgba(0,229,255,.3); border-radius: 99px;
      padding: 4px 14px; margin-bottom: 20px;
    }}
    .hero-eyebrow::before {{
      content: ""; display: block; width: 7px; height: 7px;
      border-radius: 50%; background: var(--cyan);
      animation: pulse 1.6s ease-in-out infinite;
    }}
    @keyframes pulse {{
      0%,100% {{ opacity:1; transform:scale(1); }}
      50% {{ opacity:.45; transform:scale(0.75); }}
    }}
    .hero h1 {{
      font-size: clamp(28px, 5vw, 48px);
      font-weight: 900; letter-spacing: -0.02em;
      background: linear-gradient(130deg, #fff 20%, var(--cyan) 60%, var(--green) 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      background-clip: text; margin-bottom: 14px;
    }}
    .hero-meta {{
      font-size: 13px; color: var(--muted); line-height: 1.9;
    }}
    .hero-meta strong {{ color: #a0c8e8; }}

    /* ─── STAT ROW ─── */
    .stat-row {{
      display: flex; flex-wrap: wrap; gap: 16px; justify-content: center;
      padding: 28px 32px;
      border-bottom: 1px solid var(--border);
    }}
    .stat-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px; padding: 14px 22px;
      min-width: 140px; text-align: center;
      position: relative; overflow: hidden;
      transition: border-color .2s, transform .2s;
    }}
    .stat-card:hover {{ border-color: var(--cyan); transform: translateY(-2px); }}
    .stat-card::after {{
      content: ""; position: absolute;
      inset: 0; border-radius: 8px;
      background: linear-gradient(135deg, rgba(0,229,255,.04), transparent);
      pointer-events: none;
    }}
    .stat-label {{ font-size: 10px; font-weight: 700; letter-spacing: .12em;
                   text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }}
    .stat-value {{ font-size: 20px; font-weight: 800; color: #fff; }}
    .stat-value.up   {{ color: var(--green); }}
    .stat-value.down {{ color: var(--red); }}

    /* ─── CHART SECTIONS ─── */
    .main {{ max-width: 1440px; margin: 0 auto; padding: 40px 24px 80px; }}

    .chart-section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: 36px;
      overflow: hidden;
      transition: border-color .25s;
    }}
    .chart-section:hover {{ border-color: rgba(0,229,255,.25); }}

    .section-header {{
      display: flex; gap: 18px; align-items: flex-start;
      padding: 22px 28px 16px;
      border-bottom: 1px solid var(--border);
    }}
    .section-num {{
      flex-shrink: 0;
      width: 36px; height: 36px; border-radius: 50%;
      background: linear-gradient(135deg, rgba(0,229,255,.2), rgba(0,255,136,.1));
      border: 1px solid var(--cyan);
      display: flex; align-items: center; justify-content: center;
      font-size: 14px; font-weight: 900; color: var(--cyan);
    }}
    .section-title-block {{ flex: 1; }}
    .section-title {{
      font-size: 16px; font-weight: 700; color: #e0eeff;
      letter-spacing: .01em; margin-bottom: 4px;
    }}
    .section-desc {{ font-size: 12.5px; color: var(--muted); line-height: 1.65; }}

    .chart-container {{
      padding: 6px 10px 10px;
    }}

    /* ─── FOOTER ─── */
    footer {{
      text-align: center; font-size: 11px; color: var(--muted);
      padding: 24px 0 40px;
      border-top: 1px solid var(--border);
    }}
  </style>
</head>
<body>

<nav class="topbar">
  <span class="topbar-brand">RoSe · Monte Carlo</span>
  <div class="topbar-nav">
    <a href="#section-tornado">Tornado</a>
    <a href="#section-density">Density Wave</a>
    <a href="#section-cloud">Cloud</a>
    <a href="#section-heatmap">Heatmap</a>
  </div>
</nav>

<header class="hero">
  <div class="hero-eyebrow">Live Simulation</div>
  <h1>{INSTRUMENT} — Advanced 3D Monte Carlo</h1>
  <p class="hero-meta">
    <strong>{meta_line}</strong><br>
    Geometric Brownian Motion &nbsp;·&nbsp; Log-normal returns
  </p>
</header>

<div class="stat-row">
  <div class="stat-card">
    <div class="stat-label">Spot Price</div>
    <div class="stat-value">₹{START_PRICE:,.0f}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">Expected (Day 30)</div>
    <div class="stat-value up">₹{MEAN[-1]:,.0f}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">P5 Downside</div>
    <div class="stat-value down">₹{P5[-1]:,.0f}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">P95 Upside</div>
    <div class="stat-value up">₹{P95[-1]:,.0f}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">P(Gain)</div>
    <div class="stat-value up">{np.mean(FINAL > START_PRICE)*100:.1f}%</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">Range Width</div>
    <div class="stat-value">₹{P95[-1] - P5[-1]:,.0f}</div>
  </div>
</div>

<main class="main">
  {sections_html}
</main>

<footer>
  Generated {generated} &nbsp;·&nbsp; {INSTRUMENT} · GBM · {NUM_SIMS:,} paths · {NUM_DAYS}-day horizon
</footer>

<script>
  "use strict";
{scripts}
</script>
</body>
</html>"""


# ============================================================
# ENTRY POINT
# ============================================================
def main():
    print("Building Chart 1: Tornado …")
    f1 = chart_tornado()
    print("Building Chart 2: Density Surface …")
    f2 = chart_density_surface()
    print("Building Chart 3: Scatter Cloud …")
    f3 = chart_scatter_cloud()
    print("Building Chart 4: Heatmap …")
    f4 = chart_heatmap()

    print("Assembling HTML dashboard …")
    html = build_html({
        "tornado": f1,
        "density": f2,
        "cloud":   f3,
        "heatmap": f4,
    })

    # Inject precomputed stats into template
    # (f-string already embedded MEAN, P5, P95 via Python values)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        fh.write(html)

    print(f"\n✅  Dashboard saved → {OUTPUT_FILE}")
    size_mb = len(html.encode()) / 1_048_576
    print(f"   File size : {size_mb:.1f} MB")
    print(f"   Expected  : ₹{MEAN[-1]:,.0f}")
    print(f"   P5 / P95  : ₹{P5[-1]:,.0f} / ₹{P95[-1]:,.0f}")
    print(f"   P(Gain)   : {np.mean(FINAL > START_PRICE)*100:.1f}%")


if __name__ == "__main__":
    main()
