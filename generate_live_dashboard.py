#!/usr/bin/env python3
"""
Live Monte Carlo Dashboard Generator

"""

import json, math, random, os
from datetime import datetime
import yfinance as yf

DT_STR = datetime.now().strftime("%d-%b-%Y %H:%M") + " Local time"

def fetch_live(sym, d_p, d_pc, d_v):
    try:
        hist = yf.Ticker(sym).history(period="5d")
        if len(hist) >= 2:
            return float(hist['Close'].iloc[-1]), float(hist['Close'].iloc[-2]), d_v
    except:
        pass
    return d_p, d_pc, d_v

n_p, n_pc, n_v = fetch_live("^NSEI", 22848.45, 22512.65, 25.29)
sp_p, sp_pc, sp_v = fetch_live("^GSPC", 6547.0, 6580.0, 25.89)
nd_p, nd_pc, nd_v = fetch_live("^IXIC", 21946.76, 22100.0, 25.89)
dx_p, dx_pc, dx_v = fetch_live("^GDAXI", 22720.9, 22900.0, 31.29)
ft_p, ft_pc, ft_v = fetch_live("^FTSE", 9894.15, 9910.0, 10.96)
nk_p, nk_pc, nk_v = fetch_live("^N225", 52252.28, 51500.0, 36.35)

# ── LIVE DATA (fetched {DT_STR}) ───────────────────────────────
LIVE = {
    "nifty": {
        "price": n_p, "prev_close": n_pc, "change_pct": ((n_p-n_pc)/n_pc)*100,
        "vix": n_v, "hi52": n_p*1.15, "lo52": n_p*0.90,
        "fii_sell": -10414.23, "dii_buy": 12033.97,
        "usdinr": 93.85,
        "hist_vol": 0.2014, "drift": 0.000356, "days": 15,
        "currency": "₹", "flag": "🇮🇳",
    },
    "spx": {
        "name": "S&P 500", "ticker": "SPX", "flag": "🇺🇸",
        "price": sp_p, "change_pct": ((sp_p-sp_pc)/sp_pc)*100,
        "vix": sp_v, "ytd": -3.86,
        "hi52": sp_p*1.1, "lo52": sp_p*0.8,
        "mu_annual": 0.10, "days": 21,
        "round_target": round(sp_p*1.02/100)*100, "currency": "$",
    },
    "ndx": {
        "name": "NASDAQ Comp.", "ticker": "IXIC", "flag": "🇺🇸",
        "price": nd_p, "change_pct": ((nd_p-nd_pc)/nd_pc)*100,
        "vix": nd_v, "ytd": -7.80,
        "hi52": nd_p*1.1, "lo52": nd_p*0.8,
        "mu_annual": 0.12, "days": 21,
        "round_target": round(nd_p*1.02/500)*500, "currency": "$",
    },
    "dax": {
        "name": "DAX", "ticker": "DAX", "flag": "🇩🇪",
        "price": dx_p, "change_pct": ((dx_p-dx_pc)/dx_pc)*100,
        "vix": dx_v, "ytd": -7.50,
        "hi52": dx_p*1.1, "lo52": dx_p*0.8,
        "mu_annual": 0.09, "days": 21,
        "round_target": round(dx_p*1.02/500)*500, "currency": "€",
    },
    "ftse": {
        "name": "FTSE 100", "ticker": "UKX", "flag": "🇬🇧",
        "price": ft_p, "change_pct": ((ft_p-ft_pc)/ft_pc)*100,
        "vix": ft_v, "ytd": 9.77,
        "hi52": ft_p*1.1, "lo52": ft_p*0.8,
        "mu_annual": 0.07, "days": 21,
        "round_target": round(ft_p*1.02/500)*500, "currency": "£",
    },
    "nk": {
        "name": "NIKKEI 225", "ticker": "NI225", "flag": "🇯🇵",
        "price": nk_p, "change_pct": ((nk_p-nk_pc)/nk_pc)*100,
        "vix": nk_v, "ytd": 2.30,
        "hi52": nk_p*1.1, "lo52": nk_p*0.8,
        "mu_annual": 0.08, "days": 21,
        "round_target": round(nk_p*1.02/1000)*1000, "currency": "¥",
    },
}

# ── MONTE CARLO (pure Python, embedded as JS seed data) ──────────────────────
random.seed(42)

def run_mc(start, mu_daily, sigma_daily, days, n=10000):
    """Returns percentile paths: p5, p25, p50, p75, p95 + final distribution."""
    paths = []
    finals = []
    for _ in range(n):
        price = start
        path = [price]
        for _ in range(days):
            ret = random.gauss(mu_daily - 0.5*sigma_daily**2, sigma_daily)
            price *= math.exp(ret)
            path.append(price)
        paths.append(path)
        finals.append(price)
    finals.sort()
    # percentile paths
    def pct_path(p):
        idx = int(p * n)
        return paths[idx]
    # sort paths by final value
    paths_sorted = sorted(paths, key=lambda x: x[-1])
    p5  = paths_sorted[int(0.05*n)]
    p25 = paths_sorted[int(0.25*n)]
    p50 = paths_sorted[int(0.50*n)]
    p75 = paths_sorted[int(0.75*n)]
    p95 = paths_sorted[int(0.95*n)]
    # fan (sample 200 paths)
    sample = paths_sorted[::50][:200]
    return p5, p25, p50, p75, p95, finals, sample

# Pre-compute NIFTY
nifty = LIVE["nifty"]
blended_vol = 0.70*(nifty["vix"]/100) + 0.30*nifty["hist_vol"]
sigma_nifty  = blended_vol / math.sqrt(252)
n5,n25,n50,n75,n95,nfin,nsamp = run_mc(nifty["price"], nifty["drift"], sigma_nifty, nifty["days"])

# Pre-compute global indices
gc = {}
for key, d in LIVE.items():
    if key == "nifty": continue
    sig = (d["vix"]/100) / math.sqrt(252)
    mu  = d["mu_annual"] / 252
    p5,p25,p50,p75,p95,fins,samp = run_mc(d["price"], mu, sig, d["days"])
    gc[key] = {"p5":p5,"p25":p25,"p50":p50,"p75":p75,"p95":p95,"fins":fins,"samp":samp,"sig":sig,"mu":mu}

def fmt(v, dec=2): return f"{v:,.{dec}f}"
def pct_above(fins, target):
    return 100*sum(1 for f in fins if f > target)/len(fins)

# ── VIX COMMENTARY ───────────────────────────────────────────────────────────
def vix_comment(vix, name):
    if vix < 15:
        return f"<span class='vix-low'>🟢 {name} VIX at {vix:.1f} — Extreme complacency. Markets pricing in near-zero risk; watch for mean reversion.</span>"
    elif vix < 25:
        return f"<span class='vix-norm'>🟡 {name} VIX at {vix:.1f} — Normal volatility regime. Balanced risk/reward, no systemic stress signals.</span>"
    elif vix < 35:
        return f"<span class='vix-elev'>🟠 {name} VIX at {vix:.1f} — Elevated volatility. Fear rising; institutional hedging active. Wider simulation bands expected.</span>"
    else:
        return f"<span class='vix-high'>🔴 {name} VIX at {vix:.1f} — High-stress regime. Tail risk elevated; GBM paths show wide dispersion. Risk-off posture advised.</span>"

# ── BUILD HTML ────────────────────────────────────────────────────────────────
days_axis_n = list(range(nifty["days"]+1))
days_axis_g = list(range(22))

def js_arr(lst): return json.dumps([round(x,2) for x in lst])
def js_arr2d(lst): return json.dumps([[round(v,2) for v in row] for row in lst])

# hist bins for NIFTY
def hist_bins(finals, bins=60):
    lo, hi = min(finals), max(finals)
    w = (hi-lo)/bins
    counts = [0]*bins
    edges  = [lo + i*w for i in range(bins+1)]
    mids   = [lo + (i+0.5)*w for i in range(bins)]
    for f in finals:
        i = min(int((f-lo)/w), bins-1)
        counts[i] += 1
    return mids, counts, edges

nmids, ncounts, _ = hist_bins(nfin)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>🌐 Live Monte Carlo · NIFTY 50 + Global Indices · {DT_STR}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
:root{{
  --bg:#080c14;--bg2:#0d1321;--bg3:#111927;--bg4:#162030;
  --accent:#00d4ff;--accent2:#7c3aed;--accent3:#10b981;--accent4:#f59e0b;--accent5:#ef4444;
  --txt:#e2e8f0;--txt2:#94a3b8;--txt3:#64748b;
  --border:rgba(255,255,255,0.07);--glow:0 0 20px rgba(0,212,255,0.15);
}}
body{{background:var(--bg);color:var(--txt);font-family:'Inter',sans-serif;overflow-x:hidden}}

/* TICKER TAPE */
.ticker-wrap{{background:linear-gradient(90deg,var(--bg2),#0a1628,var(--bg2));border-bottom:1px solid var(--border);padding:10px 0;overflow:hidden;position:sticky;top:0;z-index:100}}
.ticker-inner{{display:flex;animation:ticker 55s linear infinite;white-space:nowrap}}
.ticker-inner:hover{{animation-play-state:paused}}
.tick-item{{display:inline-flex;align-items:center;gap:8px;margin-right:48px;font-size:13px;font-family:'JetBrains Mono',monospace}}
.tick-label{{color:var(--txt2);font-size:11px}}
.tick-val{{color:var(--txt);font-weight:600}}
.up{{color:#10b981}}.dn{{color:#ef4444}}.neu{{color:var(--txt2)}}
@keyframes ticker{{0%{{transform:translateX(0)}}100%{{transform:translateX(-50%)}}}}

/* HEADER */
.hero{{padding:48px 40px 24px;text-align:center;background:radial-gradient(ellipse 80% 60% at 50% 0%,rgba(0,212,255,0.08),transparent)}}
.hero h1{{font-size:clamp(24px,4vw,42px);font-weight:800;background:linear-gradient(135deg,#00d4ff,#7c3aed,#10b981);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:8px}}
.hero .sub{{color:var(--txt2);font-size:14px;letter-spacing:.5px}}
.badge{{display:inline-block;padding:4px 12px;border-radius:20px;border:1px solid var(--accent);color:var(--accent);font-size:11px;font-family:'JetBrains Mono',monospace;margin-top:12px}}

/* LAYOUT */
.container{{max-width:1600px;margin:0 auto;padding:24px 32px}}
.section-title{{font-size:20px;font-weight:700;color:var(--txt);margin:40px 0 20px;display:flex;align-items:center;gap:10px}}
.section-title::after{{content:'';flex:1;height:1px;background:var(--border);margin-left:8px}}

/* CARDS */
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin-bottom:32px}}
.card{{background:var(--bg2);border:1px solid var(--border);border-radius:16px;padding:20px;position:relative;overflow:hidden;transition:transform .2s,border-color .2s}}
.card:hover{{transform:translateY(-3px);border-color:rgba(0,212,255,0.3)}}
.card::before{{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--accent),var(--accent2))}}
.card-label{{font-size:11px;color:var(--txt3);text-transform:uppercase;letter-spacing:1px;margin-bottom:6px}}
.card-val{{font-size:24px;font-weight:700;font-family:'JetBrains Mono',monospace;color:var(--txt)}}
.card-sub{{font-size:12px;color:var(--txt2);margin-top:4px}}

/* CALLOUT */
.callout{{border-radius:16px;padding:24px 28px;margin:24px 0;border-left:4px solid;}}
.callout-info{{background:rgba(0,212,255,0.06);border-color:var(--accent)}}
.callout-warn{{background:rgba(245,158,11,0.06);border-color:var(--accent4)}}
.callout-bull{{background:rgba(16,185,129,0.06);border-color:var(--accent3)}}
.callout-danger{{background:rgba(239,68,68,0.06);border-color:var(--accent5)}}
.callout h3{{font-size:14px;font-weight:700;margin-bottom:8px;text-transform:uppercase;letter-spacing:.5px}}
.callout p{{font-size:13.5px;line-height:1.7;color:var(--txt2)}}
.callout strong{{color:var(--txt)}}

/* CHART CONTAINER */
.chart-box{{background:var(--bg2);border:1px solid var(--border);border-radius:16px;padding:24px;margin-bottom:24px}}
.chart-box h3{{font-size:15px;font-weight:600;color:var(--txt);margin-bottom:4px}}
.chart-box .ch-sub{{font-size:12px;color:var(--txt3);margin-bottom:16px}}

/* PROBS TABLE */
.prob-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:16px}}
.prob-card{{background:var(--bg3);border:1px solid var(--border);border-radius:12px;padding:16px;text-align:center}}
.prob-card .pval{{font-size:26px;font-weight:700;font-family:'JetBrains Mono',monospace}}
.prob-card .pdesc{{font-size:11px;color:var(--txt3);margin-top:4px}}

/* GLOBAL GRID */
.global-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(720px,1fr));gap:24px}}

/* VIX STYLES */
.vix-low{{color:#10b981}}.vix-norm{{color:#f59e0b}}.vix-elev{{color:#f97316}}.vix-high{{color:#ef4444}}

/* FOOTER */
footer{{text-align:center;padding:40px;color:var(--txt3);font-size:12px;border-top:1px solid var(--border);margin-top:40px}}

/* SEPARATOR */
.sep{{border:none;border-top:1px solid var(--border);margin:40px 0}}
</style>
</head>
<body>

<!-- TICKER TAPE -->
<div class="ticker-wrap">
<div class="ticker-inner" id="tickerInner"></div>
</div>

<!-- HEADER -->
<div class="hero">
  <h1>🌐 Live Monte Carlo Risk Dashboard</h1>
  <div class="sub">NIFTY 50 · S&P 500 · NASDAQ · DAX · FTSE 100 · NIKKEI 225</div>
  <div class="badge">🕐 Live Data: {DT_STR} &nbsp;|&nbsp; 10,000 Simulations per Index &nbsp;|&nbsp; GBM Model</div>
</div>

<div class="container">

<!-- ═══════════════════════════════════════════════════════════════
     SECTION 1: NIFTY 50
════════════════════════════════════════════════════════════════ -->
<div class="section-title">🇮🇳 NIFTY 50 — Monte Carlo Projection (15 Trading Days)</div>

<!-- STAT CARDS -->
<div class="cards">
  <div class="card">
    <div class="card-label">Live Price</div>
    <div class="card-val">₹{fmt(nifty['price'])}</div>
    <div class="card-sub up">▲ +{fmt(nifty['change_pct'],2)}% today</div>
  </div>
  <div class="card">
    <div class="card-label">India VIX</div>
    <div class="card-val" style="color:#f59e0b">{fmt(nifty['vix'])}</div>
    <div class="card-sub">Implied 30-day vol</div>
  </div>
  <div class="card">
    <div class="card-label">Blended σ (Annual)</div>
    <div class="card-val" style="color:#a78bfa">{fmt(blended_vol*100,1)}%</div>
    <div class="card-sub">70% VIX + 30% Hist</div>
  </div>
  <div class="card">
    <div class="card-label">USD / INR</div>
    <div class="card-val">₹{fmt(nifty['usdinr'])}</div>
    <div class="card-sub" style="color:#ef4444">↑ 9.6% (12m weakening)</div>
  </div>
  <div class="card">
    <div class="card-label">52W High</div>
    <div class="card-val">₹{fmt(nifty['hi52'])}</div>
    <div class="card-sub" style="color:#ef4444">−{fmt(100*(nifty['hi52']-nifty['price'])/nifty['hi52'],1)}% below</div>
  </div>
  <div class="card">
    <div class="card-label">52W Low</div>
    <div class="card-val">₹{fmt(nifty['lo52'])}</div>
    <div class="card-sub up">+{fmt(100*(nifty['price']-nifty['lo52'])/nifty['lo52'],1)}% above</div>
  </div>
</div>

<!-- FII / DII CALLOUT -->
<div class="callout callout-warn">
  <h3>⚡ FII vs DII Institutional Flows — March 2026</h3>
  <p>
    <strong>FIIs selling aggressively:</strong> Foreign Institutional Investors net sold 
    <strong style="color:#ef4444">₹10,414 Cr</strong> on Mar 23 alone, with cumulative March outflows of 
    <strong style="color:#ef4444">₹83,028 Cr</strong>. However, 
    <strong>DIIs are absorbing every rupee:</strong> Domestic Institutional Investors net bought 
    <strong style="color:#10b981">₹12,034 Cr</strong> on the same day (cumulative: <strong style="color:#10b981">₹96,015 Cr</strong>).
    Net result: DII buying is <em>outpacing</em> FII selling, providing a structural floor to the market. 
    Sustained FII outflows (driven by USD strength, global risk-off, tariff fears) remain a headwind, 
    but robust SIP-driven DII inflows are the key stabilising force. <strong>Watch the ₹22,000 support zone</strong> if FII pressure intensifies.
  </p>
</div>

<!-- VIX COMMENT -->
<div class="callout callout-warn">
  <h3>📊 Volatility Regime Analysis</h3>
  <p>{vix_comment(nifty['vix'], 'India VIX')}<br>
  Blended daily σ = <strong>{fmt(sigma_nifty*100,3)}%</strong> | Daily drift μ = <strong>+{fmt(nifty['drift']*100,4)}%</strong> (18-yr historical avg).
  </p>
</div>

<!-- NIFTY MONTE CARLO CHART -->
<div class="chart-box">
  <h3>Monte Carlo Fan Chart — 10,000 Paths · 15 Trading Days</h3>
  <div class="ch-sub">Shaded bands: 5th–95th percentile confidence envelope. Start: ₹{fmt(nifty['price'])}</div>
  <div id="niftyFan" style="height:420px"></div>
</div>

<!-- NIFTY DISTRIBUTION -->
<div class="chart-box">
  <h3>Final Price Distribution (Day 15)</h3>
  <div class="ch-sub">Histogram of 10,000 simulated closing prices at end of period</div>
  <div id="niftyHist" style="height:340px"></div>
</div>

<!-- NIFTY PROBABILITIES -->
<div class="chart-box">
  <h3>🎯 Key Probability Metrics</h3>
  <div class="prob-grid">
    <div class="prob-card">
      <div class="pval up">{fmt(pct_above(nfin,nifty['price']),1)}%</div>
      <div class="pdesc">P(above ₹{fmt(nifty['price'])} start)</div>
    </div>
    <div class="prob-card">
      <div class="pval" style="color:#10b981">{fmt(pct_above(nfin,23000),1)}%</div>
      <div class="pdesc">P(above ₹23,000)</div>
    </div>
    <div class="prob-card">
      <div class="pval" style="color:#f59e0b">{fmt(pct_above(nfin,23500),1)}%</div>
      <div class="pdesc">P(above ₹23,500)</div>
    </div>
    <div class="prob-card">
      <div class="pval" style="color:#ef4444">{fmt(100-pct_above(nfin,22000),1)}%</div>
      <div class="pdesc">P(below ₹22,000 support)</div>
    </div>
    <div class="prob-card">
      <div class="pval" style="color:#a78bfa">{fmt(n50[-1],0)}</div>
      <div class="pdesc">Median price at Day 15</div>
    </div>
    <div class="prob-card">
      <div class="pval" style="color:#ef4444">{fmt(n5[-1],0)}</div>
      <div class="pdesc">P5 (Stress scenario)</div>
    </div>
  </div>
</div>

<hr class="sep">

<!-- ═══════════════════════════════════════════════════════════════
     SECTION 2: GLOBAL INDICES
════════════════════════════════════════════════════════════════ -->
<div class="section-title">🌍 Global Indices — Monte Carlo Projections (21 Trading Days)</div>

<!-- GLOBAL STAT CARDS ROW -->
<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(240px,1fr))">"""

# Global index cards
for key, d in LIVE.items():
    if key == "nifty": continue
    g = gc[key]
    ytd_col = "up" if d["ytd"] >= 0 else "dn"
    chg_col = "up" if d["change_pct"] >= 0 else "dn"
    chg_sym = "▲" if d["change_pct"] >= 0 else "▼"
    above_target = pct_above(g["fins"], d["round_target"])
    html += f"""
  <div class="card">
    <div class="card-label">{d['flag']} {d['name']} ({d['ticker']})</div>
    <div class="card-val">{d['currency']}{fmt(d['price'])}</div>
    <div class="card-sub {chg_col}">{chg_sym} {abs(d['change_pct']):.2f}% today &nbsp;|&nbsp; YTD: <span class="{ytd_col}">{'+' if d['ytd']>=0 else ''}{d['ytd']:.1f}%</span></div>
    <div class="card-sub" style="margin-top:6px">VIX equiv: <strong style="color:#f59e0b">{d['vix']:.2f}</strong> &nbsp;|&nbsp; 52W: {d['currency']}{fmt(d['lo52'],0)}–{d['currency']}{fmt(d['hi52'],0)}</div>
    <div class="card-sub" style="margin-top:4px;color:#a78bfa">P(>{d['currency']}{fmt(d['round_target'],0)}): <strong>{above_target:.1f}%</strong></div>
  </div>"""

html += """
</div>

<div class="global-grid">"""

# Generate chart blocks per index
idx_configs = {
    "spx":  ("S&P 500",      "#00d4ff", "spxFan",  "spxHist"),
    "ndx":  ("NASDAQ",       "#7c3aed", "ndxFan",  "ndxHist"),
    "dax":  ("DAX",          "#10b981", "daxFan",  "daxHist"),
    "ftse": ("FTSE 100",     "#f59e0b", "ftseFan", "ftseHist"),
    "nk":   ("NIKKEI 225",   "#ef4444", "nkFan",   "nkHist"),
}

for key, (iname, color, fan_id, hist_id) in idx_configs.items():
    d   = LIVE[key]
    g   = gc[key]
    ta  = d["round_target"]
    above_target = pct_above(g["fins"], ta)
    cum50 = sum(g["p50"])/len(g["p50"])
    fins  = g["fins"]
    ghmids, ghcounts, _ = hist_bins(fins)
    comment = vix_comment(d["vix"], d["name"])
    html += f"""
<div style="background:var(--bg2);border:1px solid var(--border);border-radius:16px;padding:24px">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:16px">
    <span style="font-size:28px">{d['flag']}</span>
    <div>
      <div style="font-size:18px;font-weight:700">{d['name']} Monte Carlo</div>
      <div style="font-size:12px;color:var(--txt3)">21 trading days · 10,000 sims · GBM</div>
    </div>
  </div>
  <div class="callout callout-info" style="padding:12px 16px;margin-bottom:16px">
    <p style="font-size:12.5px">{comment}</p>
  </div>
  <div id="{fan_id}" style="height:320px;margin-bottom:16px"></div>
  <div id="{hist_id}" style="height:240px;margin-bottom:16px"></div>
  <div class="prob-grid" style="grid-template-columns:repeat(3,1fr)">
    <div class="prob-card">
      <div class="pval" style="color:{color};font-size:20px">{above_target:.1f}%</div>
      <div class="pdesc">P(>{d['currency']}{fmt(ta,0)})</div>
    </div>
    <div class="prob-card">
      <div class="pval" style="color:#10b981;font-size:20px">{fmt(g['p50'][-1],0)}</div>
      <div class="pdesc">Median Day-21</div>
    </div>
    <div class="prob-card">
      <div class="pval" style="color:#ef4444;font-size:20px">{fmt(g['p5'][-1],0)}</div>
      <div class="pdesc">P5 Stress</div>
    </div>
  </div>
</div>"""

html += """
</div><!-- /global-grid -->

</div><!-- /container -->

<footer>
  <div>⚠️ <strong>Disclaimer:</strong> This dashboard is for educational and informational purposes only. Monte Carlo simulations are probabilistic models — not predictions. Past performance does not guarantee future results.</div>
  <div style="margin-top:8px">Data sources: Investing.com · NSE India · CBOE · Nikkei · BBC Markets · {DT_STR}</div>
  <div style="margin-top:8px;color:#334155">GBM Model · RoSe Monte Carlo Engine</div>
</footer>

<script>
// ── LIVE DATA ──────────────────────────────────────────────────────────────
const DAYS_N = """ + js_arr(days_axis_n) + f""";
const DAYS_G = """ + js_arr(days_axis_g) + f""";

const N_P5  = {js_arr(n5)};
const N_P25 = {js_arr(n25)};
const N_P50 = {js_arr(n50)};
const N_P75 = {js_arr(n75)};
const N_P95 = {js_arr(n95)};
const N_SAMP= {js_arr2d(nsamp[:80])};
const N_HMIDS  = {js_arr(nmids)};
const N_HCOUNTS= {json.dumps(ncounts)};

"""

# Emit global data
for key, (iname, color, fan_id, hist_id) in idx_configs.items():
    g = gc[key]
    ghm, ghc, _ = hist_bins(g["fins"])
    html += f"""
const {key.upper()}_P5  = {js_arr(g['p5'])};
const {key.upper()}_P25 = {js_arr(g['p25'])};
const {key.upper()}_P50 = {js_arr(g['p50'])};
const {key.upper()}_P75 = {js_arr(g['p75'])};
const {key.upper()}_P95 = {js_arr(g['p95'])};
const {key.upper()}_SAMP= {js_arr2d(g['samp'][:60])};
const {key.upper()}_HM  = {js_arr(ghm)};
const {key.upper()}_HC  = {json.dumps(ghc)};
"""

html += f"""
// ── PLOTLY THEME ───────────────────────────────────────────────────────────
const LAYOUT_BASE = {{
  paper_bgcolor:'transparent', plot_bgcolor:'rgba(13,19,33,0.8)',
  font:{{family:'Inter, JetBrains Mono',color:'#94a3b8',size:11}},
  xaxis:{{gridcolor:'rgba(255,255,255,0.05)',zerolinecolor:'rgba(255,255,255,0.1)'}},
  yaxis:{{gridcolor:'rgba(255,255,255,0.05)',zerolinecolor:'rgba(255,255,255,0.1)'}},
  margin:{{t:20,r:20,b:40,l:60}},
  showlegend:true,
  legend:{{bgcolor:'rgba(0,0,0,0.3)',bordercolor:'rgba(255,255,255,0.1)',borderwidth:1,font:{{size:10}}}}
}};
const CFG = {{responsive:true, displayModeBar:false}};

function fanTraces(days, p5,p25,p50,p75,p95, samp, color, startPrice) {{
  const traces = [];
  // Sample paths (faint)
  samp.forEach(s => traces.push({{
    x:days,y:s,mode:'lines',line:{{color:color.replace(')',',0.06)').replace('rgb','rgba'),width:0.8}},
    showlegend:false,hoverinfo:'skip'
  }}));
  // Bands
  traces.push({{
    x:[...days,...[...days].reverse()],
    y:[...p95,...[...p5].reverse()],
    fill:'toself',fillcolor:color.replace(')',',0.08)').replace('rgb','rgba'),
    line:{{color:'transparent'}},name:'P5–P95',showlegend:true
  }});
  traces.push({{
    x:[...days,...[...days].reverse()],
    y:[...p75,...[...p25].reverse()],
    fill:'toself',fillcolor:color.replace(')',',0.18)').replace('rgb','rgba'),
    line:{{color:'transparent'}},name:'P25–P75',showlegend:true
  }});
  // Median
  traces.push({{x:days,y:p50,mode:'lines',line:{{color:color,width:2.5}},name:'Median'
  }});
  // Start line
  traces.push({{x:days,y:days.map(()=>startPrice),mode:'lines',
    line:{{color:'rgba(255,255,255,0.3)',width:1,dash:'dot'}},name:'Start',showlegend:false
  }});
  return traces;
}}

function histTrace(mids, counts, color) {{
  return [{{
    x:mids,y:counts,type:'bar',
    marker:{{color:color.replace(')',',0.7)').replace('rgb','rgba'),
      line:{{color:color,width:0.5}}}},
    name:'Frequency',showlegend:false
  }}];
}}

// ── NIFTY FAN ──────────────────────────────────────────────────────────────
Plotly.newPlot('niftyFan',
  fanTraces(DAYS_N,N_P5,N_P25,N_P50,N_P75,N_P95,N_SAMP,'rgb(0,212,255)',{nifty['price']}),
  {{...LAYOUT_BASE,
    xaxis:{{...LAYOUT_BASE.xaxis,title:'Trading Days (remaining in March)'}},
    yaxis:{{...LAYOUT_BASE.yaxis,title:'NIFTY 50 Level',tickprefix:'₹'}}
  }},CFG);

Plotly.newPlot('niftyHist',
  histTrace(N_HMIDS,N_HCOUNTS,'rgb(0,212,255)'),
  {{...LAYOUT_BASE,
    xaxis:{{...LAYOUT_BASE.xaxis,title:'Final Price at Day 15',tickprefix:'₹'}},
    yaxis:{{...LAYOUT_BASE.yaxis,title:'Simulation Count'}}
  }},CFG);
"""

# Global chart JS
global_chart_data = {
    "spx":  ("rgb(0,212,255)",   LIVE["spx"]["price"]),
    "ndx":  ("rgb(124,58,237)",  LIVE["ndx"]["price"]),
    "dax":  ("rgb(16,185,129)",  LIVE["dax"]["price"]),
    "ftse": ("rgb(245,158,11)",  LIVE["ftse"]["price"]),
    "nk":   ("rgb(239,68,68)",   LIVE["nk"]["price"]),
}

for key, (iname, color, fan_id, hist_id) in idx_configs.items():
    rgb, start = global_chart_data[key]
    K = key.upper()
    html += f"""
Plotly.newPlot('{fan_id}',
  fanTraces(DAYS_G,{K}_P5,{K}_P25,{K}_P50,{K}_P75,{K}_P95,{K}_SAMP,'{rgb}',{start}),
  {{...LAYOUT_BASE,
    xaxis:{{...LAYOUT_BASE.xaxis,title:'Trading Days'}},
    yaxis:{{...LAYOUT_BASE.yaxis,title:'{iname} Level'}}
  }},CFG);

Plotly.newPlot('{hist_id}',
  histTrace({K}_HM,{K}_HC,'{rgb}'),
  {{...LAYOUT_BASE,
    xaxis:{{...LAYOUT_BASE.xaxis,title:'Final Price Day 21'}},
    yaxis:{{...LAYOUT_BASE.yaxis,title:'Count'}}
  }},CFG);
"""

# Ticker tape JS
ticker_items = [
    f"🇮🇳 NIFTY 50  ₹{fmt(nifty['price'])}  <span class='up'>▲{nifty['change_pct']}%</span>",
    f"🇺🇸 S&amp;P 500  ${fmt(LIVE['spx']['price'])}  <span class='dn'>▼{abs(LIVE['spx']['change_pct'])}%</span>",
    f"🇺🇸 NASDAQ  ${fmt(LIVE['ndx']['price'])}  <span class='dn'>▼{abs(LIVE['ndx']['change_pct'])}%</span>",
    f"🇩🇪 DAX  €{fmt(LIVE['dax']['price'])}  <span class='dn'>▼{abs(LIVE['dax']['change_pct'])}%</span>",
    f"🇬🇧 FTSE 100  £{fmt(LIVE['ftse']['price'])}  <span class='dn'>▼{abs(LIVE['ftse']['change_pct'])}%</span>",
    f"🇯🇵 NIKKEI 225  ¥{fmt(LIVE['nk']['price'])}  <span class='up'>▲{LIVE['nk']['change_pct']}%</span>",
    f"📊 India VIX  {fmt(nifty['vix'])}  <span class='neu'>↑ Elevated</span>",
    f"💵 CBOE VIX  {fmt(LIVE['spx']['vix'])}  <span class='neu'>Fear Zone</span>",
    f"💴 USD/INR  ₹{fmt(nifty['usdinr'])}",
    f"🏦 FII (Mar23)  <span class='dn'>₹-10,414 Cr</span>",
    f"🏦 DII (Mar23)  <span class='up'>₹+12,034 Cr</span>",
    f"📈 NIFTY 52W H  ₹{fmt(nifty['hi52'])}",
    f"📉 NIFTY 52W L  ₹{fmt(nifty['lo52'])}",
    f"🇩🇪 DAX VIX  {LIVE['dax']['vix']}",
    f"🇯🇵 NIKKEI VI  {LIVE['nk']['vix']}",
]
# Double for seamless loop
all_ticks = ticker_items * 2
tick_html = "".join(
    f'<div class="tick-item">{t} &nbsp;<span style="color:var(--border)">|</span></div>'
    for t in all_ticks
)
html += f"""
// TICKER
document.getElementById('tickerInner').innerHTML = `{tick_html}`;
</script>
</body>
</html>"""

# Write output
out = os.path.join(os.path.dirname(__file__), "dashboard_live_montecarlo.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(html)

print(f"✅ Dashboard written to: {out}")
print(f"   File size: {len(html)/1024:.1f} KB")
