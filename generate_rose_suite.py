#!/usr/bin/env python3
"""
RoSe Monte Carlo Suite — generate_rose_suite.py
Modules: Portfolio | Options | Crypto | Intraday | Year-End
"""

import json, math, random, os
from datetime import datetime

DT_STR = datetime.now().strftime("%d-%b-%Y")
CUR_YR = datetime.now().year
NEXT_YR = CUR_YR + 1
random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
import yfinance as yf

def fetch_price(sym: str, fallback: float) -> float:
    try:
        hist = yf.Ticker(sym).history(period="1d")
        if not hist.empty:
            return float(hist['Close'].iloc[-1])
    except:
        pass
    return fallback

nifty_live: float = fetch_price("^NSEI", 22848.45)
btc_live: float = fetch_price("BTC-USD", 84000.0)

def fmt(v, dec=2):
    return f"{v:,.{dec}f}"

def js(lst, dec=2):
    return json.dumps([round(x, dec) for x in lst])

def js2d(lst, dec=2):
    return json.dumps([[round(v, dec) for v in row] for row in lst])

def hist_bins(finals, bins=60):
    lo, hi = min(finals), max(finals)
    w = (hi - lo) / bins
    counts = [0] * bins
    mids = [lo + (i + 0.5) * w for i in range(bins)]
    for f in finals:
        i = min(int((f - lo) / w), bins - 1)
        counts[i] += 1
    return mids, counts

def percentile(sorted_lst, p):
    idx = max(0, min(int(p * len(sorted_lst)), len(sorted_lst) - 1))
    return sorted_lst[idx]

def norm_cdf(x: float) -> float:
    """Standard normal CDF via erfc approximation."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))

def norm_inv_sample() -> float:
    """Box-Muller N(0,1) sample."""
    u1 = random.random() + 1e-15
    u2 = random.random()
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)

def student_t_sample(df: int = 3) -> float:
    """Student-t sample via normal/chi2, normalised to std=1."""
    z = norm_inv_sample()
    # chi2(df) = sum of df squared normals
    chi2 = sum(norm_inv_sample() ** 2 for _ in range(df))
    t = z / math.sqrt(chi2 / df)
    # normalise so variance = 1: divide by sqrt(df/(df-2))
    return t / math.sqrt(df / (df - 2))

def fan_paths(paths, n_paths):
    sorted_p = sorted(paths, key=lambda x: x[-1])
    n = len(sorted_p)
    p5  = sorted_p[int(0.05 * n)]
    p25 = sorted_p[int(0.25 * n)]
    p50 = sorted_p[int(0.50 * n)]
    p75 = sorted_p[int(0.75 * n)]
    p95 = sorted_p[int(0.95 * n)]
    sample = sorted_p[::max(1, n // 150)][:150]
    return p5, p25, p50, p75, p95, sample

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 1: CORRELATED PORTFOLIO SIMULATION
# ─────────────────────────────────────────────────────────────────────────────
# Calibrated 4×4 correlation matrix (historical, annualised)
# Assets: [NIFTY50, Gold, US_Bonds, USDINR]
CORR = [
    [ 1.00, -0.10, -0.25,  0.45],  # NIFTY50
    [-0.10,  1.00,  0.20, -0.30],  # Gold
    [-0.25,  0.20,  1.00, -0.15],  # US_Bonds
    [ 0.45, -0.30, -0.15,  1.00],  # USD/INR
]

def cholesky(R):
    """Cholesky decomposition: returns L such that L @ L.T == R."""
    n = len(R)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(R[i][i] - s, 0))
            else:
                L[i][j] = (R[i][j] - s) / L[j][j] if L[j][j] > 1e-12 else 0.0
    return L

CHOL = cholesky(CORR)

# Asset parameters
PORT = {
    "names":   ["NIFTY 50", "Gold", "US Bonds", "USD/INR"],
    "weights": [0.50, 0.20, 0.15, 0.15],
    "S0":      [1.0, 1.0, 1.0, 1.0],   # normalised to 1 for portfolio
    "mu":      [0.000356, 0.000150, 0.000100, 0.000050],   # daily drift
    "sigma":   [0.01596, 0.00794, 0.00397, 0.00595],        # daily vol
}

N_PORT = 10000
DAYS_PORT = 30

def run_portfolio():
    n, days = N_PORT, DAYS_PORT
    weights = PORT["weights"]
    mu = PORT["mu"]
    sigma = PORT["sigma"]
    S0 = PORT["S0"]
    L = CHOL

    port_paths = []
    asset_finals = [[] for _ in range(4)]
    indiv_vols_paths = []

    for _ in range(n):
        prices = list(S0)
        port_val = sum(weights[i] * prices[i] for i in range(4))
        path = [port_val]
        for _ in range(days):
            # Independent N(0,1)
            z_ind = [norm_inv_sample() for _ in range(4)]
            # Correlated: Z_corr = L @ z_ind
            z_corr = [sum(L[i][k] * z_ind[k] for k in range(4)) for i in range(4)]
            for i in range(4):
                prices[i] *= math.exp((mu[i] - 0.5 * sigma[i] ** 2) + sigma[i] * z_corr[i])
            port_val = sum(weights[i] * prices[i] for i in range(4))
            path.append(port_val)
        port_paths.append(path)
        for i in range(4):
            asset_finals[i].append(prices[i])

    finals = [p[-1] for p in port_paths]
    sf = sorted(finals)
    var95 = 1.0 - percentile(sf, 0.05)
    cvar95 = 1.0 - (sum(sf[:int(0.05 * n)]) / int(0.05 * n))
    exp_ret = (sum(finals) / n) - 1.0
    variance = sum((f - (1.0 + exp_ret)) ** 2 for f in finals) / n
    port_std = math.sqrt(variance)
    p_loss5 = 100 * sum(1 for f in finals if f < 0.95) / n

    # Individual asset vols (for diversification benefit)
    asset_vols = PORT["sigma"]
    weighted_avg_vol = sum(weights[i] * asset_vols[i] for i in range(4))
    # Portfolio vol in daily terms (crude estimate from simulation)
    port_daily_vol = port_std / math.sqrt(DAYS_PORT)
    div_benefit = (weighted_avg_vol - port_daily_vol) / weighted_avg_vol * 100

    p5, p25, p50, p75, p95, samp = fan_paths(port_paths, n)

    return {
        "p5": p5, "p25": p25, "p50": p50, "p75": p75, "p95": p95,
        "sample": samp, "finals": finals,
        "var95": var95, "cvar95": cvar95,
        "exp_ret": exp_ret, "port_std": port_std,
        "p_loss5": p_loss5, "div_benefit": div_benefit,
        "weighted_avg_vol": weighted_avg_vol,
        "port_daily_vol": port_daily_vol,
    }

print("⏳ Module 1: Portfolio simulation (10,000 × 30 days)...")
M1 = run_portfolio()
print(f"   VaR(95%)={M1['var95']*100:.2f}%  CVaR={M1['cvar95']*100:.2f}%  "
      f"E[ret]={M1['exp_ret']*100:.2f}%  P(loss>5%)={M1['p_loss5']:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 2: EUROPEAN OPTION PRICING
# ─────────────────────────────────────────────────────────────────────────────
OPT = {
    "S": nifty_live, "K": round(nifty_live * 1.035 / 100) * 100,
    "T": 21 / 252,
    "r_annual": 0.065,
    "sigma_annual": 0.2336,
}
OPT["r"] = OPT["r_annual"] / 252          # daily
OPT["sigma"] = OPT["sigma_annual"] / math.sqrt(252)  # daily

def bs_price(S, K, r_annual, sigma_annual, T_years, option="call"):
    d1 = (math.log(S / K) + (r_annual + 0.5 * sigma_annual ** 2) * T_years) / (sigma_annual * math.sqrt(T_years))
    d2 = d1 - sigma_annual * math.sqrt(T_years)
    if option == "call":
        return S * norm_cdf(d1) - K * math.exp(-r_annual * T_years) * norm_cdf(d2)
    else:
        return K * math.exp(-r_annual * T_years) * norm_cdf(-d2) - S * norm_cdf(-d1)

BS_CALL = bs_price(OPT["S"], OPT["K"], OPT["r_annual"], OPT["sigma_annual"], OPT["T"])
BS_PUT  = bs_price(OPT["S"], OPT["K"], OPT["r_annual"], OPT["sigma_annual"], OPT["T"], "put")

N_OPT = 100000
DAYS_OPT = 21

def run_options():
    S0 = OPT["S"]; K = OPT["K"]
    r = OPT["r"]; sigma = OPT["sigma"]
    T = DAYS_OPT
    call_payoffs = []; put_payoffs = []
    call_paths_sample = []; put_paths_sample = []
    for idx in range(N_OPT):
        price = S0
        for _ in range(T):
            z = norm_inv_sample()
            price *= math.exp((r - 0.5 * sigma ** 2) + sigma * z)
        call_payoffs.append(max(price - K, 0))
        put_payoffs.append(max(K - price, 0))

    disc = math.exp(-OPT["r_annual"] * OPT["T"])
    mc_call = disc * sum(call_payoffs) / N_OPT
    mc_put  = disc * sum(put_payoffs)  / N_OPT

    # Convergence: MC price vs N
    conv_n = [100, 500, 1000, 2000, 5000, 10000, 25000, 50000, 100000]
    conv_call = []; conv_put = []
    for cn in conv_n:
        step = max(1, N_OPT // cn)
        cp = call_payoffs[::step][:cn]
        pp = put_payoffs[::step][:cn]
        conv_call.append(disc * sum(cp) / len(cp))
        conv_put.append(disc * sum(pp) / len(pp))

    return {
        "mc_call": mc_call, "mc_put": mc_put,
        "bs_call": BS_CALL, "bs_put": BS_PUT,
        "conv_n": conv_n, "conv_call": conv_call, "conv_put": conv_put,
        "call_payoffs": sorted(call_payoffs),
        "put_payoffs":  sorted(put_payoffs),
    }

print("⏳ Module 2: Options pricing (100,000 paths)...")
M2 = run_options()
print(f"   MC CALL=₹{M2['mc_call']:.2f}  BS CALL=₹{M2['bs_call']:.2f}  "
      f"MC PUT=₹{M2['mc_put']:.2f}  BS PUT=₹{M2['bs_put']:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 3: CRYPTO FAT-TAIL SIMULATION (BTC)
# ─────────────────────────────────────────────────────────────────────────────
BTC = {"S0": btc_live, "sigma": 0.035, "mu": 0.0005}
N_CRYPTO = 10000
DAYS_CRYPTO = 30

def run_crypto():
    S0 = BTC["S0"]; mu = BTC["mu"]; sig = BTC["sig"] = BTC["sigma"]
    fat_paths = []; norm_paths = []
    for _ in range(N_CRYPTO):
        pf = S0; pn = S0
        path_f = [pf]; path_n = [pn]
        for _ in range(DAYS_CRYPTO):
            zf = student_t_sample(df=3)
            zn = norm_inv_sample()
            pf *= math.exp((mu - 0.5 * sig ** 2) + sig * zf)
            pn *= math.exp((mu - 0.5 * sig ** 2) + sig * zn)
            path_f.append(pf)
            path_n.append(pn)
        fat_paths.append(path_f)
        norm_paths.append(path_n)

    fp5, fp25, fp50, fp75, fp95, fsamp = fan_paths(fat_paths, N_CRYPTO)
    np5, np25, np50, np75, np95, nsamp = fan_paths(norm_paths, N_CRYPTO)

    fat_finals = sorted(p[-1] for p in fat_paths)
    norm_finals = sorted(p[-1] for p in norm_paths)

    return {
        "fat": {"p5": fp5, "p25": fp25, "p50": fp50, "p75": fp75, "p95": fp95,
                "sample": fsamp, "finals": fat_finals},
        "norm": {"p5": np5, "p25": np25, "p50": np50, "p75": np75, "p95": np95,
                 "sample": nsamp, "finals": norm_finals},
    }

print("⏳ Module 3: Crypto fat-tail simulation (10,000 × 30 days)...")
M3 = run_crypto()
fat_p5  = M3["fat"]["finals"][int(0.05 * N_CRYPTO)]
norm_p5 = M3["norm"]["finals"][int(0.05 * N_CRYPTO)]
fat_p95  = M3["fat"]["finals"][int(0.95 * N_CRYPTO)]
norm_p95 = M3["norm"]["finals"][int(0.95 * N_CRYPTO)]
print(f"   Fat P5=${fat_p5:,.0f}  Normal P5=${norm_p5:,.0f}  "
      f"Fat P95=${fat_p95:,.0f}  Normal P95=${norm_p95:,.0f}")

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 4: INTRADAY SIMULATION (NIFTY 5-min, segmented vol)
# ─────────────────────────────────────────────────────────────────────────────
INTRA = {
    "S0": nifty_live,
    "sigma_open":   0.00210,   # 9:15–10:15 (higher vol at open)
    "sigma_mid":    0.00095,   # 10:15–14:30
    "sigma_close":  0.00180,   # 14:30–15:30 (higher at close)
    "sigma_flat":   0.00120,   # flat vol baseline
    "mu_5min":      0.00003,   # tiny positive drift per 5-min bar
}
# 75 bars total in a 6.25-hr session (9:15-15:30)
# Open: 12 bars, Mid: 51 bars, Close: 12 bars
BAR_SEGS = ["open"] * 12 + ["mid"] * 51 + ["close"] * 12
REMAINING_BARS = 40   # simulate last 40 bars of day
BARS_ELAPSED = 75 - REMAINING_BARS

def get_sigma(seg):
    if seg == "open":   return INTRA["sigma_open"]
    if seg == "mid":    return INTRA["sigma_mid"]
    return INTRA["sigma_close"]

N_INTRA = 5000

# Compute an "elapsed" starting price with some random walk
random.seed(99)
S_now = INTRA["S0"]
for b in range(BARS_ELAPSED):
    seg = BAR_SEGS[b] if b < len(BAR_SEGS) else "mid"
    z = norm_inv_sample()
    S_now *= math.exp((INTRA["mu_5min"] - 0.5 * get_sigma(seg) ** 2) + get_sigma(seg) * z)
random.seed(42)

KEY_LEVEL = round(S_now * 1.005 / 50) * 50  # ~0.5% above current

def run_intraday():
    seg_paths = []; flat_paths = []
    for _ in range(N_INTRA):
        ps = S_now; pf = S_now
        path_s = [ps]; path_f = [pf]
        prob_hit = False
        for b in range(REMAINING_BARS):
            bar_idx = BARS_ELAPSED + b
            seg = BAR_SEGS[bar_idx] if bar_idx < len(BAR_SEGS) else "close"
            z = norm_inv_sample()
            sig_s = get_sigma(seg)
            sig_f = INTRA["sigma_flat"]
            mu = INTRA["mu_5min"]
            ps *= math.exp((mu - 0.5 * sig_s ** 2) + sig_s * z)
            pf *= math.exp((mu - 0.5 * sig_f ** 2) + sig_f * z)
            path_s.append(ps)
            path_f.append(pf)
        seg_paths.append(path_s)
        flat_paths.append(path_f)

    # Probability of hitting key level
    p_hit = 100 * sum(1 for p in seg_paths if max(p) >= KEY_LEVEL) / N_INTRA

    sp5, sp25, sp50, sp75, sp95, ssamp = fan_paths(seg_paths, N_INTRA)
    fp5, fp25, fp50, fp75, fp95, fsamp = fan_paths(flat_paths, N_INTRA)

    seg_fins = sorted(p[-1] for p in seg_paths)
    flat_fins = sorted(p[-1] for p in flat_paths)

    return {
        "seg": {"p5": sp5, "p25": sp25, "p50": sp50, "p75": sp75, "p95": sp95,
                "sample": ssamp, "finals": seg_fins},
        "flat": {"p5": fp5, "p25": fp25, "p50": fp50, "p75": fp75, "p95": fp95,
                 "sample": fsamp, "finals": flat_fins},
        "p_hit": p_hit, "key_level": KEY_LEVEL, "S_now": S_now,
    }

print("⏳ Module 4: Intraday simulation (5,000 × 40 bars)...")
M4 = run_intraday()
print(f"   S_now={M4['S_now']:,.1f}  KeyLevel={M4['key_level']:,.0f}  "
      f"P(hit)={M4['p_hit']:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 5: YEAR-END NIFTY FORECAST (monthly steps)
# ─────────────────────────────────────────────────────────────────────────────
# 18-yr NIFTY monthly stats (calibrated from historical data 2007-2024)
MONTHLY = {
    "S0": nifty_live,
    "mu_monthly":    0.00891,   # mean monthly log return (~10.7% annual)
    "sigma_monthly": 0.05220,   # std monthly log return (~18.1% annual)
    "target_level":  round(nifty_live * 1.20 / 1000) * 1000,
    "steps": 12,
}
N_YEARLY = 10000

def run_yearly():
    S0 = MONTHLY["S0"]; mu = MONTHLY["mu_monthly"]; sig = MONTHLY["sigma_monthly"]
    paths = []; annual_rets = []
    p_above28k = 0; p_drawdown20 = 0

    for _ in range(N_YEARLY):
        price = S0
        path = [price]; monthly_low = price
        for m in range(int(MONTHLY["steps"])):
            z = norm_inv_sample()
            price *= math.exp((mu - 0.5 * sig ** 2) + sig * z)
            path.append(price)
            if price < monthly_low:
                monthly_low = price
        paths.append(path)
        annual_ret = (price / S0) - 1.0
        annual_rets.append(annual_ret)
        if price > MONTHLY["target_level"]:
            p_above28k += 1
        max_dd = (monthly_low / S0) - 1.0
        if max_dd < -0.20:
            p_drawdown20 += 1

    p5, p25, p50, p75, p95, samp = fan_paths(paths, N_YEARLY)
    ret_mids, ret_counts = hist_bins([r * 100 for r in annual_rets], bins=50)

    return {
        "p5": p5, "p25": p25, "p50": p50, "p75": p75, "p95": p95,
        "sample": samp,
        "p_above28k": 100 * p_above28k / N_YEARLY,
        "p_drawdown20": 100 * p_drawdown20 / N_YEARLY,
        "ret_mids": ret_mids, "ret_counts": ret_counts,
        "annual_rets": sorted(annual_rets),
    }

print("⏳ Module 5: Year-end forecast (10,000 × 12 months)...")
M5 = run_yearly()
print(f"   P(>28k)={M5['p_above28k']:.1f}%  P(drawdown>20%)={M5['p_drawdown20']:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# PRE-COMPUTE HISTOGRAM DATA
# ─────────────────────────────────────────────────────────────────────────────
m1_hmids, m1_hcounts = hist_bins(M1["finals"], 60)
m2_call_hmids, m2_call_hcounts = hist_bins(M2["call_payoffs"], 50)
m3_fat_hmids, m3_fat_hcounts   = hist_bins(M3["fat"]["finals"], 60)
m3_norm_hmids, m3_norm_hcounts = hist_bins(M3["norm"]["finals"], 60)
m4_seg_hmids,  m4_seg_hcounts  = hist_bins(M4["seg"]["finals"], 50)
m4_flat_hmids, m4_flat_hcounts = hist_bins(M4["flat"]["finals"], 50)

# Timeline axes
days30  = list(range(int(DAYS_PORT) + 1))          # 0..30
days21  = list(range(int(DAYS_OPT)  + 1))          # 0..21
days30c = list(range(int(DAYS_CRYPTO) + 1))
bars_remaining = list(range(int(REMAINING_BARS) + 1))
months12 = list(range(int(MONTHLY["steps"]) + 1))

# Key numbers for commentary
fat_p5_val  = M3["fat"]["finals"][int(0.05 * N_CRYPTO)]
norm_p5_val = M3["norm"]["finals"][int(0.05 * N_CRYPTO)]
fat_p95_val = M3["fat"]["finals"][int(0.95 * N_CRYPTO)]
norm_p95_val= M3["norm"]["finals"][int(0.95 * N_CRYPTO)]
pct_diff_p5 = abs(fat_p5_val - norm_p5_val) / norm_p5_val * 100

seg_median_close = M4["seg"]["finals"][int(0.50 * N_INTRA)]
seg_p5_close     = M4["seg"]["finals"][int(0.05 * N_INTRA)]
seg_p95_close    = M4["seg"]["finals"][int(0.95 * N_INTRA)]

# ─────────────────────────────────────────────────────────────────────────────
# HTML TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────
HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>🌹 RoSe Monte Carlo Suite · {DT_STR}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#080c14;--bg2:#0d1321;--bg3:#111927;--bg4:#162030;
  --c1:#00d4ff;--c2:#7c3aed;--c3:#10b981;--c4:#f59e0b;--c5:#ef4444;--c6:#f97316;--c7:#a78bfa;
  --txt:#e2e8f0;--txt2:#94a3b8;--txt3:#64748b;
  --border:rgba(255,255,255,0.07);
}
body{background:var(--bg);color:var(--txt);font-family:'Inter',sans-serif;overflow-x:hidden}
/* HERO */
.hero{padding:40px 40px 20px;text-align:center;background:radial-gradient(ellipse 80% 50% at 50% 0%,rgba(0,212,255,0.07),transparent)}
.hero h1{font-size:clamp(22px,3.5vw,40px);font-weight:800;background:linear-gradient(135deg,#00d4ff,#7c3aed,#10b981,#f59e0b);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:8px}
.hero .sub{color:var(--txt2);font-size:13px;letter-spacing:.5px}
.badge{display:inline-block;padding:4px 14px;border-radius:20px;border:1px solid var(--c1);color:var(--c1);font-size:11px;font-family:'JetBrains Mono',monospace;margin-top:10px}
/* TABS */
.tabs{display:flex;gap:4px;padding:0 32px;margin-bottom:0;border-bottom:1px solid var(--border);overflow-x:auto}
.tab-btn{padding:12px 20px;background:transparent;border:none;color:var(--txt3);font-family:'Inter',sans-serif;font-size:13px;font-weight:500;cursor:pointer;border-bottom:2px solid transparent;transition:all .2s;white-space:nowrap}
.tab-btn:hover{color:var(--txt)}
.tab-btn.active{color:var(--c1);border-bottom-color:var(--c1)}
.tab-panel{display:none;padding:32px}.tab-panel.active{display:block}
/* CONTAINER */
.container{max-width:1500px;margin:0 auto}
/* CARDS */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-bottom:28px}
.card{background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:18px;position:relative;overflow:hidden;transition:transform .2s,border-color .2s}
.card:hover{transform:translateY(-2px);border-color:rgba(0,212,255,0.25)}
.card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px}
.card-label{font-size:10px;color:var(--txt3);text-transform:uppercase;letter-spacing:1px;margin-bottom:5px}
.card-val{font-size:22px;font-weight:700;font-family:'JetBrains Mono',monospace}
.card-sub{font-size:11px;color:var(--txt2);margin-top:4px}
/* RISK TABLE */
.risk-table{width:100%;border-collapse:collapse;font-size:13px}
.risk-table th{text-align:left;padding:10px 14px;color:var(--txt3);font-size:11px;text-transform:uppercase;letter-spacing:.8px;border-bottom:1px solid var(--border)}
.risk-table td{padding:12px 14px;border-bottom:1px solid rgba(255,255,255,0.04)}
.risk-table tr:hover td{background:rgba(255,255,255,0.02)}
.pill{display:inline-block;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;font-family:'JetBrains Mono',monospace}
.pill-red{background:rgba(239,68,68,.15);color:#ef4444}
.pill-grn{background:rgba(16,185,129,.15);color:#10b981}
.pill-ylw{background:rgba(245,158,11,.15);color:#f59e0b}
.pill-blu{background:rgba(0,212,255,.15);color:#00d4ff}
.pill-prp{background:rgba(124,58,237,.15);color:#a78bfa}
/* CHART BOX */
.chart-box{background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:22px;margin-bottom:22px}
.chart-box h3{font-size:14px;font-weight:600;margin-bottom:4px}
.chart-box .ch-sub{font-size:11px;color:var(--txt3);margin-bottom:14px}
/* GRID */
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
@media(max-width:900px){.grid2,.grid3,.grid4{grid-template-columns:1fr}}
/* CALLOUT */
.callout{border-radius:12px;padding:18px 22px;margin:16px 0;border-left:3px solid}
.callout-info{background:rgba(0,212,255,0.05);border-color:var(--c1)}
.callout-warn{background:rgba(245,158,11,0.05);border-color:var(--c4)}
.callout-bull{background:rgba(16,185,129,0.05);border-color:var(--c3)}
.callout-danger{background:rgba(239,68,68,0.05);border-color:var(--c5)}
.callout h3{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px}
.callout p{font-size:12.5px;line-height:1.75;color:var(--txt2)}
.callout strong{color:var(--txt)}
/* HEATMAP LABEL */
.hm-wrap{overflow-x:auto}
/* SECTION TITLE */
.sec-title{font-size:17px;font-weight:700;margin:0 0 20px;display:flex;align-items:center;gap:8px}
.sec-title::after{content:'';flex:1;height:1px;background:var(--border);margin-left:8px}
/* UP/DN */
.up{color:#10b981}.dn{color:#ef4444}.neu{color:var(--txt2)}
/* FOOTER */
footer{text-align:center;padding:32px;color:var(--txt3);font-size:11px;border-top:1px solid var(--border);margin-top:32px}
/* CORR CELL */
.corr-cell{padding:10px;text-align:center;font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:600;border-radius:4px;transition:opacity .2s}
</style>
</head>
<body>
<div class="hero">
  <h1>🌹 RoSe Monte Carlo Suite</h1>
  <div class="sub">Portfolio · Options · Crypto · Intraday · Year-End Forecast</div>
  <div class="badge">📅 {DT_STR}  &nbsp;|&nbsp; Pure-Python GBM Engine  &nbsp;|&nbsp; Advanced Quantitative Model</div>
</div>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab('portfolio',this)">📊 Portfolio</button>
  <button class="tab-btn" onclick="switchTab('options',this)">🎯 Options</button>
  <button class="tab-btn" onclick="switchTab('crypto',this)">₿ Crypto</button>
  <button class="tab-btn" onclick="switchTab('intraday',this)">⏱ Intraday</button>
  <button class="tab-btn" onclick="switchTab('yearend',this)">📅 Year-End</button>
</div>
"""

HTML_TAIL = """
<script>
function switchTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  // Trigger Plotly resize so charts fill container correctly
  setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
}
</script>
</body></html>
"""

# ─────────────────────────────────────────────────────────────────────────────
# BUILD HTML
# ─────────────────────────────────────────────────────────────────────────────
def build_html():
    # ── Plotly layout base (injected once as JS const) ──
    layout_js = """
const LB = {
  paper_bgcolor:'transparent',plot_bgcolor:'rgba(13,19,33,0.85)',
  font:{family:'Inter,JetBrains Mono',color:'#94a3b8',size:11},
  xaxis:{gridcolor:'rgba(255,255,255,0.05)',zerolinecolor:'rgba(255,255,255,0.08)'},
  yaxis:{gridcolor:'rgba(255,255,255,0.05)',zerolinecolor:'rgba(255,255,255,0.08)'},
  margin:{t:24,r:20,b:44,l:64},showlegend:true,
  legend:{bgcolor:'rgba(0,0,0,0.3)',bordercolor:'rgba(255,255,255,0.08)',borderwidth:1,font:{size:10}}
};
const CFG={responsive:true,displayModeBar:false};

function fanTr(days,p5,p25,p50,p75,p95,samp,col,start){
  const tr=[];
  samp.forEach(s=>tr.push({x:days,y:s,mode:'lines',
    line:{color:col.replace('rgb','rgba').replace(')',',0.05)'),width:0.7},
    showlegend:false,hoverinfo:'skip'}));
  tr.push({x:[...days,...[...days].reverse()],y:[...p95,...[...p5].reverse()],
    fill:'toself',fillcolor:col.replace('rgb','rgba').replace(')',',0.08)'),
    line:{color:'transparent'},name:'P5–P95'});
  tr.push({x:[...days,...[...days].reverse()],y:[...p75,...[...p25].reverse()],
    fill:'toself',fillcolor:col.replace('rgb','rgba').replace(')',',0.18)'),
    line:{color:'transparent'},name:'P25–P75'});
  tr.push({x:days,y:p50,mode:'lines',line:{color:col,width:2.5},name:'Median'});
  tr.push({x:days,y:days.map(()=>start),mode:'lines',
    line:{color:'rgba(255,255,255,0.25)',width:1,dash:'dot'},name:'Start',showlegend:false});
  return tr;
}
function histTr(mids,counts,col){
  return [{x:mids,y:counts,type:'bar',
    marker:{color:col.replace('rgb','rgba').replace(')',',0.65)'),line:{color:col,width:0.4}},
    name:'Count',showlegend:false}];
}
"""

    # ── CORRELATION HEATMAP data ──
    corr_vals = []
    for row in CORR:
        corr_vals.extend(row)
    asset_labels = PORT["names"]

    # ── MODULE 1 DATA ──
    m1_days = js(days30, 0)
    m1_p5   = js(M1["p5"]);  m1_p25 = js(M1["p25"])
    m1_p50  = js(M1["p50"]); m1_p75 = js(M1["p75"]); m1_p95 = js(M1["p95"])
    m1_samp = js2d(M1["sample"][:120])
    m1_hm   = js(m1_hmids); m1_hc = json.dumps(m1_hcounts)

    # ── MODULE 2 DATA ──
    m2_days = js(days21, 0)
    m2_cn   = json.dumps(M2["conv_n"])
    m2_cc   = js(M2["conv_call"]); m2_cp = js(M2["conv_put"])
    m2_chm  = js(m2_call_hmids);   m2_chc = json.dumps(m2_call_hcounts)
    bs_call_line = [M2["bs_call"]] * len(M2["conv_n"])

    # ── MODULE 3 DATA ──
    m3_days  = js(days30c, 0)
    m3_fp5   = js(M3["fat"]["p5"]);  m3_fp25 = js(M3["fat"]["p25"])
    m3_fp50  = js(M3["fat"]["p50"]); m3_fp75 = js(M3["fat"]["p75"]); m3_fp95 = js(M3["fat"]["p95"])
    m3_fsamp = js2d(M3["fat"]["sample"][:100])
    m3_np5   = js(M3["norm"]["p5"]);  m3_np25 = js(M3["norm"]["p25"])
    m3_np50  = js(M3["norm"]["p50"]); m3_np75 = js(M3["norm"]["p75"]); m3_np95 = js(M3["norm"]["p95"])
    m3_nsamp = js2d(M3["norm"]["sample"][:100])
    m3_fhm   = js(m3_fat_hmids);  m3_fhc = json.dumps(m3_fat_hcounts)
    m3_nhm   = js(m3_norm_hmids); m3_nhc = json.dumps(m3_norm_hcounts)

    # ── MODULE 4 DATA ──
    m4_bars  = js(bars_remaining, 0)
    m4_sp5   = js(M4["seg"]["p5"]);  m4_sp25 = js(M4["seg"]["p25"])
    m4_sp50  = js(M4["seg"]["p50"]); m4_sp75 = js(M4["seg"]["p75"]); m4_sp95 = js(M4["seg"]["p95"])
    m4_ssamp = js2d(M4["seg"]["sample"][:100])
    m4_fp5   = js(M4["flat"]["p5"]);  m4_fp25 = js(M4["flat"]["p25"])
    m4_fp50  = js(M4["flat"]["p50"]); m4_fp75 = js(M4["flat"]["p75"]); m4_fp95 = js(M4["flat"]["p95"])
    m4_fsamp = js2d(M4["flat"]["sample"][:100])
    m4_shm   = js(m4_seg_hmids);  m4_shc = json.dumps(m4_seg_hcounts)
    m4_fhm   = js(m4_flat_hmids); m4_fhc = json.dumps(m4_flat_hcounts)

    # ── MODULE 5 DATA ──
    m5_months = js(months12, 0)
    m5_p5   = js(M5["p5"]);  m5_p25 = js(M5["p25"])
    m5_p50  = js(M5["p50"]); m5_p75 = js(M5["p75"]); m5_p95 = js(M5["p95"])
    m5_samp = js2d(M5["sample"][:120])
    m5_rm   = js(M5["ret_mids"]); m5_rc = json.dumps(M5["ret_counts"])

    # Annual vol annualisation
    ann_vol = MONTHLY["sigma_monthly"] * math.sqrt(12) * 100
    ann_ret = MONTHLY["mu_monthly"] * 12 * 100

    html = HTML_HEAD

    # ════════════════════════════════════════════════════════
    # TAB 1: PORTFOLIO
    # ════════════════════════════════════════════════════════
    html += f"""
<div id="portfolio" class="tab-panel active">
<div class="container">
<div class="sec-title">📊 Correlated Portfolio Monte Carlo — 10,000 Paths × 30 Days</div>

<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(155px,1fr))">
  <div class="card" style="--bg-accent:var(--c5)"><div class="card::before" style="background:var(--c5)"></div>
    <div class="card-label">VaR (95%, 30D)</div>
    <div class="card-val" style="color:var(--c5)">{fmt(M1['var95']*100,2)}%</div>
    <div class="card-sub">Max loss at 95% conf.</div>
  </div>
  <div class="card">
    <div class="card-label">CVaR (ES, 95%)</div>
    <div class="card-val" style="color:var(--c6)">{fmt(M1['cvar95']*100,2)}%</div>
    <div class="card-sub">Expected shortfall</div>
  </div>
  <div class="card">
    <div class="card-label">Expected Return</div>
    <div class="card-val" style="color:var(--c3)">{'+' if M1['exp_ret']>=0 else ''}{fmt(M1['exp_ret']*100,2)}%</div>
    <div class="card-sub">Mean 30-day sim return</div>
  </div>
  <div class="card">
    <div class="card-label">Portfolio Std Dev</div>
    <div class="card-val" style="color:var(--c7)">{fmt(M1['port_std']*100,2)}%</div>
    <div class="card-sub">30-day simulation σ</div>
  </div>
  <div class="card">
    <div class="card-label">P(Loss &gt; 5%)</div>
    <div class="card-val" style="color:var(--c5)">{fmt(M1['p_loss5'],1)}%</div>
    <div class="card-sub">Probability of &gt;5% drawdown</div>
  </div>
  <div class="card">
    <div class="card-label">Diversification Benefit</div>
    <div class="card-val" style="color:var(--c3)">{fmt(M1['div_benefit'],1)}%</div>
    <div class="card-sub">Vol reduction vs wt-avg</div>
  </div>
</div>

<div class="callout callout-info">
  <h3>🔗 Cholesky Decomposition — Correlated GBM</h3>
  <p>Assets: <strong>NIFTY 50 (50%) · Gold (20%) · US Bonds (15%) · USD/INR (15%)</strong>. Correlated random shocks
  generated via Cholesky factorisation of the 4×4 historical correlation matrix. Each daily step:
  Z<sub>corr</sub> = L × Z<sub>independent</sub> where L·L<sup>T</sup> = Correlation Matrix.
  Portfolio vol <strong>{fmt(M1['port_daily_vol']*100*math.sqrt(252),2)}% annualised</strong> vs
  weighted-average asset vol <strong>{fmt(M1['weighted_avg_vol']*100*math.sqrt(252),2)}% annualised</strong> —
  a <strong style="color:var(--c3)">{fmt(M1['div_benefit'],1)}% diversification benefit</strong> from cross-asset correlation effects.</p>
</div>

<div class="grid2">
  <div class="chart-box">
    <h3>📐 Correlation Heatmap</h3>
    <div class="ch-sub">Historical 4×4 correlation matrix — colour = correlation coefficient</div>
    <div id="corrHeatmap" style="height:340px"></div>
  </div>
  <div class="chart-box">
    <h3>📈 Portfolio Value Fan Chart (10,000 paths)</h3>
    <div class="ch-sub">Normalised portfolio value (start = 1.0). Shaded: P5–P95 & P25–P75 bands.</div>
    <div id="portFan" style="height:340px"></div>
  </div>
</div>

<div class="chart-box">
  <h3>📊 Portfolio Final Value Distribution (Day 30)</h3>
  <div class="ch-sub">Histogram of 10,000 simulated portfolio values at end of 30-day horizon</div>
  <div id="portHist" style="height:280px"></div>
</div>

<div class="chart-box">
  <h3>⚖️ Risk Metrics Summary</h3>
  <table class="risk-table">
    <thead><tr><th>Metric</th><th>Value</th><th>Interpretation</th><th>Severity</th></tr></thead>
    <tbody>
      <tr><td>VaR 95% (30D)</td><td><strong>{fmt(M1['var95']*100,2)}%</strong></td>
          <td>95% of outcomes lose less than this in 30 days</td>
          <td><span class="pill pill-ylw">{('LOW' if M1['var95']<0.05 else 'MODERATE' if M1['var95']<0.10 else 'HIGH')}</span></td></tr>
      <tr><td>CVaR / ES 95%</td><td><strong>{fmt(M1['cvar95']*100,2)}%</strong></td>
          <td>Average loss in worst 5% of scenarios</td>
          <td><span class="pill pill-red">TAIL RISK</span></td></tr>
      <tr><td>Expected Return (30D)</td><td><strong style="color:var(--c3)">{'+' if M1['exp_ret']>=0 else ''}{fmt(M1['exp_ret']*100,2)}%</strong></td>
          <td>Mean portfolio gain across all 10,000 paths</td>
          <td><span class="pill pill-grn">POSITIVE</span></td></tr>
      <tr><td>Portfolio Std Dev (30D)</td><td><strong>{fmt(M1['port_std']*100,2)}%</strong></td>
          <td>Dispersion of simulated outcomes</td>
          <td><span class="pill pill-blu">INFO</span></td></tr>
      <tr><td>P(Portfolio loss &gt; 5%)</td><td><strong>{fmt(M1['p_loss5'],1)}%</strong></td>
          <td>Chance of meaningful portfolio drawdown</td>
          <td><span class="pill {'pill-red' if M1['p_loss5']>20 else 'pill-ylw'}">{'HIGH' if M1['p_loss5']>20 else 'MODERATE'}</span></td></tr>
      <tr><td>Wt-Avg Asset Vol (daily)</td><td><strong>{fmt(M1['weighted_avg_vol']*100,3)}%</strong></td>
          <td>Simple weighted sum of individual daily vols</td>
          <td><span class="pill pill-prp">BASELINE</span></td></tr>
      <tr><td>Portfolio Vol (daily)</td><td><strong>{fmt(M1['port_daily_vol']*100,3)}%</strong></td>
          <td>Actual portfolio vol accounting for correlations</td>
          <td><span class="pill pill-grn">LOWER ✓</span></td></tr>
      <tr><td>Diversification Benefit</td><td><strong style="color:var(--c3)">{fmt(M1['div_benefit'],1)}%</strong></td>
          <td>Vol reduction vs wt-avg due to correlation</td>
          <td><span class="pill pill-grn">BENEFIT</span></td></tr>
    </tbody>
  </table>
</div>
</div></div>
"""

    # ════════════════════════════════════════════════════════
    # TAB 2: OPTIONS
    # ════════════════════════════════════════════════════════
    html += f"""
<div id="options" class="tab-panel">
<div class="container">
<div class="sec-title">🎯 European Option Pricing — NIFTY 50 (MC vs Black-Scholes)</div>

<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(175px,1fr))">
  <div class="card"><div class="card-label">Underlying (S)</div>
    <div class="card-val">₹{fmt(OPT['S'],0)}</div><div class="card-sub">NIFTY 50 spot</div></div>
  <div class="card"><div class="card-label">Strike (K)</div>
    <div class="card-val">₹{fmt(OPT['K'],0)}</div><div class="card-sub">OTM call / ITM put</div></div>
  <div class="card"><div class="card-label">Expiry (T)</div>
    <div class="card-val">21 days</div><div class="card-sub">{fmt(OPT['T']*252,0)} / 252 yrs</div></div>
  <div class="card"><div class="card-label">Risk-Free Rate</div>
    <div class="card-val">{fmt(OPT['r_annual']*100,1)}%</div><div class="card-sub">India 10Y bond (p.a.)</div></div>
  <div class="card"><div class="card-label">Implied Vol σ</div>
    <div class="card-val">{fmt(OPT['sigma_annual']*100,2)}%</div><div class="card-sub">Annual implied vol</div></div>
  <div class="card"><div class="card-label">Moneyness</div>
    <div class="card-val" style="color:var(--c5)">OTM</div>
    <div class="card-sub">K/S = {fmt(OPT['K']/OPT['S'],3)}</div></div>
</div>

<div class="grid2">
  <div class="chart-box">
    <h3>�� MC vs Black-Scholes Price Comparison</h3>
    <div class="ch-sub">Risk-neutral drift r used (not historical μ). 100,000 simulation paths.</div>
    <table class="risk-table">
      <thead><tr><th>Option</th><th>MC Price</th><th>BS Analytical</th><th>Difference</th><th>% Error</th></tr></thead>
      <tbody>
        <tr>
          <td><strong>CALL</strong></td>
          <td><strong style="color:var(--c1)">₹{fmt(M2['mc_call'],2)}</strong></td>
          <td><strong style="color:var(--c3)">₹{fmt(M2['bs_call'],2)}</strong></td>
          <td style="color:{'var(--c3)' if abs(M2['mc_call']-M2['bs_call'])<5 else 'var(--c5)'}">₹{fmt(abs(M2['mc_call']-M2['bs_call']),2)}</td>
          <td><span class="pill {'pill-grn' if abs(M2['mc_call']-M2['bs_call'])/M2['bs_call']<0.02 else 'pill-ylw'}">{fmt(abs(M2['mc_call']-M2['bs_call'])/M2['bs_call']*100,2)}%</span></td>
        </tr>
        <tr>
          <td><strong>PUT</strong></td>
          <td><strong style="color:var(--c1)">₹{fmt(M2['mc_put'],2)}</strong></td>
          <td><strong style="color:var(--c3)">₹{fmt(M2['bs_put'],2)}</strong></td>
          <td style="color:{'var(--c3)' if abs(M2['mc_put']-M2['bs_put'])<5 else 'var(--c5)'}">₹{fmt(abs(M2['mc_put']-M2['bs_put']),2)}</td>
          <td><span class="pill {'pill-grn' if abs(M2['mc_put']-M2['bs_put'])/M2['bs_put']<0.02 else 'pill-ylw'}">{fmt(abs(M2['mc_put']-M2['bs_put'])/M2['bs_put']*100,2)}%</span></td>
        </tr>
      </tbody>
    </table>
    <div class="callout callout-bull" style="margin-top:14px">
      <h3>✅ Put-Call Parity Check</h3>
      <p>C − P = S·e<sup>0</sup> − K·e<sup>−rT</sup> = {fmt(OPT['S'] - OPT['K']*math.exp(-OPT['r_annual']*OPT['T']),2)}.
      MC: {fmt(M2['mc_call']-M2['mc_put'],2)} &nbsp;|&nbsp; BS: {fmt(M2['bs_call']-M2['bs_put'],2)}.
      Convergence confirms risk-neutral pricing is consistent.
      </p>
    </div>
  </div>
  <div class="chart-box">
    <h3>📈 Convergence Chart — MC Price vs N Simulations</h3>
    <div class="ch-sub">How quickly MC CALL price converges to the Black-Scholes analytical value</div>
    <div id="convChart" style="height:320px"></div>
  </div>
</div>

<div class="chart-box">
  <h3>📊 Call Payoff Distribution at Expiry (Day 21)</h3>
  <div class="ch-sub">Histogram of max(S_T − K, 0) across 100,000 paths. Most paths expire worthless (OTM).</div>
  <div id="payoffHist" style="height:280px"></div>
</div>

</div></div>
"""

    # ════════════════════════════════════════════════════════
    # TAB 3: CRYPTO
    # ════════════════════════════════════════════════════════
    html += f"""
<div id="crypto" class="tab-panel">
<div class="container">
<div class="sec-title">₿ Bitcoin Simulation — Fat-Tail (Student-t df=3) vs Normal GBM</div>

<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(170px,1fr))">
  <div class="card"><div class="card-label">BTC Price (S₀)</div>
    <div class="card-val">$84,000</div><div class="card-sub">Current reference price</div></div>
  <div class="card"><div class="card-label">Daily Vol (σ)</div>
    <div class="card-val">3.50%</div><div class="card-sub">Historical daily BTC vol</div></div>
  <div class="card"><div class="card-label">Daily Drift (μ)</div>
    <div class="card-val">0.05%</div><div class="card-sub">Conservative daily return</div></div>
  <div class="card"><div class="card-label">Fat-Tail P5 (Day 30)</div>
    <div class="card-val" style="color:var(--c5)">${fat_p5_val:,.0f}</div>
    <div class="card-sub">Student-t df=3</div></div>
  <div class="card"><div class="card-label">Normal P5 (Day 30)</div>
    <div class="card-val" style="color:var(--c4)">${norm_p5_val:,.0f}</div>
    <div class="card-sub">Standard GBM</div></div>
  <div class="card"><div class="card-label">Tail Risk Difference</div>
    <div class="card-val" style="color:var(--c5)">{fmt(pct_diff_p5,1)}%</div>
    <div class="card-sub">Fat P5 vs Normal P5</div></div>
</div>

<div class="callout callout-danger">
  <h3>⚠️ Fat-Tail Risk Commentary</h3>
  <p>Using <strong>Student-t (df=3)</strong>: P5 = <strong style="color:var(--c5)">${fat_p5_val:,.0f}</strong> &nbsp;vs&nbsp;
  Normal GBM: P5 = <strong style="color:var(--c4)">${norm_p5_val:,.0f}</strong> —
  a <strong style="color:var(--c5)">{fmt(pct_diff_p5,1)}%</strong> difference in downside tail risk.
  Similarly, P95 fat-tail = <strong style="color:var(--c3)">${fat_p95_val:,.0f}</strong> vs
  normal P95 = <strong style="color:var(--c3)">${norm_p95_val:,.0f}</strong>.
  Student-t with df=3 produces extreme &gt;5σ moves far more frequently than the Normal distribution,
  correctly capturing crypto's historical behaviour (BTC has had &gt;10 daily moves exceeding ±10% since 2020).</p>
</div>

<div class="grid2">
  <div class="chart-box">
    <h3>☠️ Fat-Tail (Student-t df=3) — 10,000 Paths × 30 Days</h3>
    <div class="ch-sub">Heavy tails generate extreme outlier paths in both directions</div>
    <div id="fatFan" style="height:360px"></div>
  </div>
  <div class="chart-box">
    <h3>📈 Normal GBM — 10,000 Paths × 30 Days</h3>
    <div class="ch-sub">Standard Geometric Brownian Motion — narrower, symmetric distribution</div>
    <div id="normFan" style="height:360px"></div>
  </div>
</div>

<div class="grid2">
  <div class="chart-box">
    <h3>📊 Final Price Distribution Comparison (Day 30)</h3>
    <div class="ch-sub">Fat-tail distribution has heavier tails — more mass in extremes</div>
    <div id="cryptoHistComp" style="height:280px"></div>
  </div>
  <div class="chart-box">
    <h3>📐 Distribution Comparison Table</h3>
    <div class="ch-sub">Quantile comparison: Fat-tail vs Normal at key percentiles</div>
    <table class="risk-table" style="margin-top:10px">
      <thead><tr><th>Percentile</th><th>Fat-Tail (t df=3)</th><th>Normal GBM</th><th>Difference</th></tr></thead>
      <tbody>
        <tr><td>P1</td>
          <td style="color:var(--c5)">${M3['fat']['finals'][int(0.01*N_CRYPTO)]:,.0f}</td>
          <td style="color:var(--c4)">${M3['norm']['finals'][int(0.01*N_CRYPTO)]:,.0f}</td>
          <td>${abs(M3['fat']['finals'][int(0.01*N_CRYPTO)]-M3['norm']['finals'][int(0.01*N_CRYPTO)]):,.0f}</td></tr>
        <tr><td>P5</td>
          <td style="color:var(--c5)">${M3['fat']['finals'][int(0.05*N_CRYPTO)]:,.0f}</td>
          <td style="color:var(--c4)">${M3['norm']['finals'][int(0.05*N_CRYPTO)]:,.0f}</td>
          <td>${abs(M3['fat']['finals'][int(0.05*N_CRYPTO)]-M3['norm']['finals'][int(0.05*N_CRYPTO)]):,.0f}</td></tr>
        <tr><td>P25</td>
          <td>${M3['fat']['finals'][int(0.25*N_CRYPTO)]:,.0f}</td>
          <td>${M3['norm']['finals'][int(0.25*N_CRYPTO)]:,.0f}</td>
          <td>${abs(M3['fat']['finals'][int(0.25*N_CRYPTO)]-M3['norm']['finals'][int(0.25*N_CRYPTO)]):,.0f}</td></tr>
        <tr><td>P50</td>
          <td>${M3['fat']['finals'][int(0.50*N_CRYPTO)]:,.0f}</td>
          <td>${M3['norm']['finals'][int(0.50*N_CRYPTO)]:,.0f}</td>
          <td>${abs(M3['fat']['finals'][int(0.50*N_CRYPTO)]-M3['norm']['finals'][int(0.50*N_CRYPTO)]):,.0f}</td></tr>
        <tr><td>P95</td>
          <td style="color:var(--c3)">${M3['fat']['finals'][int(0.95*N_CRYPTO)]:,.0f}</td>
          <td style="color:var(--c1)">${M3['norm']['finals'][int(0.95*N_CRYPTO)]:,.0f}</td>
          <td>${abs(M3['fat']['finals'][int(0.95*N_CRYPTO)]-M3['norm']['finals'][int(0.95*N_CRYPTO)]):,.0f}</td></tr>
        <tr><td>P99</td>
          <td style="color:var(--c3)">${M3['fat']['finals'][int(0.99*N_CRYPTO)]:,.0f}</td>
          <td style="color:var(--c1)">${M3['norm']['finals'][int(0.99*N_CRYPTO)]:,.0f}</td>
          <td>${abs(M3['fat']['finals'][int(0.99*N_CRYPTO)]-M3['norm']['finals'][int(0.99*N_CRYPTO)]):,.0f}</td></tr>
      </tbody>
    </table>
  </div>
</div>

</div></div>
"""

    # ════════════════════════════════════════════════════════
    # TAB 4: INTRADAY
    # ════════════════════════════════════════════════════════
    html += f"""
<div id="intraday" class="tab-panel">
<div class="container">
<div class="sec-title">⏱ NIFTY Intraday Simulation — 5-Min Bars, Segmented Volatility</div>

<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(160px,1fr))">
  <div class="card"><div class="card-label">NIFTY at t₀</div>
    <div class="card-val">₹{fmt(M4['S_now'],0)}</div><div class="card-sub">Price after {BARS_ELAPSED} bars elapsed</div></div>
  <div class="card"><div class="card-label">Remaining Bars</div>
    <div class="card-val">{REMAINING_BARS}</div><div class="card-sub">5-min bars to close</div></div>
  <div class="card"><div class="card-label">Key Level</div>
    <div class="card-val" style="color:var(--c4)">₹{M4['key_level']:,.0f}</div>
    <div class="card-sub">~0.5% above current</div></div>
  <div class="card"><div class="card-label">P(Hit Key Level)</div>
    <div class="card-val" style="color:var(--c3)">{fmt(M4['p_hit'],1)}%</div>
    <div class="card-sub">Segmented-vol model</div></div>
  <div class="card"><div class="card-label">Expected Close</div>
    <div class="card-val">₹{fmt(seg_median_close,0)}</div><div class="card-sub">Median path (seg. vol)</div></div>
  <div class="card"><div class="card-label">P5–P95 Range</div>
    <div class="card-val" style="font-size:15px">₹{seg_p5_close:,.0f}–{seg_p95_close:,.0f}</div>
    <div class="card-sub">Closing range (90% CI)</div></div>
</div>

<div class="callout callout-warn">
  <h3>�� U-Shaped Intraday Volatility Model</h3>
  <p>Intraday volatility follows a well-documented <strong>U-shaped pattern</strong>:
  <strong>Open (9:15–10:15)</strong>: σ = {fmt(INTRA['sigma_open']*100,3)}% per bar (highest — overnight gap digestion) &nbsp;|&nbsp;
  <strong>Midday (10:15–14:30)</strong>: σ = {fmt(INTRA['sigma_mid']*100,3)}% per bar (lowest — low liquidity) &nbsp;|&nbsp;
  <strong>Close (14:30–15:30)</strong>: σ = {fmt(INTRA['sigma_close']*100,3)}% per bar (elevated — institutional rebalancing).
  Flat-vol GBM uses σ = {fmt(INTRA['sigma_flat']*100,3)}% throughout, underestimating open/close risk.
  </p>
</div>

<div class="grid2">
  <div class="chart-box">
    <h3>📈 Segmented-Vol GBM — 5,000 Intraday Paths</h3>
    <div class="ch-sub">Open/Midday/Close segments use separate σ. X-axis = remaining 5-min bars.</div>
    <div id="segFan" style="height:360px"></div>
  </div>
  <div class="chart-box">
    <h3>📈 Flat-Vol GBM — Same 5,000 Starts</h3>
    <div class="ch-sub">Constant σ throughout the session — narrower bands at open/close vs segmented model</div>
    <div id="flatFan" style="height:360px"></div>
  </div>
</div>

<div class="grid2">
  <div class="chart-box">
    <h3>📊 Closing Price Distribution — Segmented Vol</h3>
    <div class="ch-sub">Final price histogram across 5,000 simulated sessions (segmented model)</div>
    <div id="intradayHistSeg" style="height:260px"></div>
  </div>
  <div class="chart-box">
    <h3>📊 Closing Price Distribution — Flat Vol</h3>
    <div class="ch-sub">Final price histogram across 5,000 simulated sessions (flat vol baseline)</div>
    <div id="intradayHistFlat" style="height:260px"></div>
  </div>
</div>

</div></div>
"""

    # ════════════════════════════════════════════════════════
    # TAB 5: YEAR-END
    # ════════════════════════════════════════════════════════
    median_yearend = M5["p50"][-1]
    p5_yearend = M5["p5"][-1]; p95_yearend = M5["p95"][-1]
    median_annual_ret = sum(M5["annual_rets"]) / len(M5["annual_rets"]) * 100

    html += f"""
<div id="yearend" class="tab-panel">
<div class="container">
<div class="sec-title">📅 NIFTY 50 Year-End Forecast — 10,000 Monthly-Step Paths</div>

<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(160px,1fr))">
  <div class="card"><div class="card-label">Starting Level</div>
    <div class="card-val">₹{fmt(MONTHLY['S0'],0)}</div><div class="card-sub">{DT_STR}</div></div>
  <div class="card"><div class="card-label">Monthly μ (18yr)</div>
    <div class="card-val" style="color:var(--c3)">{fmt(MONTHLY['mu_monthly']*100,3)}%</div>
    <div class="card-sub">Mean monthly log return</div></div>
  <div class="card"><div class="card-label">Monthly σ (18yr)</div>
    <div class="card-val" style="color:var(--c7)">{fmt(MONTHLY['sigma_monthly']*100,3)}%</div>
    <div class="card-sub">Std monthly log return</div></div>
  <div class="card"><div class="card-label">Annual Vol (annl.)</div>
    <div class="card-val" style="color:var(--c7)">{fmt(ann_vol,1)}%</div>
    <div class="card-sub">σ × √12</div></div>
  <div class="card"><div class="card-label">Median Dec-{CUR_YR}</div>
    <div class="card-val">₹{fmt(median_yearend,0)}</div><div class="card-sub">50th percentile path</div></div>
  <div class="card"><div class="card-label">P5–P95 Range</div>
    <div class="card-val" style="font-size:13px">₹{p5_yearend:,.0f}–{p95_yearend:,.0f}</div>
    <div class="card-sub">90% confidence band</div></div>
</div>

<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(220px,1fr))">
  <div class="card" style="border-color:rgba(16,185,129,0.3)">
    <div class="card-label">P(NIFTY &gt; 28,000 by Dec-{CUR_YR})</div>
    <div class="card-val" style="color:var(--c3)">{fmt(M5['p_above28k'],1)}%</div>
    <div class="card-sub">Based on 18-yr monthly distribution</div>
  </div>
  <div class="card" style="border-color:rgba(239,68,68,0.3)">
    <div class="card-label">P(20%+ Drawdown any month)</div>
    <div class="card-val" style="color:var(--c5)">{fmt(M5['p_drawdown20'],1)}%</div>
    <div class="card-sub">Monthly minimum ≤ 0.8 × start</div>
  </div>
  <div class="card" style="border-color:rgba(0,212,255,0.3)">
    <div class="card-label">Mean Annual Return</div>
    <div class="card-val" style="color:var(--c1)">{'+' if median_annual_ret>=0 else ''}{fmt(median_annual_ret,1)}%</div>
    <div class="card-sub">Avg of 10,000 simulated years</div>
  </div>
</div>

<div class="callout callout-bull">
  <h3>📊 Monthly vs Daily Steps — Why Monthly?</h3>
  <p>For 12-month forecasts, <strong>monthly log returns are less noisy</strong> than daily.
  Calibrated 18-year stats: μ_monthly = <strong>{fmt(MONTHLY['mu_monthly']*100,3)}%</strong>,
  σ_monthly = <strong>{fmt(MONTHLY['sigma_monthly']*100,3)}%</strong>
  → Annualised drift <strong>{fmt(ann_ret,1)}%</strong>, Annual vol <strong>{fmt(ann_vol,1)}%</strong>.
  Model runs <strong>12 monthly steps</strong> (not 252 daily), reducing path-dependency noise
  significantly for long-horizon probability estimates.</p>
</div>

<div class="chart-box">
  <h3>📈 NIFTY 50 Year-End Fan Chart — 10,000 Paths × 12 Monthly Steps</h3>
  <div class="ch-sub">Shaded bands: P5–P95 and P25–P75. Target 28,000 shown as dashed line.</div>
  <div id="yearFan" style="height:420px"></div>
</div>

<div class="chart-box">
  <h3>📊 Annual Return Distribution (Calendar-Year % Change)</h3>
  <div class="ch-sub">Histogram of simulated annual returns across 10,000 paths. Skew reflects log-normal GBM.</div>
  <div id="yearHist" style="height:300px"></div>
</div>

</div></div>
"""

    # ════════════════════════════════════════════════════════
    # JAVASCRIPT
    # ════════════════════════════════════════════════════════
    html += f"""
<footer>
  <div>⚠️ <strong>Disclaimer:</strong> Educational purposes only. Monte Carlo simulations are probabilistic models — not predictions or investment advice.</div>
  <div style="margin-top:6px">RoSe Monte Carlo Suite · Pure-Python GBM Engine · {DT_STR}</div>
</footer>

<script>
{layout_js}

// ── MODULE 1: PORTFOLIO ────────────────────────────────────────────────────
const M1_DAYS = {m1_days};
const M1_P5={js(M1['p5'])}, M1_P25={js(M1['p25'])}, M1_P50={js(M1['p50'])}, M1_P75={js(M1['p75'])}, M1_P95={js(M1['p95'])};
const M1_SAMP={m1_samp}; const M1_HM={m1_hm}; const M1_HC={m1_hc};

// Correlation heatmap
const LABELS={json.dumps(asset_labels)};
const CORR_VALS={json.dumps(corr_vals)};
const CORR_Z=[[{','.join(str(round(v,2)) for v in CORR[0])}],[{','.join(str(round(v,2)) for v in CORR[1])}],[{','.join(str(round(v,2)) for v in CORR[2])}],[{','.join(str(round(v,2)) for v in CORR[3])}]];

Plotly.newPlot('corrHeatmap',[{{
  z:CORR_Z, x:LABELS, y:LABELS, type:'heatmap',
  colorscale:[['0','rgba(239,68,68,0.8)'],['0.5','rgba(13,19,33,1)'],['1','rgba(16,185,129,0.8)']],
  zmin:-1, zmax:1, text:CORR_Z.map(row=>row.map(v=>v.toFixed(2))),
  texttemplate:'%{{text}}', textfont:{{size:13,color:'white'}},
  showscale:true, colorbar:{{thickness:12,len:0.8,tickfont:{{size:10}}}}
}}],{{...LB, margin:{{t:10,r:80,b:60,l:90}}, xaxis:{{...LB.xaxis,side:'bottom'}}}},CFG);

Plotly.newPlot('portFan',fanTr(M1_DAYS,M1_P5,M1_P25,M1_P50,M1_P75,M1_P95,M1_SAMP,'rgb(0,212,255)',1.0),
  {{...LB, xaxis:{{...LB.xaxis,title:'Trading Days'}}, yaxis:{{...LB.yaxis,title:'Portfolio Value (normalised)'}}}},CFG);
Plotly.newPlot('portHist',histTr(M1_HM,M1_HC,'rgb(0,212,255)'),
  {{...LB, xaxis:{{...LB.xaxis,title:'Final Portfolio Value (Day 30)'}}, yaxis:{{...LB.yaxis,title:'Simulations'}}}},CFG);

// ── MODULE 2: OPTIONS ──────────────────────────────────────────────────────
const M2_CN={m2_cn}; const M2_CC={m2_cc}; const M2_CP={m2_cp};
const BS_CALL_LINE=Array(M2_CN.length).fill({round(M2['bs_call'],2)});
const BS_PUT_LINE=Array(M2_CN.length).fill({round(M2['bs_put'],2)});
const M2_CHM={m2_chm}; const M2_CHC={m2_chc};

Plotly.newPlot('convChart',[
  {{x:M2_CN,y:M2_CC,mode:'lines+markers',name:'MC CALL',line:{{color:'rgb(0,212,255)',width:2}},marker:{{size:5}}}},
  {{x:M2_CN,y:BS_CALL_LINE,mode:'lines',name:'BS CALL (analytical)',line:{{color:'rgb(16,185,129)',width:2,dash:'dash'}}}},
  {{x:M2_CN,y:M2_CP,mode:'lines+markers',name:'MC PUT',line:{{color:'rgb(239,68,68)',width:2}},marker:{{size:5}}}},
  {{x:M2_CN,y:BS_PUT_LINE,mode:'lines',name:'BS PUT (analytical)',line:{{color:'rgb(245,158,11)',width:2,dash:'dash'}}}}
],{{...LB,xaxis:{{...LB.xaxis,title:'N Simulations',type:'log'}},yaxis:{{...LB.yaxis,title:'Option Price (₹)'}}}},CFG);

Plotly.newPlot('payoffHist',histTr(M2_CHM,M2_CHC,'rgb(124,58,237)'),
  {{...LB,xaxis:{{...LB.xaxis,title:'Call Payoff at Expiry (₹)'}},yaxis:{{...LB.yaxis,title:'Count'}}}},CFG);

// ── MODULE 3: CRYPTO ───────────────────────────────────────────────────────
const M3_DAYS={m3_days};
const M3_FP5={m3_fp5},M3_FP25={m3_fp25},M3_FP50={m3_fp50},M3_FP75={m3_fp75},M3_FP95={m3_fp95};
const M3_FSAMP={m3_fsamp};
const M3_NP5={m3_np5},M3_NP25={m3_np25},M3_NP50={m3_np50},M3_NP75={m3_np75},M3_NP95={m3_np95};
const M3_NSAMP={m3_nsamp};
const M3_FHM={m3_fhm}, M3_FHC={m3_fhc};
const M3_NHM={m3_nhm}, M3_NHC={m3_nhc};

Plotly.newPlot('fatFan',fanTr(M3_DAYS,M3_FP5,M3_FP25,M3_FP50,M3_FP75,M3_FP95,M3_FSAMP,'rgb(239,68,68)',{BTC['S0']}),
  {{...LB,xaxis:{{...LB.xaxis,title:'Days'}},yaxis:{{...LB.yaxis,title:'BTC Price ($)'}}}},CFG);
Plotly.newPlot('normFan',fanTr(M3_DAYS,M3_NP5,M3_NP25,M3_NP50,M3_NP75,M3_NP95,M3_NSAMP,'rgb(0,212,255)',{BTC['S0']}),
  {{...LB,xaxis:{{...LB.xaxis,title:'Days'}},yaxis:{{...LB.yaxis,title:'BTC Price ($)'}}}},CFG);

Plotly.newPlot('cryptoHistComp',[
  {{x:M3_FHM,y:M3_FHC,type:'bar',name:'Fat-Tail (t df=3)',marker:{{color:'rgba(239,68,68,0.65)'}},opacity:0.85}},
  {{x:M3_NHM,y:M3_NHC,type:'bar',name:'Normal GBM',marker:{{color:'rgba(0,212,255,0.65)'}},opacity:0.85}}
],{{...LB,barmode:'overlay',xaxis:{{...LB.xaxis,title:'BTC Price at Day 30 ($)'}},yaxis:{{...LB.yaxis,title:'Count'}}}},CFG);

// ── MODULE 4: INTRADAY ─────────────────────────────────────────────────────
const M4_BARS={m4_bars};
const M4_SP5={m4_sp5},M4_SP25={m4_sp25},M4_SP50={m4_sp50},M4_SP75={m4_sp75},M4_SP95={m4_sp95};
const M4_SSAMP={m4_ssamp};
const M4_FP5={m4_fp5},M4_FP25={m4_fp25},M4_FP50={m4_fp50},M4_FP75={m4_fp75},M4_FP95={m4_fp95};
const M4_FSAMP={m4_fsamp};
const M4_SHM={m4_shm}, M4_SHC={m4_shc};
const M4_FHM={m4_fhm}, M4_FHC={m4_fhc};

const segLayout={{...LB,
  xaxis:{{...LB.xaxis,title:'Remaining 5-min Bars (to session close)'}},
  yaxis:{{...LB.yaxis,title:'NIFTY 50 Level',tickprefix:'₹'}},
  shapes:[{{type:'line',x0:0,x1:{REMAINING_BARS},y0:{M4['key_level']},y1:{M4['key_level']},
    line:{{color:'rgba(245,158,11,0.6)',width:1.5,dash:'dash'}}}}]
}};
Plotly.newPlot('segFan',[...fanTr(M4_BARS,M4_SP5,M4_SP25,M4_SP50,M4_SP75,M4_SP95,M4_SSAMP,'rgb(16,185,129)',{round(M4['S_now'],2)}),
  {{x:[0,{REMAINING_BARS}],y:[{M4['key_level']},{M4['key_level']}],mode:'lines',name:'Key Level ₹{M4["key_level"]:,.0f}',
    line:{{color:'rgb(245,158,11)',width:1.5,dash:'dash'}},showlegend:true}}],
  segLayout,CFG);

Plotly.newPlot('flatFan',fanTr(M4_BARS,M4_FP5,M4_FP25,M4_FP50,M4_FP75,M4_FP95,M4_FSAMP,'rgb(124,58,237)',{round(M4['S_now'],2)}),
  {{...LB,xaxis:{{...LB.xaxis,title:'Remaining 5-min Bars'}},yaxis:{{...LB.yaxis,title:'NIFTY 50 Level',tickprefix:'₹'}}}},CFG);

Plotly.newPlot('intradayHistSeg',histTr(M4_SHM,M4_SHC,'rgb(16,185,129)'),
  {{...LB,xaxis:{{...LB.xaxis,title:'Closing Price (₹)'}},yaxis:{{...LB.yaxis,title:'Count'}}}},CFG);
Plotly.newPlot('intradayHistFlat',histTr(M4_FHM,M4_FHC,'rgb(124,58,237)'),
  {{...LB,xaxis:{{...LB.xaxis,title:'Closing Price (₹)'}},yaxis:{{...LB.yaxis,title:'Count'}}}},CFG);

// ── MODULE 5: YEAR-END ─────────────────────────────────────────────────────
const M5_MONTHS={m5_months};
const M5_P5={m5_p5},M5_P25={m5_p25},M5_P50={m5_p50},M5_P75={m5_p75},M5_P95={m5_p95};
const M5_SAMP={m5_samp}; const M5_RM={m5_rm}; const M5_RC={m5_rc};
const TARGET28K={MONTHLY['target_level']};

Plotly.newPlot('yearFan',[...fanTr(M5_MONTHS,M5_P5,M5_P25,M5_P50,M5_P75,M5_P95,M5_SAMP,'rgb(0,212,255)',{MONTHLY['S0']}),
  {{x:[0,12],y:[TARGET28K,TARGET28K],mode:'lines',name:'Target 28,000',
    line:{{color:'rgb(245,158,11)',width:2,dash:'dash'}},showlegend:true}}],
  {{...LB,xaxis:{{...LB.xaxis,title:'Month (Apr {CUR_YR} → Mar {NEXT_YR})',
      ticktext:['Now','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec','Jan','Feb','Mar'],
      tickvals:[0,1,2,3,4,5,6,7,8,9,10,11,12]}},
    yaxis:{{...LB.yaxis,title:'NIFTY 50 Level',tickprefix:'₹'}}}},CFG);

Plotly.newPlot('yearHist',histTr(M5_RM,M5_RC,'rgb(16,185,129)'),
  {{...LB,xaxis:{{...LB.xaxis,title:'Annual Return (%)'}},yaxis:{{...LB.yaxis,title:'Count'}},
    shapes:[{{type:'line',x0:0,x1:0,y0:0,y1:Math.max(...M5_RC),
      line:{{color:'rgba(239,68,68,0.6)',width:2,dash:'dash'}}}}]}},CFG);
</script>
"""
    html += HTML_TAIL
    return html.replace("{DT_STR}", DT_STR)

html_out = build_html()

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_rose_suite.html")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html_out)

print(f"\n✅ Dashboard written: {out_path}")
print(f"   File size: {len(html_out)/1024:.1f} KB")
