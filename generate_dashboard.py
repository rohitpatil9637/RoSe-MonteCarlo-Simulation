import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import argparse
import sys
from datetime import datetime, timedelta

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
NIFTY_TICKER = "^NSEI"
DEFAULT_START_PRICE = 24158
DEFAULT_VIX = 23.36
DEFAULT_HIST_VOL = 20.14 / 100
BLEND_RATIO_IMPLIED = 0.70

# Regime Thresholds
REGIME_THRESHOLDS = {
    'LOW': 0.15,
    'MEDIUM': 0.25,
    'HIGH': 0.35,
    'CRISIS': float('inf')
}

# Calculated Regime Stats (from 18yr analysis)
REGIME_STATS = {
    'LOW':    {'mu': 0.060, 'sigma': 0.131},
    'MEDIUM': {'mu': 0.110, 'sigma': 0.177},
    'HIGH':   {'mu': 0.313, 'sigma': 0.253},
    'CRISIS': {'mu': 0.147, 'sigma': 0.420}
}

# ==========================================
# CORE SIMULATION ENGINE
# ==========================================
class MonteCarloEngine:
    def __init__(self, start_price, mu_annual, sigma_annual, sims=10000, horizon=30, seed=42):
        self.start_price = start_price
        self.mu_annual = mu_annual
        self.sigma_annual = sigma_annual
        self.sims = sims
        self.horizon = horizon
        self.seed = seed
        self.prices = None

    def run(self):
        np.random.seed(self.seed)
        mu_daily = self.mu_annual / 252
        sigma_daily = self.sigma_annual / np.sqrt(252)
        
        drift = (mu_daily - 0.5 * sigma_daily**2)
        Z = np.random.standard_normal((self.horizon, self.sims))
        growth_factors = np.exp(drift + sigma_daily * Z)
        
        self.prices = np.zeros((self.horizon + 1, self.sims))
        self.prices[0] = self.start_price
        
        for t in range(1, self.horizon + 1):
            self.prices[t] = self.prices[t-1] * growth_factors[t-1]
        
        return self.prices

# ==========================================
# ANALYTICS HELPERS
# ==========================================
def get_stats(prices, start_price):
    final = prices[-1]
    return {
        'mean': np.mean(final),
        'p5': np.percentile(final, 5),
        'p95': np.percentile(final, 95),
        'p_gain': np.mean(final > start_price)
    }

def get_historical_nifty(years=18):
    end = datetime.now()
    start = end - timedelta(days=years*365)
    df = yf.download(NIFTY_TICKER, start=start, end=end)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

# ==========================================
# FEATURE IMPLEMENTATIONS
# ==========================================

def run_blended_vol_analysis():
    blended_sigma = BLEND_RATIO_IMPLIED * (DEFAULT_VIX/100) + (1-BLEND_RATIO_IMPLIED) * DEFAULT_HIST_VOL
    
    # Run Blended
    engine_b = MonteCarloEngine(DEFAULT_START_PRICE, 0.10, blended_sigma, horizon=15)
    prices_b = engine_b.run()
    
    # Run Hist Only
    engine_h = MonteCarloEngine(DEFAULT_START_PRICE, 0.10, DEFAULT_HIST_VOL, horizon=15)
    prices_h = engine_h.run()
    
    return prices_b, prices_h, blended_sigma

def run_regime_analysis():
    # Current Regime: HIGH
    params_high = REGIME_STATS['HIGH']
    engine_curr = MonteCarloEngine(DEFAULT_START_PRICE, params_high['mu'], params_high['sigma'], horizon=30)
    prices_curr = engine_curr.run()
    
    # Recovery Regime: MEDIUM
    params_rec = REGIME_STATS['MEDIUM']
    engine_rec = MonteCarloEngine(DEFAULT_START_PRICE, params_rec['mu'], params_rec['sigma'], horizon=30)
    prices_rec = engine_rec.run()
    
    return prices_curr, prices_rec

def run_sensitivity_analysis():
    mu_scenarios = [('Bear', -0.0005), ('Neutral', 0.0004), ('Bull', 0.0012)]
    sigma_scenarios = [('Low', 0.008), ('Base', 0.0141), ('High', 0.022)]
    
    results = []
    grid_prices = {}
    
    for s_name, s_val in sigma_scenarios:
        row = []
        for m_name, m_val in mu_scenarios:
            # Convert daily to annual for engine
            mu_ann = m_val * 252
            sigma_ann = s_val * np.sqrt(252)
            
            engine = MonteCarloEngine(DEFAULT_START_PRICE, mu_ann, sigma_ann, horizon=30, sims=5000)
            prices = engine.run()
            stats = get_stats(prices, DEFAULT_START_PRICE)
            
            cell_data = {
                'mu_name': m_name,
                'sigma_name': s_name,
                'mu_val': m_val,
                'sigma_val': s_val,
                'expected': stats['mean'],
                'p_gain': stats['p_gain'],
                'p5': stats['p5'],
                'p95': stats['p95']
            }
            row.append(cell_data)
            grid_prices[f"{s_name}_{m_name}"] = prices
            
        results.append(row)
    
    return results, grid_prices

def run_backtest():
    # Fetch data
    df = yf.download(NIFTY_TICKER, start="2010-01-01", end="2024-10-31")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Monthly windows
    backtest_results = []
    
    # Start from Jan 2013 (after 36 months of data)
    dates = pd.date_range(start="2013-01-01", end="2024-09-01", freq='MS')
    
    for start_date in dates:
        # 36 month lookback
        lookback_start = start_date - pd.DateOffset(months=36)
        train_df = df.loc[lookback_start:start_date].dropna()
        
        if len(train_df) < 500: continue
        
        mu_ann = train_df['Log_Ret'].mean() * 252
        sigma_ann = train_df['Log_Ret'].std() * np.sqrt(252)
        
        start_price = train_df['Close'].iloc[-1]
        
        # Sim for 30 days
        engine = MonteCarloEngine(start_price, mu_ann, sigma_ann, horizon=20, sims=2000) # Using 20 trading days ~ 1 month
        prices = engine.run()
        
        # Actual price after 20 trading days
        try:
            actual_end_idx = df.index.get_loc(start_date) + 20
            if actual_end_idx >= len(df): continue
            actual_price = df['Close'].iloc[actual_end_idx]
        except:
            continue
            
        stats = get_stats(prices, start_price)
        
        backtest_results.append({
            'date': start_date.strftime('%Y-%m'),
            'p5': stats['p5'],
            'p95': stats['p95'],
            'mean': stats['mean'],
            'actual': actual_price,
            'hit': 1 if stats['p5'] <= actual_price <= stats['p95'] else 0,
            'error': abs(stats['mean'] - actual_price) / actual_price
        })
        
    return backtest_results

# ==========================================
# DASHBOARD GENERATION
# ==========================================

def generate_full_dashboard():
    print("Running Blended Vol Analysis...")
    prices_b, prices_h, blended_sigma = run_blended_vol_analysis()
    
    print("Running Regime Analysis...")
    prices_curr, prices_rec = run_regime_analysis()
    
    print("Running Sensitivity Analysis...")
    sens_table, sens_grid = run_sensitivity_analysis()
    
    print("Running Backtest Analysis...")
    bt_results = run_backtest()
    
    # --- Chart Generation ---
    days_15 = list(range(16))
    days_30 = list(range(31))
    
    # 1. Blended Chart
    fig_blended = make_subplots(rows=1, cols=2, subplot_titles=("Blended Vol Results", "Historical Vol Results"))
    for i, (p, name, color) in enumerate([(prices_b, 'Blended', 'cyan'), (prices_h, 'Historical', 'white')]):
        p5, p95, mean = np.percentile(p, 5, axis=1), np.percentile(p, 95, axis=1), np.mean(p, axis=1)
        fig_blended.add_trace(go.Scatter(x=days_15, y=p95, line=dict(width=0), showlegend=False), row=1, col=i+1)
        fig_blended.add_trace(go.Scatter(x=days_15, y=p5, fill='tonexty', fillcolor=f'rgba({0 if color=="cyan" else 255}, 255, 255, 0.1)', line=dict(width=0), name=f'90% CI {name}'), row=1, col=i+1)
        fig_blended.add_trace(go.Scatter(x=days_15, y=mean, line=dict(color=color, width=2), name=f'Mean {name}'), row=1, col=i+1)
    fig_blended.update_layout(template='plotly_dark', height=400, paper_bgcolor='#050A0F', plot_bgcolor='#050A0F')

    # 2. Regime Fans
    fig_regime = make_subplots(rows=1, cols=2, subplot_titles=("Current Regime (HIGH)", "Recovery Scenario (MEDIUM)"))
    for i, (p, name, color) in enumerate([(prices_curr, 'HIGH', 'orange'), (prices_rec, 'MEDIUM', 'green')]):
        p5, p95, mean = np.percentile(p, 5, axis=1), np.percentile(p, 95, axis=1), np.mean(p, axis=1)
        fig_regime.add_trace(go.Scatter(x=days_30, y=p95, line=dict(width=0), showlegend=False), row=1, col=i+1)
        fig_regime.add_trace(go.Scatter(x=days_30, y=p5, fill='tonexty', fillcolor=f'rgba({255 if color=="orange" else 0}, {165 if color=="orange" else 128}, 0, 0.1)', line=dict(width=0), name=f'90% CI {name}'), row=1, col=i+1)
        fig_regime.add_trace(go.Scatter(x=days_30, y=mean, line=dict(color=color, width=2), name=f'Mean {name}'), row=1, col=i+1)
    fig_regime.update_layout(template='plotly_dark', height=400, paper_bgcolor='#050A0F', plot_bgcolor='#050A0F')

    # 3. Sensitivity Grid
    fig_sens = make_subplots(rows=3, cols=3, 
                            subplot_titles=[f"{s} Sigma + {m} Drift" for s in ['Low', 'Base', 'High'] for m in ['Bear', 'Neutral', 'Bull']])
    for r, s_name in enumerate(['Low', 'Base', 'High']):
        for c, m_name in enumerate(['Bear', 'Neutral', 'Bull']):
            p = sens_grid[f"{s_name}_{m_name}"]
            p5, p95, mean = np.percentile(p, 5, axis=1), np.percentile(p, 95, axis=1), np.mean(p, axis=1)
            idx = r*3 + c + 1
            fig_sens.add_trace(go.Scatter(x=days_30, y=p95, line=dict(width=0), showlegend=False), row=r+1, col=c+1)
            fig_sens.add_trace(go.Scatter(x=days_30, y=p5, fill='tonexty', fillcolor='rgba(0, 180, 255, 0.1)', line=dict(width=0), showlegend=False), row=r+1, col=c+1)
            fig_sens.add_trace(go.Scatter(x=days_30, y=mean, line=dict(color='cyan', width=1), showlegend=False), row=r+1, col=c+1)
    fig_sens.update_layout(template='plotly_dark', height=800, paper_bgcolor='#050A0F', plot_bgcolor='#050A0F', showlegend=False)

    # 4. Backtest Charts
    df_bt = pd.DataFrame(bt_results)
    fig_bt = make_subplots(rows=1, cols=2, subplot_titles=("Backtest: Range vs Actual", "Coverage Ratio (Rolling 12m)"))
    
    fig_bt.add_trace(go.Scatter(x=df_bt['date'], y=df_bt['p95'], line=dict(width=0), showlegend=False), row=1, col=1)
    fig_bt.add_trace(go.Scatter(x=df_bt['date'], y=df_bt['p5'], fill='tonexty', fillcolor='rgba(100, 100, 100, 0.2)', line=dict(width=0), name='90% CI'), row=1, col=1)
    fig_bt.add_trace(go.Scatter(x=df_bt['date'], y=df_bt['actual'], line=dict(color='yellow', width=2), name='Actual Price'), row=1, col=1)
    
    # Rolling coverage
    df_bt['rolling_cov'] = df_bt['hit'].rolling(window=12).mean() * 100
    fig_bt.add_trace(go.Scatter(x=df_bt['date'], y=df_bt['rolling_cov'], line=dict(color='lime', width=2), name='Coverage %'), row=1, col=2)
    fig_bt.add_hline(y=90, line_dash="dash", line_color="white", row=1, col=2)
    fig_bt.update_layout(template='plotly_dark', height=400, paper_bgcolor='#050A0F', plot_bgcolor='#050A0F')

    # --- HTML Templates ---
    
    # Sensitivity Table HTML
    table_rows = ""
    for r_idx, (s_name, _) in enumerate([('Low', 0.8), ('Base', 1.41), ('High', 2.2)]):
        row_html = f"<tr><td class='sigma-header'>{s_name} Vol ({_}%)</td>"
        for c_idx, (m_name, _) in enumerate([('Bear', -0.05), ('Neutral', 0.04), ('Bull', 0.12)]):
            cell = sens_table[r_idx][c_idx]
            bg = "transparent"
            if cell['p_gain'] > 0.55: bg = "rgba(34, 197, 94, 0.2)"
            elif cell['p_gain'] < 0.45: bg = "rgba(239, 68, 68, 0.2)"
            if s_name == 'Base' and m_name == 'Neutral': border = "2px solid cyan"
            else: border = "1px solid #1e293b"
            
            row_html += f"""<td style='background:{bg}; border:{border}'>
                <div style='font-size:14px; font-weight:bold;'>{cell['expected']:,.0f}</div>
                <div style='font-size:11px; color:#94a3b8;'>P(Gain): {cell['p_gain']*100:.1f}%</div>
                <div style='font-size:10px; color:#94a3b8;'>P5-P95: {cell['p5']:,.0f} - {cell['p95']:,.0f}</div>
            </td>"""
        row_html += "</tr>"
        table_rows += row_html

    # Final HTML
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8"><title>NIFTY 50 Advanced Monte Carlo</title>
        <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        <style>
            body {{ background-color: #050A0F; color: #FFFFFF; font-family: 'Inter', monospace; margin: 0; padding: 30px; line-height: 1.6; }}
            .container {{ max-width: 1400px; margin: 0 auto; }}
            .header {{ border-bottom: 2px solid #334155; padding-bottom: 20px; margin-bottom: 30px; display: flex; justify-content: space-between; align-items: flex-end; }}
            h1 {{ color: #facc15; font-size: 32px; margin: 0; font-weight: 800; }}
            h2 {{ color: #38bdf8; font-size: 20px; margin-top: 40px; border-left: 4px solid #38bdf8; padding-left: 15px; }}
            .section {{ background-color: #0f172a; border: 1px solid #1e293b; padding: 25px; border-radius: 8px; margin-bottom: 30px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }}
            .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
            .card {{ background: #1e293b; padding: 15px; border-radius: 4px; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
            th, td {{ padding: 12px; text-align: center; border: 1px solid #334155; }}
            th {{ background: #111827; color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
            .sigma-header {{ text-align: left; font-weight: bold; width: 150px; background: #111827; }}
            .interpretation {{ background: rgba(56, 189, 248, 0.1); border-left: 4px solid #38bdf8; padding: 15px; margin-top: 20px; font-style: italic; font-size: 14px; color: #e2e8f0; }}
            .chart {{ width: 100%; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <div>
                    <h1>NIFTY 50 QUANTITATIVE RISK DASHBOARD</h1>
                    <div style="color: #94a3b8; margin-top: 8px;">SPOT: {DEFAULT_START_PRICE:,.0f} | VIX: {DEFAULT_VIX}% | HIST VOL: {DEFAULT_HIST_VOL*100:.2f}%</div>
                </div>
                <div style="text-align: right; color: #64748b; font-size: 12px;">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
            </div>

            <div class="section">
                <h2>1. BLENDED VOLATILITY ANALYSIS</h2>
                <div class="chart" id="chart-blended"></div>
                <div class="interpretation">
                    Current VIX of {DEFAULT_VIX}% signals elevated fear — the market is pricing in more risk than the 18-year average of {DEFAULT_HIST_VOL*100:.2f}%. 
                    Blended volatility ({blended_sigma*100:.2f}%) gives a wider confidence interval because it incorporates higher forward-looking implied volatility.
                </div>
            </div>

            <div class="section">
                <h2>2. REGIME-AWARE SIMULATIONS</h2>
                <div class="chart" id="chart-regime"></div>
                <div class="interpretation">
                    In HIGH volatility regimes historically, NIFTY has shown higher mean returns (31.3% ann) but significantly wider dispersion. 
                    The 'Recovery Scenario' uses MEDIUM regime parameters, reflecting a normalization of volatility to 17.7%.
                </div>
                <table style="margin-top: 30px;">
                    <thead>
                        <tr><th>Regime</th><th>Description</th><th>Avg Annual Return</th><th>Annual Vol</th><th>P(Gain)</th></tr>
                    </thead>
                    <tbody>
                        <tr><td>LOW</td><td>Calm (<15%)</td><td>6.0%</td><td>13.1%</td><td>52.4%</td></tr>
                        <tr><td>MEDIUM</td><td>Normal (15-25%)</td><td>11.0%</td><td>17.7%</td><td>54.1%</td></tr>
                        <tr><td style="color:#facc15">HIGH</td><td>Stressed (25-35%)</td><td>31.3%</td><td>25.3%</td><td>58.2%</td></tr>
                        <tr><td>CRISIS</td><td>Crash (>35%)</td><td>14.7%</td><td>42.0%</td><td>51.8%</td></tr>
                    </tbody>
                </table>
            </div>

            <div class="section">
                <h2>3. SENSITIVITY GRID (3x3)</h2>
                <div class="chart" id="chart-sens"></div>
                <div style="margin-top: 30px; overflow-x: auto;">
                    <table>
                        <thead>
                            <tr>
                                <th>Vol \ Drift</th>
                                <th>Bear (-0.05%/d)</th>
                                <th>Neutral (0.04%/d)</th>
                                <th>Bull (0.12%/d)</th>
                            </tr>
                        </thead>
                        <tbody>
                            {table_rows}
                        </tbody>
                    </table>
                </div>
                <div style="margin-top: 10px; font-size: 12px; color: #94a3b8;">
                    * Cyan border indicates BASE CASE. Green cells: P(Gain) > 55%. Red cells: P(Gain) < 45%.
                </div>
            </div>

            <div class="section">
                <h2>4. BACKTESTING & MODEL ACCURACY</h2>
                <div class="chart" id="chart-backtest"></div>
                <div class="interpretation">
                    The GBM model captured {df_bt['hit'].mean()*100:.1f}% of outcomes within the 90% Confidence Interval. 
                    Average Prediction Error: {df_bt['error'].mean()*100:.2f}%.
                </div>
            </div>
        </div>

        <script>
            Plotly.newPlot('chart-blended', {fig_blended.to_json()}.data, {fig_blended.to_json()}.layout);
            Plotly.newPlot('chart-regime', {fig_regime.to_json()}.data, {fig_regime.to_json()}.layout);
            Plotly.newPlot('chart-sens', {fig_sens.to_json()}.data, {fig_sens.to_json()}.layout);
            Plotly.newPlot('chart-backtest', {fig_bt.to_json()}.data, {fig_bt.to_json()}.layout);
        </script>
    </body>
    </html>
    """
    
    with open("dashboard_NSEI_advanced.html", "w") as f:
        f.write(html_content)
    print("Dashboard generated: dashboard_NSEI_advanced.html")

if __name__ == "__main__":
    generate_full_dashboard()
