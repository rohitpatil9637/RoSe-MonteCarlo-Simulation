# RoSe Monte Carlo Simulation Suite

A financial engine designed to run Monte Carlo simulations across various asset classes using Geometric Brownian Motion (GBM) and stochastic volatility processes. 

The suite dynamically generates interactive HTML dashboards directly from Python without the need for complex web frameworks or backend servers. It fetches live, real-time market data to ensure projections are grounded in current market reality.

## 🚀 Key Features

The **RoSe Simulation Simulator** consists of distinct financial modeling modules unified in a responsive frontend application:

1. **NIFTY 50 Year-End Forecast**: A long-term baseline projection model demonstrating standard normal GBM.
2. **Multi-Asset Portfolio Simulator**: Features correlated random walks utilizing Cholesky decomposition to accurately model the relationship between different assets (e.g., NIFTY, S&P 500, Gold).
3. **European Options Pricing (Risk-Neutral)**: An interactive option pricing module that simulates terminal asset prices under a risk-neutral measure, acting as a numeric validation against analytical benchmarks like Black-Scholes.
4. **Crypto Fat-Tail Simulator**: Implements advanced Student-t distribution sampling with customizable degrees of freedom to capture the extreme kurtosis (fat tails) typical in cryptocurrency markets like BTC-USD.
5. **Intraday Regime-Aware Model**: Captures segmented intraday volatility, simulating structural market changes (e.g., algorithmic trading bursts, news events) throughout a single trading session.

**Additional Capabilities:**
* **Real-time Data Integration**: Leverages `yfinance` to inject live market prices instantly into all generators.
* **Advanced Visualizations**: Contains interactive charts, probability density heatmaps, and full 3D mathematical surfaces to explore the full outcome distributions in 3D space.
* **Stand-Alone Architecture**: Generates portable, zero-dependency HTML dashboards that can be hosted on GitHub Pages or directly opened in any modern web browser.

## 🛠️ Installation


```bash
# Clone the repository
git clone https://github.com/rohitpatil9637/RoSe-MonteCarlo-Simulation
cd RoSe-MonteCarlo-Simulation

# Install required packages
pip install yfinance
```

## 💻 Usage & Dashboard Generation


### 1. Unified Simulation Suite
Generates the cornerstone dashboard combining all 5 core modules into a single web application:
```bash
python generate_rose_suite.py
```
**Output:** `dashboard_rose_suite.html`

### 2. Live Global Index Dashboard
Focuses entirely on global indices with a fully cohesive visual interface across international markets:
```bash
python generate_live_dashboard.py
```
**Output:** `dashboard_live_montecarlo.html`

### 3. Advanced 3D Interactive Visualizations
A dedicated 3D mathematical presentation layer combining scatter clouds, probability surfaces, and 3D paths:
```bash
python generate_3d_viz.py
```
**Output:** `dashboard_3d_viz.html`

## 🧠 Technical Architecture

- **Simulation Back-End:** Pure Python (`random`, `math`)
- **Real-Time Data Injection:** Yahoo Finance API (`yfinance`)
- **Presentation Layer:** Python HTML String Generation, Standalone Zero-Dependency Build 
- **Visualization:** Custom Charting Engine Built for Real-Time rendering
- **Styling:** Custom Vanilla CSS featuring dynamic responsive layouts, dark-glassmorphism aesthetics, and professional typographic hierarchies.

---

*⚠️ **Disclaimer**: This simulation is built for educational, theoretical, and quantitative financial modeling research purposes. Monte Carlo simulations are probabilistic models mathematically projecting historical variance, NOT financial predictions or investment advice. Past performance and purely stochastic paths do not guarantee future results.*
