# ⚡ V2G Savings Calculator Germany

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Optimization](https://img.shields.io/badge/Solver-SciPy%20HiGHS%20MILP-009688)](https://scipy.org/)
[![Data Source](https://img.shields.io/badge/Market%20Data-Fraunhofer%20ISE%20Energy--Charts-10B981)](https://api.energy-charts.info/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A production-grade interactive web application that quantifies **Vehicle-to-Grid (V2G)** day-ahead electricity arbitrage savings in the **Germany–Luxembourg (`DE-LU`)** wholesale spot market.

Built with **Python 3.12**, **Streamlit**, **Pandas**, **NumPy**, **SciPy (HiGHS MILP)**, and **Plotly**, the application ingests live day-ahead EPEX SPOT / SMARD prices from the **Fraunhofer ISE Energy-Charts API** and computes the globally optimal hourly charging and discharging schedule for bidirectional electric vehicles.

---

## ✨ Key Features

- **Live German Spot Market Ingestion (`DE-LU`)**: Fetches real day-ahead electricity prices from `https://api.energy-charts.info/price`, automatically normalizing both 15-minute and 60-minute market time units (MTU) as well as 23h/24h/25h `Europe/Berlin` DST transitions, cached via `@st.cache_data`.
- **Globally Optimal MILP Dispatch**: Uses Mixed-Integer Linear Programming (`scipy.optimize.milp` with the HiGHS solver) to select the cheapest charging hours and highest-value discharging hours while strictly enforcing battery capacity, minimum SoC reserve, charger power rating, conversion efficiencies, and mutual charge/discharge exclusivity (crucial during negative German solar price hours).
- **Reference EV Presets & Full Customization**: Includes presets for bidirectional EVs (Renault 5 E-Tech V2G, VW ID.4 Bidirectional, Hyundai IONIQ 5, BMW Neue Klasse iX3) alongside granular sliders for capacity, wallbox power, asymmetric charge/discharge efficiencies, initial/minimum SoC, energy-neutral end-of-day cycling, and optional battery wear hurdle rates.
- **Interactive Plotly Visual Analytics**:
  - **Hourly Spot Price & V2G Windows**: Highlights charging hours in **green** and discharging hours in **red** with volume-weighted buy/sell price reference lines.
  - **Continuous Battery State of Charge (SoC) Trajectory**: Displays the hourly SoC curve (`%` and `kWh`) over shaded charging/discharging intervals and operating safety bounds.
  - **Bidirectional Power Flow & Cumulative Profit**: Dual-axis view tracking grid import/export (`kW`) alongside cumulative net arbitrage profit (`€`).
- **8 Portfolio-Grade KPI Cards & CSV Export**: Tracks Net Profit, Selling Revenue, Charging Cost, Estimated Battery Cycles (EFC), Energy Charged, Energy Discharged, Average Buy Price, and Average Sell Price, with one-click CSV report download.
- **Resilient Error Handling & Offline Demo Mode**: Gracefully handles API timeouts, rate limits, unpublished future auction dates, and invalid configurations, offering an instant deterministic German duck-curve fallback profile when offline.

---

## 📸 Screenshots

| Dashboard Overview & KPI Cards | SoC Trajectory & Power Dispatch |
| :---: | :---: |
| ![Dashboard Overview & KPI Cards](docs/screenshots/dashboard_overview.png) | ![SoC Trajectory & Power Dispatch](docs/screenshots/soc_and_dispatch.png) |
| *KPI summary strip and hourly DE-LU spot price chart with green charging and red discharging windows.* | *Continuous battery SoC operating envelope, bidirectional kW dispatch, and cumulative arbitrage cashflow.* |

---

## 🏗️ System Architecture

The codebase strictly separates **data ingestion**, **mathematical optimization**, **financial KPI calculation**, **visualization**, and **Streamlit presentation**:

```mermaid
flowchart LR
    API["Fraunhofer ISE\nEnergy-Charts API\n(DE-LU Spot Prices)"] --> DL["data_loader.py\nFetch, TZ Normalize,\n15m->1h Resample & Cache"]
    UI["app.py\nStreamlit Sidebar\n& Dashboard UI"] --> VAL["utils.py\nBatteryConfig &\nInput Validation"]
    DL --> OPT["optimizer.py\nSciPy HiGHS MILP\nOptimal V2G Dispatch"]
    VAL --> OPT
    OPT --> CALC["calculator.py\nHourly Cashflows &\n8 Portfolio KPIs"]
    CALC --> CHARTS["charts.py\nInteractive Plotly\nVisualizations"]
    CALC --> CSV["utils.py\nUTF-8 CSV Report\nSerializer"]
    CHARTS --> UI
    CSV --> UI
```

### Project Structure

```text
v2g-savings-calculator-germany/
├── .streamlit/
│   └── config.toml          # Streamlit theme & headless server configuration
├── tests/
│   ├── conftest.py          # Shared pytest fixtures (configs & German spot profiles)
│   ├── test_app_ui.py       # Headless Streamlit AppTest UI integration tests
│   ├── test_calculator.py   # Unit tests for KPI math, EFC, CSV export & charts
│   ├── test_data_loader.py  # Unit tests for API parsing, 15m MTU, DST & HTTP errors
│   └── test_optimizer.py    # Unit tests for MILP optimality, bounds & negative prices
├── app.py                   # Streamlit UI entrypoint (presentation layer only)
├── calculator.py            # Financial cashflow enrichment & KPI computation
├── charts.py                # Interactive Plotly chart builders
├── data_loader.py           # Energy-Charts API client, caching & demo generator
├── optimizer.py             # Mixed-Integer Linear Programming (MILP) V2G solver
├── utils.py                 # Dataclasses, exceptions, validators, logging & CSV helpers
├── .gitignore               # Git ignore rules for Python & Streamlit
├── .python-version          # Python 3.12 version pin
├── LICENSE                  # MIT License
├── README.md                # Project documentation
├── requirements.txt         # Production & test dependencies
└── runtime.txt              # Streamlit Community Cloud Python 3.12 runtime spec
```

---

## 🧮 Optimization Formulation

For each hourly interval $t \in \{0, \dots, T-1\}$ of duration $\Delta t = 1\text{ h}$ with wholesale spot price $p_t$ (`€/kWh`), the optimizer solves for grid charging power $c_t \ge 0$ (`kW`), grid discharging power $d_t \ge 0$ (`kW`), and binary mode indicator $z_t \in \{0, 1\}$:

$$\max_{c_t, d_t, z_t} \sum_{t=0}^{T-1} \Delta t \left[ p_t (d_t - c_t) - w \left(\eta_c c_t + \frac{d_t}{\eta_d}\right) \right]$$

subject to:

- **State of Charge Dynamics**: $\text{SoC}_{t+1} = \text{SoC}_t + \Delta t \left(\eta_c c_t - \frac{d_t}{\eta_d}\right)$
- **Capacity & Safety Reserve Bounds**: $\text{SoC}_{\min} \le \text{SoC}_{t+1} \le C_{\max} \quad \forall t$
- **Mutual Charge/Discharge Exclusivity**: $0 \le c_t \le P_{\max} z_t$ and $0 \le d_t \le P_{\max} (1 - z_t)$
- **Optional Energy-Neutral Cycle**: $\text{SoC}_T \ge \text{SoC}_0$

---

## 🚀 Installation & Local Setup

### Prerequisites

- **Git** (`git --version`)
- **Python 3.12+** (recommended via `brew install python@3.12`, [python.org](https://www.python.org/downloads/), `pyenv`, or `uv`)

### Fresh Setup (If Cloning from GitHub on Another Machine)

#### macOS / Linux

```bash
# 1. Clone the repository from GitHub
git clone https://github.com/avhadatharva2524/V2G-Saving-Calculator.git
cd V2G-Saving-Calculator

# 2. Create and activate a Python virtual environment
python3.12 -m venv .venv   # Or: python3 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip and install all dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Launch the Streamlit web application (opens browser automatically)
streamlit run app.py --server.headless false
```

#### Windows (PowerShell)

```powershell
# 1. Clone the repository from GitHub
git clone https://github.com/avhadatharva2524/V2G-Saving-Calculator.git
cd V2G-Saving-Calculator

# 2. Create and activate a Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install all dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Launch the Streamlit web application (opens browser automatically)
streamlit run app.py --server.headless false
```

The app will open automatically in your browser at `http://localhost:8501` (press `Ctrl + C` in the terminal to stop the server).

### Running Again Later (After Initial Setup)

```bash
cd V2G-Saving-Calculator
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
streamlit run app.py --server.headless false
```

### Running Unit Tests

```bash
pytest -v
```

---

## ☁️ Deployment on Streamlit Community Cloud

This repository is pre-configured for zero-configuration deployment on **Streamlit Community Cloud**:

1. Push this directory to a public or private **GitHub** repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Under **Advanced settings**, confirm **Python version** is set to **3.12** (also pinned automatically via `.python-version` and `runtime.txt`).
5. Click **Deploy!** — no API keys or secrets are required because the Fraunhofer ISE Energy-Charts API is publicly accessible under **CC BY 4.0**.

---

## 🔮 Future Improvements

- **German Retail & §14a EnWG Tariff Layer**: Incorporate dynamic grid fees (*zeitvariable Netzentgelte* under §14a EnWG), electricity tax (*Stromsteuer*), VAT, and bidirectional metering levies alongside wholesale spot prices.
- **Rooftop Solar PV Co-Optimization**: Couple local residential PV generation forecasts with day-ahead V2G dispatch to maximize self-consumption before exporting to the grid.
- **Empirical Battery Degradation Modeling**: Replace the linear throughput hurdle with chemistry-specific (LFP vs. NMC) rainflow cycle-depth and SoC-dependent calendar aging models.
- **Mobility Departure Schedules**: Support multi-day commuter departure timestamps and target departure SoC constraints (e.g., *"Must reach 80% SoC by 07:30 on weekdays"*).
- **Intraday Continuous & FCR/aFRR Stacking**: Extend revenue modeling from EPEX Day-Ahead auctions to 15-minute Intraday Continuous spreads and frequency containment reserves.

---

## 📄 Data Attribution & License

- **Electricity Market Data**: Day-ahead spot prices (`DE-LU`) courtesy of [Fraunhofer ISE Energy-Charts](https://api.energy-charts.info/) / Bundesnetzagentur | SMARD.de, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Source Code**: Released under the [MIT License](LICENSE).
