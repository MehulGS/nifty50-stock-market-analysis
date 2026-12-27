# Nifty 50 Stock Market Analysis & Portfolio Strategy

An end-to-end financial analytics project covering approximately two decades of Nifty 50 constituent stock data. Built as the Intellipaat Executive Post Graduate Capstone Project.

---

## Problem Statement

Indian equity markets contain decades of historical price data, but extracting actionable insight requires systematic analysis of volatility, return patterns, and risk-adjusted performance. This project addresses four core tasks:

1. **Volatility Analysis** – Identify drivers of stock volatility using the latest 10 years of data.  
2. **Stock Selection** – Rank and select promising stocks using a transparent, multi-metric scoring system.  
3. **Portfolio Strategy** – Construct and backtest portfolios with clearly stated assumptions.  
4. **Machine Learning** – Predict next-day return direction using historical features.

---

## Project Objectives

- Load and clean all 49 available Nifty 50 constituent CSV files automatically.
- Perform comprehensive EDA including return distributions, correlations, and outlier analysis.
- Compute volatility indicators: rolling volatility, drawdown, RSI, beta, Sharpe ratio.
- Select the top 10 stocks using a composite scoring methodology.
- Build and backtest equal-weight and inverse-volatility portfolios.
- Compare portfolio performance against the Nifty 50 benchmark.
- Train a machine learning classifier to predict next-day return direction.
- Present all results in an interactive Streamlit dashboard.

---

## Dataset Description

| File | Description | Date Range | Rows |
|------|-------------|------------|------|
| `ADANIPORTS.csv` … `ZEEL.csv` | Individual stock daily OHLCV data | 2000–2021 (varies) | 2,598–5,306 |
| `NIFTY50_all.csv` | All constituent stock data combined | 2007–2021 | 235,192 |
| `stock_metadata.csv` | Company name, sector, ISIN | — | 50 |
| `INFRATEL.csv` | Empty file (stock delisted) | — | 0 (skipped) |

**Columns in every stock file:**  
`Date, Symbol, Series, Prev Close, Open, High, Low, Last, Close, VWAP, Volume, Turnover, Trades, Deliverable Volume, %Deliverble`

**Note:** Some stocks use older ticker symbols in the Symbol column (e.g. HEROHONDA for HEROMOTOCO). The filename is used as the stable ticker throughout.

---

## Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.14 | Runtime |
| Pandas 3.x | Data loading, cleaning, manipulation |
| NumPy | Numerical calculations, ML model |
| Plotly | Interactive charts |
| Matplotlib / Seaborn | Static charts |
| Streamlit 1.69 | Interactive dashboard |
| scikit-learn (metrics only) | Evaluation metrics |

> **Note:** scikit-learn compiled C extensions (RandomForestClassifier) are blocked by the system Application Control policy. The ML model is implemented as a pure-Python/NumPy bagged decision tree ensemble that is functionally equivalent to a shallow Random Forest.

---

## Project Structure

```
Project/
│
├── Data/
│   ├── ADANIPORTS.csv ... ZEEL.csv   (49 individual stock files)
│   ├── NIFTY50_all.csv               (combined benchmark data)
│   └── stock_metadata.csv            (company names and sectors)
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py        Load and inspect all CSV files
│   ├── preprocessing.py      Clean, combine, compute returns
│   ├── analysis.py           EDA: summaries, correlations, outliers
│   ├── volatility.py         Volatility indicators, drawdown, beta
│   ├── stock_selection.py    Multi-metric scoring and ranking
│   ├── portfolio.py          Portfolio construction and backtest
│   └── ml_model.py           Feature engineering and ML classifier
│
├── outputs/                  Generated outputs (test logs)
│
├── app.py                    Streamlit dashboard (main entry point)
├── requirements.txt          Python dependencies
├── test_pipeline.py          End-to-end pipeline smoke test
└── README.md                 This file
```

---

## Installation Instructions

### 1. Prerequisites

- Python 3.8 or later (tested on Python 3.14.7)
- pip

### 2. Set up a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The `requirements.txt` includes:
```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
plotly>=5.10.0
scikit-learn>=1.1.0
streamlit>=1.20.0
```

---

## Running the Dashboard

```bash
streamlit run app.py
```

The dashboard opens in your browser at `http://localhost:8501`.

---

## Dashboard Sections

### A. Market Overview
- KPIs: total stocks, records, date range.
- Top 10 and bottom 10 all-time performers.
- Sector distribution pie chart.
- Distribution of annualised returns.

### B. Stock Analysis
- Dropdown to select any of the 49 stocks.
- Date range slider.
- Price chart with 20, 50, and 200-day moving averages.
- Daily returns bar chart (green/red).
- Volume chart.
- RSI (14-period) with overbought/oversold lines.
- Return distribution histogram.

### C. Volatility Analysis
- 10-year window (latest 10 years of data).
- Most and least volatile stocks table.
- Annualised volatility bar chart.
- Risk vs Return scatter plot (coloured by Sharpe ratio).
- Rolling volatility explorer (20-day and 50-day).
- Drawdown chart.
- Pairwise return correlation heatmap.

### D. Stock Ranking
- Full ranking table (all 49 stocks, 5-metric composite score).
- Top 10 selected stocks with reasons.
- Composite score bar chart.

### E. Portfolio Analysis
- Toggle between Equal-Weight and Inverse-Volatility strategies.
- Allocation pie chart.
- Weights table.
- In-sample and out-of-sample backtest metrics.
- Cumulative return chart with benchmark overlay.
- Strategy comparison table.

### F. Machine Learning
- Model: Bagged Decision Tree ensemble (30 trees, max depth 3).
- Target: predict next-day return direction (up = 1, down/flat = 0).
- Metrics: accuracy, precision, recall, F1, vs majority-class baseline.
- Confusion matrix heatmap.
- Feature importance bar chart (top 15 features).
- Actual vs predicted scatter (last 120 test days).

---

## Methodology

### EDA
Daily returns are computed as `(Close_t / Close_{t-1}) - 1`. Stocks are sorted chronologically. Missing close prices are dropped. The analysis covers the full available history of each stock (2000–2021 for most, shorter for newer listings).

### Volatility Analysis
Focuses on the latest 10 years (`2011-05-01` to `2021-04-30`). Annualised volatility = daily return std × √252. Rolling volatility uses 20-day and 50-day windows. Drawdown = (price − rolling peak) / rolling peak. Beta = Cov(stock, benchmark) / Var(benchmark) using the NIFTY50_all mean index as the benchmark.

**Risk-free rate assumption:** 6% per annum (approximate Indian 10-year Government Securities yield).

### Stock Selection
Five metrics are min-max normalised to [0, 1] and combined with weights:

| Metric | Weight |
|--------|--------|
| Annualised Return | 25% |
| Annualised Volatility (inverted) | 20% |
| Sharpe Ratio | 30% |
| Maximum Drawdown (less negative = better) | 15% |
| Momentum | 10% |

The top 10 stocks by composite score are selected.

**Limitation:** Rankings are based entirely on historical data. Past performance does not predict future returns.

### Portfolio Strategy
Two strategies are built from the 10 selected stocks:

1. **Equal-Weight (EW):** Each stock receives weight 1/10 = 10%.
2. **Inverse-Volatility (IV):** Weight = (1/vol_i) / sum(1/vol_j). Lower-volatility stocks receive higher weights.

**Backtest setup:**
- 10-year data split 70% in-sample / 30% out-of-sample.
- Weights are computed from in-sample data only (no look-ahead).
- No transaction costs (assumption: long-term buy-and-hold, low turnover).
- Annual rebalancing cadence assumed.

### Machine Learning
**Features** (all use only information available before the prediction date):
- Lagged returns: 1, 2, 3, 5, 10 days.
- Rolling mean and std: 5, 10, 20-day windows.
- SMA ratios: price / 20-day SMA, price / 50-day SMA.
- Momentum: 10-day and 20-day price change.
- RSI (14-period).
- Volume change (1-day).

**Splits:** Chronological 80/20 train/test. No random shuffling.

**Model:** Bagged Decision Tree ensemble (20 trees, max depth 3, bootstrap sampling). Equivalent in concept to a shallow Random Forest.

**Limitation:** No machine learning model can reliably predict stock market direction. The model is for educational purposes only.

---

## Important Assumptions

1. Risk-free rate = 6% per annum throughout.
2. Benchmark = average daily close of all NIFTY50_all.csv constituents (proxy for Nifty 50 index).
3. All returns are unadjusted (dividends and splits not accounted for).
4. INFRATEL.csv is empty (delisted stock) and is skipped.
5. Stocks with changed ticker symbols (e.g. HEROHONDA → HEROMOTOCO) are treated as continuous history.
6. Transaction costs are not modelled.

---

## Limitations

- Price data is unadjusted; actual returns may differ due to corporate actions.
- The Nifty 50 benchmark proxy (mean close of constituents) is not the actual Nifty 50 index level.
- The ML model uses a pure-NumPy ensemble (not scikit-learn Random Forest) due to system policy restrictions.
- Stock selection is entirely backward-looking; it may not generalise to future periods.
- Data ends at April 2021; more recent market conditions are not reflected.

---

## Disclaimer

> This project is for **educational and research purposes only**. It is not financial advice. The portfolio strategies, stock selections, and ML predictions presented here do not constitute a recommendation to buy or sell any security. Past performance does not guarantee future results. Always consult a qualified financial advisor before making investment decisions.

---

*Intellipaat Executive Post Graduate Certification in Data Science & AI — Capstone Project*
