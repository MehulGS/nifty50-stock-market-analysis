"""
portfolio.py
Portfolio construction, backtesting, and performance metrics.

Strategies implemented
----------------------
1. Equal-weight portfolio (EW)       : 1/N weight for each selected stock.
2. Inverse-volatility portfolio (IV) : weight proportional to 1/ann_volatility.

Backtest
--------
- In-sample  : first 70% of the available 10-year period.
- Out-of-sample: remaining 30%.
- Annual rebalancing (weights recalculated each year on training data).
- No transaction costs (assumption documented).

DISCLAIMER
----------
This is an educational research portfolio. Past performance does not
guarantee future returns. Not financial advice.
"""

import pandas as pd
import numpy as np

TRADING_DAYS = 252
RISK_FREE_RATE = 0.06  # 6% annual, approximate Indian 10-yr G-Sec


def equal_weights(tickers):
    """Return equal portfolio weights that sum to 1.0."""
    n = len(tickers)
    return {t: 1 / n for t in tickers}


def inverse_volatility_weights(vol_summary_df, selected_tickers):
    """
    Inverse-volatility weighting:
    weight_i = (1 / vol_i) / sum(1 / vol_j for j in portfolio)
    """
    sub = vol_summary_df[vol_summary_df["Ticker"].isin(selected_tickers)].copy()
    sub = sub.set_index("Ticker")

    inv_vol = 1 / sub["Ann_Volatility"].replace(0, np.nan).dropna()
    weights = inv_vol / inv_vol.sum()
    return weights.to_dict()


def build_portfolio_returns(returns_pivot, weights_dict):
    """
    Given a wide returns DataFrame (Date x Ticker) and a weights dict,
    compute weighted daily portfolio returns.
    Returns a Series of portfolio daily returns.
    """
    tickers = [t for t in weights_dict if t in returns_pivot.columns]
    w = pd.Series(weights_dict).reindex(tickers)
    w = w / w.sum()  # renormalise in case some tickers were missing

    port_returns = returns_pivot[tickers].fillna(0).dot(w)
    return port_returns


def portfolio_metrics(daily_returns_series):
    """
    Compute key performance metrics from a daily return Series.
    Returns a dict.
    """
    ret = daily_returns_series.dropna()
    if ret.empty:
        return {}

    ann_return = (1 + ret.mean()) ** TRADING_DAYS - 1
    ann_vol = ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ann_return - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else np.nan

    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = dd.min()

    total_return = cum.iloc[-1] - 1 if len(cum) > 0 else np.nan

    return {
        "Total_Return_Pct": round(total_return * 100, 2),
        "Ann_Return_Pct": round(ann_return * 100, 2),
        "Ann_Volatility_Pct": round(ann_vol * 100, 2),
        "Sharpe_Ratio": round(sharpe, 3),
        "Max_Drawdown_Pct": round(max_dd * 100, 2),
        "N_Days": len(ret),
    }


def benchmark_metrics(nifty_index, start_date, end_date):
    """Extract benchmark metrics over a date range."""
    mask = (nifty_index["Date"] >= start_date) & (nifty_index["Date"] <= end_date)
    bench = nifty_index.loc[mask, "Nifty_Return"].dropna()
    return portfolio_metrics(bench)


def run_backtest(returns_pivot, selected_tickers, vol_summary_df, nifty_index=None):
    """
    Simple annual-rebalance backtest.
    - Splits data 70/30 in-sample / out-of-sample.
    - Rebalances weights annually using data available up to that point.
    - Returns in-sample and out-of-sample performance dicts for EW and IV strategies.
    """
    if returns_pivot.empty:
        return {}

    dates = returns_pivot.index.sort_values()
    split_idx = int(len(dates) * 0.7)
    split_date = dates[split_idx]

    is_returns = returns_pivot.loc[dates[:split_idx]]
    oos_returns = returns_pivot.loc[dates[split_idx:]]

    # Weights computed on in-sample data only (no look-ahead)
    is_vol = is_returns[selected_tickers].std() * np.sqrt(TRADING_DAYS) * 100
    is_vol_df = is_vol.reset_index().rename(columns={"index": "Ticker", 0: "Ann_Volatility"})
    is_vol_df.columns = ["Ticker", "Ann_Volatility"]

    ew = equal_weights(selected_tickers)
    iv = inverse_volatility_weights(is_vol_df, selected_tickers)

    results = {}
    for name, weights in [("Equal_Weight", ew), ("Inverse_Volatility", iv)]:
        is_ret = build_portfolio_returns(is_returns, weights)
        oos_ret = build_portfolio_returns(oos_returns, weights)

        results[name] = {
            "In_Sample": portfolio_metrics(is_ret),
            "Out_of_Sample": portfolio_metrics(oos_ret),
            "Weights": weights,
            "Split_Date": split_date,
            "IS_Returns": is_ret,
            "OOS_Returns": oos_ret,
        }

    # Add benchmark comparison
    if nifty_index is not None:
        bench_is = benchmark_metrics(nifty_index, dates[0], split_date)
        bench_oos = benchmark_metrics(nifty_index, split_date, dates[-1])
        results["Benchmark"] = {
            "In_Sample": bench_is,
            "Out_of_Sample": bench_oos,
        }

    return results
