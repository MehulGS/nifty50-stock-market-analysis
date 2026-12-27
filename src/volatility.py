"""
volatility.py
Volatility analysis for the latest 10 years of data.
Computes rolling volatility, annualised volatility, drawdown, RSI,
momentum, beta, and risk-adjusted returns.
"""

import pandas as pd
import numpy as np

TRADING_DAYS = 252  # Indian market trading days per year


def compute_rolling_volatility(df, windows=(20, 50)):
    """
    Add rolling volatility columns to a single-stock DataFrame.
    Volatility = rolling std of daily returns * sqrt(252) for annualised figure.
    """
    df = df.copy().sort_values("Date")
    for w in windows:
        col = f"RollingVol_{w}d"
        df[col] = df["Daily_Return"].rolling(w).std() * np.sqrt(TRADING_DAYS)
    return df


def compute_annualised_volatility(returns_series):
    """Annualised volatility from a series of daily returns."""
    return returns_series.std() * np.sqrt(TRADING_DAYS)


def compute_moving_averages(df, windows=(20, 50, 100, 200)):
    """Add SMA columns to a single-stock DataFrame."""
    df = df.copy().sort_values("Date")
    for w in windows:
        if len(df) >= w:
            df[f"SMA_{w}"] = df["Close"].rolling(w).mean()
    return df


def compute_max_drawdown(close_series):
    """
    Maximum drawdown = worst peak-to-trough decline.
    Returns a float (negative percentage, e.g. -0.42 means -42%).
    """
    roll_max = close_series.cummax()
    drawdown = (close_series - roll_max) / roll_max
    return drawdown.min()


def compute_drawdown_series(close_series):
    """Return the full drawdown time series."""
    roll_max = close_series.cummax()
    return (close_series - roll_max) / roll_max


def compute_rsi(close_series, period=14):
    """
    Relative Strength Index (14-period).
    Returns a Series aligned with the input index.
    """
    delta = close_series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_momentum(close_series, period=20):
    """Price momentum: percentage change over `period` days."""
    return close_series.pct_change(period)


def compute_beta(stock_returns, benchmark_returns):
    """
    Beta of a stock relative to benchmark.
    Uses NumPy on aligned index intersection to avoid slow pd.concat.
    Returns np.nan if insufficient data.
    """
    # Align on common dates using index intersection
    common_idx = stock_returns.index.intersection(benchmark_returns.index)
    if len(common_idx) < 30:
        return np.nan
    s = stock_returns.loc[common_idx].values.astype(float)
    b = benchmark_returns.loc[common_idx].values.astype(float)
    # Remove NaNs
    mask = ~(np.isnan(s) | np.isnan(b))
    s, b = s[mask], b[mask]
    if len(s) < 30:
        return np.nan
    var_b = np.var(b, ddof=1)
    if var_b == 0:
        return np.nan
    cov = np.cov(s, b, ddof=1)[0, 1]
    return cov / var_b


def compute_volatility_summary(df_10yr, nifty_index=None):
    """
    For each stock in the 10-year window, compute a full volatility summary.
    Avoids pandas groupby on large DataFrames (slow on pandas 3.x / Python 3.14).
    Returns a DataFrame with one row per stock.
    """
    rows = []

    # Build benchmark return series if available
    bench_returns = None
    if nifty_index is not None:
        bench_returns = nifty_index.set_index("Date")["Nifty_Return"].dropna()

    # Sort once, then split manually to avoid repeated groupby overhead
    df_sorted = df_10yr.sort_values(["Ticker", "Date"])
    tickers = df_sorted["Ticker"].unique()

    for ticker in tickers:
        grp = df_sorted[df_sorted["Ticker"] == ticker]
        ret = grp["Daily_Return"].dropna()
        close_series = grp.set_index("Date")["Close"]

        if len(ret) < 30:
            continue

        ret_vals = ret.values.astype(float)
        ann_vol = float(np.std(ret_vals, ddof=1)) * np.sqrt(TRADING_DAYS)
        max_dd = float(compute_max_drawdown(close_series))
        ann_ret = (1 + float(np.mean(ret_vals))) ** TRADING_DAYS - 1
        rf = 0.06  # risk-free rate: 6% Indian 10-yr G-Sec approximate
        sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else np.nan

        # Rolling vol averages using pandas rolling (fast path)
        ret_series = pd.Series(ret_vals)
        rv20_arr = ret_series.rolling(20).std().values * np.sqrt(TRADING_DAYS)
        rv50_arr = ret_series.rolling(50).std().values * np.sqrt(TRADING_DAYS)
        rv20_mean = float(np.nanmean(rv20_arr)) if not np.all(np.isnan(rv20_arr)) else np.nan
        rv50_mean = float(np.nanmean(rv50_arr)) if not np.all(np.isnan(rv50_arr)) else np.nan

        # Beta
        beta = np.nan
        if bench_returns is not None:
            stock_ret_indexed = grp.set_index("Date")["Daily_Return"].dropna()
            beta = compute_beta(stock_ret_indexed, bench_returns)

        # Momentum: mean 20-day price change
        close_arr = close_series.values.astype(float)
        mom_arr = np.where(close_arr[:-20] > 0,
                           (close_arr[20:] - close_arr[:-20]) / close_arr[:-20],
                           np.nan) if len(close_arr) > 20 else np.array([np.nan])
        mom = float(np.nanmean(mom_arr))

        rows.append({
            "Ticker": ticker,
            "Ann_Volatility": round(ann_vol * 100, 2),
            "Ann_Return_Pct": round(ann_ret * 100, 2),
            "Sharpe_Ratio": round(sharpe, 3) if not np.isnan(sharpe) else np.nan,
            "Max_Drawdown_Pct": round(max_dd * 100, 2),
            "Mean_RollingVol_20d": round(rv20_mean * 100, 2) if not np.isnan(rv20_mean) else np.nan,
            "Mean_RollingVol_50d": round(rv50_mean * 100, 2) if not np.isnan(rv50_mean) else np.nan,
            "Beta": round(beta, 3) if not np.isnan(beta) else np.nan,
            "Momentum": round(mom * 100, 4) if not np.isnan(mom) else np.nan,
            "N_Days": len(grp),
        })

    vol_summary = pd.DataFrame(rows).sort_values("Ann_Volatility", ascending=False)
    return vol_summary
