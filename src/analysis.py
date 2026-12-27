"""
analysis.py
EDA functions: summary stats, return distributions, sector mapping, etc.
"""

import pandas as pd
import numpy as np


def compute_stock_summary(df, metadata_df=None):
    """
    For each stock compute key metrics.
    Uses manual ticker filtering to avoid slow pandas 3.x groupby on large frames.
    """
    rows = []
    tickers = df["Ticker"].unique()

    for ticker in tickers:
        grp = df[df["Ticker"] == ticker].sort_values("Date")
        first_close = grp["Close"].iloc[0]
        last_close = grp["Close"].iloc[-1]
        first_date = grp["Date"].iloc[0]
        last_date = grp["Date"].iloc[-1]
        n_days = len(grp)
        years = max((last_date - first_date).days / 365.25, 0.01)

        total_return = (last_close / first_close) - 1 if first_close > 0 else np.nan
        ann_return = (1 + total_return) ** (1 / years) - 1 if not np.isnan(total_return) else np.nan

        daily_ret = grp["Daily_Return"].dropna()
        mean_ret = float(daily_ret.mean()) if len(daily_ret) > 0 else np.nan
        std_ret  = float(daily_ret.std())  if len(daily_ret) > 1 else np.nan

        rows.append({
            "Ticker": ticker,
            "First_Date": first_date,
            "Last_Date": last_date,
            "Records": n_days,
            "Years_Available": round(years, 1),
            "Total_Return_Pct": round(total_return * 100, 2) if not np.isnan(total_return) else np.nan,
            "Ann_Return_Pct": round(ann_return * 100, 2) if not np.isnan(ann_return) else np.nan,
            "Mean_Daily_Return": round(mean_ret * 100, 4) if not np.isnan(mean_ret) else np.nan,
            "Std_Daily_Return": round(std_ret * 100, 4) if not np.isnan(std_ret) else np.nan,
        })

    summary = pd.DataFrame(rows)

    if metadata_df is not None and not metadata_df.empty:
        meta_map = metadata_df.set_index("Symbol")[["Company Name", "Industry"]].to_dict("index")
        summary["Company"] = summary["Ticker"].map(lambda t: meta_map.get(t, {}).get("Company Name", t))
        summary["Sector"] = summary["Ticker"].map(lambda t: meta_map.get(t, {}).get("Industry", "Unknown"))
    else:
        summary["Company"] = summary["Ticker"]
        summary["Sector"] = "Unknown"

    return summary.sort_values("Ann_Return_Pct", ascending=False).reset_index(drop=True)


def compute_monthly_returns(df):
    """Compute mean monthly return per stock."""
    df = df.copy()
    df["YearMonth"] = df["Date"].dt.to_period("M")
    monthly = (
        df.groupby(["Ticker", "YearMonth"])["Daily_Return"]
        .sum()
        .reset_index()
        .rename(columns={"Daily_Return": "Monthly_Return"})
    )
    return monthly


def compute_yearly_returns(df):
    """Compute mean yearly return per stock."""
    df = df.copy()
    df["Year"] = df["Date"].dt.year
    yearly = (
        df.groupby(["Ticker", "Year"])["Daily_Return"]
        .sum()
        .reset_index()
        .rename(columns={"Daily_Return": "Yearly_Return"})
    )
    return yearly


def compute_correlation_matrix(returns_pivot):
    """Compute pairwise return correlation matrix."""
    return returns_pivot.corr()


def detect_outliers(df, threshold=5.0):
    """
    Flag daily returns that exceed `threshold` standard deviations
    from the mean for each stock.
    Returns a filtered DataFrame of outlier rows.
    """
    outliers = []
    for ticker, grp in df.groupby("Ticker"):
        ret = grp["Daily_Return"].dropna()
        if ret.empty:
            continue
        mu, sigma = ret.mean(), ret.std()
        if sigma == 0:
            continue
        z = (ret - mu) / sigma
        mask = z.abs() > threshold
        outlier_rows = grp.loc[ret[mask].index]
        outliers.append(outlier_rows)
    if outliers:
        return pd.concat(outliers)
    return pd.DataFrame()


def get_best_worst_stocks(summary_df, n=5):
    """Return top-n and bottom-n stocks by annualised return."""
    valid = summary_df.dropna(subset=["Ann_Return_Pct"])
    best = valid.nlargest(n, "Ann_Return_Pct")
    worst = valid.nsmallest(n, "Ann_Return_Pct")
    return best, worst
