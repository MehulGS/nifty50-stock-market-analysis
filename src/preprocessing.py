"""
preprocessing.py
Cleans, standardises, and combines all stock data into one unified DataFrame.
"""

import pandas as pd
import numpy as np


def clean_single_stock(df, file_key):
    """
    Clean one stock DataFrame:
    - Standardise column names.
    - Parse dates.
    - Remove duplicates and rows with missing Close price.
    - Add a consistent 'Symbol' column using file_key as fallback.
    - Sort chronologically.
    """
    df = df.copy()

    # Standardise column names: strip spaces, title-case known variants
    df.columns = [c.strip() for c in df.columns]

    # Ensure required columns exist
    if "Date" not in df.columns or "Close" not in df.columns:
        return None

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # Drop rows where Close is missing or zero
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df[df["Close"] > 0].copy()

    # Numeric conversion for price/volume columns
    numeric_cols = ["Prev Close", "Open", "High", "Low", "Last", "Close",
                    "VWAP", "Volume", "Turnover"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Use file_key as symbol if Symbol column is missing or blank
    if "Symbol" not in df.columns:
        df["Symbol"] = file_key
    else:
        df["Symbol"] = df["Symbol"].fillna(file_key).astype(str).str.strip()
        df.loc[df["Symbol"] == "", "Symbol"] = file_key

    # Keep file_key as a stable ticker throughout the analysis
    df["Ticker"] = file_key

    # Remove duplicates (same date and ticker)
    df = df.drop_duplicates(subset=["Date", "Ticker"])

    # Sort chronologically
    df = df.sort_values("Date").reset_index(drop=True)

    return df


def build_combined_dataset(stocks_dict):
    """
    Merge all cleaned individual stock DataFrames into one combined DataFrame.
    Each row: one trading day for one stock.
    Uses batch concatenation to avoid pandas 3.x performance issues with many DFs.
    Returns the combined DataFrame.
    """
    cleaned = []
    skipped = []

    for file_key, raw_df in stocks_dict.items():
        clean = clean_single_stock(raw_df, file_key)
        if clean is None or clean.empty:
            skipped.append(file_key)
            continue
        cleaned.append(clean)

    if skipped:
        print(f"  Skipped during cleaning: {skipped}")

    # Batch concat to avoid pandas 3.x slowdown with many DataFrames at once
    batch_size = 10
    batches = []
    for i in range(0, len(cleaned), batch_size):
        batch = pd.concat(cleaned[i:i + batch_size], ignore_index=True)
        batches.append(batch)
    combined = pd.concat(batches, ignore_index=True)

    combined = combined.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    print(f"Combined dataset: {len(combined):,} rows, {combined['Ticker'].nunique()} stocks.")
    return combined


def add_returns(df):
    """
    Add daily return column to a combined DataFrame.
    Uses sort + shift within each Ticker group, then masks cross-ticker boundaries.
    Avoids groupby().pct_change() which is slow on pandas 3.x.
    """
    df = df.copy()
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    # pct_change on the whole column, then zero out the first row of each new ticker
    df["Daily_Return"] = df["Close"].pct_change()
    # Mark first row of each new ticker group as NaN
    ticker_change = df["Ticker"] != df["Ticker"].shift(1)
    df.loc[ticker_change, "Daily_Return"] = float("nan")
    return df


def clean_nifty_benchmark(nifty_raw):
    """
    Build a Nifty 50 index-level price series by averaging across all
    constituent stocks on each trading day.
    Returns a DataFrame with columns: Date, Nifty_Close, Nifty_Return.
    """
    df = nifty_raw.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"])
    df = df[df["Close"] > 0]

    # Aggregate: use mean close across all stocks as a proxy index level
    nifty_index = (
        df.groupby("Date")["Close"]
        .mean()
        .reset_index()
        .rename(columns={"Close": "Nifty_Close"})
        .sort_values("Date")
    )
    nifty_index["Nifty_Return"] = nifty_index["Nifty_Close"].pct_change()
    return nifty_index


def get_latest_n_years(df, n=10):
    """Filter combined DataFrame to only the latest n years of data."""
    max_date = df["Date"].max()
    cutoff = max_date - pd.DateOffset(years=n)
    return df[df["Date"] >= cutoff].copy()


def pivot_close_prices(df):
    """
    Create a wide-format DataFrame: Date as index, Ticker as columns, Close as values.
    """
    pivot = df.pivot_table(index="Date", columns="Ticker", values="Close", aggfunc="last")
    pivot = pivot.sort_index()
    return pivot


def pivot_returns(df):
    """Wide-format daily returns: Date x Ticker."""
    pivot = df.pivot_table(index="Date", columns="Ticker", values="Daily_Return", aggfunc="last")
    pivot = pivot.sort_index()
    return pivot
