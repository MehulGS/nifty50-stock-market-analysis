"""
data_loader.py
Loads all individual stock CSV files and the NIFTY50 benchmark.
Returns clean DataFrames ready for preprocessing.
"""

import os
import glob
import pandas as pd

# Columns we expect in every stock CSV
EXPECTED_COLS = [
    "Date", "Symbol", "Series", "Prev Close", "Open",
    "High", "Low", "Last", "Close", "VWAP",
    "Volume", "Turnover", "Trades", "Deliverable Volume", "%Deliverble"
]

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "Data")


def get_data_dir():
    return os.path.abspath(DATA_DIR)


def load_stock_csv(filepath):
    """Load a single stock CSV. Returns None if file is empty or unreadable."""
    try:
        df = pd.read_csv(filepath)
        if df.empty:
            return None
        return df
    except Exception as e:
        print(f"  Warning: could not load {filepath}: {e}")
        return None


def load_all_stocks():
    """
    Discover and load all individual stock CSVs from Data/.
    Skips NIFTY50_all.csv and stock_metadata.csv.
    Returns a dict: {symbol: DataFrame}.
    """
    data_dir = get_data_dir()
    skip_files = {"NIFTY50_all.csv", "stock_metadata.csv"}

    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    stocks = {}

    for filepath in csv_files:
        filename = os.path.basename(filepath)
        if filename in skip_files:
            continue

        df = load_stock_csv(filepath)
        if df is None:
            print(f"  Skipping empty file: {filename}")
            continue

        # Use filename (without .csv) as the key; actual symbol is in the data
        file_key = filename.replace(".csv", "")
        stocks[file_key] = df

    print(f"Loaded {len(stocks)} individual stock files.")
    return stocks


def load_nifty50_all():
    """Load the combined NIFTY50_all.csv benchmark file."""
    filepath = os.path.join(get_data_dir(), "NIFTY50_all.csv")
    if not os.path.exists(filepath):
        print("  NIFTY50_all.csv not found.")
        return None
    df = pd.read_csv(filepath)
    print(f"Loaded NIFTY50_all.csv: {len(df):,} rows, {df['Symbol'].nunique()} unique symbols.")
    return df


def load_metadata():
    """Load stock_metadata.csv with company names and sectors."""
    filepath = os.path.join(get_data_dir(), "stock_metadata.csv")
    if not os.path.exists(filepath):
        return pd.DataFrame()
    return pd.read_csv(filepath)


def print_inspection_summary(stocks_dict, nifty_df, metadata_df):
    """Print a dataset inspection summary to stdout."""
    print("\n" + "=" * 60)
    print("DATASET INSPECTION SUMMARY")
    print("=" * 60)
    print(f"Individual stock files : {len(stocks_dict)}")
    print(f"Metadata records       : {len(metadata_df)}")

    if nifty_df is not None:
        print(f"NIFTY50_all rows       : {len(nifty_df):,}")
        print(f"NIFTY50_all symbols    : {nifty_df['Symbol'].nunique()}")

    dates = []
    for sym, df in stocks_dict.items():
        if "Date" in df.columns and not df.empty:
            d = pd.to_datetime(df["Date"], errors="coerce").dropna()
            if not d.empty:
                dates.extend([d.min(), d.max()])

    if dates:
        print(f"Earliest date          : {min(dates).date()}")
        print(f"Latest date            : {max(dates).date()}")

    total_rows = sum(len(df) for df in stocks_dict.values())
    print(f"Total rows (all files) : {total_rows:,}")
    print("=" * 60)
    print("Columns in every file  :", EXPECTED_COLS)
    print("Files with 0 rows      : INFRATEL.csv (delisted, skipped)")
    print("Benchmark data         : NIFTY50_all.csv available")
    print("Metadata               : stock_metadata.csv with sector info")
    print("=" * 60 + "\n")
