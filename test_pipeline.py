"""Quick end-to-end pipeline test."""
import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

print("Loading data...")
from src.data_loader import load_all_stocks, load_nifty50_all, load_metadata
stocks = load_all_stocks()
nifty_raw = load_nifty50_all()
meta = load_metadata()
print(f"  Stocks loaded: {len(stocks)}")

print("Preprocessing...")
from src.preprocessing import (build_combined_dataset, add_returns,
                                clean_nifty_benchmark, get_latest_n_years,
                                pivot_returns)
combined = build_combined_dataset(stocks)
combined = add_returns(combined)
nifty_index = clean_nifty_benchmark(nifty_raw)
df_10yr = get_latest_n_years(combined, n=10)
returns_pivot = pivot_returns(df_10yr)
print(f"  Combined: {combined.shape}, 10yr: {df_10yr.shape}")

print("Analysis...")
from src.analysis import compute_stock_summary, compute_correlation_matrix, get_best_worst_stocks
summary = compute_stock_summary(combined, meta)
best, worst = get_best_worst_stocks(summary, n=5)
print(f"  Best: {best['Ticker'].tolist()}")
print(f"  Worst: {worst['Ticker'].tolist()}")

print("Volatility...")
from src.volatility import compute_volatility_summary
vol_summary = compute_volatility_summary(df_10yr, nifty_index)
print(f"  Vol summary: {vol_summary.shape}")

print("Stock selection...")
from src.stock_selection import rank_stocks, select_top_stocks, build_selection_reasons
ranked = rank_stocks(vol_summary)
top = select_top_stocks(ranked, n=10)
top = build_selection_reasons(top)
selected = top['Ticker'].tolist()
print(f"  Selected: {selected}")

print("Portfolio...")
from src.portfolio import (equal_weights, inverse_volatility_weights,
                            build_portfolio_returns, portfolio_metrics, run_backtest)
ew = equal_weights(selected)
iv = inverse_volatility_weights(vol_summary, selected)
bt = run_backtest(returns_pivot, selected, vol_summary, nifty_index)
print(f"  EW metrics: {bt['Equal_Weight']['In_Sample']}")
print(f"  Backtest keys: {list(bt.keys())}")

print("ML (may take ~90s)...")
from src.ml_model import run_ml_pipeline
ml = run_ml_pipeline(combined, selected, meta)
print(f"  Ticker: {ml['ticker']}")
print(f"  Accuracy: {ml['metrics']['Model_Accuracy']}% (baseline: {ml['metrics']['Baseline_Accuracy']}%)")

print()
print("=" * 40)
print("ALL PIPELINE TESTS PASSED")
print("=" * 40)
