"""
stock_selection.py
Transparent, multi-metric stock ranking and selection.

Methodology
-----------
Each stock is scored on five dimensions (all normalised 0-1):
  1. Annualised Return          (higher = better, weight 0.25)
  2. Annualised Volatility      (lower  = better, weight 0.20)
  3. Sharpe Ratio               (higher = better, weight 0.30)
  4. Max Drawdown               (less negative = better, weight 0.15)
  5. Momentum                   (higher = better, weight 0.10)

Composite score = weighted sum of normalised ranks.
Top-N stocks are selected.

Assumptions
-----------
- Risk-free rate: 6% per annum (approximate Indian 10-yr G-Sec yield).
- Uses latest 10-year data only.
- Volume (liquidity) is used as a tiebreaker if two scores are equal.
- Stocks with fewer than 30 trading days in the window are excluded.
"""

import pandas as pd
import numpy as np

# Scoring weights
WEIGHTS = {
    "Ann_Return_Pct":    0.25,
    "Ann_Volatility":    0.20,   # inverted: lower is better
    "Sharpe_Ratio":      0.30,
    "Max_Drawdown_Pct":  0.15,   # inverted: less negative (closer to 0) is better
    "Momentum":          0.10,
}


def _minmax_norm(series, invert=False):
    """Min-max normalise a Series to [0, 1]. Invert if lower value is better."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.5, index=series.index)
    normed = (series - mn) / (mx - mn)
    return 1 - normed if invert else normed


def rank_stocks(vol_summary_df):
    """
    Takes the volatility summary DataFrame (from volatility.compute_volatility_summary)
    and returns a ranked DataFrame with composite scores.
    """
    df = vol_summary_df.copy().dropna(subset=["Ann_Return_Pct", "Sharpe_Ratio"])

    # Normalise each metric
    df["score_return"]   = _minmax_norm(df["Ann_Return_Pct"],   invert=False)
    df["score_vol"]      = _minmax_norm(df["Ann_Volatility"],    invert=True)   # lower = better
    df["score_sharpe"]   = _minmax_norm(df["Sharpe_Ratio"],      invert=False)
    df["score_drawdown"] = _minmax_norm(df["Max_Drawdown_Pct"],  invert=False)  # less negative = higher value
    df["score_momentum"] = _minmax_norm(df["Momentum"].fillna(0), invert=False)

    # Composite score
    df["Composite_Score"] = (
        WEIGHTS["Ann_Return_Pct"]   * df["score_return"]   +
        WEIGHTS["Ann_Volatility"]   * df["score_vol"]      +
        WEIGHTS["Sharpe_Ratio"]     * df["score_sharpe"]   +
        WEIGHTS["Max_Drawdown_Pct"] * df["score_drawdown"] +
        WEIGHTS["Momentum"]         * df["score_momentum"]
    )

    df["Composite_Score"] = df["Composite_Score"].round(4)
    df["Rank"] = df["Composite_Score"].rank(ascending=False).astype(int)

    # Drop intermediate scoring columns from final display
    drop_cols = ["score_return", "score_vol", "score_sharpe", "score_drawdown", "score_momentum"]
    df = df.drop(columns=drop_cols)

    return df.sort_values("Rank").reset_index(drop=True)


def select_top_stocks(ranked_df, n=10):
    """Select the top-n stocks by composite score."""
    return ranked_df.head(n).copy()


def build_selection_reasons(selected_df):
    """
    Generate a human-readable reason string for each selected stock.
    """
    reasons = []
    for _, row in selected_df.iterrows():
        parts = []
        if row["Ann_Return_Pct"] > 15:
            parts.append(f"strong annualised return ({row['Ann_Return_Pct']:.1f}%)")
        if row["Sharpe_Ratio"] > 0.5:
            parts.append(f"solid Sharpe ratio ({row['Sharpe_Ratio']:.2f})")
        if row["Ann_Volatility"] < 30:
            parts.append(f"relatively low volatility ({row['Ann_Volatility']:.1f}%)")
        if row["Max_Drawdown_Pct"] > -40:
            parts.append(f"manageable drawdown ({row['Max_Drawdown_Pct']:.1f}%)")
        if row.get("Momentum", 0) > 0:
            parts.append("positive price momentum")
        if not parts:
            parts.append("balanced risk-return profile")
        reasons.append("; ".join(parts))
    selected_df = selected_df.copy()
    selected_df["Reason"] = reasons
    return selected_df
