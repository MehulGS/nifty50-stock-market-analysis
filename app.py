"""
app.py  –  Nifty 50 Stock Market Analysis & Portfolio Strategy
Streamlit dashboard

Run with:  streamlit run app.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Make src importable
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Streamlit page config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Nifty 50 Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for financial look ─────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e2130;
        border: 1px solid #2d3348;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .stMetric label { font-size: 0.8rem !important; color: #9ca3af !important; }
    section[data-testid="stSidebar"] { background: #111827; }
    h1, h2, h3 { color: #f9fafb; }
    .disclaimer {
        background: #1f2937;
        border-left: 4px solid #f59e0b;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 0.82rem;
        color: #d1d5db;
    }
</style>
""", unsafe_allow_html=True)

# ── Imports from src ──────────────────────────────────────────────────────────
from src.data_loader import load_all_stocks, load_nifty50_all, load_metadata
from src.preprocessing import (build_combined_dataset, add_returns,
                                clean_nifty_benchmark, get_latest_n_years,
                                pivot_returns)
from src.analysis import (compute_stock_summary, compute_correlation_matrix,
                           get_best_worst_stocks)
from src.volatility import (compute_volatility_summary, compute_rolling_volatility,
                             compute_moving_averages, compute_drawdown_series,
                             compute_rsi)
from src.stock_selection import rank_stocks, select_top_stocks, build_selection_reasons
from src.portfolio import (equal_weights, inverse_volatility_weights,
                            build_portfolio_returns, portfolio_metrics,
                            run_backtest)
from src.ml_model import run_ml_pipeline


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING  (cached so it only runs once per session)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading and processing data…")
def load_data():
    stocks_dict = load_all_stocks()
    nifty_raw   = load_nifty50_all()
    metadata_df = load_metadata()

    combined = build_combined_dataset(stocks_dict)
    combined = add_returns(combined)

    nifty_index = clean_nifty_benchmark(nifty_raw) if nifty_raw is not None else None

    df_10yr = get_latest_n_years(combined, n=10)
    returns_pivot_10yr = pivot_returns(df_10yr)

    stock_summary    = compute_stock_summary(combined, metadata_df)
    vol_summary      = compute_volatility_summary(df_10yr, nifty_index)
    ranked_stocks    = rank_stocks(vol_summary)
    top_stocks       = select_top_stocks(ranked_stocks, n=10)
    top_stocks       = build_selection_reasons(top_stocks)
    selected_tickers = top_stocks["Ticker"].tolist()

    # Merge metadata for display names
    if not metadata_df.empty:
        name_map = metadata_df.set_index("Symbol")["Company Name"].to_dict()
        sector_map = metadata_df.set_index("Symbol")["Industry"].to_dict()
    else:
        name_map = {}
        sector_map = {}

    # Portfolio
    ew_weights = equal_weights(selected_tickers)
    iv_weights = inverse_volatility_weights(vol_summary, selected_tickers)

    backtest_results = run_backtest(
        returns_pivot_10yr, selected_tickers, vol_summary, nifty_index
    )

    ml_results = run_ml_pipeline(combined, selected_tickers, metadata_df)

    # Correlation matrix
    corr_matrix = compute_correlation_matrix(returns_pivot_10yr)

    return {
        "combined":          combined,
        "df_10yr":           df_10yr,
        "returns_pivot":     returns_pivot_10yr,
        "nifty_index":       nifty_index,
        "stock_summary":     stock_summary,
        "vol_summary":       vol_summary,
        "ranked_stocks":     ranked_stocks,
        "top_stocks":        top_stocks,
        "selected_tickers":  selected_tickers,
        "ew_weights":        ew_weights,
        "iv_weights":        iv_weights,
        "backtest":          backtest_results,
        "ml":                ml_results,
        "corr_matrix":       corr_matrix,
        "name_map":          name_map,
        "sector_map":        sector_map,
        "metadata_df":       metadata_df,
    }


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Nifty 50 Analysis")
    st.markdown("---")
    page = st.radio(
        "Navigate to",
        ["🏠 Market Overview",
         "📊 Stock Analysis",
         "🌪️ Volatility Analysis",
         "🏆 Stock Ranking",
         "💼 Portfolio Analysis",
         "🤖 Machine Learning"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("⚠️ Educational research only. Not financial advice.")
    st.caption("Data: NSE Nifty 50 | Period: up to Apr 2021")

# ── Load data ─────────────────────────────────────────────────────────────────
data = load_data()

combined         = data["combined"]
df_10yr          = data["df_10yr"]
returns_pivot    = data["returns_pivot"]
nifty_index      = data["nifty_index"]
stock_summary    = data["stock_summary"]
vol_summary      = data["vol_summary"]
ranked_stocks    = data["ranked_stocks"]
top_stocks       = data["top_stocks"]
selected_tickers = data["selected_tickers"]
ew_weights       = data["ew_weights"]
iv_weights       = data["iv_weights"]
backtest         = data["backtest"]
ml               = data["ml"]
corr_matrix      = data["corr_matrix"]
name_map         = data["name_map"]
sector_map       = data["sector_map"]
metadata_df      = data["metadata_df"]

all_tickers = sorted(combined["Ticker"].unique().tolist())

def display_name(ticker):
    return name_map.get(ticker, ticker)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE A – MARKET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Market Overview":
    st.title("🏠 Nifty 50 Market Overview")
    st.markdown("Analysis of approximately two decades of Nifty 50 constituent stock data.")

    # KPI row
    total_stocks = combined["Ticker"].nunique()
    total_records = len(combined)
    min_date = combined["Date"].min().date()
    max_date = combined["Date"].max().date()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Stocks", total_stocks)
    c2.metric("Total Records", f"{total_records:,}")
    c3.metric("Data From", str(min_date))
    c4.metric("Data To", str(max_date))

    st.markdown("---")

    # Best and worst performers
    best, worst = get_best_worst_stocks(stock_summary, n=10)

    col_b, col_w = st.columns(2)
    with col_b:
        st.subheader("🟢 Top 10 Performers (All-time Ann. Return)")
        display_best = best[["Ticker", "Company", "Ann_Return_Pct", "Total_Return_Pct", "Sector"]].copy()
        display_best.columns = ["Ticker", "Company", "Ann Return %", "Total Return %", "Sector"]
        st.dataframe(display_best.style.format({"Ann Return %": "{:.1f}", "Total Return %": "{:.1f}"}),
                     use_container_width=True, hide_index=True)

    with col_w:
        st.subheader("🔴 Bottom 10 Performers")
        display_worst = worst[["Ticker", "Company", "Ann_Return_Pct", "Total_Return_Pct", "Sector"]].copy()
        display_worst.columns = ["Ticker", "Company", "Ann Return %", "Total Return %", "Sector"]
        st.dataframe(display_worst.style.format({"Ann Return %": "{:.1f}", "Total Return %": "{:.1f}"}),
                     use_container_width=True, hide_index=True)

    st.markdown("---")

    # Sector distribution
    if "Sector" in stock_summary.columns:
        sector_counts = stock_summary["Sector"].value_counts().reset_index()
        sector_counts.columns = ["Sector", "Count"]
        fig_sector = px.pie(sector_counts, names="Sector", values="Count",
                            title="Stocks by Sector",
                            color_discrete_sequence=px.colors.qualitative.Set3)
        fig_sector.update_layout(paper_bgcolor="#0e1117", font_color="white")
        st.plotly_chart(fig_sector, use_container_width=True)

    # Return distribution across all stocks
    st.subheader("Annual Return Distribution (All Stocks)")
    fig_ret = px.histogram(
        stock_summary.dropna(subset=["Ann_Return_Pct"]),
        x="Ann_Return_Pct", nbins=20,
        labels={"Ann_Return_Pct": "Annualised Return (%)"},
        color_discrete_sequence=["#3b82f6"],
        title="Distribution of Annualised Returns Across All Stocks"
    )
    fig_ret.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e", font_color="white")
    st.plotly_chart(fig_ret, use_container_width=True)

    st.markdown('<div class="disclaimer">Data source: NSE Nifty 50 constituent historical price data. '
                'Annualised returns are calculated from the full available history of each stock, '
                'which varies (2000–2021 for most, shorter for newer listings).</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE B – STOCK ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Stock Analysis":
    st.title("📊 Individual Stock Analysis")

    ticker = st.selectbox(
        "Select a stock",
        all_tickers,
        format_func=lambda t: f"{t}  –  {display_name(t)}"
    )

    stock_df = combined[combined["Ticker"] == ticker].sort_values("Date").copy()

    # Date range filter
    min_d = stock_df["Date"].min().date()
    max_d = stock_df["Date"].max().date()
    d1, d2 = st.slider("Date range", min_value=min_d, max_value=max_d,
                        value=(min_d, max_d), format="YYYY-MM-DD")
    stock_df = stock_df[(stock_df["Date"].dt.date >= d1) & (stock_df["Date"].dt.date <= d2)]

    if stock_df.empty:
        st.warning("No data for the selected range.")
        st.stop()

    # Key metrics
    first_c = stock_df["Close"].iloc[0]
    last_c  = stock_df["Close"].iloc[-1]
    total_ret = (last_c / first_c - 1) * 100
    yrs = max((stock_df["Date"].max() - stock_df["Date"].min()).days / 365.25, 0.01)
    ann_ret = ((1 + total_ret / 100) ** (1 / yrs) - 1) * 100
    vol = stock_df["Daily_Return"].std() * np.sqrt(252) * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Current Price (last)", f"₹{last_c:,.2f}")
    k2.metric("Total Return", f"{total_ret:.1f}%")
    k3.metric("Ann. Return", f"{ann_ret:.1f}%")
    k4.metric("Ann. Volatility", f"{vol:.1f}%")

    st.markdown("---")

    # Price chart with moving averages
    stock_df = compute_moving_averages(stock_df, windows=(20, 50, 200))

    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=stock_df["Date"], y=stock_df["Close"],
                                   name="Close", line=dict(color="#3b82f6", width=1.5)))
    for ma, color in [("SMA_20", "#f59e0b"), ("SMA_50", "#10b981"), ("SMA_200", "#ef4444")]:
        if ma in stock_df.columns:
            fig_price.add_trace(go.Scatter(x=stock_df["Date"], y=stock_df[ma],
                                           name=ma, line=dict(width=1, dash="dot"),
                                           line_color=color))
    fig_price.update_layout(
        title=f"{ticker} – Price History with Moving Averages",
        xaxis_title="Date", yaxis_title="Price (₹)",
        paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e", font_color="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=420,
    )
    st.plotly_chart(fig_price, use_container_width=True)

    # Daily returns chart
    fig_ret = px.bar(stock_df, x="Date", y="Daily_Return",
                     color=stock_df["Daily_Return"].apply(lambda x: "Positive" if x >= 0 else "Negative"),
                     color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444"},
                     title=f"{ticker} – Daily Returns",
                     labels={"Daily_Return": "Daily Return"})
    fig_ret.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e", font_color="white",
                          showlegend=False, height=300)
    st.plotly_chart(fig_ret, use_container_width=True)

    # Volume chart
    if "Volume" in stock_df.columns and stock_df["Volume"].notna().sum() > 10:
        fig_vol = px.bar(stock_df, x="Date", y="Volume",
                         title=f"{ticker} – Trading Volume",
                         color_discrete_sequence=["#6366f1"])
        fig_vol.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                              font_color="white", height=280)
        st.plotly_chart(fig_vol, use_container_width=True)

    # RSI
    rsi_series = compute_rsi(stock_df["Close"])
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=stock_df["Date"], y=rsi_series,
                                 name="RSI(14)", line=dict(color="#a78bfa")))
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ef4444", annotation_text="Overbought (70)")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="#10b981", annotation_text="Oversold (30)")
    fig_rsi.update_layout(title=f"{ticker} – RSI (14-period)",
                          paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                          font_color="white", height=280,
                          yaxis=dict(range=[0, 100]))
    st.plotly_chart(fig_rsi, use_container_width=True)

    # Return distribution
    fig_hist = px.histogram(stock_df.dropna(subset=["Daily_Return"]),
                            x="Daily_Return", nbins=60,
                            title=f"{ticker} – Distribution of Daily Returns",
                            color_discrete_sequence=["#3b82f6"],
                            labels={"Daily_Return": "Daily Return"})
    fig_hist.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                           font_color="white", height=300)
    st.plotly_chart(fig_hist, use_container_width=True)

    st.caption(f"Sector: {sector_map.get(ticker, 'N/A')}  |  Company: {display_name(ticker)}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE C – VOLATILITY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🌪️ Volatility Analysis":
    st.title("🌪️ Volatility Analysis  (Latest 10 Years)")
    st.info("Analysis covers the most recent 10 years of available data: "
            f"{df_10yr['Date'].min().date()} to {df_10yr['Date'].max().date()}")

    # Most and least volatile
    most_vol  = vol_summary.head(10)[["Ticker", "Ann_Volatility", "Ann_Return_Pct",
                                       "Sharpe_Ratio", "Max_Drawdown_Pct"]]
    least_vol = vol_summary.tail(10)[["Ticker", "Ann_Volatility", "Ann_Return_Pct",
                                       "Sharpe_Ratio", "Max_Drawdown_Pct"]]

    cv1, cv2 = st.columns(2)
    with cv1:
        st.subheader("⚡ Most Volatile Stocks")
        st.dataframe(most_vol.style.format({
            "Ann_Volatility": "{:.1f}%",
            "Ann_Return_Pct": "{:.1f}%",
            "Sharpe_Ratio": "{:.2f}",
            "Max_Drawdown_Pct": "{:.1f}%"
        }), use_container_width=True, hide_index=True)
    with cv2:
        st.subheader("🧘 Least Volatile Stocks")
        st.dataframe(least_vol.style.format({
            "Ann_Volatility": "{:.1f}%",
            "Ann_Return_Pct": "{:.1f}%",
            "Sharpe_Ratio": "{:.2f}",
            "Max_Drawdown_Pct": "{:.1f}%"
        }), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Volatility bar chart
    fig_vbar = px.bar(
        vol_summary.sort_values("Ann_Volatility", ascending=False),
        x="Ticker", y="Ann_Volatility",
        title="Annualised Volatility by Stock (10-Year Window)",
        color="Ann_Volatility",
        color_continuous_scale="RdYlGn_r",
        labels={"Ann_Volatility": "Ann. Volatility (%)"},
    )
    fig_vbar.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                           font_color="white", height=400, xaxis_tickangle=-45)
    st.plotly_chart(fig_vbar, use_container_width=True)

    # Risk vs Return scatter
    fig_scatter = px.scatter(
        vol_summary,
        x="Ann_Volatility", y="Ann_Return_Pct",
        text="Ticker", color="Sharpe_Ratio",
        color_continuous_scale="RdYlGn",
        title="Risk vs Return (10-Year Window)",
        labels={"Ann_Volatility": "Annualised Volatility (%)",
                "Ann_Return_Pct": "Annualised Return (%)"},
        hover_data=["Max_Drawdown_Pct", "Sharpe_Ratio"],
    )
    fig_scatter.update_traces(textposition="top center", marker_size=10)
    fig_scatter.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                               font_color="white", height=500)
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.caption("Stocks towards the top-left (high return, low volatility) have the most attractive risk-return profiles.")

    st.markdown("---")

    # Rolling volatility for a selected stock
    st.subheader("Rolling Volatility Explorer")
    vol_ticker = st.selectbox("Select stock for rolling volatility",
                               all_tickers, key="vol_ticker",
                               format_func=lambda t: f"{t}  –  {display_name(t)}")
    stock_10 = df_10yr[df_10yr["Ticker"] == vol_ticker].sort_values("Date").copy()

    if len(stock_10) > 50:
        stock_10 = compute_rolling_volatility(stock_10, windows=(20, 50))
        fig_rv = go.Figure()
        if "RollingVol_20d" in stock_10.columns:
            fig_rv.add_trace(go.Scatter(x=stock_10["Date"], y=stock_10["RollingVol_20d"] * 100,
                                        name="20-day Rolling Vol (%)", line=dict(color="#f59e0b")))
        if "RollingVol_50d" in stock_10.columns:
            fig_rv.add_trace(go.Scatter(x=stock_10["Date"], y=stock_10["RollingVol_50d"] * 100,
                                        name="50-day Rolling Vol (%)", line=dict(color="#6366f1")))
        fig_rv.update_layout(title=f"{vol_ticker} – Rolling Volatility (Annualised)",
                             paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                             font_color="white", height=360,
                             yaxis_title="Annualised Volatility (%)")
        st.plotly_chart(fig_rv, use_container_width=True)

        # Drawdown chart
        dd_series = compute_drawdown_series(stock_10.set_index("Date")["Close"])
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=dd_series.index, y=dd_series * 100,
                                    fill="tozeroy", name="Drawdown (%)",
                                    line=dict(color="#ef4444")))
        fig_dd.update_layout(title=f"{vol_ticker} – Drawdown Chart",
                             paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                             font_color="white", height=320,
                             yaxis_title="Drawdown (%)")
        st.plotly_chart(fig_dd, use_container_width=True)
    else:
        st.warning("Insufficient data in 10-year window for this stock.")

    # Correlation heatmap
    st.markdown("---")
    st.subheader("Return Correlation Heatmap (10-Year, All Stocks)")
    corr_data = corr_matrix.copy()
    fig_heatmap = px.imshow(
        corr_data,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Pairwise Correlation of Daily Returns",
        aspect="auto",
    )
    fig_heatmap.update_layout(paper_bgcolor="#0e1117", font_color="white", height=600)
    st.plotly_chart(fig_heatmap, use_container_width=True)
    st.caption("Stocks with high positive correlation move together, reducing diversification benefit. "
               "A well-diversified portfolio includes stocks with lower inter-correlations.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE D – STOCK RANKING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🏆 Stock Ranking":
    st.title("🏆 Stock Ranking & Selection")

    st.markdown("""
    **Methodology:** Each stock is scored on five dimensions using 10-year data.
    | Metric | Weight | Direction |
    |---|---|---|
    | Annualised Return | 25% | Higher is better |
    | Annualised Volatility | 20% | Lower is better |
    | Sharpe Ratio | 30% | Higher is better |
    | Max Drawdown | 15% | Less negative is better |
    | Momentum | 10% | Higher is better |

    *Risk-free rate assumption: 6% per annum (approximate Indian 10-yr G-Sec yield).*
    """)

    st.subheader("Full Ranking Table (all stocks, 10-year data)")
    display_ranked = ranked_stocks[["Rank", "Ticker", "Composite_Score",
                                    "Ann_Return_Pct", "Ann_Volatility",
                                    "Sharpe_Ratio", "Max_Drawdown_Pct",
                                    "Momentum", "Beta"]].copy()
    display_ranked.insert(2, "Company", display_ranked["Ticker"].map(lambda t: display_name(t)))
    st.dataframe(
        display_ranked.style.format({
            "Composite_Score": "{:.3f}",
            "Ann_Return_Pct": "{:.1f}%",
            "Ann_Volatility": "{:.1f}%",
            "Sharpe_Ratio": "{:.2f}",
            "Max_Drawdown_Pct": "{:.1f}%",
            "Momentum": "{:.2f}%",
            "Beta": "{:.2f}",
        }),
        use_container_width=True, hide_index=True
    )

    st.markdown("---")
    st.subheader("🌟 Top 10 Selected Stocks")

    display_top = top_stocks[["Rank", "Ticker", "Composite_Score",
                               "Ann_Return_Pct", "Ann_Volatility",
                               "Sharpe_Ratio", "Max_Drawdown_Pct", "Reason"]].copy()
    display_top.insert(2, "Company", display_top["Ticker"].map(lambda t: display_name(t)))
    st.dataframe(
        display_top.style.format({
            "Composite_Score": "{:.3f}",
            "Ann_Return_Pct": "{:.1f}%",
            "Ann_Volatility": "{:.1f}%",
            "Sharpe_Ratio": "{:.2f}",
            "Max_Drawdown_Pct": "{:.1f}%",
        }),
        use_container_width=True, hide_index=True
    )

    # Score bar chart
    fig_scores = px.bar(
        display_top.sort_values("Composite_Score"),
        x="Composite_Score", y="Ticker",
        orientation="h",
        color="Composite_Score",
        color_continuous_scale="Blues",
        title="Top 10 Stocks – Composite Selection Score",
        labels={"Composite_Score": "Score (0–1)"},
    )
    fig_scores.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                              font_color="white", height=400)
    st.plotly_chart(fig_scores, use_container_width=True)

    st.markdown('<div class="disclaimer">⚠️ Stock selection is based purely on historical metrics. '
                'Past performance does not predict future results. '
                'This is a research exercise, not investment advice.</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE E – PORTFOLIO ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💼 Portfolio Analysis":
    st.title("💼 Portfolio Analysis")
    st.markdown('<div class="disclaimer">⚠️ Educational research portfolio. Not financial advice. '
                'Past performance does not guarantee future results.</div>',
                unsafe_allow_html=True)
    st.markdown("")

    # Portfolio selector
    port_choice = st.radio("Select Portfolio Strategy",
                            ["Equal Weight", "Inverse Volatility"],
                            horizontal=True)

    if port_choice == "Equal Weight":
        weights = ew_weights
        bt_key = "Equal_Weight"
        label = "Equal-Weight Portfolio"
    else:
        weights = iv_weights
        bt_key = "Inverse_Volatility"
        label = "Inverse-Volatility Portfolio"

    # Pie chart of weights
    weight_df = pd.DataFrame([
        {"Ticker": t, "Company": display_name(t), "Weight": w * 100}
        for t, w in weights.items()
    ])
    fig_pie = px.pie(weight_df, names="Ticker", values="Weight",
                     title=f"{label} – Allocation",
                     color_discrete_sequence=px.colors.qualitative.Set2)
    fig_pie.update_layout(paper_bgcolor="#0e1117", font_color="white")
    fig_pie.update_traces(textinfo="label+percent")
    st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Portfolio Weights")
    st.dataframe(weight_df.sort_values("Weight", ascending=False).style.format({"Weight": "{:.2f}%"}),
                 use_container_width=True, hide_index=True)

    st.markdown("---")

    # In-sample / Out-of-sample performance
    if bt_key in backtest:
        bt = backtest[bt_key]
        is_m  = bt["In_Sample"]
        oos_m = bt["Out_of_Sample"]
        split_date = bt["Split_Date"]

        st.subheader(f"Backtest Results  (Split: {split_date.date()})")
        st.caption("In-sample = first 70% of 10-year period | Out-of-sample = last 30%. "
                   "Weights are calculated from in-sample data only (no look-ahead bias). "
                   "No transaction costs assumed.")

        col_is, col_oos = st.columns(2)
        with col_is:
            st.markdown("**In-Sample**")
            for k, v in is_m.items():
                if k != "N_Days":
                    st.metric(k.replace("_", " "), f"{v:.2f}{'%' if 'Pct' in k or 'Return' in k or 'Volatility' in k else ''}")
        with col_oos:
            st.markdown("**Out-of-Sample**")
            for k, v in oos_m.items():
                if k != "N_Days":
                    st.metric(k.replace("_", " "), f"{v:.2f}{'%' if 'Pct' in k or 'Return' in k or 'Volatility' in k else ''}")

        # Cumulative return chart
        is_ret  = bt["IS_Returns"]
        oos_ret = bt["OOS_Returns"]
        full_ret = pd.concat([is_ret, oos_ret])
        cum_ret = (1 + full_ret).cumprod() - 1

        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=is_ret.index, y=((1 + is_ret).cumprod() - 1) * 100,
            name="In-Sample", line=dict(color="#3b82f6")))
        fig_cum.add_trace(go.Scatter(
            x=oos_ret.index, y=((1 + oos_ret).cumprod() - 1) * 100,
            name="Out-of-Sample", line=dict(color="#f59e0b")))

        # Benchmark
        if "Benchmark" in backtest and nifty_index is not None:
            ni = nifty_index.set_index("Date")["Nifty_Return"]
            ni_full = ni.loc[ni.index >= full_ret.index.min()]
            ni_cum = ((1 + ni_full).cumprod() - 1) * 100
            fig_cum.add_trace(go.Scatter(x=ni_cum.index, y=ni_cum,
                                         name="Nifty50 Benchmark",
                                         line=dict(color="#6b7280", dash="dot")))

        fig_cum.add_vline(x=str(split_date.date()), line_dash="dash",
                          line_color="white", annotation_text="Split")
        fig_cum.update_layout(
            title=f"{label} – Cumulative Return (%)",
            paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
            font_color="white", height=420,
            yaxis_title="Cumulative Return (%)",
        )
        st.plotly_chart(fig_cum, use_container_width=True)

        # Compare all strategies
        if "Benchmark" in backtest:
            st.subheader("Strategy Comparison")
            rows = []
            for strat in ["Equal_Weight", "Inverse_Volatility"]:
                if strat in backtest:
                    for period in ["In_Sample", "Out_of_Sample"]:
                        m = backtest[strat][period]
                        rows.append({"Strategy": strat.replace("_", " "),
                                     "Period": period.replace("_", "-"),
                                     **{k: v for k, v in m.items() if k != "N_Days"}})
            if "Benchmark" in backtest:
                for period in ["In_Sample", "Out_of_Sample"]:
                    m = backtest["Benchmark"][period]
                    rows.append({"Strategy": "Nifty50 Benchmark",
                                 "Period": period.replace("_", "-"),
                                 **{k: v for k, v in m.items() if k != "N_Days"}})
            comp_df = pd.DataFrame(rows)
            st.dataframe(comp_df.style.format({
                "Total_Return_Pct": "{:.1f}%",
                "Ann_Return_Pct": "{:.1f}%",
                "Ann_Volatility_Pct": "{:.1f}%",
                "Sharpe_Ratio": "{:.2f}",
                "Max_Drawdown_Pct": "{:.1f}%",
            }), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE F – MACHINE LEARNING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Machine Learning":
    st.title("🤖 Machine Learning – Return Direction Prediction")

    st.markdown(f"""
    **Model:** Random Forest Classifier (100 trees, max depth 5)

    **Target stock:** `{ml['ticker']}` – {display_name(ml['ticker'])}

    **Prediction task:** Predict whether tomorrow's closing return will be **positive (1)** or **not (0)**.

    **Split:** Chronological 80/20 train/test – no random shuffling, no look-ahead.

    **Risk-free rate assumption:** 6% per annum (Indian 10-yr G-Sec approximate).
    """)

    if "error" in ml.get("metrics", {}):
        st.error(f"ML pipeline error: {ml['metrics']['error']}")
        st.stop()

    # Metrics
    metrics = ml["metrics"]
    st.subheader("Model Evaluation Metrics")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy",         f"{metrics.get('Model_Accuracy', 0):.1f}%")
    m2.metric("Precision",        f"{metrics.get('Model_Precision', 0):.1f}%")
    m3.metric("Recall",           f"{metrics.get('Model_Recall', 0):.1f}%")
    m4.metric("F1 Score",         f"{metrics.get('Model_F1', 0):.1f}%")
    m5.metric("Baseline Accuracy",f"{metrics.get('Baseline_Accuracy', 0):.1f}%")

    st.caption(f"Train size: {metrics.get('Train_Size', 0):,} days  |  "
               f"Test size: {metrics.get('Test_Size', 0):,} days  |  "
               f"Positive class (up days) in test: {metrics.get('Positive_Class_Pct', 0):.1f}%")

    # Explanation
    model_acc = metrics.get("Model_Accuracy", 0)
    base_acc  = metrics.get("Baseline_Accuracy", 0)
    lift = model_acc - base_acc
    if lift > 0:
        expl = (f"The model achieves {model_acc:.1f}% accuracy vs the {base_acc:.1f}% baseline "
                f"(always predict the majority class), a lift of +{lift:.1f} percentage points. "
                "This is a modest but meaningful improvement on a very hard prediction problem.")
    else:
        expl = (f"The model achieves {model_acc:.1f}% accuracy, similar to the {base_acc:.1f}% baseline. "
                "Stock direction prediction is an extremely hard problem; "
                "a model near baseline is expected and not surprising.")
    st.info(expl)

    st.markdown("---")

    # Confusion matrix
    if ml.get("confusion_matrix") is not None:
        cm = ml["confusion_matrix"]
        cm_df = pd.DataFrame(cm,
                             index=["Actual: Down (0)", "Actual: Up (1)"],
                             columns=["Predicted: Down (0)", "Predicted: Up (1)"])
        fig_cm = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues",
                           title="Confusion Matrix")
        fig_cm.update_layout(paper_bgcolor="#0e1117", font_color="white", height=350)
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption("Rows = Actual class | Columns = Predicted class")

    st.markdown("---")

    # Feature importance
    if ml.get("feature_importance") is not None:
        fi = ml["feature_importance"].head(15)
        fig_fi = px.bar(fi.sort_values("Importance"),
                        x="Importance", y="Feature", orientation="h",
                        title="Top 15 Feature Importances",
                        color="Importance", color_continuous_scale="Blues",
                        labels={"Importance": "Relative Importance"})
        fig_fi.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
                              font_color="white", height=450)
        st.plotly_chart(fig_fi, use_container_width=True)
        st.caption("Feature importance shows which signals the Random Forest relies on most. "
                   "Lagged returns, RSI, and rolling statistics tend to dominate.")

    st.markdown("---")

    # Actual vs predicted chart
    if ml.get("test_results") is not None:
        test_df = ml["test_results"].copy()
        # Show last 120 trading days for readability
        test_df = test_df.tail(120)
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Actual"],
                                      mode="markers", name="Actual",
                                      marker=dict(color="#10b981", size=6)))
        fig_pred.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Predicted"],
                                      mode="markers", name="Predicted",
                                      marker=dict(color="#f59e0b", symbol="x", size=6)))
        fig_pred.update_layout(
            title=f"Actual vs Predicted Direction – {ml['ticker']} (last 120 test days)",
            paper_bgcolor="#0e1117", plot_bgcolor="#1a1f2e",
            font_color="white", height=320,
            yaxis=dict(tickvals=[0, 1], ticktext=["Down (0)", "Up (1)"]),
        )
        st.plotly_chart(fig_pred, use_container_width=True)

    st.markdown('<div class="disclaimer">⚠️ This model is built for educational purposes only. '
                'No machine learning model can reliably predict stock market direction. '
                'Do not use this for real trading decisions.</div>',
                unsafe_allow_html=True)
