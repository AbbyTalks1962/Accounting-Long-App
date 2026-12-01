import io
import math
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Long-Only Equity Screening Lab", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1700px}
[data-testid="stMetric"]{background:rgba(120,140,160,.09);border:1px solid rgba(120,140,160,.28);padding:14px 16px;border-radius:12px;min-height:108px}
[data-testid="stMetricValue"]{font-weight:750}
h1,h2,h3{letter-spacing:-.025em}
[data-testid="stSidebar"]{border-right:1px solid #e8ebf0}
</style>
""", unsafe_allow_html=True)

DATA_URL = "https://raw.githubusercontent.com/JANalytics/us-stock-universe/main/us_listed_companies.csv"
SOURCE_PAGE = "https://github.com/JANalytics/us-stock-universe"
SECTOR_PALETTE = px.colors.qualitative.Dark24 + px.colors.qualitative.Set3 + px.colors.qualitative.Pastel1


def sector_color_map(sectors):
    names = sorted(str(s) for s in sectors if pd.notna(s))
    return {name: SECTOR_PALETTE[i % len(SECTOR_PALETTE)] for i, name in enumerate(names)}


def style_sector_cells(frame, color_map):
    if frame is None or frame.empty or "Sector" not in frame.columns:
        return frame
    def _style(value):
        return f"background-color: {color_map.get(str(value), '#f3f4f6')}; color: #172033; font-weight: 600"
    return frame.style.map(_style, subset=["Sector"])


@st.cache_data(ttl=12 * 60 * 60, show_spinner=False)
def fetch_sec_dataset():
    response = requests.get(DATA_URL, timeout=60, headers={"User-Agent": "EquityScreeningLab/1.0 educational project"})
    response.raise_for_status()
    return pd.read_csv(io.BytesIO(response.content), low_memory=False)


def numcol(df, names, scale=1.0):
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce") / scale
    return pd.Series(np.nan, index=df.index, dtype=float)


def txtcol(df, names, default="Unknown"):
    for name in names:
        if name in df.columns:
            s = df[name].fillna("").astype(str).str.strip()
            return s.replace("", default)
    return pd.Series(default, index=df.index, dtype=object)


def build_screen_dataset(raw, count=1000):
    d = raw.copy()
    d["Ticker"] = txtcol(d, ["Ticker", "Symbol"], "").str.upper()
    d["Company"] = txtcol(d, ["Issuer Name", "SEC Company Name", "Company", "Security Name"], "Unknown company")
    d["Sector"] = txtcol(d, ["Sector"], "Unclassified")
    d["Industry"] = txtcol(d, ["Industry (SIC Description)", "Industry", "SIC Description"], "Unclassified")

    assets_m = numcol(d, ["Total Assets ($M)"])
    if assets_m.isna().all(): assets_m = numcol(d, ["Assets"]) / 1_000_000
    liabilities_m = numcol(d, ["Liabilities"]) / 1_000_000
    equity_m = numcol(d, ["Shareholders Equity ($M)"])
    if equity_m.isna().all(): equity_m = numcol(d, ["Equity"]) / 1_000_000
    current_assets_m = numcol(d, ["AssetsCurrent"]) / 1_000_000
    current_liabilities_m = numcol(d, ["LiabilitiesCurrent"]) / 1_000_000
    if current_assets_m.isna().all(): current_assets_m = numcol(d, ["Current Assets ($M)"])
    if current_liabilities_m.isna().all(): current_liabilities_m = numcol(d, ["Current Liabilities ($M)"])
    cash_m = numcol(d, ["Cash & Investments ($M)"])
    if cash_m.isna().all(): cash_m = numcol(d, ["Cash", "CashAndCashEquivalentsAtCarryingValue"]) / 1_000_000
    debt_m = numcol(d, ["Total Debt ($M)"])
    if debt_m.isna().all():
        long_debt = numcol(d, ["LongTermDebt", "LongTermDebtNoncurrent"]) / 1_000_000
        current_debt = numcol(d, ["CurrentDebt", "LongTermDebtCurrent"]) / 1_000_000
        # Do not silently assume an unavailable debt component is zero.
        debt_m = long_debt + current_debt
        debt_m = debt_m.where(long_debt.notna() | current_debt.notna())
    revenue_m = numcol(d, ["Revenue ($M)"])
    if revenue_m.isna().all(): revenue_m = numcol(d, ["Revenue"]) / 1_000_000
    net_income_m = numcol(d, ["Net Income ($M)"])
    if net_income_m.isna().all(): net_income_m = numcol(d, ["NetIncome", "NetIncomeLoss"]) / 1_000_000
    gross_profit_m = numcol(d, ["Gross Profit ($M)"])
    if gross_profit_m.isna().all(): gross_profit_m = numcol(d, ["GrossProfit"]) / 1_000_000
    ebit_m = numcol(d, ["Operating Income ($M)"])
    if ebit_m.isna().all(): ebit_m = numcol(d, ["OperatingIncome", "OperatingIncomeLoss"]) / 1_000_000
    ocf_m = numcol(d, ["Operating Cash Flow ($M)"])
    if ocf_m.isna().all(): ocf_m = numcol(d, ["OCF", "NetCashProvidedByUsedInOperatingActivities"]) / 1_000_000
    public_float_m = numcol(d, ["Public Float ($M)"])
    if public_float_m.isna().all(): public_float_m = numcol(d, ["PublicFloat"]) / 1_000_000

    # STA uses the latest available annual filing values in the source dataset.
    d["STA"] = (net_income_m - ocf_m) / assets_m.replace(0, np.nan)

    # P/E proxy: public float / latest annual net income. The source intentionally
    # provides float-based valuation fields, not a complete market-cap history.
    direct_pe = numcol(d, ["P/E", "PE", "PE Ratio", "P/E Ratio", "Trailing P/E", "Float / Net Income"])
    pe_proxy = public_float_m / net_income_m.where(net_income_m > 0)
    d["PE_Ratio"] = direct_pe.where(direct_pe.notna(), pe_proxy)
    d.loc[~np.isfinite(d["PE_Ratio"]) | (d["PE_Ratio"] <= 0), "PE_Ratio"] = np.nan

    # Enterprise yield = EBIT / enterprise value. Prefer a source-provided ratio;
    # otherwise estimate EV only when all required components are available.
    direct_ey = numcol(d, ["Enterprise Yield", "EBIT / Enterprise Value", "EBIT/EV"])
    direct_ev_m = numcol(d, ["Enterprise Value ($M)", "Enterprise Value", "EV ($M)"])
    net_cash_m = numcol(d, ["Net Cash ($M)", "Net Cash"])
    ev_proxy_m = direct_ev_m.copy()
    missing_ev = ev_proxy_m.isna()
    can_use_net_cash = missing_ev & public_float_m.notna() & net_cash_m.notna()
    ev_proxy_m.loc[can_use_net_cash] = public_float_m.loc[can_use_net_cash] - net_cash_m.loc[can_use_net_cash]
    can_build_ev = missing_ev & ev_proxy_m.isna() & public_float_m.notna() & debt_m.notna() & cash_m.notna()
    ev_proxy_m.loc[can_build_ev] = (public_float_m + debt_m - cash_m).loc[can_build_ev]
    ey_proxy = ebit_m / ev_proxy_m.where(ev_proxy_m > 0)
    d["Enterprise_Yield"] = direct_ey.where(direct_ey.notna(), ey_proxy)
    d.loc[~np.isfinite(d["Enterprise_Yield"]), "Enterprise_Yield"] = np.nan

    d["NetIncome_M"] = net_income_m
    d["EBIT_M"] = ebit_m
    d["EV_Proxy_M"] = ev_proxy_m
    d["PublicFloat_M"] = public_float_m
    d["DataSource"] = "SEC filings via JANalytics US stock universe"
    d["DataDate"] = txtcol(d, ["Revenue Period End", "Assets As Of"], "Latest filed period")

    d = d[d["Ticker"].str.len().between(1, 12) & (d["Ticker"] != "UNKNOWN")].copy()
    d = d.drop_duplicates("Ticker")
    if "Data Completeness %" in d:
        d["_completeness"] = pd.to_numeric(d["Data Completeness %"], errors="coerce").fillna(0)
    else:
        d["_completeness"] = d[["STA", "PE_Ratio", "Enterprise_Yield"]].notna().sum(axis=1)
    d = d.sort_values(["_completeness", "Ticker"], ascending=[False, True])
    if count < len(d):
        sectors = sorted(d["Sector"].dropna().unique())
        buckets = {s: d[d["Sector"] == s].copy() for s in sectors}
        chosen = []
        while len(chosen) < count:
            added = False
            for sector in sectors:
                if len(chosen) >= count: break
                if len(buckets[sector]):
                    chosen.append(buckets[sector].iloc[0])
                    buckets[sector] = buckets[sector].iloc[1:]
                    added = True
            if not added: break
        d = pd.DataFrame(chosen)
    return d.drop(columns=["_completeness"], errors="ignore").reset_index(drop=True)


def run_long_only_screen(data):
    # Missing STA cannot be classified into the low-STA half, so it is excluded.
    sta_valid = data[pd.to_numeric(data["STA"], errors="coerce").notna()].copy()
    sta_valid["STA_Rank"] = sta_valid["STA"].rank(method="average", ascending=True)
    sta_valid = sta_valid.sort_values(["STA", "Ticker"], ascending=[True, True]).reset_index(drop=True)
    keep_n = int(math.ceil(len(sta_valid) * 0.50))
    stage1 = sta_valid.head(keep_n).copy()
    stage1["Stage1_Status"] = "Passed: lower-STA half"

    missing_sta = int(data["STA"].isna().sum())
    removed_high_sta = len(sta_valid) - len(stage1)
    rankable_mask = stage1["PE_Ratio"].notna() & stage1["Enterprise_Yield"].notna()
    rankable = stage1[rankable_mask].copy()
    excluded_valuation = int((~rankable_mask).sum())
    if len(rankable):
        # High values are best as explicitly requested; rank 1 is the highest value.
        rankable["P/E_Rank"] = rankable["PE_Ratio"].rank(method="average", ascending=False)
        rankable["Enterprise_Yield_Rank"] = rankable["Enterprise_Yield"].rank(method="average", ascending=False)
        rankable["Average_Rank"] = rankable[["P/E_Rank", "Enterprise_Yield_Rank"]].mean(axis=1)
        rankable = rankable.sort_values(["Average_Rank", "Ticker"], ascending=[True, True]).reset_index(drop=True)
        select_n = int(math.ceil(len(rankable) * 0.15)) if len(rankable) else 0
        selected = rankable.head(select_n).copy()
        selected["Portfolio_Status"] = "Selected — top 15%"
        rankable["Portfolio_Status"] = np.where(rankable.index < select_n, "Selected — top 15%", "Not selected")
    else:
        selected = rankable.copy()
        for col in ["P/E_Rank", "Enterprise_Yield_Rank", "Average_Rank"]:
            rankable[col] = pd.Series(dtype=float)
        rankable["Portfolio_Status"] = pd.Series(dtype=str)

    stage1 = stage1.merge(rankable[["Ticker", "P/E_Rank", "Enterprise_Yield_Rank", "Average_Rank", "Portfolio_Status"]], on="Ticker", how="left", suffixes=("", "_ranked"))
    stage1["Portfolio_Status"] = stage1["Portfolio_Status"].fillna("Excluded: missing P/E or Enterprise Yield")
    stage1["Stage1_Status"] = np.where(stage1["Portfolio_Status"].str.startswith("Selected"), "Passed Stage 1 and selected", "Passed Stage 1")
    stats = {
        "input": len(data), "missing_sta": missing_sta, "sta_valid": len(sta_valid),
        "removed_high_sta": removed_high_sta, "stage1_kept": len(stage1),
        "excluded_valuation": excluded_valuation, "rankable": len(rankable),
        "selected": len(selected), "select_n": int(math.ceil(len(rankable) * 0.15)) if len(rankable) else 0,
    }
    return sta_valid, stage1, rankable, selected, stats


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def fetch_yahoo_prices(tickers, period="max"):
    """Download adjusted daily close prices in batches. Yahoo history is available for each ticker's listing life."""
    import yfinance as yf
    all_tickers = list(dict.fromkeys([str(t).replace(".", "-") for t in tickers if str(t).strip()] + ["SPY"]))
    pieces = []
    batch_size = 35
    for start in range(0, len(all_tickers), batch_size):
        batch = all_tickers[start:start + batch_size]
        raw = yf.download(batch, period=period, auto_adjust=True, group_by="ticker", threads=True, progress=False, timeout=30)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = raw.columns.get_level_values(0)
            for ticker in batch:
                if ticker in level0:
                    sub = raw[ticker]
                    if "Close" in sub.columns:
                        pieces.append(sub["Close"].rename(ticker))
        elif "Close" in raw.columns and len(batch) == 1:
            pieces.append(raw["Close"].rename(batch[0]))
    if not pieces:
        return pd.DataFrame()
    prices = pd.concat(pieces, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index()
    return prices.dropna(how="all")



@st.cache_data(ttl=12 * 60 * 60, show_spinner=False)
def fetch_yahoo_company_detail(ticker):
    """Fetch Yahoo Finance as the primary source for one selected company on demand."""
    import yfinance as yf
    t = yf.Ticker(str(ticker))
    result = {"info": {}, "annual_income": pd.DataFrame(), "annual_balance": pd.DataFrame(),
              "annual_cashflow": pd.DataFrame(), "quarterly_income": pd.DataFrame(),
              "quarterly_balance": pd.DataFrame(), "quarterly_cashflow": pd.DataFrame()}
    try: result["info"] = t.get_info() or {}
    except Exception: pass
    for key, attr in [("annual_income", "financials"), ("annual_balance", "balance_sheet"),
                      ("annual_cashflow", "cashflow"), ("quarterly_income", "quarterly_financials"),
                      ("quarterly_balance", "quarterly_balance_sheet"),
                      ("quarterly_cashflow", "quarterly_cashflow")]:
        try:
            value = getattr(t, attr)
            result[key] = value if isinstance(value, pd.DataFrame) else pd.DataFrame()
        except Exception:
            result[key] = pd.DataFrame()
    return result

def format_statement(frame):
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    out.columns = [pd.to_datetime(c, errors="coerce").strftime("%Y-%m-%d") if not pd.isna(pd.to_datetime(c, errors="coerce")) else str(c) for c in out.columns]
    out = out.apply(pd.to_numeric, errors="coerce")
    return out

def google_finance_search_url(ticker):
    from urllib.parse import quote
    return "https://www.google.com/finance/search?q=" + quote(str(ticker))


def calculate_backtest(prices, portfolio_tickers):
    yahoo_tickers = [str(t).replace(".", "-") for t in portfolio_tickers]
    available = [t for t in yahoo_tickers if t in prices.columns]
    if not available or "SPY" not in prices.columns:
        return pd.DataFrame(), {"available": len(available), "requested": len(yahoo_tickers)}
    stock_prices = prices[available].apply(pd.to_numeric, errors="coerce").sort_index()
    # Keep pre-listing dates as cash (0% daily return); adjusted prices include splits/dividends.
    stock_prices = stock_prices.ffill()
    stock_returns = stock_prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    portfolio_returns = stock_returns.mean(axis=1)
    benchmark = pd.to_numeric(prices["SPY"], errors="coerce").sort_index().ffill()
    benchmark_returns = benchmark.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    result = pd.DataFrame({"Portfolio": portfolio_returns, "S&P 500 (SPY)": benchmark_returns}).dropna(how="all")
    result = result.loc[result.index.notna()]
    result["Portfolio Growth of $1"] = (1 + result["Portfolio"]).cumprod()
    result["S&P 500 Growth of $1"] = (1 + result["S&P 500 (SPY)"]).cumprod()
    return result, {"available": len(available), "requested": len(yahoo_tickers), "missing": sorted(set(yahoo_tickers) - set(available))}


def performance_metrics(returns, growth):
    if len(returns) < 2 or growth.empty:
        return {"total": np.nan, "cagr": np.nan, "vol": np.nan, "drawdown": np.nan}
    total = growth.iloc[-1] - 1
    years = max((growth.index[-1] - growth.index[0]).days / 365.25, 1 / 365.25)
    cagr = growth.iloc[-1] ** (1 / years) - 1 if growth.iloc[-1] > 0 else np.nan
    vol = returns.std(ddof=1) * np.sqrt(252)
    drawdown = (growth / growth.cummax() - 1).min()
    return {"total": total, "cagr": cagr, "vol": vol, "drawdown": drawdown}


st.title("Long-Only Equity Screening Lab")
st.caption("STA quality filter · P/E and Enterprise Yield ranking · long-only portfolio · historical performance")

with st.sidebar:
    st.header("Universe settings")
    count = st.select_slider("Companies to screen", options=[100, 250, 500, 750, 1000, 1500, 2000], value=1000)
    min_completeness = st.slider("Minimum data completeness (%)", 0, 100, 0, 10, help="Uses the source's completeness field when available. This is data availability, not company quality.")
    if st.button("Refresh financial dataset", use_container_width=True):
        fetch_sec_dataset.clear()

try:
    with st.spinner("Loading SEC-derived company fundamentals…"):
        raw = fetch_sec_dataset()
        data = build_screen_dataset(raw, int(count))
except Exception as exc:
    st.error("The company dataset could not be reached. The app downloads one cached CSV from GitHub; it does not make one fundamentals request per company.")
    st.code(str(exc))
    st.markdown(f"Dataset source: [{SOURCE_PAGE}]({SOURCE_PAGE})")
    st.stop()

if "Data Completeness %" in data:
    data = data[pd.to_numeric(data["Data Completeness %"], errors="coerce").fillna(0) >= min_completeness].copy()

st.caption(f"Financial dataset: [JANalytics US stock universe]({SOURCE_PAGE}) · {len(raw):,} source rows · fundamentals are from latest available filings, not historical point-in-time snapshots.")

f1, f2, f3 = st.columns([1, 1, 2])
sectors = sorted(data["Sector"].dropna().unique().tolist())
selected_sectors = f1.multiselect("Sector filter", sectors, default=sectors)
industries = sorted(data.loc[data["Sector"].isin(selected_sectors), "Industry"].dropna().unique().tolist()) if selected_sectors else []
selected_industries = f2.multiselect("Industry filter", industries, default=industries)
search = f3.text_input("Company / ticker search", placeholder="Search company name or ticker")
filtered = data[data["Sector"].isin(selected_sectors) & data["Industry"].isin(selected_industries)].copy()
if search.strip():
    filtered = filtered[filtered["Company"].str.contains(search, case=False, na=False) | filtered["Ticker"].str.contains(search, case=False, na=False)]
if filtered.empty:
    st.warning("No companies match the selected filters.")
    st.stop()

sta_valid, stage1, ranked, selected, stats = run_long_only_screen(filtered)
sector_colors = sector_color_map(filtered["Sector"].dropna().unique())

overview_tab, screening_tab, portfolio_tab, company_tab, backtest_tab = st.tabs(["Overview", "Screening Method", "Long-Only Portfolio", "Company Research", "Backtesting"])

with overview_tab:
    st.header("Screening overview")
    a, b, c, d = st.columns(4)
    a.metric("Companies in filtered universe", f"{stats['input']:,}")
    b.metric("Valid STA observations", f"{stats['sta_valid']:,}", delta=f"{stats['missing_sta']:,} missing STA excluded")
    c.metric("Passed low-STA filter", f"{stats['stage1_kept']:,}", delta=f"{stats['removed_high_sta']:,} highest-STA removed")
    d.metric("Selected for long-only portfolio", f"{stats['selected']:,}", delta=f"Top 15% of {stats['rankable']:,} rankable companies")
    left, right = st.columns(2)
    with left:
        sector_summary = filtered.groupby("Sector", as_index=False).size().sort_values("size", ascending=False)
        st.plotly_chart(px.bar(sector_summary, x="Sector", y="size", color="Sector", color_discrete_map=sector_colors, title="Filtered universe by sector", labels={"size": "Companies"}), use_container_width=True)
    with right:
        flow = pd.DataFrame({"Step": ["Filtered universe", "Valid STA", "Low-STA half", "Valid P/E + EY", "Selected top 15%"], "Companies": [stats["input"], stats["sta_valid"], stats["stage1_kept"], stats["rankable"], stats["selected"]]})
        st.plotly_chart(px.bar(flow, x="Step", y="Companies", title="Screening funnel", text="Companies"), use_container_width=True)
    st.subheader("Current selected companies")
    display_cols = ["Average_Rank", "Ticker", "Company", "Sector", "Industry", "STA", "PE_Ratio", "P/E_Rank", "Enterprise_Yield", "Enterprise_Yield_Rank"]
    st.dataframe(style_sector_cells(selected[[x for x in display_cols if x in selected]], sector_colors), use_container_width=True, hide_index=True)

with screening_tab:
    st.header("Screening methodology")
    st.markdown("""
    ### Stage 1 — remove the 50% with the highest STA
    **STA (scaled total accruals)** = (net income − operating cash flow) ÷ total assets. Companies are sorted from lowest STA to highest STA. The lowest-STA half advances; the half with the highest STA is removed. Companies with missing STA cannot be classified and are excluded.

    ### Stage 2 — rank P/E and Enterprise Yield
    The companies that pass Stage 1 are ranked separately on each ratio. **Higher values receive better ranks**, with rank 1 representing the highest value. The average of the two ranks is calculated for each company. A lower average rank is better.

    - **P/E** = price-to-earnings ratio. This app follows the requested rule that a higher P/E receives a better rank; this is not the usual interpretation in many value-investing screens, where lower P/E is often preferred. Confirm that the higher-is-better direction matches the assignment methodology.
    - **Enterprise Yield** = EBIT ÷ Enterprise Value. Higher enterprise yield means more operating earnings relative to the estimated enterprise value.

    ### Final selection — top 15%
    The app selects the top 15% of companies that passed Stage 1 and have both P/E and Enterprise Yield available. The 15% is calculated from this rankable Stage 1 group, rounded up to a whole company.

    **Missing data rule:** missing STA excludes a company from Stage 1. Missing P/E or Enterprise Yield excludes a company from Stage 2 ranking. Missing values are never replaced with zero or treated as strong performance.
    """)
    m1, m2, m3 = st.columns(3)
    m1.metric("Missing STA excluded", f"{stats['missing_sta']:,}")
    m2.metric("Highest STA removed", f"{stats['removed_high_sta']:,}")
    m3.metric("Missing P/E or Enterprise Yield", f"{stats['excluded_valuation']:,}")
    st.subheader("Stage 1: STA ranking")
    st.dataframe(sta_valid[["Ticker", "Company", "Sector", "Industry", "STA", "STA_Rank"]].head(100), use_container_width=True, hide_index=True)
    st.subheader("Stage 2: valuation ranks")
    stage2_cols = ["Ticker", "Company", "Sector", "Industry", "STA", "PE_Ratio", "P/E_Rank", "Enterprise_Yield", "Enterprise_Yield_Rank", "Average_Rank", "Portfolio_Status"]
    st.dataframe(style_sector_cells(stage1[[c for c in stage2_cols if c in stage1]], sector_colors), use_container_width=True, hide_index=True)
    st.download_button("Download full screening results", stage1.to_csv(index=False).encode("utf-8"), "long_only_screening_results.csv", "text/csv")

with portfolio_tab:
    st.header("Long-only portfolio")
    st.caption("The selected list contains the top 15% by average P/E and Enterprise Yield rank after removing the highest-STA half. It does not create short positions or assign target weights.")
    st.metric("Selected companies", f"{len(selected):,}")
    if len(selected):
        portfolio_cols = ["Average_Rank", "Ticker", "Company", "Sector", "Industry", "STA", "PE_Ratio", "P/E_Rank", "Enterprise_Yield", "Enterprise_Yield_Rank"]
        st.dataframe(style_sector_cells(selected[[c for c in portfolio_cols if c in selected]], sector_colors), use_container_width=True, hide_index=True)
        st.download_button("Download long-only portfolio", selected.to_csv(index=False).encode("utf-8"), "long_only_portfolio.csv", "text/csv")
    else:
        st.warning("No companies qualify. Check whether enough companies have all three required ratios.")


with company_tab:
    st.header("Company research and financial statements")
    st.caption("Choose a company in the selected long-only portfolio to review its business profile and available annual or quarterly statements.")
    if selected.empty:
        st.info("No companies are currently selected. Adjust the screening filters to create a portfolio first.")
    else:
        options = selected.sort_values("Ticker")["Ticker"].astype(str).tolist()
        chosen_ticker = st.selectbox("Portfolio company", options, format_func=lambda x: f"{x} — {selected.loc[selected['Ticker'].astype(str).eq(x), 'Company'].iloc[0]}")
        company_row = selected[selected["Ticker"].astype(str).eq(chosen_ticker)].iloc[0]
        st.subheader(str(company_row["Company"]))
        g1, g2, g3 = st.columns(3)
        g1.metric("Sector", str(company_row.get("Sector", "Not available")))
        g2.metric("Industry", str(company_row.get("Industry", "Not available")))
        g3.metric("Average rank", f"{company_row.get('Average_Rank', np.nan):.2f}" if pd.notna(company_row.get("Average_Rank")) else "N/A")
        st.markdown(f"[Yahoo Finance — primary company data](https://finance.yahoo.com/quote/{chosen_ticker}/) · [Google Finance — supplemental lookup]({google_finance_search_url(chosen_ticker)})")
        st.info("Source priority: Yahoo Finance is the primary source for company profiles and available financial statements. Google Finance is a supplemental reference when Yahoo Finance fields are missing or you want to cross-check market information. Google Finance does not offer a supported public API for this app to import its data automatically, so the app provides a direct lookup link rather than scraping or inventing values. Screening ratios continue to use the clearly identified SEC-derived fundamentals dataset.")
        if st.button("Load Yahoo Finance company data", type="primary"):
            fetch_yahoo_company_detail.clear()
            st.session_state["load_company_detail"] = chosen_ticker
        if st.session_state.get("load_company_detail") == chosen_ticker:
            try:
                with st.spinner(f"Loading primary company information from Yahoo Finance for {chosen_ticker}…"):
                    detail = fetch_yahoo_company_detail(chosen_ticker)
                info = detail.get("info", {}) or {}
                description = info.get("longBusinessSummary") or info.get("description")
                st.subheader("Business overview")
                if description:
                    st.write(description)
                    st.caption("Source: Yahoo Finance")
                else:
                    st.warning("Yahoo Finance did not return a company description. Use the Google Finance supplemental lookup below to check for additional company information.")
                profile_fields = {"Website": info.get("website"), "Country": info.get("country"), "Employees": info.get("fullTimeEmployees"),
                                  "CEO / management details": info.get("companyOfficers") and ", ".join([x.get("name", "") for x in info.get("companyOfficers", [])[:3]])}
                profile_fields = {k: v for k, v in profile_fields.items() if v not in (None, "", 0)}
                if profile_fields:
                    st.dataframe(pd.DataFrame([profile_fields]), use_container_width=True, hide_index=True)
                else:
                    st.warning("Yahoo Finance did not return supplemental profile fields for this company.")
                st.subheader("Financial statements")
                frequency = st.radio("Reporting period", ["Annual", "Quarterly"], horizontal=True, key=f"statement_frequency_{chosen_ticker}")
                prefix = "annual" if frequency == "Annual" else "quarterly"
                statement_specs = [("Income statement", f"{prefix}_income"), ("Balance sheet", f"{prefix}_balance"), ("Cash-flow statement", f"{prefix}_cashflow")]
                missing_statements = []
                for label, key in statement_specs:
                    with st.expander(label, expanded=(label == "Income statement")):
                        statement = format_statement(detail.get(key))
                        if statement.empty:
                            missing_statements.append(label)
                            st.warning(f"Yahoo Finance did not return {frequency.lower()} {label.lower()} data for {chosen_ticker}.")
                            st.markdown(f"[Check {label.lower()} and company information on Google Finance]({google_finance_search_url(chosen_ticker)})")
                        else:
                            st.caption("Source: Yahoo Finance")
                            st.dataframe(statement, use_container_width=True)
                            st.download_button(f"Download {label.lower()} (CSV)", statement.to_csv().encode("utf-8"), f"{chosen_ticker}_{key}.csv", key=f"download_{chosen_ticker}_{key}")
                if missing_statements:
                    st.warning("Some statement data was unavailable from Yahoo Finance. Google Finance is provided as a supplemental manual lookup, but it does not expose a supported API for importing full statements into this app. Do not treat the link as an automatically retrieved replacement.")
                    st.link_button("Open Google Finance for supplemental information", google_finance_search_url(chosen_ticker))
                st.caption("Yahoo Finance is the primary source for the profile and statements shown here. Availability, line items and reporting periods vary by company. Verify units and reporting dates before using values in coursework.")
            except Exception as exc:
                st.error("Yahoo Finance primary company data could not be loaded. Try again later or use the Google Finance supplemental lookup.")
                st.link_button("Open Google Finance supplemental lookup", google_finance_search_url(chosen_ticker))
                st.code(str(exc))
        else:
            st.info("Yahoo Finance data is fetched only when you select a company and request its profile and statements. Google Finance links are available as a supplemental source when Yahoo data is missing.")


with backtest_tab:
    st.header("Historical portfolio performance")
    st.caption("Yahoo Finance is used for adjusted historical share prices. The selected companies are the current screen's constituents, not stocks selected using historical financial statements at each past date.")
    st.warning("Research limitation: this is a historical-price backtest of today's selected companies. Because the screen uses today's/latest available fundamentals and today's active-company universe, the result has look-ahead and survivorship bias. It does not prove the strategy would have selected these companies historically.")
    if selected.empty:
        st.info("There are no selected companies to backtest under the current filters.")
    else:
        col1, col2 = st.columns([1, 2])
        period = col1.selectbox("Yahoo Finance history", ["max", "10y", "5y", "3y", "1y"], index=0, help="Max requests the longest daily price history Yahoo Finance makes available for each ticker. The portfolio begins with the available history returned for this group.")
        col2.caption("Portfolio method: equal-weight daily return across selected stocks. Adjusted prices account for splits and dividends. Stocks with shorter histories contribute 0% while they have no price history; they enter the return series when Yahoo data becomes available.")
        tickers = selected["Ticker"].dropna().astype(str).tolist()
        if st.button("Run / refresh Yahoo Finance backtest", type="primary", disabled=not tickers):
            fetch_yahoo_prices.clear()
            st.session_state["run_backtest"] = True
        if st.session_state.get("run_backtest", False):
            try:
                with st.spinner("Downloading adjusted historical prices from Yahoo Finance in batches…"):
                    prices = fetch_yahoo_prices(tuple(tickers), period)
                if prices.empty:
                    st.error("Yahoo Finance did not return usable price history. Try again later or check ticker symbols.")
                else:
                    results, coverage = calculate_backtest(prices, tickers)
                    if results.empty:
                        st.error("There was not enough overlapping price data to calculate portfolio and benchmark returns.")
                    else:
                        p_metrics = performance_metrics(results["Portfolio"], results["Portfolio Growth of $1"])
                        b_metrics = performance_metrics(results["S&P 500 (SPY)"], results["S&P 500 Growth of $1"])
                        st.caption(f"Data period: {results.index.min().date()} to {results.index.max().date()} · Yahoo returned prices for {coverage['available']} of {coverage['requested']} selected tickers · Benchmark: SPY")
                        if coverage["missing"]:
                            st.info("No usable Yahoo history for: " + ", ".join(coverage["missing"][:25]) + (" …" if len(coverage["missing"]) > 25 else ""))
                        k1, k2, k3, k4 = st.columns(4)
                        k1.metric("Portfolio total return", f"{p_metrics['total']:.1%}", delta=f"vs SPY {p_metrics['total'] - b_metrics['total']:+.1%}")
                        k2.metric("Portfolio CAGR", f"{p_metrics['cagr']:.1%}", delta=f"SPY {b_metrics['cagr']:.1%}")
                        k3.metric("Portfolio annualized volatility", f"{p_metrics['vol']:.1%}", delta=f"SPY {b_metrics['vol']:.1%}")
                        k4.metric("Portfolio maximum drawdown", f"{p_metrics['drawdown']:.1%}", delta=f"SPY {b_metrics['drawdown']:.1%}")
                        chart_data = results[["Portfolio Growth of $1", "S&P 500 Growth of $1"]].rename(columns={"Portfolio Growth of $1": "Selected portfolio", "S&P 500 Growth of $1": "S&P 500 (SPY)"})
                        st.plotly_chart(px.line(chart_data, title="Growth of $1: selected portfolio vs S&P 500", labels={"value": "Portfolio value ($)", "index": "Date"}), use_container_width=True)
                        draw = pd.DataFrame({"Portfolio": results["Portfolio Growth of $1"] / results["Portfolio Growth of $1"].cummax() - 1, "S&P 500 (SPY)": results["S&P 500 Growth of $1"] / results["S&P 500 Growth of $1"].cummax() - 1})
                        st.plotly_chart(px.line(draw, title="Drawdown over time", labels={"value": "Drawdown", "index": "Date"}), use_container_width=True)
                        st.download_button("Download daily backtest returns", results.to_csv().encode("utf-8"), "long_only_backtest_daily_returns.csv", "text/csv")
                        st.caption("Metrics are calculated from daily adjusted-price returns. The benchmark uses SPY. This is an educational historical simulation, not a forecast or a recommendation.")
            except Exception as exc:
                st.error("The Yahoo Finance download failed. Yahoo data access can be intermittent or rate-limited; try again later.")
                st.code(str(exc))
        else:
            st.info("Choose a history period and run the backtest to download Yahoo Finance adjusted prices. The default is the maximum history available.")

st.caption("Sources: SEC-derived latest fundamentals from JANalytics for screening; Yahoo Finance via yfinance as the primary source for selected-company profiles, financial statements and historical adjusted prices; Google Finance as a supplemental manual lookup when Yahoo information is missing or needs cross-checking. Google Finance data is not programmatically scraped. Missing ratios remain missing. Educational screening and historical simulation only; not personalized investment advice.")
