import pandas as pd
import streamlit as st

from src.agent import research_stock

st.set_page_config(
    page_title="AI Investment Researcher",
    page_icon="📈",
    layout="wide",
)

st.title("📈 AI Investment Researcher")
st.caption(
    "Stock research combining Yahoo Finance market data, company fundamentals, "
    "financial news, technical indicators and a locally running Llama model."
)


def metric(label, value, prefix="", suffix=""):
    if value is None or value == "":
        display = "N/A"
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        display = f"{prefix}{value:,.2f}{suffix}"
    else:
        display = str(value)
    st.metric(label, display)


def large_number(value):
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    for divisor, unit in (
        (1_000_000_000_000, "T"),
        (1_000_000_000, "B"),
        (1_000_000, "M"),
    ):
        if abs(number) >= divisor:
            return f"{number / divisor:.2f} {unit}"
    return f"{number:,.2f}"


def large_metric(label, value, currency=""):
    st.metric(label, "N/A" if value is None else f"{currency}{large_number(value)}")


def percentage_metric(label, value):
    if value is None:
        display = "N/A"
    else:
        try:
            display = f"{float(value) * 100:.2f}%"
        except (TypeError, ValueError):
            display = str(value)
    st.metric(label, display)


ticker = st.text_input(
    "Stock ticker",
    value="RELIANCE.NS",
    help="Examples: RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS",
).strip().upper()

if st.button("Generate Investment Research", type="primary", use_container_width=True):
    if not ticker:
        st.error("Enter a stock ticker.")
    else:
        with st.spinner("Collecting market data and running local AI analysis..."):
            result = research_stock(ticker)
        if result.get("error"):
            st.error(result["error"])
        else:
            st.session_state["research_result"] = result
            st.session_state["research_ticker"] = ticker

result = st.session_state.get("research_result")
if result:
    stock = result.get("stock_data", {})
    market = result.get("market_summary", {})
    fundamentals = result.get("fundamentals", {})
    technical = result.get("technical_indicators", {})
    news = result.get("news_data", [])
    currency = stock.get("currency") or ""

    st.divider()
    st.header("📊 Stock Overview")
    st.subheader(stock.get("company_name") or result.get("ticker", ""))

    c1, c2, c3 = st.columns(3)
    with c1:
        metric("Latest available price", stock.get("current_price"), f"{currency} ")
    with c2:
        metric("One-year price change", market.get("period_change_percent"), suffix="%")
    with c3:
        metric("Trading sessions", market.get("trading_sessions"))

    st.caption(
        f"Ticker: {result.get('ticker')} · Price source: "
        f"{stock.get('price_source', 'Unavailable')} · Latest history date: "
        f"{stock.get('latest_history_date', 'Unavailable')}"
    )

    st.divider()
    st.header("📈 One-Year Stock Price History")
    history = stock.get("historical_prices", [])
    if history:
        frame = pd.DataFrame(history)
        date_col = next((c for c in frame.columns if str(c).lower() == "date"), None)
        close_col = next((c for c in frame.columns if str(c).lower() == "close"), None)
        if date_col and close_col:
            frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
            frame[close_col] = pd.to_numeric(frame[close_col], errors="coerce")
            frame = frame.dropna(subset=[date_col, close_col]).sort_values(date_col)
            if not frame.empty:
                st.line_chart(frame.set_index(date_col)[[close_col]])
            else:
                st.info("No valid historical closing prices were returned.")
        else:
            st.info("Historical date or closing-price data is unavailable.")
    else:
        st.info("No historical prices were returned.")

    st.subheader("Market Performance")
    cols = st.columns(4)
    market_metrics = [
        ("First close", "first_closing_price"),
        ("Latest close", "latest_closing_price"),
        ("Highest close", "highest_closing_price"),
        ("Lowest close", "lowest_closing_price"),
    ]
    for col, (label, key) in zip(cols, market_metrics):
        with col:
            metric(label, market.get(key), f"{currency} ")

    st.divider()
    st.header("📉 Technical Analysis")
    if technical.get("error"):
        st.warning(technical["error"])
    else:
        cols = st.columns(3)
        for col, label, key in zip(
            cols,
            ("20-day SMA", "50-day SMA", "200-day SMA"),
            ("sma_20", "sma_50", "sma_200"),
        ):
            with col:
                metric(label, technical.get(key), f"{currency} ")

        cols = st.columns(3)
        with cols[0]:
            metric("RSI (14)", technical.get("rsi_14"))
        with cols[1]:
            metric(
                "Annualized historical volatility",
                technical.get("annualized_volatility_percent"),
                suffix="%",
            )
        with cols[2]:
            metric("Price observations", technical.get("data_points"))

        cols = st.columns(2)
        with cols[0]:
            metric("52-week high", technical.get("high_52_week"), f"{currency} ")
        with cols[1]:
            metric("52-week low", technical.get("low_52_week"), f"{currency} ")

        comparison = technical.get("price_vs_moving_averages_percent", {})
        if comparison:
            st.caption("Latest close relative to each moving average")
            comparison_frame = pd.DataFrame(
                [
                    {"Moving average": name.replace("_", " ").title(),
                     "Difference (%)": value}
                    for name, value in comparison.items()
                ]
            )
            st.dataframe(comparison_frame, hide_index=True, use_container_width=True)

    st.divider()
    st.header("🏢 Company Fundamentals")
    if fundamentals.get("error"):
        st.warning(fundamentals["error"])
    else:
        cols = st.columns(3)
        for col, label, key in zip(
            cols, ("Sector", "Industry", "Country"), ("sector", "industry", "country")
        ):
            with col:
                st.markdown(f"**{label}**")
                st.write(fundamentals.get(key) or "N/A")

        if fundamentals.get("longBusinessSummary"):
            with st.expander("Company description"):
                st.write(fundamentals["longBusinessSummary"])

        st.subheader("Valuation")
        cols = st.columns(4)
        with cols[0]:
            large_metric("Market capitalization", fundamentals.get("marketCap"), f"{currency} ")
        with cols[1]:
            metric("Trailing P/E", fundamentals.get("trailingPE"))
        with cols[2]:
            metric("Forward P/E", fundamentals.get("forwardPE"))
        with cols[3]:
            metric("Price-to-book", fundamentals.get("priceToBook"))

        st.subheader("Profitability")
        cols = st.columns(4)
        with cols[0]:
            large_metric("Total revenue", fundamentals.get("totalRevenue"), f"{currency} ")
        with cols[1]:
            large_metric("Net income", fundamentals.get("netIncomeToCommon"), f"{currency} ")
        with cols[2]:
            percentage_metric("Revenue growth", fundamentals.get("revenueGrowth"))
        with cols[3]:
            percentage_metric("Profit margin", fundamentals.get("profitMargins"))

        st.subheader("Financial health")
        cols = st.columns(4)
        for col, label, key in zip(
            cols,
            ("Total debt", "Total cash", "Operating cash flow", "Free cash flow"),
            ("totalDebt", "totalCash", "operatingCashflow", "freeCashflow"),
        ):
            with col:
                large_metric(label, fundamentals.get(key), f"{currency} ")

        statements = fundamentals.get("financial_statements", {})
        if statements:
            st.subheader("Financial Statements")
            for statement_name, statement_data in statements.items():
                with st.expander(statement_name.replace("_", " ").title()):
                    st.json(statement_data)

        availability = fundamentals.get("data_availability")
        if availability:
            with st.expander("Fundamental data availability"):
                st.json(availability)

    st.divider()
    st.header("📰 Recent Financial News")
    if news:
        for index, article in enumerate(news, start=1):
            title = article.get("title") or "Untitled article"
            with st.expander(f"{index}. {title}"):
                st.caption(
                    f"Source: {article.get('source') or 'Unknown'}"
                    + (f" · {article.get('date')}" if article.get("date") else "")
                )
                if article.get("summary"):
                    st.write(article["summary"])
                if article.get("url"):
                    st.markdown(f"[Read full article]({article['url']})")
    else:
        st.info("No relevant recent financial news was retrieved.")

    st.divider()
    st.header("🧠 AI Market Sentiment")
    st.markdown(result.get("market_sentiment") or "Not available.")

    st.divider()
    st.header("💡 AI Investment Research")
    st.markdown(result.get("investment_insights") or "Not available.")

    st.divider()
    st.header("📑 Complete Research Report")
    report = result.get("research_report") or ""
    st.markdown(report)
    if report:
        st.download_button(
            "Download research report",
            data=report,
            file_name=f"{result.get('ticker', 'stock')}_research_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.divider()
    st.caption(
        "For informational and educational purposes only. Market data and news may be "
        "delayed, incomplete or inaccurate. Historical indicators do not guarantee "
        "future performance. This is not personalized investment advice."
    )
