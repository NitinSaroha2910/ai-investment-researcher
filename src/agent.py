import json
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from src.technical_analysis import calculate_technical_indicators
from src.tools import (
    get_company_fundamentals,
    get_financial_news,
    get_stock_data,
)

load_dotenv()
MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2:3b")


class ResearchState(TypedDict, total=False):
    ticker: str
    stock_data: dict
    fundamentals: dict
    market_summary: dict
    technical_indicators: dict
    news_data: list
    market_sentiment: str
    investment_insights: str
    research_report: str
    error: str


def get_local_model():
    return ChatOllama(model=MODEL_NAME, temperature=0)


def _json(data):
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


def calculate_market_summary(stock_data):
    """Calculate deterministic one-year price performance statistics."""
    import pandas as pd

    records = stock_data.get("historical_prices") or []
    if not records:
        return {"error": "Historical price data unavailable."}

    frame = pd.DataFrame(records)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "close" not in frame.columns:
        return {"error": "Closing price data unavailable."}

    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["close"])
    if frame.empty:
        return {"error": "No valid closing prices available."}

    first_close = float(frame["close"].iloc[0])
    latest_close = float(frame["close"].iloc[-1])
    dates = frame["date"].astype(str) if "date" in frame.columns else []

    result = {
        "period_start": dates.iloc[0] if len(dates) else None,
        "period_end": dates.iloc[-1] if len(dates) else None,
        "trading_sessions": int(len(frame)),
        "first_closing_price": round(first_close, 2),
        "latest_closing_price": round(latest_close, 2),
        "highest_closing_price": round(float(frame["close"].max()), 2),
        "lowest_closing_price": round(float(frame["close"].min()), 2),
        "period_change_percent": round(
            ((latest_close - first_close) / first_close) * 100, 2
        ) if first_close else None,
    }

    if "high" in frame.columns:
        values = pd.to_numeric(frame["high"], errors="coerce").dropna()
        result["highest_intraday_price"] = round(float(values.max()), 2) if not values.empty else None
    if "low" in frame.columns:
        values = pd.to_numeric(frame["low"], errors="coerce").dropna()
        result["lowest_intraday_price"] = round(float(values.min()), 2) if not values.empty else None
    return result


def collect_market_data(state: ResearchState):
    ticker = state["ticker"].strip().upper()
    stock_data = get_stock_data(ticker)
    if not stock_data or stock_data.get("error"):
        return {"error": (stock_data or {}).get("error", "Stock data unavailable.")}

    company_name = stock_data.get("company_name") or ticker
    fundamentals = get_company_fundamentals(ticker)
    if not isinstance(fundamentals, dict):
        fundamentals = {"error": "Fundamentals returned an unexpected response."}

    news_result = get_financial_news(company_name, max_results=7, ticker=ticker)
    if isinstance(news_result, list):
        news_data = news_result
        news_error = ""
    elif isinstance(news_result, dict):
        news_data = news_result.get("articles", [])
        news_error = news_result.get("error", "")
    else:
        news_data, news_error = [], "News provider returned an unexpected response."

    return {
        "ticker": ticker,
        "stock_data": stock_data,
        "fundamentals": fundamentals,
        "market_summary": calculate_market_summary(stock_data),
        "technical_indicators": calculate_technical_indicators(
            stock_data.get("historical_prices", [])
        ),
        "news_data": news_data,
        "news_error": news_error,
    }


def analyze_market_sentiment(state: ResearchState):
    news = state.get("news_data", [])
    if not news:
        message = "Insufficient recent company news was retrieved to assess news sentiment."
        if state.get("news_error"):
            message += f" Provider detail: {state['news_error']}"
        return {"market_sentiment": message}

    try:
        prompt = f"""
Assess the supplied company news. Do not use outside facts.

COMPANY: {state.get('stock_data', {}).get('company_name')}
TICKER: {state.get('ticker')}

ARTICLES:
{_json(news)}

For each article, identify its main development and classify its tone as
Positive, Negative, Neutral, or Mixed. Then summarize recurring themes,
conflicting evidence, and overall news sentiment. Explain uncertainty.
News sentiment is not a forecast of stock returns. Do not invent facts.
"""
        response = get_local_model().invoke([
            SystemMessage(content="You are a cautious financial news analyst."),
            HumanMessage(content=prompt),
        ])
        return {"market_sentiment": str(response.content)}
    except Exception as error:
        return {"market_sentiment": f"Sentiment analysis unavailable: {error}"}


def analyze_investment_insights(state: ResearchState):
    try:
        evidence = {
            "company": state.get("stock_data", {}).get("company_name"),
            "ticker": state.get("ticker"),
            "quote": {
                "price": state.get("stock_data", {}).get("current_price"),
                "currency": state.get("stock_data", {}).get("currency"),
                "price_source": state.get("stock_data", {}).get("price_source"),
                "latest_history_date": state.get("stock_data", {}).get("latest_history_date"),
            },
            "one_year_market_summary": state.get("market_summary"),
            "company_fundamentals": state.get("fundamentals"),
            "technical_indicators": state.get("technical_indicators"),
            "financial_news": state.get("news_data"),
            "news_sentiment": state.get("market_sentiment"),
        }

        prompt = f"""
Prepare an evidence-based investment research analysis using only this data.

DATA:
{_json(evidence)}

Use these sections:
1. Overall market picture and one-year performance
2. Company and business overview
3. Fundamentals: revenue, earnings, profitability and financial health
4. Valuation: discuss available valuation ratios and their limitations
5. Technical analysis: 20/50/200-day averages, RSI(14), annualized volatility,
   52-week range and price distance from moving averages
6. Financial news and sentiment
7. Potentially positive factors
8. Potentially negative factors
9. Key investment risks
10. Evidence-based investment insights
11. Missing information and research limitations

Rules:
- Treat the supplied data as the complete evidence set; do not invent facts.
- Explicitly identify unavailable or stale information.
- Missing values are unknown, not zero.
- Distinguish reported facts from interpretation.
- Do not claim the quote is real-time unless the source says so.
- RSI and moving averages are historical indicators, not guaranteed signals.
- Do not predict a target price or make unsupported Buy/Sell/Hold calls.
- State when evidence is insufficient for a conclusion.
"""
        response = get_local_model().invoke([
            SystemMessage(content=(
                "You are a disciplined equity research analyst. "
                "Accuracy, source limitations and uncertainty take priority."
            )),
            HumanMessage(content=prompt),
        ])
        return {"investment_insights": str(response.content)}
    except Exception as error:
        return {"investment_insights": f"Investment analysis unavailable: {error}"}


def generate_research_report(state: ResearchState):
    stock = state.get("stock_data", {})
    report = f"""# AI Investment Research Report

## Company Overview

- **Company:** {stock.get('company_name', 'Unavailable')}
- **Ticker:** {state.get('ticker', 'Unavailable')}
- **Currency:** {stock.get('currency', 'Unavailable')}

## Current Stock Information

- **Latest available price:** {stock.get('current_price', 'Unavailable')}
- **Price source:** {stock.get('price_source', 'Unavailable')}
- **Latest historical date:** {stock.get('latest_history_date', 'Unavailable')}

## One-Year Stock Performance

{_json(state.get('market_summary', {}))}

## Company Fundamentals

{_json(state.get('fundamentals', {}))}

## Technical Indicators

{_json(state.get('technical_indicators', {}))}

## Financial News

{_json(state.get('news_data', []))}

## AI Market Sentiment

{state.get('market_sentiment', 'Unavailable')}

## AI Investment Research and Insights

{state.get('investment_insights', 'Unavailable')}

## Research Limitations and Disclaimer

Market quotes and company information are supplied by Yahoo Finance and may be
delayed, incomplete, or unavailable. News coverage is based on retrieved search
results and may not represent every relevant development. Technical indicators
describe historical price behaviour and do not guarantee future performance.

This report is for informational and educational purposes. It is not personalized
investment advice and does not guarantee investment returns.
"""
    return {"research_report": report.strip()}


def route_after_collection(state: ResearchState):
    return "end" if state.get("error") else "continue"


workflow = StateGraph(ResearchState)
workflow.add_node("collect_market_data", collect_market_data)
workflow.add_node("analyze_market_sentiment", analyze_market_sentiment)
workflow.add_node("analyze_investment_insights", analyze_investment_insights)
workflow.add_node("generate_research_report", generate_research_report)

workflow.add_edge(START, "collect_market_data")
workflow.add_conditional_edges(
    "collect_market_data",
    route_after_collection,
    {"continue": "analyze_market_sentiment", "end": END},
)
workflow.add_edge("analyze_market_sentiment", "analyze_investment_insights")
workflow.add_edge("analyze_investment_insights", "generate_research_report")
workflow.add_edge("generate_research_report", END)
research_graph = workflow.compile()


def research_stock(ticker: str):
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return {"error": "Please enter a valid stock ticker."}

    initial_state = {
        "ticker": ticker,
        "stock_data": {},
        "fundamentals": {},
        "market_summary": {},
        "technical_indicators": {},
        "news_data": [],
        "market_sentiment": "",
        "investment_insights": "",
        "research_report": "",
        "error": "",
    }
    try:
        return research_graph.invoke(initial_state)
    except Exception as error:
        return {"error": f"Research workflow failed: {error}"}
