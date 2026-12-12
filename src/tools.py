import math
import re
from difflib import SequenceMatcher
from typing import Any

import yfinance as yf
from ddgs import DDGS


COMPANY_ALIASES = {
    "TCS.NS": ["TCS", "Tata Consultancy Services"],
    "RELIANCE.NS": ["Reliance Industries", "RIL"],
    "INFY.NS": ["Infosys"],
    "HDFCBANK.NS": ["HDFC Bank"],
    "ICICIBANK.NS": ["ICICI Bank"],
    "SBIN.NS": ["State Bank of India", "SBI"],
    "WIPRO.NS": ["Wipro"],
    "ITC.NS": ["ITC Limited"],
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for",
    "with", "by", "from", "at", "as", "is", "are", "has", "have",
    "had", "will", "its", "this", "that", "after", "over", "under",
    "into", "their", "company", "limited", "ltd", "industries",
    "says", "said", "new", "what", "how", "why", "can", "could",
    "would", "report", "reports", "update", "updates", "latest",
    "india", "indian", "today", "amid", "among", "according",
}

EVENT_SYNONYMS = {
    "settlement": "settle", "settles": "settle", "settled": "settle",
    "agreement": "agree", "agrees": "agree", "agreed": "agree",
    "dispute": "dispute", "row": "dispute", "case": "dispute",
    "acquisition": "acquire", "acquires": "acquire", "acquired": "acquire",
    "launches": "launch", "launched": "launch",
    "announces": "announce", "announced": "announce",
    "earnings": "result", "results": "result",
}


def clean_value(value: Any):
    """Convert numpy/pandas scalar values into JSON-safe Python values."""
    if value is None:
        return None
    try:
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, (str, int, float, bool)):
            return value
        return str(value)
    except (TypeError, ValueError):
        return None


def _history_records(history):
    """Convert a yfinance history DataFrame into JSON-safe records."""
    records = []
    frame = history.reset_index()
    for record in frame.to_dict(orient="records"):
        cleaned = {str(key): clean_value(value) for key, value in record.items()}
        if "Date" in cleaned and cleaned["Date"] is not None:
            cleaned["Date"] = str(cleaned["Date"])
        elif "Datetime" in cleaned and cleaned["Datetime"] is not None:
            cleaned["Date"] = str(cleaned.pop("Datetime"))
        records.append(cleaned)
    return records


def get_stock_data(ticker: str):
    """Fetch current quote information and one year of daily price history."""
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return {"error": "Please provide a valid stock ticker."}

    try:
        stock = yf.Ticker(ticker)
        history = stock.history(period="1y", interval="1d", auto_adjust=False)
        if history is None or history.empty:
            return {"error": f"No one-year stock history was found for {ticker}."}

        info = {}
        try:
            info = stock.info or {}
        except Exception:
            info = {}

        fast_info = {}
        try:
            fast_info = stock.fast_info or {}
        except Exception:
            fast_info = {}

        latest_close = clean_value(history["Close"].dropna().iloc[-1])
        current_price = (
            clean_value(info.get("currentPrice"))
            or clean_value(info.get("regularMarketPrice"))
            or clean_value(fast_info.get("last_price"))
            or latest_close
        )

        if info.get("currentPrice") is not None:
            price_source = "Yahoo Finance quote information"
        elif info.get("regularMarketPrice") is not None:
            price_source = "Yahoo Finance regular-market quote"
        elif fast_info.get("last_price") is not None:
            price_source = "Yahoo Finance fast quote"
        else:
            price_source = "Latest available daily closing price"

        records = _history_records(history)
        if not records:
            return {"error": f"No usable historical prices were found for {ticker}."}

        return {
            "ticker": ticker,
            "company_name": info.get("longName") or info.get("shortName") or ticker,
            "currency": info.get("currency") or fast_info.get("currency") or "Unknown",
            "current_price": current_price,
            "price_source": price_source,
            "latest_history_date": records[-1].get("Date"),
            "history_period": "1y",
            "historical_prices": records,
        }
    except Exception as error:
        return {"error": f"Unable to fetch stock data for {ticker}: {error}"}


def get_company_fundamentals(ticker: str):
    """Retrieve company profile, valuation fields and latest annual statements."""
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return {"error": "Please provide a valid stock ticker."}

    try:
        stock = yf.Ticker(ticker)
        try:
            info = stock.info or {}
        except Exception as error:
            return {"error": f"Yahoo Finance company information unavailable: {error}"}

        fields = [
            "longName", "shortName", "sector", "industry", "country",
            "website", "longBusinessSummary", "currency", "marketCap",
            "enterpriseValue", "trailingPE", "forwardPE", "priceToBook",
            "trailingEps", "forwardEps", "revenueGrowth", "earningsGrowth",
            "profitMargins", "operatingMargins", "returnOnEquity",
            "returnOnAssets", "totalRevenue", "netIncomeToCommon",
            "totalDebt", "totalCash", "operatingCashflow", "freeCashflow",
            "dividendYield", "sharesOutstanding",
        ]
        fundamentals = {field: clean_value(info.get(field)) for field in fields}

        statement_specs = {
            "income_statement": (
                "financials",
                ["Total Revenue", "Operating Income", "Net Income",
                 "Basic EPS", "Diluted EPS"],
            ),
            "balance_sheet": (
                "balance_sheet",
                ["Total Assets", "Total Liabilities Net Minority Interest",
                 "Stockholders Equity", "Total Debt",
                 "Cash And Cash Equivalents", "Working Capital"],
            ),
            "cash_flow": (
                "cashflow",
                ["Operating Cash Flow", "Free Cash Flow",
                 "Capital Expenditure", "Investing Cash Flow",
                 "Financing Cash Flow"],
            ),
        }

        statements = {}
        for output_name, (attribute, rows) in statement_specs.items():
            try:
                frame = getattr(stock, attribute)
                if frame is None or frame.empty:
                    statements[output_name] = {
                        "message": "Financial statement data unavailable."
                    }
                    continue

                # yfinance normally places the most recent annual period first.
                latest_column = frame.columns[0]
                period = (
                    latest_column.date().isoformat()
                    if hasattr(latest_column, "date")
                    else str(latest_column)
                )
                values = {"period": period}
                for row in rows:
                    values[row] = (
                        clean_value(frame.loc[row, latest_column])
                        if row in frame.index else None
                    )
                statements[output_name] = values
            except Exception as error:
                statements[output_name] = {
                    "message": f"Statement unavailable: {error}"
                }

        fundamentals["financial_statements"] = statements
        fundamentals["ticker"] = ticker
        fundamentals["data_availability"] = {
            "company_profile": bool(fundamentals.get("longName") or fundamentals.get("sector")),
            "valuation_metrics": any(
                fundamentals.get(key) is not None
                for key in ("trailingPE", "forwardPE", "priceToBook", "marketCap")
            ),
            "income_statement": "period" in statements["income_statement"],
            "balance_sheet": "period" in statements["balance_sheet"],
            "cash_flow": "period" in statements["cash_flow"],
        }
        return fundamentals
    except Exception as error:
        return {"error": f"Unable to fetch company fundamentals: {error}"}


def _event_tokens(text: str):
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    normalized = {
        EVENT_SYNONYMS.get(token, token)
        for token in tokens
        if token not in STOPWORDS and len(token) > 1
    }
    return normalized


def are_similar_events(title_one: str, title_two: str):
    """Conservative title similarity check to reduce repeated coverage of one event."""
    first = _event_tokens(title_one)
    second = _event_tokens(title_two)
    if not first or not second:
        return False
    overlap = len(first & second) / max(1, min(len(first), len(second)))
    sequence_similarity = SequenceMatcher(
        None, " ".join(sorted(first)), " ".join(sorted(second))
    ).ratio()
    return overlap >= 0.60 or sequence_similarity >= 0.78


def get_financial_news(company_name: str, max_results: int = 5, ticker: str = ""):
    """Fetch recent company news, filter irrelevant items and reduce duplicates."""
    company_name = (company_name or "").strip()
    ticker = (ticker or "").strip().upper()

    if not company_name:
        return {"error": "Please provide a company name.", "articles": []}
    if not 1 <= max_results <= 20:
        return {"error": "max_results must be between 1 and 20.", "articles": []}

    try:
        aliases = COMPANY_ALIASES.get(ticker, [])
        query_terms = [company_name] + aliases
        query = f'"{company_name}" financial business news'
        if aliases:
            query += " " + " OR ".join(aliases)

        raw_results = DDGS().news(
            query=query,
            max_results=max_results * 6,
            timelimit="m",
        )

        articles = []
        excluded_text = (
            "stock quote", "price history", "historical data",
            "share price", "ticker",
        )
        excluded_urls = ("/quote/", "/historical/", "/chart/")

        for item in raw_results:
            title = item.get("title") or ""
            summary = item.get("body") or item.get("summary") or ""
            url = item.get("url") or ""
            if not title or not url:
                continue

            combined = f"{title} {summary}".lower()
            if any(term in combined for term in excluded_text):
                continue
            if any(term in url.lower() for term in excluded_urls):
                continue

            # Require the company name or a known alias in the article text.
            if not any(term.lower() in combined for term in query_terms if term):
                continue

            if any(are_similar_events(title, existing["title"]) for existing in articles):
                continue

            articles.append({
                "title": title,
                "source": item.get("source") or "Unknown",
                "date": item.get("date") or "",
                "url": url,
                "summary": summary,
            })
            if len(articles) >= max_results:
                break

        return articles
    except Exception as error:
        return {"error": f"Unable to fetch financial news: {error}", "articles": []}
