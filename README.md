# AI Investment Researcher

A local AI-assisted stock research dashboard built with Streamlit, Yahoo Finance,
DuckDuckGo news search, LangGraph and a locally running Ollama model.

## Phase 1 features

- Current/latest available quote information and one year of daily price history.
- One-year closing-price chart and deterministic performance statistics.
- Company profile, valuation fields and available annual financial statements.
- Recent company news retrieval and basic duplicate-event filtering.
- Local LLM news sentiment analysis.
- Technical indicators: 20/50/200-day simple moving averages, RSI(14),
  annualized historical volatility and 52-week high/low.
- Evidence-based AI research covering fundamentals, valuation, technical context,
  news, potential positive/negative factors, risks and missing information.
- Downloadable Markdown research report.

## Requirements

- Python 3.11 or newer (the installed versions of the dependencies must support
  the Python version you use).
- Ollama installed and running locally.
- Internet connection for Yahoo Finance and DuckDuckGo search.
- No paid API key is required.

## Windows setup (PowerShell)

Open PowerShell in the project folder:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` if `.env` does not already exist.

Install the local model:

```powershell
ollama pull llama3.2:3b
```

Make sure Ollama is running, then launch:

```powershell
python -m streamlit run src/app.py
```

Open the local Streamlit URL shown in the terminal.

## Example tickers

- `RELIANCE.NS`
- `TCS.NS`
- `INFY.NS`
- `HDFCBANK.NS`
- `ICICIBANK.NS`
- `SBIN.NS`

Use the ticker format accepted by Yahoo Finance for the exchange you want.

## Data and limitations

Yahoo Finance data may be delayed, incomplete, or unavailable. The displayed quote
uses the best available Yahoo Finance quote field and falls back to the latest
available daily close. The dashboard labels the source used. Fundamental fields
vary by company and provider coverage; unavailable values remain unavailable.

News retrieval is based on search results and its filtering/deduplication is
heuristic, not a guarantee that every article is relevant or every duplicate is
removed. RSI, moving averages and volatility describe historical observations;
they are not guaranteed trading signals. The local model can make mistakes, so
verify important claims against primary filings and source articles.

The application is an educational research aid, not personalized investment
advice or a guarantee of returns.
