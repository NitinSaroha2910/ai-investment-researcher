import pandas as pd


def calculate_technical_indicators(historical_prices):
    """Calculate commonly used historical technical indicators."""
    if not historical_prices:
        return {"error": "Historical price data is unavailable."}

    try:
        frame = pd.DataFrame(historical_prices)
        frame.columns = [str(column).strip().lower() for column in frame.columns]
        if "close" not in frame.columns:
            return {"error": "Closing price data is unavailable."}

        close = pd.to_numeric(frame["close"], errors="coerce").dropna()
        if close.empty:
            return {"error": "No valid closing prices were found."}

        latest = float(close.iloc[-1])
        sma_20 = float(close.tail(20).mean()) if len(close) >= 20 else None
        sma_50 = float(close.tail(50).mean()) if len(close) >= 50 else None
        sma_200 = float(close.tail(200).mean()) if len(close) >= 200 else None

        rsi = None
        if len(close) >= 15:
            changes = close.diff()
            gains = changes.clip(lower=0)
            losses = -changes.clip(upper=0)
            avg_gain = gains.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
            avg_loss = losses.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
            if avg_gain == 0 and avg_loss == 0:
                rsi = 50.0
            elif avg_loss == 0:
                rsi = 100.0
            elif avg_gain == 0:
                rsi = 0.0
            else:
                rs = avg_gain / avg_loss
                rsi = float(100 - (100 / (1 + rs)))

        returns = close.pct_change().dropna()
        volatility = (
            float(returns.std() * (252 ** 0.5) * 100)
            if len(returns) >= 2 else None
        )

        high_52 = None
        low_52 = None
        if "high" in frame.columns:
            highs = pd.to_numeric(frame["high"], errors="coerce").dropna()
            if not highs.empty:
                high_52 = float(highs.max())
        if "low" in frame.columns:
            lows = pd.to_numeric(frame["low"], errors="coerce").dropna()
            if not lows.empty:
                low_52 = float(lows.min())

        averages = {"20_day": sma_20, "50_day": sma_50, "200_day": sma_200}
        price_vs_averages = {
            label: round((latest - average) / average * 100, 2)
            if average is not None and average != 0 else None
            for label, average in averages.items()
        }

        return {
            "latest_closing_price": round(latest, 2),
            "sma_20": round(sma_20, 2) if sma_20 is not None else None,
            "sma_50": round(sma_50, 2) if sma_50 is not None else None,
            "sma_200": round(sma_200, 2) if sma_200 is not None else None,
            "rsi_14": round(rsi, 2) if rsi is not None else None,
            "annualized_volatility_percent": round(volatility, 2) if volatility is not None else None,
            "high_52_week": round(high_52, 2) if high_52 is not None else None,
            "low_52_week": round(low_52, 2) if low_52 is not None else None,
            "price_vs_moving_averages_percent": price_vs_averages,
            "data_points": int(len(close)),
        }
    except Exception as error:
        return {"error": f"Technical analysis failed: {error}"}
