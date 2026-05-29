"""
Intraday SPY data pipeline.

Fetches 1-minute OHLCV bars, computes microstructure features, and produces
dollar bars and volume bars per Lopez de Prado (2018).

Research basis:
  - Easley, Lopez de Prado & O'Hara (2012) — Volume Clock
  - Chordia et al. (2002) — Order Flow Imbalance
  - Stoikov (2017) — Micro-price
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_MARKET_OPEN = "09:30"
_MARKET_CLOSE = "16:00"
_TZ = "America/New_York"

_SESSION_RULES: list[tuple[str, str, str]] = [
    ("09:30", "10:00", "open"),
    ("10:00", "12:00", "morning"),
    ("12:00", "14:00", "midday"),
    ("14:00", "15:30", "afternoon"),
    ("15:30", "16:00", "close"),
]


def get_spy_intraday_bars(date: str, interval: str = "1m", ticker: str = "SPY") -> pd.DataFrame:
    """
    Fetch 1-minute OHLCV bars for the given date.

    Args:
        date: Trading date in "YYYY-MM-DD" format.
        interval: Bar interval — "1m" or "5m".
        ticker: Ticker symbol (default SPY).

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume] indexed by
        timezone-aware datetime in US/Eastern. Empty DataFrame on failure.
    """
    try:
        import yfinance as yf

        # yfinance requires a 2-day window to reliably return 1-min data
        start = pd.Timestamp(date, tz=_TZ)
        end = start + pd.Timedelta(days=1)

        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval=interval,
            progress=False,
            auto_adjust=True,
        )

        if df.empty:
            logger.warning("yfinance returned empty DataFrame for %s on %s", ticker, date)
            return _empty_ohlcv()

        # Flatten MultiIndex columns produced by yfinance when downloading a single ticker
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Normalize column names
        df.columns = [c.strip().title() for c in df.columns]

        # Ensure timezone
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert(_TZ)
        else:
            df.index = df.index.tz_convert(_TZ)

        # Filter to regular market hours only
        df = df.between_time(_MARKET_OPEN, _MARKET_CLOSE)

        # Validate
        df = _validate_bars(df, date)
        return df

    except Exception as exc:
        logger.error("Failed to fetch intraday bars for %s on %s: %s", ticker, date, exc)
        return _empty_ohlcv()


def _validate_bars(df: pd.DataFrame, date: str) -> pd.DataFrame:
    """Drop bars with zero volume and log gaps."""
    before = len(df)
    df = df[df["Volume"] > 0].copy()
    if len(df) < before:
        logger.debug("Dropped %d zero-volume bars for %s", before - len(df), date)
    return df


def _empty_ohlcv() -> pd.DataFrame:
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])


# ── Dollar bars ──────────────────────────────────────────────────────────────

def compute_dollar_bars(df: pd.DataFrame, threshold: float = 1e7) -> pd.DataFrame:
    """
    Group 1-minute bars into dollar bars each containing ~threshold dollars traded.

    Per Lopez de Prado (2018) Advances in Financial Machine Learning ch. 2.
    Dollar bars provide more statistically uniform sampling than time bars.

    Args:
        df: OHLCV DataFrame (1-minute bars).
        threshold: Target dollar volume per bar (default 10M USD).

    Returns:
        OHLCV DataFrame with additional columns: bar_count, dollar_volume.
    """
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "bar_count", "dollar_volume"])

    records: list[dict] = []
    bar_open = bar_high = bar_low = bar_close = None
    bar_volume = bar_dollars = bar_count = 0
    bar_start_time = None

    for ts, row in df.iterrows():
        price = float(row["Close"])
        vol = float(row["Volume"])
        dollar_vol = price * vol

        if bar_open is None:
            bar_open = float(row["Open"])
            bar_high = float(row["High"])
            bar_low = float(row["Low"])
            bar_start_time = ts

        bar_high = max(bar_high, float(row["High"]))
        bar_low = min(bar_low, float(row["Low"]))
        bar_close = price
        bar_volume += vol
        bar_dollars += dollar_vol
        bar_count += 1

        if bar_dollars >= threshold:
            records.append({
                "timestamp": bar_start_time,
                "Open": bar_open,
                "High": bar_high,
                "Low": bar_low,
                "Close": bar_close,
                "Volume": bar_volume,
                "bar_count": bar_count,
                "dollar_volume": bar_dollars,
            })
            bar_open = bar_high = bar_low = bar_close = None
            bar_volume = bar_dollars = bar_count = 0
            bar_start_time = None

    # Flush incomplete bar
    if bar_open is not None:
        records.append({
            "timestamp": bar_start_time,
            "Open": bar_open,
            "High": bar_high,
            "Low": bar_low,
            "Close": bar_close,
            "Volume": bar_volume,
            "bar_count": bar_count,
            "dollar_volume": bar_dollars,
        })

    if not records:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "bar_count", "dollar_volume"])

    result = pd.DataFrame(records).set_index("timestamp")
    result.index.name = "timestamp"
    return result


# ── Microstructure features ───────────────────────────────────────────────────

def compute_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute microstructure features on OHLCV bar data.

    Features computed:
      - vwap_cumulative: Cumulative VWAP from session open
      - vwap_rolling_20: Rolling 20-bar VWAP
      - vwap_deviation: (close - vwap_cumulative) / vwap_cumulative
      - ofi: Order Flow Imbalance proxy (Chordia et al. 2002)
      - realized_vol: Rolling 20-bar annualized realized volatility
      - momentum_5: 5-bar log return
      - momentum_20: 20-bar log return
      - volume_ratio: bar volume / rolling 20-bar mean volume
      - micro_price: (high + low) / 2 approximation of Stoikov (2017) micro-price
      - session: intraday session label

    Args:
        df: OHLCV DataFrame with timezone-aware DatetimeIndex.

    Returns:
        DataFrame with all original columns plus feature columns.
    """
    if df.empty:
        return df

    out = df.copy()

    # Typical price for VWAP
    out["typical_price"] = (out["High"] + out["Low"] + out["Close"]) / 3
    tp_vol = out["typical_price"] * out["Volume"]

    # Cumulative VWAP
    out["vwap_cumulative"] = tp_vol.cumsum() / out["Volume"].cumsum()

    # Rolling 20-bar VWAP
    out["vwap_rolling_20"] = (
        tp_vol.rolling(20, min_periods=1).sum()
        / out["Volume"].rolling(20, min_periods=1).sum()
    )

    # VWAP deviation
    out["vwap_deviation"] = (out["Close"] - out["vwap_cumulative"]) / (out["vwap_cumulative"] + 1e-10)

    # Order Flow Imbalance proxy: (close - open) / (high - low) ∈ [-1, +1]
    hl_range = (out["High"] - out["Low"]).replace(0, np.nan)
    out["ofi"] = ((out["Close"] - out["Open"]) / (hl_range + 1e-8)).clip(-1, 1)

    # Log returns
    out["log_return"] = np.log(out["Close"] / out["Close"].shift(1))

    # Realized volatility (annualized): rolling std of log returns × sqrt(252 × 390)
    # 390 = minutes per trading day
    ann_factor = np.sqrt(252 * 390)
    out["realized_vol"] = out["log_return"].rolling(20, min_periods=5).std() * ann_factor

    # Momentum
    out["momentum_5"] = np.log(out["Close"] / out["Close"].shift(5))
    out["momentum_20"] = np.log(out["Close"] / out["Close"].shift(20))

    # Volume ratio
    vol_mean_20 = out["Volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
    out["volume_ratio"] = out["Volume"] / vol_mean_20

    # Micro-price approximation (Stoikov 2017): (high + low) / 2 when L2 unavailable
    out["micro_price"] = (out["High"] + out["Low"]) / 2

    # Session flag
    out["session"] = out.index.map(_label_session)

    out.drop(columns=["typical_price", "log_return"], inplace=True, errors="ignore")
    return out


def _label_session(ts: pd.Timestamp) -> str:
    t = ts.strftime("%H:%M")
    for start, end, label in _SESSION_RULES:
        if start <= t < end:
            return label
    return "after_hours"


def get_opening_range(df: pd.DataFrame) -> Optional[dict]:
    """
    Compute the Opening Range (first 30 minutes) high and low.

    Args:
        df: Intraday OHLCV DataFrame with timezone-aware DatetimeIndex.

    Returns:
        Dict with keys 'orh' (open range high) and 'orl' (open range low), or None.
    """
    if df.empty:
        return None
    or_bars = df.between_time("09:30", "10:00")
    if or_bars.empty:
        return None
    return {
        "orh": float(or_bars["High"].max()),
        "orl": float(or_bars["Low"].min()),
    }
