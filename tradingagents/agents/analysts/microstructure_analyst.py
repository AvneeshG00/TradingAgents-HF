"""
Microstructure Signal Analyst.

Pure-computation agent — no LLM call required. Computes Order Flow Imbalance,
VWAP positioning, momentum, and volume signals from the last 2 hours of
1-minute SPY bars.

Research basis:
  - Chordia, Roll & Subrahmanyam (2002) — Order Flow Imbalance
  - Cont, Kukanov & Stoikov (2014) — Price impact of order book events
  - Stoikov (2017) — Micro-price
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from tradingagents.dataflows.intraday_spy import (
    compute_microstructure_features,
    get_spy_intraday_bars,
    get_opening_range,
)

logger = logging.getLogger(__name__)


class MicrostructureAnalyst:
    """Computes microstructure signals from intraday SPY data."""

    LOOKBACK_BARS = 120  # ~2 hours of 1-min data

    def compute_signal(self, date: str, ticker: str = "SPY") -> dict:
        """
        Fetch data and compute a structured microstructure signal.

        Args:
            date: Trading date "YYYY-MM-DD".
            ticker: Instrument (default SPY).

        Returns:
            Dict with keys: direction, confidence, ofi_20, vwap_deviation,
            volume_ratio, momentum_5, momentum_20, realized_vol, session,
            orb_signal, report (str).
        """
        df = get_spy_intraday_bars(date, interval="1m", ticker=ticker)

        if df.empty:
            logger.warning("No intraday data for %s on %s; returning neutral", ticker, date)
            return self._neutral_signal()

        df = compute_microstructure_features(df)
        df_recent = df.tail(self.LOOKBACK_BARS)

        or_bounds = get_opening_range(df)

        return self._build_signal(df_recent, or_bounds)

    def _build_signal(self, df: pd.DataFrame, or_bounds: dict | None) -> dict:
        if df.empty:
            return self._neutral_signal()

        last = df.iloc[-1]

        ofi_20 = float(df["ofi"].tail(20).mean()) if "ofi" in df else 0.0
        vwap_dev = float(last.get("vwap_deviation", 0.0))
        vol_ratio = float(last.get("volume_ratio", 1.0))
        mom_5 = float(last.get("momentum_5", 0.0))
        mom_20 = float(last.get("momentum_20", 0.0))
        rvol = float(last.get("realized_vol", 0.20))
        session = str(last.get("session", "unknown"))
        close_price = float(last.get("Close", 0.0))

        direction, confidence = self._score_direction(ofi_20, vwap_dev, mom_5, mom_20)
        orb_signal = self._orb_signal(close_price, or_bounds)

        report = self._format_report(
            ofi_20, vwap_dev, vol_ratio, mom_5, mom_20, rvol,
            session, direction, confidence, orb_signal,
        )

        return {
            "direction": direction,
            "confidence": confidence,
            "ofi_20": round(ofi_20, 4),
            "vwap_deviation": round(vwap_dev, 4),
            "volume_ratio": round(vol_ratio, 2),
            "momentum_5": round(mom_5, 4),
            "momentum_20": round(mom_20, 4),
            "realized_vol": round(rvol, 4),
            "session": session,
            "orb_signal": orb_signal,
            "report": report,
        }

    def _score_direction(
        self,
        ofi: float,
        vwap_dev: float,
        mom_5: float,
        mom_20: float,
    ) -> tuple[str, str]:
        """Simple weighted vote → direction and confidence."""
        score = 0.0
        score += np.sign(ofi) * min(abs(ofi), 1.0) * 0.40
        score += np.sign(vwap_dev) * min(abs(vwap_dev) * 100, 1.0) * 0.25
        score += np.sign(mom_5) * min(abs(mom_5) * 100, 1.0) * 0.20
        score += np.sign(mom_20) * min(abs(mom_20) * 100, 1.0) * 0.15

        if score > 0.3:
            direction = "LONG"
            confidence = "HIGH" if score > 0.6 else "MEDIUM"
        elif score < -0.3:
            direction = "SHORT"
            confidence = "HIGH" if score < -0.6 else "MEDIUM"
        else:
            direction = "FLAT"
            confidence = "LOW"

        return direction, confidence

    def _orb_signal(self, price: float, or_bounds: dict | None) -> str:
        if or_bounds is None or price == 0.0:
            return "UNKNOWN"
        if price > or_bounds["orh"]:
            return "BULLISH_BREAKOUT"
        if price < or_bounds["orl"]:
            return "BEARISH_BREAKDOWN"
        return "INSIDE_RANGE"

    def _format_report(
        self,
        ofi_20: float,
        vwap_dev: float,
        vol_ratio: float,
        mom_5: float,
        mom_20: float,
        rvol: float,
        session: str,
        direction: str,
        confidence: str,
        orb_signal: str,
    ) -> str:
        ofi_label = "BULLISH" if ofi_20 > 0.05 else ("BEARISH" if ofi_20 < -0.05 else "NEUTRAL")
        vwap_side = "above" if vwap_dev >= 0 else "below"
        vol_label = "elevated" if vol_ratio > 1.3 else ("subdued" if vol_ratio < 0.7 else "normal")

        return (
            "MICROSTRUCTURE SIGNAL REPORT\n"
            "=============================\n"
            f"Current OFI (20-bar): {ofi_20:+.4f} — {ofi_label}\n"
            f"VWAP Position: Price is {abs(vwap_dev)*100:.2f}% {vwap_side} VWAP\n"
            f"Volume Ratio: {vol_ratio:.2f}x average ({vol_label})\n"
            f"Momentum (5-bar): {mom_5*100:+.3f}%\n"
            f"Momentum (20-bar): {mom_20*100:+.3f}%\n"
            f"Realized Vol (annualized): {rvol*100:.1f}%\n"
            f"Session: {session.upper()}\n"
            f"Opening Range Breakout: {orb_signal}\n"
            "\n"
            f"SIGNAL: {direction}\n"
            f"CONFIDENCE: {confidence}\n"
            "RATIONALE: Signal derived from 20-bar OFI ("
            f"{ofi_20:+.4f}), VWAP deviation ({vwap_dev*100:+.2f}%), "
            f"5-bar momentum ({mom_5*100:+.3f}%), and 20-bar momentum ({mom_20*100:+.3f}%). "
            f"Session context ({session}) affects signal reliability."
        )

    def _neutral_signal(self) -> dict:
        neutral_report = (
            "MICROSTRUCTURE SIGNAL REPORT\n"
            "=============================\n"
            "DATA UNAVAILABLE — insufficient intraday bars.\n"
            "SIGNAL: FLAT\n"
            "CONFIDENCE: LOW\n"
            "RATIONALE: Could not fetch intraday data; no microstructure signal."
        )
        return {
            "direction": "FLAT",
            "confidence": "LOW",
            "ofi_20": 0.0,
            "vwap_deviation": 0.0,
            "volume_ratio": 1.0,
            "momentum_5": 0.0,
            "momentum_20": 0.0,
            "realized_vol": 0.0,
            "session": "unknown",
            "orb_signal": "UNKNOWN",
            "report": neutral_report,
        }


# ── LangGraph node factory ───────────────────────────────────────────────────

def create_microstructure_analyst():
    """
    Return a LangGraph node that computes microstructure signals (no LLM).

    Sets state keys:
      - microstructure_report: str
      - microstructure_data: dict
    """
    analyst = MicrostructureAnalyst()

    def microstructure_analyst_node(state: dict) -> dict:
        ticker = state.get("company_of_interest", "SPY")
        date = state.get("trade_date", "")
        intraday_mode = state.get("intraday_mode", False)

        # Only fetch real intraday data in intraday mode; otherwise return neutral
        if not intraday_mode:
            signal = analyst._neutral_signal()
            signal["report"] = (
                "MICROSTRUCTURE SIGNAL REPORT\n"
                "=============================\n"
                "Intraday mode disabled — microstructure signals not computed.\n"
                "SIGNAL: FLAT\nCONFIDENCE: LOW"
            )
        else:
            try:
                signal = analyst.compute_signal(date, ticker=ticker)
            except Exception as exc:
                logger.error("Microstructure analyst failed: %s", exc)
                signal = analyst._neutral_signal()

        logger.info(
            "Microstructure signal: %s (%s) OFI=%.4f",
            signal["direction"], signal["confidence"], signal["ofi_20"],
        )

        return {
            "microstructure_report": signal["report"],
            "microstructure_data": signal,
        }

    return microstructure_analyst_node
