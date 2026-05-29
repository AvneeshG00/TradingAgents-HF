"""
Market Regime Classifier.

Classifies the current market regime using VIX level, realized volatility,
and recent price action — inspired by Hamilton (1989) HMM regime-switching
models and Ang & Bekaert (2002).

Runs as the first node in the trading graph so all downstream agents can
receive regime context in their prompts.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RegimeAnalyst:
    """
    Classifies the market regime from SPY price history and VIX.

    Regimes:
        high_vol       — VIX > 25 OR realized daily vol > 2%
        trending_up    — 5-day return > +1.5% AND VIX < 20
        trending_down  — 5-day return < -1.5% AND VIX < 20
        range_bound    — everything else
    """

    VIX_HIGH_THRESHOLD = 25.0
    VIX_LOW_THRESHOLD = 20.0
    DAILY_VOL_HIGH = 0.02
    TREND_RETURN_THRESHOLD = 0.015  # 1.5%

    def classify_regime(self, df_spy: Optional[pd.DataFrame] = None) -> dict:
        """
        Classify current regime from recent SPY daily bars and VIX.

        Args:
            df_spy: Daily OHLCV DataFrame for SPY. If None, fetched via yfinance.

        Returns:
            dict with keys: regime, vix, realized_vol, trend_strength, confidence
        """
        vix_level = self._fetch_vix()
        spy_df = df_spy if df_spy is not None else self._fetch_spy_daily()

        if spy_df is None or spy_df.empty:
            logger.warning("Could not fetch SPY daily data; defaulting to range_bound")
            return self._neutral_regime(vix_level)

        returns = spy_df["Close"].pct_change().dropna()

        realized_vol = float(returns.tail(20).std()) if len(returns) >= 5 else 0.01
        five_day_return = (
            float((spy_df["Close"].iloc[-1] / spy_df["Close"].iloc[-6]) - 1)
            if len(spy_df) >= 6
            else 0.0
        )

        regime, confidence = self._classify(vix_level, realized_vol, five_day_return)

        return {
            "regime": regime,
            "vix": round(vix_level, 2),
            "realized_vol": round(realized_vol, 4),
            "trend_strength": round(abs(five_day_return), 4),
            "confidence": confidence,
        }

    def _classify(
        self,
        vix: float,
        realized_vol: float,
        five_day_return: float,
    ) -> tuple[str, float]:
        high_vol_condition = vix > self.VIX_HIGH_THRESHOLD or realized_vol > self.DAILY_VOL_HIGH
        if high_vol_condition:
            borderline = (
                self.VIX_HIGH_THRESHOLD <= vix <= self.VIX_HIGH_THRESHOLD + 3
                and realized_vol <= self.DAILY_VOL_HIGH * 1.2
            )
            return "high_vol", (0.7 if borderline else 1.0)

        if five_day_return > self.TREND_RETURN_THRESHOLD and vix < self.VIX_LOW_THRESHOLD:
            borderline = (
                five_day_return < self.TREND_RETURN_THRESHOLD * 1.3
                or vix > self.VIX_LOW_THRESHOLD * 0.9
            )
            return "trending_up", (0.7 if borderline else 1.0)

        if five_day_return < -self.TREND_RETURN_THRESHOLD and vix < self.VIX_LOW_THRESHOLD:
            borderline = (
                abs(five_day_return) < self.TREND_RETURN_THRESHOLD * 1.3
                or vix > self.VIX_LOW_THRESHOLD * 0.9
            )
            return "trending_down", (0.7 if borderline else 1.0)

        return "range_bound", 1.0

    def get_regime_prompt_context(self, regime: dict) -> str:
        """
        Format regime info as a natural language string for injection into agent prompts.

        Args:
            regime: Dict returned by classify_regime().

        Returns:
            Formatted multi-line string.
        """
        r = regime.get("regime", "range_bound")
        vix = regime.get("vix", 0.0)
        rvol = regime.get("realized_vol", 0.0)
        conf = regime.get("confidence", 1.0)

        regime_descriptions = {
            "high_vol": (
                f"HIGH VOLATILITY. VIX at {vix:.1f}, realized vol at {rvol*100:.1f}% daily. "
                "All signals should be treated with extra skepticism. Reduce position sizes by 50%."
            ),
            "trending_up": (
                f"TRENDING UP. VIX at {vix:.1f} (low fear), 5-day momentum is positive, "
                f"realized vol at {rvol*100:.1f}% daily. Momentum strategies favored."
            ),
            "trending_down": (
                f"TRENDING DOWN. VIX at {vix:.1f}, 5-day momentum is negative, "
                f"realized vol at {rvol*100:.1f}% daily. Defensive posture warranted."
            ),
            "range_bound": (
                f"RANGE BOUND. VIX at {vix:.1f}, limited directional trend. "
                f"Realized vol at {rvol*100:.1f}% daily. Mean-reversion signals more reliable."
            ),
        }

        description = regime_descriptions.get(r, regime_descriptions["range_bound"])
        conf_str = f"(classifier confidence: {conf:.0%})"

        return (
            f"Current market regime: {r.upper().replace('_', ' ')} {conf_str}\n"
            f"{description}"
        )

    # ── Private data fetchers ────────────────────────────────────────────────

    def _fetch_vix(self) -> float:
        try:
            import yfinance as yf
            vix = yf.Ticker("^VIX")
            hist = vix.history(period="5d")
            if not hist.empty:
                return float(hist["Close"].iloc[-1])
        except Exception as exc:
            logger.warning("Could not fetch VIX: %s", exc)
        return 18.0  # neutral fallback

    def _fetch_spy_daily(self, lookback_days: int = 30) -> Optional[pd.DataFrame]:
        try:
            import yfinance as yf
            df = yf.Ticker("SPY").history(period=f"{lookback_days}d")
            if df.empty:
                return None
            return df
        except Exception as exc:
            logger.warning("Could not fetch SPY daily data: %s", exc)
            return None

    def _neutral_regime(self, vix: float) -> dict:
        return {
            "regime": "range_bound",
            "vix": round(vix, 2),
            "realized_vol": 0.01,
            "trend_strength": 0.0,
            "confidence": 0.5,
        }


# ── LangGraph node factory ───────────────────────────────────────────────────

def create_regime_analyst():
    """
    Return a LangGraph node function that classifies regime and stores result in state.

    This node runs first (no LLM needed — pure computation) and sets:
      - state["regime_report"]: str — human-readable regime summary
      - state["regime_data"]: dict — structured regime dict for downstream use
    """
    analyst = RegimeAnalyst()

    def regime_analyst_node(state: dict) -> dict:
        try:
            regime = analyst.classify_regime()
            regime_context = analyst.get_regime_prompt_context(regime)
            logger.info("Regime classified: %s (VIX=%.1f)", regime["regime"], regime["vix"])
        except Exception as exc:
            logger.error("Regime classification failed: %s", exc)
            regime = {
                "regime": "range_bound",
                "vix": 18.0,
                "realized_vol": 0.01,
                "trend_strength": 0.0,
                "confidence": 0.5,
            }
            regime_context = "Regime classification unavailable; defaulting to RANGE BOUND."

        report = (
            "=== MARKET REGIME REPORT ===\n"
            f"Regime: {regime['regime'].upper().replace('_', ' ')}\n"
            f"VIX: {regime['vix']:.2f}\n"
            f"Realized Vol (daily): {regime['realized_vol']*100:.2f}%\n"
            f"Trend Strength (5d return): {regime['trend_strength']*100:.2f}%\n"
            f"Confidence: {regime['confidence']:.0%}\n\n"
            f"{regime_context}"
        )

        return {
            "regime_report": report,
            "regime_data": regime,
        }

    return regime_analyst_node
