"""
Signal Aggregation Meta-Layer.

Reads all analyst reports from graph state, extracts structured directional
signals, applies regime-based weighting, and produces a meta-signal that
the Trader and Circuit Breaker use for the final decision.

Research basis: ensemble methods; the meta-model layer from the hedge fund
blueprint architecture.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

_CONFIDENCE_MAP = {"high": 1.0, "medium": 0.6, "low": 0.3}

_DIRECTION_MAP = {"long": 1.0, "buy": 1.0, "overweight": 0.7,
                  "short": -1.0, "sell": -1.0, "underweight": -0.7,
                  "flat": 0.0, "hold": 0.0, "neutral": 0.0}

_REGIME_WEIGHTS: dict[str, dict[str, float]] = {
    "trending_up": {
        "market": 1.5,
        "microstructure": 1.3,
        "sentiment": 0.8,
        "news": 1.0,
        "fundamentals": 1.0,
    },
    "trending_down": {
        "market": 1.5,
        "microstructure": 1.3,
        "sentiment": 0.8,
        "news": 1.0,
        "fundamentals": 1.0,
    },
    "high_vol": {
        "market": 0.5,
        "microstructure": 0.5,
        "sentiment": 0.5,
        "news": 0.5,
        "fundamentals": 0.5,
    },
    "range_bound": {
        "market": 0.8,
        "microstructure": 1.5,
        "sentiment": 0.9,
        "news": 1.0,
        "fundamentals": 1.1,
    },
}


def _extract_direction(text: str) -> str:
    """Parse a direction keyword from a report string."""
    if not text:
        return "FLAT"
    lower = text.lower()
    for keyword, _ in sorted(_DIRECTION_MAP.items(), key=lambda x: -abs(x[1])):
        if keyword in lower:
            return keyword.upper()
    return "FLAT"


def _extract_confidence(text: str) -> str:
    """Parse HIGH / MEDIUM / LOW from a report string."""
    lower = text.lower()
    for level in ("high", "medium", "low"):
        if level in lower:
            return level.upper()
    return "MEDIUM"


class SignalAggregator:
    """Combines all analyst signals into a single weighted meta-signal."""

    def aggregate(self, state: dict) -> dict:
        """
        Build meta-signal from all analyst reports in graph state.

        Args:
            state: LangGraph AgentState dict.

        Returns:
            meta_signal dict with keys:
              direction, aggregate_score, signal_count, regime,
              position_size_scalar, signals (list of per-source signals).
        """
        regime_data = state.get("regime_data", {})
        regime = regime_data.get("regime", "range_bound")
        weights = _REGIME_WEIGHTS.get(regime, _REGIME_WEIGHTS["range_bound"])

        sources = {
            "market":         state.get("market_report", ""),
            "sentiment":      state.get("sentiment_report", ""),
            "news":           state.get("news_report", ""),
            "fundamentals":   state.get("fundamentals_report", ""),
            "microstructure": state.get("microstructure_report", ""),
        }

        # Also check microstructure_data for a cleaner signal
        ms_data = state.get("microstructure_data", {})
        if ms_data.get("direction"):
            ms_direction = ms_data["direction"].upper()
            ms_confidence = ms_data.get("confidence", "MEDIUM").upper()
        else:
            ms_direction = _extract_direction(sources["microstructure"])
            ms_confidence = _extract_confidence(sources["microstructure"])

        signals = []
        weighted_score = 0.0
        total_weight = 0.0

        for source, report in sources.items():
            if source == "microstructure":
                direction = ms_direction
                confidence_str = ms_confidence
            else:
                direction = _extract_direction(report)
                confidence_str = _extract_confidence(report)

            conf_val = _CONFIDENCE_MAP.get(confidence_str.lower(), 0.6)
            dir_val = _DIRECTION_MAP.get(direction.lower(), 0.0)
            weight = weights.get(source, 1.0)

            contribution = dir_val * conf_val * weight
            weighted_score += contribution
            total_weight += weight

            signals.append({
                "source": source,
                "direction": direction,
                "confidence": confidence_str,
                "confidence_value": conf_val,
                "weight": weight,
                "contribution": round(contribution, 4),
            })

        if total_weight > 0:
            aggregate_score = weighted_score / total_weight
        else:
            aggregate_score = 0.0

        if aggregate_score > 0.15:
            meta_direction = "LONG"
        elif aggregate_score < -0.15:
            meta_direction = "SHORT"
        else:
            meta_direction = "FLAT"

        position_size_scalar = self._size_scalar(regime, aggregate_score)

        logger.info(
            "Meta-signal: %s (score=%.3f, regime=%s, size_scalar=%.2f)",
            meta_direction, aggregate_score, regime, position_size_scalar,
        )

        return {
            "direction": meta_direction,
            "aggregate_score": round(aggregate_score, 4),
            "signal_count": len([s for s in signals if s["direction"] != "FLAT"]),
            "regime": regime,
            "position_size_scalar": round(position_size_scalar, 3),
            "signals": signals,
        }

    def _size_scalar(self, regime: str, score: float) -> float:
        regime_scalars = {
            "trending_up": 1.0,
            "trending_down": 1.0,
            "range_bound": 0.75,
            "high_vol": 0.40,
        }
        r_scalar = regime_scalars.get(regime, 0.75)
        conviction = min(abs(score), 1.0)

        if conviction < 0.20:
            return 0.0  # no trade below minimum conviction

        return r_scalar * conviction

    def format_report(self, meta: dict) -> str:
        """Human-readable meta-signal report."""
        lines = [
            "=== SIGNAL AGGREGATION REPORT ===",
            f"Regime: {meta['regime'].upper().replace('_', ' ')}",
            f"Aggregate Score: {meta['aggregate_score']:+.4f}",
            f"Meta Direction: {meta['direction']}",
            f"Active Signals: {meta['signal_count']}",
            f"Position Size Scalar: {meta['position_size_scalar']:.2f}x",
            "",
            "Per-Source Breakdown:",
        ]
        for s in meta.get("signals", []):
            lines.append(
                f"  {s['source']:>15}: {s['direction']:5} ({s['confidence']}) "
                f"weight={s['weight']:.2f} → {s['contribution']:+.4f}"
            )
        return "\n".join(lines)


# ── LangGraph node factory ───────────────────────────────────────────────────

def create_signal_aggregator():
    """
    Return a LangGraph node that aggregates all signals into a meta-signal.

    Sets state keys:
      - meta_signal: dict
      - signal_aggregation_report: str
    """
    agg = SignalAggregator()

    def signal_aggregator_node(state: dict) -> dict:
        try:
            meta = agg.aggregate(state)
            report = agg.format_report(meta)
        except Exception as exc:
            logger.error("Signal aggregation failed: %s", exc)
            meta = {
                "direction": "FLAT",
                "aggregate_score": 0.0,
                "signal_count": 0,
                "regime": state.get("regime_data", {}).get("regime", "range_bound"),
                "position_size_scalar": 0.0,
                "signals": [],
            }
            report = f"Signal aggregation error: {exc}"

        return {
            "meta_signal": meta,
            "signal_aggregation_report": report,
        }

    return signal_aggregator_node
