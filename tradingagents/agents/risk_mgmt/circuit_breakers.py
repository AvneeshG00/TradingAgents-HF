"""
Hard risk limits — Circuit Breakers.

These limits cannot be overridden by any agent. They enforce position size
caps, daily loss halt, minimum signal confidence, and direction vetoes.

Research basis: Risk management principles from the hedge fund blueprint;
hard stops are the last line of defense before capital deployment.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class CircuitBreaker:
    """
    Hard risk limits enforced before any trade decision is finalized.

    Attributes:
        max_position_pct: Maximum position size as fraction of capital (default 10%).
        daily_loss_limit: Halt trading when daily P&L drops below this threshold (default -2.5%).
        max_concurrent: Maximum number of simultaneous open positions (default 3).
        min_confidence: Minimum aggregate score magnitude to allow a trade (default 0.30).
    """

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self.max_position_pct: float = cfg.get("max_position_pct", 0.10)
        self.daily_loss_limit: float = cfg.get("daily_loss_limit_pct", 0.025)
        self.max_concurrent: int = cfg.get("max_concurrent_positions", 3)
        self.min_confidence: float = cfg.get("min_signal_confidence", 0.30)

    def check(self, proposed_trade: dict, portfolio_state: dict | None = None) -> dict:
        """
        Run all circuit breaker checks against a proposed trade.

        Args:
            proposed_trade: Dict with at minimum:
                - direction: "LONG" | "SHORT" | "FLAT"
                - size_pct: proposed position size (0–1)
                - aggregate_score: signal aggregator score (−1 to +1)
            portfolio_state: Optional portfolio context with:
                - daily_pnl_pct: current day's realized P&L fraction
                - open_positions: count of currently open positions

        Returns:
            dict with keys:
                - approved: bool
                - reason: str
                - adjusted_size: float
        """
        if portfolio_state is None:
            portfolio_state = {}

        checks_applied: list[str] = []

        # ── Check 1: Position size cap ────────────────────────────────────────
        raw_size = proposed_trade.get("size_pct", 0.05)
        if raw_size > self.max_position_pct:
            proposed_trade = dict(proposed_trade)
            proposed_trade["size_pct"] = self.max_position_pct
            checks_applied.append(
                f"Position capped at {self.max_position_pct*100:.0f}%"
                f" (requested {raw_size*100:.1f}%)"
            )

        # ── Check 2: Daily loss circuit breaker ───────────────────────────────
        daily_pnl = portfolio_state.get("daily_pnl_pct", 0.0)
        if daily_pnl < -self.daily_loss_limit:
            return {
                "approved": False,
                "reason": (
                    f"CIRCUIT BREAKER: Daily loss {daily_pnl:.1%} exceeds limit "
                    f"{-self.daily_loss_limit:.1%}. No new trades until next session."
                ),
                "adjusted_size": 0.0,
            }

        # ── Check 3: Minimum signal confidence ───────────────────────────────
        confidence = abs(proposed_trade.get("aggregate_score", 0.0))
        if confidence < self.min_confidence:
            return {
                "approved": False,
                "reason": (
                    f"Signal confidence {confidence:.3f} below minimum "
                    f"{self.min_confidence:.3f}. No trade."
                ),
                "adjusted_size": 0.0,
            }

        # ── Check 4: Explicit FLAT direction ──────────────────────────────────
        if proposed_trade.get("direction", "FLAT").upper() == "FLAT":
            return {
                "approved": False,
                "reason": "Signal aggregator output FLAT. No trade.",
                "adjusted_size": 0.0,
            }

        # ── Check 5: Concurrent position limit ────────────────────────────────
        open_pos = portfolio_state.get("open_positions", 0)
        if open_pos >= self.max_concurrent:
            return {
                "approved": False,
                "reason": (
                    f"Maximum concurrent positions reached ({open_pos}/{self.max_concurrent}). "
                    "Close an existing position before opening a new one."
                ),
                "adjusted_size": 0.0,
            }

        final_size = proposed_trade.get("size_pct", 0.05)
        reason = "; ".join(checks_applied) if checks_applied else "All circuit breaker checks passed."

        logger.info(
            "CircuitBreaker APPROVED: size=%.4f, score=%.4f, reason=%s",
            final_size,
            abs(proposed_trade.get("aggregate_score", 0.0)),
            reason,
        )

        return {
            "approved": True,
            "reason": reason,
            "adjusted_size": round(final_size, 6),
        }

    def summarize(self) -> str:
        """Return a human-readable summary of active thresholds."""
        return (
            "Circuit Breaker Thresholds:\n"
            f"  Max position size:       {self.max_position_pct*100:.0f}%\n"
            f"  Daily loss halt:         {-self.daily_loss_limit*100:.1f}%\n"
            f"  Max concurrent positions: {self.max_concurrent}\n"
            f"  Min signal confidence:    {self.min_confidence:.2f}"
        )


# ── LangGraph node factory ───────────────────────────────────────────────────

def create_circuit_breaker(config: dict | None = None):
    """
    Return a LangGraph node that applies circuit breaker logic before the Portfolio Manager.

    Sets state keys:
      - circuit_breaker_result: dict (approved, reason, adjusted_size)
    """
    breaker = CircuitBreaker(config)

    def circuit_breaker_node(state: dict) -> dict:
        meta = state.get("meta_signal", {})
        proposed = {
            "direction": meta.get("direction", "FLAT"),
            "size_pct": meta.get("position_size_scalar", 0.05),
            "aggregate_score": meta.get("aggregate_score", 0.0),
        }

        portfolio_state = state.get("portfolio_state", {})
        result = breaker.check(proposed, portfolio_state)

        logger.info(
            "CircuitBreaker: approved=%s size=%.4f reason=%s",
            result["approved"], result["adjusted_size"], result["reason"],
        )

        return {"circuit_breaker_result": result}

    return circuit_breaker_node
