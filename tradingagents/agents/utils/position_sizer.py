"""
Kelly Criterion position sizer with regime adjustment.

Research basis:
  - Kelly (1956) — optimal log-growth betting fraction
  - Thorp (1969) — fractional Kelly for practical trading
  - Almgren & Chriss (2000) — market impact and optimal execution
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def fractional_kelly(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    kelly_fraction: float = 0.25,
) -> float:
    """
    Compute the fractional Kelly position size as a fraction of capital.

    Args:
        win_rate: Historical win rate (0–1).
        avg_win: Average winning trade return (positive float).
        avg_loss: Average losing trade return (positive float, magnitude).
        kelly_fraction: Fraction of full Kelly to use (default 25%).

    Returns:
        Position size as fraction of capital (0–1), capped at 10% per trade.

    Example:
        >>> fractional_kelly(0.55, 0.02, 0.015, 0.25)
        0.021...  # approximately 2% of capital
    """
    if avg_loss <= 0:
        logger.warning("avg_loss must be positive; returning 0")
        return 0.0

    if not (0.0 <= win_rate <= 1.0):
        logger.warning("win_rate must be in [0, 1]; got %s — clamping", win_rate)
        win_rate = max(0.0, min(1.0, win_rate))

    b = avg_win / avg_loss  # win-to-loss ratio
    loss_rate = 1.0 - win_rate

    full_kelly = (win_rate * b - loss_rate) / b

    if full_kelly <= 0:
        return 0.0  # edge is negative — do not trade

    size = full_kelly * kelly_fraction
    capped = max(0.0, min(size, 0.10))

    logger.debug(
        "Kelly: win_rate=%.2f avg_win=%.4f avg_loss=%.4f "
        "b=%.3f full_kelly=%.4f frac=%.2f → size=%.4f (capped=%.4f)",
        win_rate, avg_win, avg_loss, b, full_kelly, kelly_fraction, size, capped,
    )
    return round(capped, 6)


def regime_adjusted_size(
    base_size: float,
    regime: str,
    aggregate_score: float,
) -> float:
    """
    Scale a Kelly position size by market regime and signal conviction.

    Args:
        base_size: Raw fractional Kelly size (0–1).
        regime: Market regime string from RegimeAnalyst.
        aggregate_score: Aggregate score from SignalAggregator (−1 to +1).

    Returns:
        Adjusted position size fraction (0–1).
    """
    regime_scalars: dict[str, float] = {
        "trending_up": 1.0,
        "trending_down": 1.0,
        "range_bound": 0.75,
        "high_vol": 0.40,
    }

    r_scalar = regime_scalars.get(regime, 0.75)
    conviction_scalar = min(abs(aggregate_score), 1.0)

    adjusted = base_size * r_scalar * conviction_scalar
    return round(max(0.0, min(adjusted, 0.10)), 6)


def compute_position_size(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    regime: str,
    aggregate_score: float,
    kelly_fraction: float = 0.25,
) -> dict:
    """
    Compute final position size with Kelly + regime + conviction scaling.

    Returns a dict with:
        base_kelly: raw fractional Kelly fraction
        adjusted_size: after regime and conviction scaling
        regime: input regime
        aggregate_score: input score
    """
    base = fractional_kelly(win_rate, avg_win, avg_loss, kelly_fraction)
    adjusted = regime_adjusted_size(base, regime, aggregate_score)

    return {
        "base_kelly": base,
        "adjusted_size": adjusted,
        "regime": regime,
        "aggregate_score": aggregate_score,
    }
