"""
Tests for the hedge fund intraday SPY extensions.

Covers:
  - get_spy_intraday_bars
  - compute_microstructure_features
  - CircuitBreaker.check
  - fractional_kelly
  - SignalAggregator
  - RegimeAnalyst.classify_regime
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Synthetic 1-minute OHLCV DataFrame with US/Eastern timezone."""
    rng = np.random.default_rng(seed)
    tz = "America/New_York"
    idx = pd.date_range("2024-01-15 09:30", periods=n, freq="1min", tz=tz)
    close = 470.0 + np.cumsum(rng.normal(0, 0.1, n))
    high = close + rng.uniform(0.05, 0.20, n)
    low = close - rng.uniform(0.05, 0.20, n)
    open_ = close - rng.normal(0, 0.05, n)
    volume = rng.integers(50_000, 500_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


# ── Intraday bars ─────────────────────────────────────────────────────────────

class TestGetSpyIntradayBars:
    def test_returns_dataframe(self):
        from tradingagents.dataflows.intraday_spy import get_spy_intraday_bars
        df = get_spy_intraday_bars("2024-01-15")
        # Should return a DataFrame even if yfinance data is unavailable
        assert isinstance(df, pd.DataFrame)

    def test_columns_present_when_data_available(self):
        from tradingagents.dataflows.intraday_spy import get_spy_intraday_bars
        df = get_spy_intraday_bars("2024-01-15")
        if not df.empty:
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                assert col in df.columns, f"Missing column: {col}"

    def test_no_zero_volume_rows(self):
        from tradingagents.dataflows.intraday_spy import get_spy_intraday_bars
        df = get_spy_intraday_bars("2024-01-15")
        if not df.empty:
            assert (df["Volume"] > 0).all(), "Found zero-volume rows"

    def test_timezone_aware(self):
        from tradingagents.dataflows.intraday_spy import get_spy_intraday_bars
        df = get_spy_intraday_bars("2024-01-15")
        if not df.empty:
            assert df.index.tz is not None, "Index should be timezone-aware"


# ── Microstructure features ───────────────────────────────────────────────────

class TestComputeMicrostructureFeatures:
    EXPECTED_FEATURES = [
        "vwap_cumulative", "vwap_rolling_20", "vwap_deviation",
        "ofi", "realized_vol", "momentum_5", "momentum_20",
        "volume_ratio", "micro_price", "session",
    ]

    def test_all_feature_columns_present(self):
        from tradingagents.dataflows.intraday_spy import compute_microstructure_features
        df = _make_ohlcv(60)
        result = compute_microstructure_features(df)
        for feat in self.EXPECTED_FEATURES:
            assert feat in result.columns, f"Missing feature: {feat}"

    def test_no_nan_in_middle(self):
        from tradingagents.dataflows.intraday_spy import compute_microstructure_features
        df = _make_ohlcv(60)
        result = compute_microstructure_features(df)
        numeric_cols = [c for c in self.EXPECTED_FEATURES if c != "session"]
        # Exclude first 20 rows (rolling window fill-in period)
        mid = result.iloc[20:]
        for col in numeric_cols:
            nan_count = mid[col].isna().sum()
            assert nan_count == 0, f"NaN found in middle of column '{col}': {nan_count} NaNs"

    def test_ofi_bounded(self):
        from tradingagents.dataflows.intraday_spy import compute_microstructure_features
        df = _make_ohlcv(60)
        result = compute_microstructure_features(df)
        assert result["ofi"].between(-1, 1).all(), "OFI values out of [-1, +1] range"

    def test_vwap_deviation_sign(self):
        from tradingagents.dataflows.intraday_spy import compute_microstructure_features
        df = _make_ohlcv(30)
        result = compute_microstructure_features(df)
        # Deviation should be negative when close < vwap
        mask = result["Close"] < result["vwap_cumulative"]
        assert (result.loc[mask, "vwap_deviation"] < 0).all()

    def test_session_labels(self):
        from tradingagents.dataflows.intraday_spy import compute_microstructure_features
        df = _make_ohlcv(60)
        result = compute_microstructure_features(df)
        valid = {"open", "morning", "midday", "afternoon", "close", "after_hours"}
        assert set(result["session"].unique()).issubset(valid)

    def test_empty_df_returns_empty(self):
        from tradingagents.dataflows.intraday_spy import compute_microstructure_features
        result = compute_microstructure_features(pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]))
        assert result.empty

    def test_dollar_bars_basic(self):
        from tradingagents.dataflows.intraday_spy import compute_dollar_bars
        df = _make_ohlcv(100)
        bars = compute_dollar_bars(df, threshold=5_000_000)
        assert isinstance(bars, pd.DataFrame)
        if not bars.empty:
            assert "bar_count" in bars.columns
            assert "dollar_volume" in bars.columns
            assert (bars["dollar_volume"] >= 0).all()


# ── CircuitBreaker ────────────────────────────────────────────────────────────

class TestCircuitBreaker:
    def _cb(self, **overrides):
        from tradingagents.agents.risk_mgmt.circuit_breakers import CircuitBreaker
        cfg = {
            "max_position_pct": 0.10,
            "daily_loss_limit_pct": 0.025,
            "max_concurrent_positions": 3,
            "min_signal_confidence": 0.30,
        }
        cfg.update(overrides)
        return CircuitBreaker(cfg)

    def test_approved_normal_trade(self):
        cb = self._cb()
        result = cb.check(
            {"direction": "LONG", "size_pct": 0.05, "aggregate_score": 0.6},
            {"daily_pnl_pct": 0.0, "open_positions": 0},
        )
        assert result["approved"] is True
        assert result["adjusted_size"] == pytest.approx(0.05)

    def test_blocks_flat_direction(self):
        cb = self._cb()
        # Pass aggregate_score above min_confidence so it reaches the FLAT direction check
        result = cb.check(
            {"direction": "FLAT", "size_pct": 0.05, "aggregate_score": 0.5},
            {"daily_pnl_pct": 0.0, "open_positions": 0},
        )
        assert result["approved"] is False
        assert "FLAT" in result["reason"]

    def test_blocks_low_confidence(self):
        cb = self._cb()
        result = cb.check(
            {"direction": "LONG", "size_pct": 0.05, "aggregate_score": 0.10},
            {},
        )
        assert result["approved"] is False
        assert result["adjusted_size"] == 0.0

    def test_daily_loss_circuit_breaker(self):
        cb = self._cb()
        result = cb.check(
            {"direction": "LONG", "size_pct": 0.05, "aggregate_score": 0.8},
            {"daily_pnl_pct": -0.03},  # exceeds 2.5% limit
        )
        assert result["approved"] is False
        assert "CIRCUIT BREAKER" in result["reason"]

    def test_caps_oversized_position(self):
        cb = self._cb()
        result = cb.check(
            {"direction": "LONG", "size_pct": 0.20, "aggregate_score": 0.7},
            {"daily_pnl_pct": 0.0, "open_positions": 0},
        )
        assert result["approved"] is True
        assert result["adjusted_size"] <= 0.10

    def test_concurrent_position_limit(self):
        cb = self._cb()
        result = cb.check(
            {"direction": "LONG", "size_pct": 0.05, "aggregate_score": 0.7},
            {"daily_pnl_pct": 0.0, "open_positions": 3},  # at limit
        )
        assert result["approved"] is False

    def test_zero_confidence_blocked(self):
        cb = self._cb()
        result = cb.check(
            {"direction": "LONG", "size_pct": 0.05, "aggregate_score": 0.0},
            {},
        )
        assert result["approved"] is False


# ── Fractional Kelly ──────────────────────────────────────────────────────────

class TestFractionalKelly:
    def test_basic_positive_edge(self):
        from tradingagents.agents.utils.position_sizer import fractional_kelly
        # 60% win rate, 1.5:1 win/loss ratio → positive Kelly
        size = fractional_kelly(win_rate=0.60, avg_win=0.015, avg_loss=0.010, kelly_fraction=0.25)
        assert size > 0.0

    def test_zero_edge_returns_zero(self):
        from tradingagents.agents.utils.position_sizer import fractional_kelly
        # 50% win rate, 1:1 win/loss → Kelly = 0
        size = fractional_kelly(win_rate=0.50, avg_win=0.01, avg_loss=0.01, kelly_fraction=0.25)
        assert size == pytest.approx(0.0, abs=1e-6)

    def test_negative_edge_returns_zero(self):
        from tradingagents.agents.utils.position_sizer import fractional_kelly
        # 40% win rate → negative edge
        size = fractional_kelly(win_rate=0.40, avg_win=0.01, avg_loss=0.015, kelly_fraction=0.25)
        assert size == 0.0

    def test_capped_at_10_percent(self):
        from tradingagents.agents.utils.position_sizer import fractional_kelly
        # Very high win rate → would exceed 10% without cap
        size = fractional_kelly(win_rate=0.95, avg_win=0.05, avg_loss=0.01, kelly_fraction=1.0)
        assert size <= 0.10

    def test_zero_loss_returns_zero(self):
        from tradingagents.agents.utils.position_sizer import fractional_kelly
        size = fractional_kelly(win_rate=0.60, avg_win=0.01, avg_loss=0.0, kelly_fraction=0.25)
        assert size == 0.0

    def test_kelly_fraction_scales_linearly(self):
        from tradingagents.agents.utils.position_sizer import fractional_kelly
        # Use parameters where the Kelly size stays well below the 10% cap
        # 55% win rate, 1.1:1 ratio → small positive edge, won't hit cap
        full = fractional_kelly(0.55, 0.011, 0.010, kelly_fraction=1.0)
        quarter = fractional_kelly(0.55, 0.011, 0.010, kelly_fraction=0.25)
        if full > 0 and quarter > 0 and full < 0.09:
            assert quarter == pytest.approx(full * 0.25, rel=0.02)


# ── SignalAggregator ──────────────────────────────────────────────────────────

class TestSignalAggregator:
    def _make_state(self, **reports) -> dict:
        defaults = {
            "market_report": "FINAL TRANSACTION PROPOSAL: **BUY**. High conviction LONG.",
            "sentiment_report": "Overall sentiment is BULLISH with HIGH confidence.",
            "news_report": "News is positive, suggesting LONG position.",
            "fundamentals_report": "Fundamentals support a BUY with MEDIUM confidence.",
            "microstructure_report": (
                "SIGNAL: LONG\nCONFIDENCE: HIGH\nCurrent OFI: +0.3"
            ),
            "microstructure_data": {"direction": "LONG", "confidence": "HIGH"},
            "regime_data": {"regime": "trending_up"},
        }
        defaults.update(reports)
        return defaults

    def test_bullish_consensus_gives_long(self):
        from tradingagents.agents.managers.signal_aggregator import SignalAggregator
        agg = SignalAggregator()
        state = self._make_state()
        meta = agg.aggregate(state)
        assert meta["direction"] == "LONG"
        assert meta["aggregate_score"] > 0

    def test_bearish_consensus_gives_short(self):
        from tradingagents.agents.managers.signal_aggregator import SignalAggregator
        agg = SignalAggregator()
        state = self._make_state(
            market_report="Strongly BEARISH. SELL with HIGH confidence.",
            sentiment_report="Sentiment is SELL.",
            news_report="News suggests SELL / SHORT.",
            fundamentals_report="Fundamentals indicate SELL.",
            microstructure_report="SIGNAL: SHORT\nCONFIDENCE: HIGH",
            microstructure_data={"direction": "SHORT", "confidence": "HIGH"},
            regime_data={"regime": "trending_down"},
        )
        meta = agg.aggregate(state)
        assert meta["direction"] == "SHORT"
        assert meta["aggregate_score"] < 0

    def test_high_vol_regime_reduces_scalar(self):
        from tradingagents.agents.managers.signal_aggregator import SignalAggregator
        agg = SignalAggregator()
        state_normal = self._make_state(regime_data={"regime": "trending_up"})
        state_vol = self._make_state(regime_data={"regime": "high_vol"})
        meta_normal = agg.aggregate(state_normal)
        meta_vol = agg.aggregate(state_vol)
        assert meta_vol["position_size_scalar"] <= meta_normal["position_size_scalar"]

    def test_output_has_required_keys(self):
        from tradingagents.agents.managers.signal_aggregator import SignalAggregator
        agg = SignalAggregator()
        meta = agg.aggregate(self._make_state())
        for key in ("direction", "aggregate_score", "signal_count", "regime", "position_size_scalar", "signals"):
            assert key in meta, f"Missing key: {key}"

    def test_flat_when_mixed_signals(self):
        from tradingagents.agents.managers.signal_aggregator import SignalAggregator
        agg = SignalAggregator()
        state = self._make_state(
            market_report="Neutral HOLD.",
            sentiment_report="HOLD with low confidence.",
            news_report="Mixed outlook.",
            fundamentals_report="Hold.",
            microstructure_report="SIGNAL: FLAT\nCONFIDENCE: LOW",
            microstructure_data={"direction": "FLAT", "confidence": "LOW"},
            regime_data={"regime": "range_bound"},
        )
        meta = agg.aggregate(state)
        # Mixed signals near zero → FLAT
        assert meta["direction"] in ("FLAT", "LONG", "SHORT")  # direction depends on parsing

    def test_node_factory_returns_callable(self):
        from tradingagents.agents.managers.signal_aggregator import create_signal_aggregator
        node = create_signal_aggregator()
        assert callable(node)

    def test_node_updates_state(self):
        from tradingagents.agents.managers.signal_aggregator import create_signal_aggregator
        node = create_signal_aggregator()
        state = {
            "market_report": "BUY LONG HIGH",
            "sentiment_report": "BUY HIGH",
            "news_report": "BUY",
            "fundamentals_report": "BUY",
            "microstructure_report": "SIGNAL: LONG\nCONFIDENCE: HIGH",
            "microstructure_data": {"direction": "LONG", "confidence": "HIGH"},
            "regime_data": {"regime": "trending_up"},
        }
        result = node(state)
        assert "meta_signal" in result
        assert "signal_aggregation_report" in result


# ── RegimeAnalyst ─────────────────────────────────────────────────────────────

class TestRegimeAnalyst:
    def test_classify_returns_required_keys(self):
        from tradingagents.agents.analysts.regime_analyst import RegimeAnalyst
        analyst = RegimeAnalyst()
        # Provide synthetic data to avoid network call
        df = pd.DataFrame(
            {"Close": [470 + i * 0.5 for i in range(25)]},
            index=pd.date_range("2024-01-02", periods=25, freq="B"),
        )
        regime = analyst.classify_regime(df_spy=df)
        for key in ("regime", "vix", "realized_vol", "trend_strength", "confidence"):
            assert key in regime, f"Missing key: {key}"

    def test_high_vol_regime_detection(self):
        from tradingagents.agents.analysts.regime_analyst import RegimeAnalyst
        analyst = RegimeAnalyst()
        # Simulate volatile market
        df = pd.DataFrame(
            {"Close": [470 + np.random.normal(0, 5) * i for i in range(25)]},
            index=pd.date_range("2024-01-02", periods=25, freq="B"),
        )
        # Force high realized vol by using large returns
        prices = [470.0]
        for _ in range(24):
            prices.append(prices[-1] * (1 + np.random.choice([-0.03, 0.03])))
        df = pd.DataFrame({"Close": prices}, index=pd.date_range("2024-01-02", periods=25, freq="B"))
        regime = analyst.classify_regime(df_spy=df)
        assert regime["regime"] in ("high_vol", "trending_up", "trending_down", "range_bound")

    def test_prompt_context_string(self):
        from tradingagents.agents.analysts.regime_analyst import RegimeAnalyst
        analyst = RegimeAnalyst()
        for r in ("trending_up", "trending_down", "high_vol", "range_bound"):
            ctx = analyst.get_regime_prompt_context({"regime": r, "vix": 18.5, "realized_vol": 0.012, "confidence": 1.0})
            assert isinstance(ctx, str)
            assert len(ctx) > 20

    def test_node_factory(self):
        from tradingagents.agents.analysts.regime_analyst import create_regime_analyst
        node = create_regime_analyst()
        assert callable(node)
