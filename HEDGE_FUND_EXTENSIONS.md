# TradingAgents-HF — Hedge Fund Extensions

This document describes every new file and modification made on top of the base
[TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents)
framework to align it with a serious, research-backed intraday SPY trading architecture.

---

## New Files

| File | Purpose |
|------|---------|
| `tradingagents/dataflows/intraday_spy.py` | Intraday SPY data pipeline: 1-min bars, dollar bars, microstructure features |
| `tradingagents/agents/analysts/regime_analyst.py` | Market regime classifier (VIX + realized vol HMM-inspired) |
| `tradingagents/agents/analysts/microstructure_analyst.py` | OFI, VWAP, momentum signals from intraday bars |
| `tradingagents/agents/managers/signal_aggregator.py` | Regime-weighted meta-signal from all analyst reports |
| `tradingagents/agents/utils/position_sizer.py` | Fractional Kelly + regime-adjusted position sizing |
| `tradingagents/agents/risk_mgmt/circuit_breakers.py` | Hard risk limits enforced before any trade |
| `tradingagents/llm_clients/task_router.py` | Task-based multi-model LLM routing |
| `tests/test_intraday_spy.py` | 35-test suite for all new components |

---

## Modified Files

| File | Change |
|------|--------|
| `tradingagents/default_config.py` | Added intraday, position sizing, multi-model routing keys + env overrides |
| `tradingagents/agents/__init__.py` | Exported 4 new factory functions |
| `tradingagents/agents/utils/agent_states.py` | Added 9 new state fields for new nodes |
| `tradingagents/agents/analysts/market_analyst.py` | SPY-specific context + regime/microstructure injection |
| `tradingagents/agents/managers/portfolio_manager.py` | Receives meta-signal, circuit breaker result, regime context |
| `tradingagents/graph/setup.py` | Wired all 6 new nodes into the graph |
| `tradingagents/graph/conditional_logic.py` | Routes risk debate end through Signal Aggregator |
| `tradingagents/graph/propagation.py` | Initializes all new state fields |
| `tradingagents/graph/trading_graph.py` | Passes `intraday_mode` and logs new state fields |

---

## How to Run in Intraday SPY Mode

### Via Python

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

config = DEFAULT_CONFIG.copy()
config["intraday_mode"] = True
config["llm_provider"] = "anthropic"
config["deep_think_llm"] = "claude-opus-4-6"
config["quick_think_llm"] = "claude-sonnet-4-6"

ta = TradingAgentsGraph(debug=True, config=config)
state, decision = ta.propagate("SPY", "2024-01-15")
print(decision)
```

### Via Environment Variables

```bash
export TRADINGAGENTS_INTRADAY_MODE=true
export TRADINGAGENTS_LLM_PROVIDER=anthropic
export TRADINGAGENTS_DEEP_THINK_LLM=claude-opus-4-6
export TRADINGAGENTS_QUICK_THINK_LLM=claude-sonnet-4-6
export ANTHROPIC_API_KEY=your_key

tradingagents  # or: python -m cli.main
# When prompted, enter: SPY
```

---

## Graph Execution Order

The LangGraph workflow runs these nodes in order:

```
1.  Regime Analyst          [NEW] Fast computation — classifies market regime from VIX + SPY price history
2.  Microstructure Analyst  [NEW] Fast computation — OFI, VWAP deviation, momentum from 1-min bars
3.  Market Analyst          [enhanced] Technical indicators + SPY-specific context + regime injection
4.  Sentiment Analyst       [unchanged] Social media sentiment
5.  News Analyst            [unchanged] News and insider transactions
6.  Fundamentals Analyst    [unchanged] Balance sheet, income statement, cashflow
7.  Bull Researcher         [unchanged] Bullish debate
8.  Bear Researcher         [unchanged] Bearish debate
9.  Research Manager        [unchanged] Synthesizes debate
10. Trader                  [unchanged] Generates trade proposal
11. Aggressive Analyst      [unchanged] Risk debate — aggressive stance
12. Conservative Analyst    [unchanged] Risk debate — conservative stance
13. Neutral Analyst         [unchanged] Risk debate — neutral stance
14. Signal Aggregator       [NEW] Regime-weighted vote across all 5 analyst signals
15. Circuit Breaker         [NEW] Hard risk limit gate
16. Portfolio Manager       [enhanced] Final decision with full context
```

---

## Multi-Model Routing Table

Different models are assigned by task to balance latency vs. capability:

| Task | Provider | Model | Use Case |
|------|----------|-------|----------|
| `deep_analysis` | Anthropic | `claude-opus-4-6` | Earnings/macro, fundamentals analysis |
| `fast_classification` | Google | `gemini-2.0-flash` | News sentiment at volume |
| `balanced` | Anthropic | `claude-sonnet-4-6` | Researcher debate, trader synthesis |
| `realtime` | OpenAI | `gpt-4o-mini` | Regime checks, OFI signals |

To use the router in your own agents:

```python
from tradingagents.llm_clients.task_router import get_llm_for_task

llm = get_llm_for_task("deep_analysis", config)
# → returns a LangChain-compatible LLM for the named task
```

The router falls back to `config["llm_provider"]` + `config["deep_think_llm"]` if
the `multi_model_routing` section is absent.

---

## Circuit Breaker Thresholds

| Check | Default | Config Key | Description |
|-------|---------|------------|-------------|
| Max position size | 10% | `max_position_pct` | Caps any single trade to 10% of capital |
| Daily loss halt | −2.5% | `daily_loss_limit_pct` | No new trades after 2.5% daily P&L loss |
| Max concurrent positions | 3 | `max_concurrent_positions` | Prevents over-concentration |
| Minimum signal confidence | 0.30 | `min_signal_confidence` | Aggregate score must exceed ±0.30 |
| FLAT direction | automatic | — | Signal aggregator FLAT → always blocked |

**To adjust thresholds:**

```python
config = DEFAULT_CONFIG.copy()
config["max_position_pct"] = 0.05        # tighten to 5%
config["daily_loss_limit_pct"] = 0.015   # halt at −1.5%
config["min_signal_confidence"] = 0.40   # require higher conviction
```

Or via environment:
```bash
export TRADINGAGENTS_MAX_POSITION_PCT=0.05
export TRADINGAGENTS_DAILY_LOSS_LIMIT=0.015
export TRADINGAGENTS_MIN_CONFIDENCE=0.40
```

---

## Signal Aggregation Weights

Weights applied per regime when combining the 5 analyst signals:

| Source | trending_up | trending_down | high_vol | range_bound |
|--------|------------|---------------|----------|-------------|
| `market` (technical) | 1.5x | 1.5x | 0.5x | 0.8x |
| `microstructure` | 1.3x | 1.3x | 0.5x | 1.5x |
| `sentiment` | 0.8x | 0.8x | 0.5x | 0.9x |
| `news` | 1.0x | 1.0x | 0.5x | 1.0x |
| `fundamentals` | 1.0x | 1.0x | 0.5x | 1.1x |

**Design rationale:**
- In trending markets, momentum (technical + microstructure) is overweighted
- In high-vol regimes, ALL signals are halved — uncertainty is systemic
- In range-bound markets, microstructure (mean-reversion signals) is boosted

**To recalibrate weights**, edit `_REGIME_WEIGHTS` in
`tradingagents/agents/managers/signal_aggregator.py`.

---

## Position Sizing

Position size is computed in two steps:

### 1. Fractional Kelly
```python
from tradingagents.agents.utils.position_sizer import fractional_kelly

size = fractional_kelly(
    win_rate=0.55,      # historical win rate
    avg_win=0.015,      # average winning trade return
    avg_loss=0.010,     # average losing trade return (magnitude)
    kelly_fraction=0.25 # use 25% of full Kelly
)
# → position size as fraction of capital, capped at 10%
```

### 2. Regime + Conviction Adjustment
```python
from tradingagents.agents.utils.position_sizer import regime_adjusted_size

final = regime_adjusted_size(
    base_size=size,
    regime="trending_up",
    aggregate_score=0.65,  # from SignalAggregator
)
```

Full Kelly fractions are typically 50–100% of capital, which is far too aggressive.
25% fractional Kelly (the default `kelly_fraction`) is the standard professional
choice, reducing volatility of the capital growth path by ~75% vs. full Kelly.

---

## Market Regime Detection

The `RegimeAnalyst` classifies one of four regimes on every run:

| Regime | Trigger Conditions | Effect on Pipeline |
|--------|-------------------|--------------------|
| `trending_up` | 5d return > +1.5% AND VIX < 20 | Technical + microstructure overweighted |
| `trending_down` | 5d return < −1.5% AND VIX < 20 | Same weights as trending_up |
| `high_vol` | VIX > 25 OR daily realized vol > 2% | All signal weights halved, size scalar 0.40x |
| `range_bound` | Everything else | Microstructure boosted for mean-reversion |

The regime output is injected into every downstream agent's prompt under
`[REGIME CONTEXT]`, giving LLMs explicit situational awareness.

---

## Research Grounding

| Component | Research Basis |
|-----------|---------------|
| Intraday bar pipeline | Easley, Lopez de Prado & O'Hara (2012) — Volume Clock |
| Dollar bars | Lopez de Prado (2018) — Advances in Financial Machine Learning |
| Order Flow Imbalance | Chordia, Roll & Subrahmanyam (2002) |
| Micro-price | Stoikov (2017) |
| Regime classification | Hamilton (1989) HMM; Ang & Bekaert (2002) |
| Signal aggregation | Ensemble methods; multi-model architecture blueprint |
| Fractional Kelly | Kelly (1956); Thorp (1969) |
| Regime-adjusted sizing | Almgren & Chriss (2000) |
| Technical patterns | Lo, Mamaysky & Wang (2000) |

---

## Required API Keys

```bash
# LLM providers (at minimum one is required)
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GOOGLE_API_KEY=...

# Data (yfinance is free and used by default — no key needed)
ALPHA_VANTAGE_API_KEY=...   # optional: richer fundamentals
POLYGON_API_KEY=...          # optional: higher-quality intraday L1 data
```

---

## Running the Test Suite

```bash
cd TradingAgents-HF
source venv/bin/activate

# New hedge fund extension tests only
python -m pytest tests/test_intraday_spy.py -v

# Full suite (existing + new)
python -m pytest tests/ -v
```

All 35 new tests pass; all 231 existing tests continue to pass.
