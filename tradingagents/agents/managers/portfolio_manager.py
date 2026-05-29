"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call.  The result is rendered
back to markdown for storage in ``final_trade_decision`` so memory log,
CLI display, and saved reports continue to consume the same shape they do
today.  When a provider does not expose structured output, the agent falls
back gracefully to free-text generation.
"""

from __future__ import annotations

from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.structured import (
    bind_structured,
    invoke_structured_or_freetext,
)


def create_portfolio_manager(llm):
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager")

    def portfolio_manager_node(state) -> dict:
        instrument_context = build_instrument_context(state["company_of_interest"])

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]

        past_context = state.get("past_context", "")
        lessons_line = (
            f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
            if past_context
            else ""
        )

        # ── Hedge fund extension: include meta-signal and circuit breaker context ──
        meta_signal = state.get("meta_signal", {})
        cb_result = state.get("circuit_breaker_result", {})
        regime_report = state.get("regime_report", "")
        signal_agg_report = state.get("signal_aggregation_report", "")

        meta_context = ""
        if meta_signal:
            meta_context = (
                "\n**Quantitative Signal Aggregation:**\n"
                f"- Direction: {meta_signal.get('direction', 'N/A')}\n"
                f"- Aggregate Score: {meta_signal.get('aggregate_score', 0):.3f}\n"
                f"- Regime: {meta_signal.get('regime', 'N/A')}\n"
                f"- Position Size Scalar: {meta_signal.get('position_size_scalar', 0):.2f}x\n"
                f"- Active Signal Count: {meta_signal.get('signal_count', 0)}\n"
            )

        cb_context = ""
        if cb_result:
            status = "APPROVED" if cb_result.get("approved") else "BLOCKED"
            cb_context = (
                f"\n**Circuit Breaker Status: {status}**\n"
                f"- Reason: {cb_result.get('reason', 'N/A')}\n"
                f"- Adjusted Size: {cb_result.get('adjusted_size', 0):.2%} of capital\n"
            )
            if not cb_result.get("approved"):
                cb_context += (
                    "\n> IMPORTANT: The circuit breaker has BLOCKED this trade. "
                    "You must reflect this in your decision (HOLD or FLAT).\n"
                )

        regime_context = f"\n**Market Regime:**\n{regime_report}\n" if regime_report else ""

        prompt = f"""As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision.

{instrument_context}
{regime_context}
---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit position or avoid entry

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{lessons_line}{meta_context}{cb_context}
**Risk Analysts Debate History:**
{history}

---

Be decisive and ground every conclusion in specific evidence from the analysts.
When the circuit breaker is BLOCKED, you must output a HOLD decision.{get_language_instruction()}"""

        final_trade_decision = invoke_structured_or_freetext(
            structured_llm,
            llm,
            prompt,
            render_pm_decision,
            "Portfolio Manager",
        )

        new_risk_debate_state = {
            "judge_decision": final_trade_decision,
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
        }

    return portfolio_manager_node
