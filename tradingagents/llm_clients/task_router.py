"""
Task-based LLM routing.

Maps task names to the right model tier based on latency / capability tradeoffs
per the hedge fund multi-model architecture blueprint.

Task categories:
  deep_analysis      — Slow, high-quality reasoning (earnings, macro). Uses Opus.
  fast_classification — Fast classification at volume (news sentiment). Uses Flash.
  balanced           — Researcher debate, trader synthesis. Uses Sonnet.
  realtime           — Regime checks, OFI signals. Uses GPT-4o-mini.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_TASK_TO_ROUTING_KEY = {
    "deep_analysis": "deep_analysis",
    "fundamentals": "deep_analysis",
    "macro": "deep_analysis",
    "fast_classification": "fast_classification",
    "news_sentiment": "fast_classification",
    "sentiment": "fast_classification",
    "balanced": "balanced",
    "researcher": "balanced",
    "trader": "balanced",
    "debate": "balanced",
    "realtime": "realtime",
    "regime": "realtime",
    "microstructure": "realtime",
    "ofi": "realtime",
}


def get_llm_for_task(
    task: str,
    config: dict,
    base_url: Optional[str] = None,
    **extra_kwargs: Any,
):
    """
    Return a LangChain-compatible LLM for the named task.

    Falls back to the global deep_think_llm / llm_provider when the
    multi_model_routing config is absent or the task is unmapped.

    Args:
        task: Task name (see _TASK_TO_ROUTING_KEY).
        config: TradingAgents config dict.
        base_url: Optional endpoint override.
        **extra_kwargs: Forwarded to create_llm_client.

    Returns:
        A LangChain BaseChatModel instance.
    """
    from tradingagents.llm_clients.factory import create_llm_client

    routing = config.get("multi_model_routing", {})
    routing_key = _TASK_TO_ROUTING_KEY.get(task.lower(), "balanced")

    provider_key = f"{routing_key}_provider"
    model_key = f"{routing_key}_model"

    provider = routing.get(provider_key)
    model = routing.get(model_key)

    # If routing config is absent fall back to global settings
    if not provider or not model:
        provider = config.get("llm_provider", "openai")
        model = config.get("deep_think_llm", "gpt-4o")
        logger.debug(
            "No multi-model routing for task '%s'; falling back to %s/%s",
            task, provider, model,
        )

    logger.debug("Routing task '%s' → %s/%s", task, provider, model)

    client = create_llm_client(
        provider=provider,
        model=model,
        base_url=base_url or config.get("backend_url"),
        **extra_kwargs,
    )
    return client.get_llm()
