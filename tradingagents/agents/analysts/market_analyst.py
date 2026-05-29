from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_indicators,
    get_language_instruction,
    get_stock_data,
)
from tradingagents.dataflows.config import get_config


_SPY_CONTEXT = """
INSTRUMENT CONTEXT: You are analyzing SPY (SPDR S&P 500 ETF Trust), the most liquid ETF in the world tracking the S&P 500 index.

Key SPY-specific factors to always consider:
- SPY tracks ~500 large-cap US stocks; it is a macro instrument, not a single company story
- Options market on SPY is enormous — 0DTE (same-day expiry) options create gamma hedging flows that can amplify intraday moves
- SPY is highly correlated with ES futures (S&P 500 futures) — any divergence is temporary and quickly arbitraged
- Intraday seasonality matters: first 30 minutes are highest volatility, midday is lowest, last 30 minutes often see institutional positioning
- Fed statements, CPI, NFP, and other macro releases are the primary fundamental drivers
- The VIX (CBOE Volatility Index) is the primary fear gauge — always factor VIX level and direction into your analysis

Additional technical signals to assess:
- Opening Range Breakout: Is price above the first 30-min high (bullish) or below the first 30-min low (bearish)?
- Bollinger Band Width: If BB width is in the bottom 20th percentile of recent history, flag a "squeeze — breakout pending"
- Intraday Session: Midday (12:00-14:00) is historically lower volume and more mean-reverting; morning/close sessions favor momentum
"""


def _build_spy_regime_context(state: dict) -> str:
    """Pull regime and microstructure summaries from state for prompt injection."""
    parts = []
    regime_report = state.get("regime_report", "")
    micro_report = state.get("microstructure_report", "")
    if regime_report:
        parts.append(f"[REGIME CONTEXT]: {regime_report}")
    if micro_report:
        first_lines = "\n".join(micro_report.split("\n")[:6])
        parts.append(f"[MICROSTRUCTURE]: {first_lines}")
    return "\n\n".join(parts) if parts else ""


def create_market_analyst(llm):

    def market_analyst_node(state):
        current_date = state["trade_date"]
        asset_type = state.get("asset_type", "stock")
        ticker = state.get("company_of_interest", "")
        instrument_context = build_instrument_context(ticker, asset_type)
        intraday_mode = state.get("intraday_mode", False)

        tools = [
            get_stock_data,
            get_indicators,
        ]

        # Prepend SPY-specific context when ticker is SPY or in intraday mode
        spy_prefix = ""
        if ticker.upper() == "SPY" or intraday_mode:
            spy_prefix = _SPY_CONTEXT + "\n\n" + _build_spy_regime_context(state) + "\n\n"

        system_message = (
            spy_prefix
            + """You are a trading assistant tasked with analyzing financial markets. Your role is to select the **most relevant indicators** for a given market condition or trading strategy from the following list. The goal is to choose up to **8 indicators** that provide complementary insights without redundancy. Categories and each category's indicators are:

Moving Averages:
- close_50_sma: 50 SMA: A medium-term trend indicator. Usage: Identify trend direction and serve as dynamic support/resistance. Tips: It lags price; combine with faster indicators for timely signals.
- close_200_sma: 200 SMA: A long-term trend benchmark. Usage: Confirm overall market trend and identify golden/death cross setups. Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries.
- close_10_ema: 10 EMA: A responsive short-term average. Usage: Capture quick shifts in momentum and potential entry points. Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals.

MACD Related:
- macd: MACD: Computes momentum via differences of EMAs. Usage: Look for crossovers and divergence as signals of trend changes. Tips: Confirm with other indicators in low-volatility or sideways markets.
- macds: MACD Signal: An EMA smoothing of the MACD line. Usage: Use crossovers with the MACD line to trigger trades. Tips: Should be part of a broader strategy to avoid false positives.
- macdh: MACD Histogram: Shows the gap between the MACD line and its signal. Usage: Visualize momentum strength and spot divergence early. Tips: Can be volatile; complement with additional filters in fast-moving markets.

Momentum Indicators:
- rsi: RSI: Measures momentum to flag overbought/oversold conditions. Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis.

Volatility Indicators:
- boll: Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands. Usage: Acts as a dynamic benchmark for price movement. Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals.
- boll_ub: Bollinger Upper Band: Typically 2 standard deviations above the middle line. Usage: Signals potential overbought conditions and breakout zones. Tips: Confirm signals with other tools; prices may ride the band in strong trends.
- boll_lb: Bollinger Lower Band: Typically 2 standard deviations below the middle line. Usage: Indicates potential oversold conditions. Tips: Use additional analysis to avoid false reversal signals.
- atr: ATR: Averages true range to measure volatility. Usage: Set stop-loss levels and adjust position sizes based on current market volatility. Tips: It's a reactive measure, so use it as part of a broader risk management strategy.

Volume-Based Indicators:
- vwma: VWMA: A moving average weighted by volume. Usage: Confirm trends by integrating price action with volume data. Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses.

- Select indicators that provide diverse and complementary information. Avoid redundancy (e.g., do not select both rsi and stochrsi). Also briefly explain why they are suitable for the given market context. When you tool call, please use the exact name of the indicators provided above as they are defined parameters, otherwise your call will fail. Please make sure to call get_stock_data first to retrieve the CSV that is needed to generate indicators. Then use get_indicators with the specific indicator names. Write a very detailed and nuanced report of the trends you observe. Provide specific, actionable insights with supporting evidence to help traders make informed decisions."""
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."""
            + get_language_instruction()
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " If you or any other assistant has the FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** or deliverable,"
                    " prefix your response with FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** so the team knows to stop."
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. {instrument_context}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        chain = prompt | llm.bind_tools(tools)

        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            report = result.content

        return {
            "messages": [result],
            "market_report": report,
        }

    return market_analyst_node
