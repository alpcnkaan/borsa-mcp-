"""Live smoke tests for every US-market tool, called through the MCP server.

These go over the network to Yahoo Finance (and FRED/BLS for US CPI), through the
same FastMCP tool layer an agent uses, and check that each answer is not only
present but plausible. Mocked tests cannot catch Yahoo changing a field or a
rate limit; this file can.

Run (excluded from the default run by the `live` marker):

    uv run pytest -m live tests/test_us_live.py -v

If Yahoo rate-limits your IP (common on cloud machines), the affected tests are
SKIPPED with a reason, not failed. Many providers swallow a rate-limit error and
return a partial answer, so a test is also skipped when a rate limit was LOGGED
during its call. Run again later or from another network.
"""
import asyncio
import logging
import re
import time

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import unified_mcp_server as srv

pytestmark = pytest.mark.live

_RATE_LIMIT_MARKERS = ("rate limit", "too many requests")
_PAUSE_SECONDS = 1.0  # between calls, to stay under Yahoo's limit


# --- helpers ---------------------------------------------------------------------

def _is_rate_limit(text: str) -> bool:
    # Not a bare "429": prices and volumes contain it too.
    return any(m in text.lower() for m in _RATE_LIMIT_MARKERS) or bool(
        re.search(r"\b(HTTP|status|error)[ :]*429\b", text, re.IGNORECASE))


class _RateLimitWatcher(logging.Handler):
    """Notices a rate-limit error that a provider logged and then swallowed."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.hit = None

    def emit(self, record):
        text = record.getMessage()
        if record.exc_info and record.exc_info[1] is not None:
            text += f" {type(record.exc_info[1]).__name__}: {record.exc_info[1]}"
        if self.hit is None and _is_rate_limit(text):
            self.hit = text[:200]


def call(tool: str, **args) -> str:
    """Call an MCP tool and return its markdown text; skip on a Yahoo rate limit."""
    async def _go():
        async with Client(srv.app) as c:
            return await c.call_tool(tool, args)

    time.sleep(_PAUSE_SECONDS)
    watcher = _RateLimitWatcher()
    root = logging.getLogger()
    root.addHandler(watcher)
    try:
        result = asyncio.run(_go())
    except ToolError as e:
        if _is_rate_limit(str(e)) or watcher.hit:
            pytest.skip(f"Yahoo rate-limited this IP: {watcher.hit or e}")
        raise
    finally:
        root.removeHandler(watcher)
    text = result.content[0].text
    if watcher.hit or _is_rate_limit(text):
        pytest.skip(f"Yahoo rate-limited this IP (answer may be partial): {watcher.hit}")
    return text


def num(text: str, key: str):
    """First `key: <number>` line in the rendered markdown, as a float (or None)."""
    m = re.search(rf"^{re.escape(key)}: (-?[\d.]+(?:e[+-]?\d+)?)\s*$", text, re.MULTILINE)
    return float(m.group(1)) if m else None


def val(text: str, key: str):
    """First `key: <value>` line in the rendered markdown, as a string (or None)."""
    m = re.search(rf"^{re.escape(key)}: (.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


def tsv_rows(text: str) -> int:
    """Data rows in the first ```tsv table (header excluded)."""
    m = re.search(r"```tsv\n(.*?)```", text, re.DOTALL)
    return max(0, len(m.group(1).strip().splitlines()) - 1) if m else 0


def require(text: str, *keys: str):
    missing = [k for k in keys if num(text, k) is None]
    assert not missing, f"missing numeric fields {missing} in:\n{text[:1500]}"


# --- lookup & quotes -------------------------------------------------------------

def test_search_symbol_by_ticker():
    text = call("search_symbol", query="MSFT", market="us")
    assert "Microsoft" in text, text[:800]


@pytest.mark.xfail(reason="Known limitation: US search is an exact-ticker lookup, "
                          "so a company name finds nothing", strict=False)
def test_search_symbol_by_company_name():
    text = call("search_symbol", query="Apple", market="us")
    assert "AAPL" in text


def test_profile():
    text = call("get_profile", symbol="AAPL", market="us")
    assert val(text, "sector") == "Technology"
    assert num(text, "market_cap") > 1e11


def test_quote_batch():
    text = call("get_quote", symbol=["AAPL", "MSFT"], market="us")
    assert "AAPL" in text and "MSFT" in text
    assert "successful_count: 2" in text, text[:800]


def test_historical_daily_bars():
    text = call("get_historical_data", symbol="AAPL", market="us", period="1mo")
    assert tsv_rows(text) >= 15, text[:800]


# --- technical analysis ----------------------------------------------------------

def test_technical_analysis_is_complete_and_correct():
    text = call("get_technical_analysis", symbol="AAPL", market="us")
    require(text, "current_price", "sma_50", "sma_200", "ema_200", "rsi_14",
            "macd", "macd_signal", "macd_histogram", "bb_upper", "bb_middle",
            "bb_lower", "stochastic_k", "fifty_two_week_high", "fifty_two_week_low")

    assert 0 <= num(text, "rsi_14") <= 100
    assert num(text, "bb_upper") > num(text, "bb_middle") > num(text, "bb_lower")
    assert num(text, "fifty_two_week_low") <= num(text, "current_price") <= num(text, "fifty_two_week_high")
    # The old bug: signal == MACD, histogram == 0.
    assert num(text, "macd_histogram") != 0
    assert num(text, "macd_signal") != num(text, "macd")
    assert val(text, "overall_signal") in ("strong_buy", "buy", "neutral", "sell", "strong_sell")


def test_sma200_matches_an_independent_calculation():
    import yfinance as yf

    text = call("get_technical_analysis", symbol="MSFT", market="us")
    served = num(text, "sma_200")
    closes = yf.Ticker("MSFT").history(period="2y")["Close"]
    expected = closes.rolling(200).mean().iloc[-1]
    assert served == pytest.approx(expected, rel=0.01)


def test_pivot_points():
    text = call("get_technical_analysis", symbol="AAPL", market="us", include_pivots=True)
    assert "## pivots" in text, text[:1500]


# --- fundamentals ----------------------------------------------------------------

def test_income_statement_annual():
    text = call("get_financial_statements", symbol="AAPL", market="us",
                statement_type="income", period="annual")
    # Yahoo labels the line "Total Revenue" or "Operating Revenue" depending on the filer.
    assert re.search(r"^(Total|Operating) Revenue\t", text, re.MULTILINE), text[:1500]
    assert re.search(r"^Net Income\t", text, re.MULTILINE), text[:1500]


def test_balance_sheet_quarterly():
    text = call("get_financial_statements", symbol="MSFT", market="us",
                statement_type="balance", period="quarterly")
    assert "total assets" in text.lower() or "totalassets" in text.lower(), text[:1500]


def test_valuation_ratios_include_sales_and_ev_multiples():
    text = call("get_financial_ratios", symbol="AAPL", market="us", ratio_set="valuation")
    require(text, "current_price", "pe_ratio", "pb_ratio", "ps_ratio", "ev_ebitda", "ev_sales")


def test_comprehensive_ratios_cover_every_set():
    text = call("get_financial_ratios", symbol="AAPL", market="us", ratio_set="comprehensive")
    for section in ("## valuation", "## buffett", "## core_health", "## advanced"):
        assert section in text, f"{section} missing:\n{text[:2500]}"
    require(text, "roe", "roic", "dcf_intrinsic_value", "z_score")
    # Apple scored 0.63 ("distress zone") when US market cap was divided by 1e6.
    assert num(text, "z_score") > 2.99, text[:3000]


def test_analyst_data():
    text = call("get_analyst_data", symbol="AAPL", market="us")
    assert num(text, "mean_target") > 0, text[:1500]


def test_earnings():
    text = call("get_earnings", symbol="AAPL", market="us")
    assert "eps" in text.lower(), text[:1500]


def test_corporate_actions_dividend_payer():
    text = call("get_corporate_actions", symbol="KO", market="us")
    assert "## dividends" in text, text[:1500]
    assert tsv_rows(text) >= 8, text[:1500]  # KO pays quarterly


# --- screening & comparison ------------------------------------------------------

def test_screener_preset():
    text = call("screen_securities", market="us", preset="large_cap", limit=10)
    assert tsv_rows(text) >= 5, text[:1500]


def test_screener_custom_filter():
    text = call("screen_securities", market="us", limit=10, custom_filters=[
        ["eq", ["sector", "Technology"]],
        ["gt", ["intradaymarketcap", 100_000_000_000]],
    ])
    assert tsv_rows(text) >= 3, text[:1500]


def test_sector_comparison_has_peers():
    text = call("get_sector_comparison", symbol="AAPL", market="us")
    assert val(text, "industry"), text[:1500]
    assert tsv_rows(text) >= 3, text[:1500]
    assert num(text, "sector_median_pe") > 0


@pytest.mark.parametrize("code", ["^GSPC", "^IXIC", "SPY"])
def test_index_data(code):
    text = call("get_index_data", code=code, market="us")
    require(text, "value", "change_percent", "fifty_two_week_high", "one_year_return")
    assert val(text, "name")


def test_compare_assets_us_stocks():
    text = call("compare_assets", assets=["AAPL", "MSFT"], start_date="2026-01-02",
                base_currency="USD")
    assert "AAPL" in text and "MSFT" in text


# --- macro -----------------------------------------------------------------------

def test_us_economic_calendar():
    text = call("get_economic_calendar", country="US", period="this_week")
    assert "US" in text, text[:1500]


def test_us_cpi():
    text = call("get_macro_data", data_type="inflation", region="us",
                start_date="2025-01-01")
    assert tsv_rows(text) >= 6 or "cpi" in text.lower(), text[:1500]
