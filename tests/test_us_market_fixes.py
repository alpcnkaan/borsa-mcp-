"""US-market regressions: tools that answered US requests with empty or wrong data.

Every test drives the real router -> client -> provider chain and fakes only the
yfinance objects at the network edge, because each of these bugs lived in the
seam between two layers that disagreed about a key name.
"""
import asyncio

import numpy as np
import pandas as pd
import pytest
import yfinance

from models.unified_base import MarketType, RatioSetType
from providers.market_router import MarketRouter


# --- fakes -----------------------------------------------------------------------

_BARS_PER_PERIOD = {"5d": 5, "1mo": 21, "3mo": 63, "6mo": 126, "1y": 252, "2y": 504, "5y": 1260}


def _ohlcv(n: int, seed: int = 7) -> pd.DataFrame:
    """A deterministic, non-monotonic daily price series of n bars."""
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0.1, 1.5, n))
    idx = pd.bdate_range(end="2026-12-18", periods=n)
    return pd.DataFrame({
        "Open": close - 0.3,
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, n),
    }, index=idx)


class FakeTicker:
    """Stands in for yfinance.Ticker; `infos` maps symbol -> .info dict."""

    infos: dict = {}

    def __init__(self, symbol, *args, **kwargs):
        self.ticker = symbol
        self.info = self.infos.get(symbol, {})
        self.recommendations = None

    def history(self, period="1mo", **kwargs):
        return _ohlcv(_BARS_PER_PERIOD[period])


class FakeIndustry:
    def __init__(self, key, *args, **kwargs):
        self.key = key
        self.top_companies = pd.DataFrame(
            [
                ("AAPL", "Apple Inc.", "Hold", 0.40),
                ("SONY", "Sony Group", "Buy", 0.20),
                ("XIACY", "Xiaomi", "Buy", 0.15),
                ("LPL", "LG Display", None, 0.05),
            ],
            columns=["symbol", "name", "rating", "market weight"],
        ).set_index("symbol")


@pytest.fixture
def fake_yahoo(monkeypatch):
    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    monkeypatch.setattr(yfinance, "Industry", FakeIndustry)
    FakeTicker.infos = {}
    return FakeTicker


def _run(coro):
    return asyncio.run(coro)


# --- technical analysis ----------------------------------------------------------

def test_us_technicals_have_long_moving_averages(fake_yahoo):
    """SMA-200 needs 200 bars; the provider fetched 6 months (~126) so it was always null."""
    res = _run(MarketRouter().get_technical_analysis("AAPL", MarketType.US))
    ma = res["moving_averages"]
    for key in ("sma_5", "sma_10", "sma_20", "sma_50", "sma_200",
                "ema_5", "ema_10", "ema_20", "ema_50", "ema_200"):
        assert ma[key] is not None, f"{key} missing"


def test_us_macd_signal_is_a_real_signal_line(fake_yahoo):
    """The signal was the EWM of a one-element series, i.e. MACD itself: histogram always 0."""
    res = _run(MarketRouter().get_technical_analysis("AAPL", MarketType.US))
    ind = res["indicators"]

    close = _ohlcv(504)["Close"]
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd_line.ewm(span=9, adjust=False).mean()

    assert ind["macd"] == pytest.approx(macd_line.iloc[-1])
    assert ind["macd_signal"] == pytest.approx(signal.iloc[-1])
    assert ind["macd_histogram"] == pytest.approx(macd_line.iloc[-1] - signal.iloc[-1])
    assert ind["macd_histogram"] != 0


def test_us_bollinger_and_stochastic_reach_the_response(fake_yahoo):
    """Three layers spelled the bands three ways; the router's spelling matched none."""
    res = _run(MarketRouter().get_technical_analysis("AAPL", MarketType.US))
    ind = res["indicators"]
    assert ind["bb_upper"] > ind["bb_middle"] > ind["bb_lower"]
    assert 0 <= ind["stochastic_k"] <= 100
    assert 0 <= ind["stochastic_d"] <= 100


def test_us_technicals_report_signals_and_52w_range(fake_yahoo):
    res = _run(MarketRouter().get_technical_analysis("AAPL", MarketType.US))
    sig = res["signals"]
    assert sig["trend"] in ("bullish", "bearish", "neutral")
    assert sig["long_term_trend"] in ("bullish", "bearish", "neutral")
    assert sig["overall_signal"] in ("strong_buy", "buy", "neutral", "sell", "strong_sell")

    close = _ohlcv(504)
    assert res["price"]["fifty_two_week_high"] == pytest.approx(close["High"].tail(252).max())
    assert res["price"]["fifty_two_week_low"] == pytest.approx(close["Low"].tail(252).min())


# --- index data ------------------------------------------------------------------

@pytest.mark.parametrize("code", ["^GSPC", "SPY"])
def test_us_index_data_is_not_empty(fake_yahoo, code):
    """The router read result['index'] from a provider that returns flat keys."""
    fake_yahoo.infos = {code: {
        "regularMarketPrice": 6000.0, "previousClose": 5940.0,
        "shortName": "SPDR S&P 500 ETF" if code == "SPY" else "S&P 500",
    }}
    res = _run(MarketRouter().get_index_data(code, MarketType.US, False))
    idx = res["index"]
    assert idx["code"] == code
    assert idx["value"] == 6000.0
    assert idx["change"] == pytest.approx(60.0)
    assert idx["change_percent"] == pytest.approx(60.0 / 5940.0 * 100)
    assert idx["name"]
    assert idx["ytd_return"] is not None
    assert idx["one_year_return"] is not None


def test_unknown_us_index_uses_yahoo_name(fake_yahoo):
    fake_yahoo.infos = {"SPY": {"regularMarketPrice": 600.0, "previousClose": 600.0,
                                "shortName": "SPDR S&P 500 ETF"}}
    res = _run(MarketRouter().get_index_data("SPY", MarketType.US, False))
    assert res["index"]["name"] == "SPDR S&P 500 ETF"


# --- sector comparison -----------------------------------------------------------

def test_us_sector_comparison_returns_industry_peers(fake_yahoo):
    """The router passed only the target and read keys the provider never wrote."""
    fake_yahoo.infos = {
        "AAPL": {"shortName": "Apple", "sector": "Technology",
                 "industry": "Consumer Electronics", "industryKey": "consumer-electronics",
                 "trailingPE": 35.0, "priceToBook": 50.0, "marketCap": 3.5e12},
        "SONY": {"shortName": "Sony", "trailingPE": 18.0, "priceToBook": 2.5, "marketCap": 1.4e11},
        "XIACY": {"shortName": "Xiaomi", "trailingPE": 25.0, "priceToBook": 4.0, "marketCap": 1.2e11},
        "LPL": {"shortName": "LG Display", "trailingPE": -3.0, "priceToBook": 0.5, "marketCap": 4e9},
    }
    res = _run(MarketRouter().get_sector_comparison("AAPL", MarketType.US))

    assert res["sector"] == "Technology"
    assert res["industry"] == "Consumer Electronics"
    symbols = [p["symbol"] for p in res["peers"]]
    assert set(symbols) == {"AAPL", "SONY", "XIACY", "LPL"}
    assert [p for p in res["peers"] if p["is_target"]][0]["symbol"] == "AAPL"
    # Median over positive P/Es only (35, 18, 25) -> 25; P/B over all positive -> (0.5,2.5,4,50) -> 3.25
    assert res["sector_median_pe"] == 25.0
    assert res["sector_median_pb"] == 3.25


def test_us_sector_comparison_without_industry_key_still_answers(fake_yahoo):
    fake_yahoo.infos = {"XYZ": {"shortName": "XYZ Corp", "sector": "Industrials",
                                "industry": "Conglomerates", "trailingPE": 12.0}}
    res = _run(MarketRouter().get_sector_comparison("XYZ", MarketType.US))
    assert res["sector"] == "Industrials"
    assert [p["symbol"] for p in res["peers"]] == ["XYZ"]
    assert any("peer" in w.lower() for w in res["warnings"])


# --- financial ratios ------------------------------------------------------------

def _ratio_router(monkeypatch):
    router = MarketRouter()
    calls = {}

    async def fake_buffett(ticker, market="BIST"):
        calls["buffett"] = (ticker, market)
        return {"owner_earnings": {"owner_earnings": 1.0e11}, "oe_yield": {"oe_yield": 0.03},
                "dcf_fisher": {"intrinsic_per_share": 150.0},
                "safety_margin": {"safety_margin": -0.2}, "buffett_score": "AVOID"}

    async def fake_health(ticker, market="BIST"):
        calls["core_health"] = (ticker, market)
        return {"roe": {"roe_percent": 150.0}, "roic": {"roic_percent": 55.0},
                "debt_ratios": {"debt_to_equity": 1.5}, "overall_health_score": "STRONG"}

    async def fake_advanced(ticker, market="BIST"):
        calls["advanced"] = (ticker, market)
        return {"altman_z_score": 7.5}

    fp = router._client.financial_ratios_provider
    monkeypatch.setattr(router._client.buffett_provider, "calculate_buffett_value_analysis", fake_buffett)
    monkeypatch.setattr(fp, "calculate_core_financial_health", fake_health)
    monkeypatch.setattr(fp, "calculate_advanced_metrics", fake_advanced)
    return router, calls


def test_us_ratio_sets_are_computed_with_us_market(monkeypatch, fake_yahoo):
    """buffett/core_health/advanced were BIST-only; US silently got P/E and P/B."""
    fake_yahoo.infos = {"AAPL": {"currentPrice": 200.0, "trailingPE": 30.0}}
    router, calls = _ratio_router(monkeypatch)
    res = _run(router.get_financial_ratios("AAPL", MarketType.US, RatioSetType.COMPREHENSIVE))

    assert calls == {"buffett": ("AAPL", "US"), "core_health": ("AAPL", "US"),
                     "advanced": ("AAPL", "US")}
    assert res["buffett"]["dcf_intrinsic_value"] == 150.0
    assert res["core_health"]["roe"] == pytest.approx(1.5)
    assert res["advanced"]["altman_z_score"] == 7.5


def test_us_valuation_ratios_include_sales_and_ev_multiples(monkeypatch, fake_yahoo):
    fake_yahoo.infos = {"AAPL": {
        "currentPrice": 200.0, "trailingPE": 30.0, "forwardPE": 27.0, "pegRatio": 2.1,
        "priceToBook": 45.0, "priceToSalesTrailing12Months": 8.0,
        "enterpriseToEbitda": 24.0, "enterpriseToRevenue": 8.2,
    }}
    router, _ = _ratio_router(monkeypatch)
    res = _run(router.get_financial_ratios("AAPL", MarketType.US, RatioSetType.VALUATION))
    assert res["current_price"] == 200.0
    assert res["valuation"] == {
        "pe_ratio": 30.0, "forward_pe": 27.0, "peg_ratio": 2.1, "pb_ratio": 45.0,
        "ps_ratio": 8.0, "ev_ebitda": 24.0, "ev_sales": 8.2,
    }


def test_index_tool_accepts_caret_index_symbols(fake_yahoo):
    """Yahoo names US indices ^GSPC, ^DJI, ^IXIC; the tool's input pattern rejected '^'."""
    from fastmcp import Client
    import unified_mcp_server as srv

    fake_yahoo.infos = {"^GSPC": {"regularMarketPrice": 6000.0, "previousClose": 5940.0}}

    async def call():
        async with Client(srv.app) as c:
            return await c.call_tool("get_index_data", {"code": "^GSPC", "market": "us"})

    text = _run(call()).content[0].text
    assert "S&P 500" in text and "6000" in text


# --- screener --------------------------------------------------------------------

def test_us_custom_screen_defaults_to_equity(monkeypatch):
    """The tool's security_type defaults to None; the provider rejected None, so every
    custom-filter screen without an explicit security_type failed."""
    import yfscreen

    seen = {}

    def fake_payload(security_type, query):
        seen["security_type"] = security_type
        return {}

    monkeypatch.setattr(yfscreen, "create_query", lambda filters: filters)
    monkeypatch.setattr(yfscreen, "create_payload", fake_payload)
    monkeypatch.setattr(yfscreen, "get_data", lambda payload: pd.DataFrame(
        [{"symbol": "MSFT", "longName": "Microsoft", "intradayMarketCap.raw": 3.4e12}]))

    res = _run(MarketRouter().screen_securities(
        MarketType.US, None, None, [["eq", ["sector", "Technology"]]], 10))
    assert seen["security_type"] == "equity"
    assert [s["symbol"] for s in res["stocks"]] == ["MSFT"]


def test_us_screen_failure_is_an_error_not_an_empty_list(monkeypatch):
    """A failed screen came back as zero results under successful_count: 1."""
    import yfscreen

    def boom(payload):
        raise RuntimeError("Yahoo screener unavailable")

    monkeypatch.setattr(yfscreen, "create_query", lambda filters: filters)
    monkeypatch.setattr(yfscreen, "create_payload", lambda st, q: {})
    monkeypatch.setattr(yfscreen, "get_data", boom)

    with pytest.raises(Exception, match="Yahoo screener unavailable"):
        _run(MarketRouter().screen_securities(MarketType.US, "large_cap", None, None, 10))


def test_yahoo_screener_rejection_gets_a_readable_error(monkeypatch):
    """yfscreen indexes result["finance"]["result"][0] without a check, so Yahoo's
    401 'Invalid Crumb' surfaced as "'NoneType' object is not subscriptable"."""
    import yfscreen

    def rejected(payload):
        result = {"finance": {"result": None, "error": {"code": "Unauthorized"}}}
        return result["finance"]["result"][0]["quotes"]

    monkeypatch.setattr(yfscreen, "create_query", lambda filters: filters)
    monkeypatch.setattr(yfscreen, "create_payload", lambda st, q: {})
    monkeypatch.setattr(yfscreen, "get_data", rejected)

    with pytest.raises(Exception, match="Yahoo screener returned no result"):
        _run(MarketRouter().screen_securities(MarketType.US, "large_cap", None, None, 10))


# --- Altman Z-Score --------------------------------------------------------------

def test_us_altman_z_uses_dollars_and_trailing_twelve_months():
    """US statements are in dollars, but market cap was divided by 1e6 'to millions'
    (MC/TL ~ 0), and EBIT and sales were one quarter. Apple scored 0.63, 'Distress
    Zone - high bankruptcy risk'. Figures below are Apple's, as Yahoo served them."""
    from types import SimpleNamespace
    from providers.financial_ratios_provider import FinancialRatiosProvider

    quarters = ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31"]

    def row(name, *values):
        return {"Kalem": name, **dict(zip(quarters, values))}

    class Data:
        async def get_us_balance_sheet(self, ticker, period_type):
            return {"tablo": [
                row("Total Assets", 404.548e9, 330e9, 340e9, 360e9),
                row("Working Capital", 3.942e9, 1e9, 1e9, 1e9),
                row("Retained Earnings", 13.7e9, 5e9, 5e9, 5e9),
                row("Total Liabilities Net Minority Interest", 292.455e9, 260e9, 270e9, 280e9),
            ]}

        async def get_us_income_statement(self, ticker, period_type):
            return {"tablo": [
                row("EBIT", 35.631e9, 32e9, 30e9, 45e9),
                row("Total Revenue", 114.477e9, 94e9, 95e9, 124e9),
            ]}

        async def get_us_quick_info(self, ticker):
            return {"bilgiler": SimpleNamespace(market_cap=4.98e12, shares_outstanding=None,
                                                last_price=None, previous_close=None,
                                                open_price=None)}

    res = _run(FinancialRatiosProvider(Data()).calculate_altman_z_score("AAPL", market="US"))
    ta, tl = 404.548e9, 292.455e9
    ebit_ttm = 35.631e9 + 32e9 + 30e9 + 45e9
    sales_ttm = 114.477e9 + 94e9 + 95e9 + 124e9
    expected = (1.2 * 3.942e9 / ta + 1.4 * 13.7e9 / ta + 3.3 * ebit_ttm / ta
                + 0.6 * 4.98e12 / tl + 1.0 * sales_ttm / ta)

    assert res["mc_to_tl"] == pytest.approx(4.98e12 / tl, rel=1e-3)
    assert res["z_score"] == pytest.approx(expected, abs=0.01)
    assert res["z_score"] > 2.99  # Safe zone, not "distress"
