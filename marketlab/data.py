"""Point-in-time data preparation for a single Indian equity instrument."""

import re

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
TRADING_DAYS = 252
MIN_FORECAST_SESSIONS = 180
MARKET_FEATURES = ["rv_1", "rv_5", "rv_22", "return_1", "return_5", "drawdown_22"]
TEXT_FEATURES = ["headlines", "scored_share", "sentiment", "mean_abs_sentiment",
                 "negative_share", "event_count", "code_mix_share"]

POSITIVE = {"gain", "gains", "rises", "surge", "upgrade", "beats", "growth", "tezi", "तेजी", "बढ़त"}
NEGATIVE = {"loss", "losses", "falls", "slump", "downgrade", "misses", "default", "mandi",
            "girawat", "गिरावट", "मंदी", "घाटा"}
EVENTS = {
    "Earnings": {"earnings", "results", "profit", "revenue", "nateeje", "नतीजे", "मुनाफा"},
    "Policy": {"rbi", "repo", "सेबी", "sebi", "दर", "policy", "tariff"},
    "Corporate action": {"buyback", "dividend", "split", "merger", "अधिग्रहण", "लाभांश"},
    "Guidance or credit": {"guidance", "outlook", "rating", "upgrade", "downgrade", "default"},
}
CODE_MIX = {"tezi", "mandi", "girawat", "aayi", "hua", "hue", "nateeje", "mein", "ke", "badha"}
TOKENS = re.compile(r"[a-z]+|[\u0900-\u097f]+", re.I)


def analyze_headline(headline):
    """Small lexicon baseline, also used to flag event and language cues."""
    tokens = set(TOKENS.findall(headline.casefold()))
    evidence = sorted(tokens & (POSITIVE | NEGATIVE))
    positive_count = len(tokens & POSITIVE)
    negative_count = len(tokens & NEGATIVE)
    score = (positive_count - negative_count) / max(len(evidence), 1)
    events = [name for name, words in EVENTS.items() if tokens & words]
    hindi = any(re.match(r"[\u0900-\u097f]", token) for token in tokens)
    latin = any(token.isascii() and token not in CODE_MIX for token in tokens)
    if latin and (hindi or tokens & CODE_MIX):
        language = "Code-mixed cues"
    elif hindi:
        language = "Devanagari cues"
    else:
        language = "Latin-script cues"
    return {"score": score, "evidence": evidence, "events": events, "language": language,
            "positive_count": positive_count, "negative_count": negative_count}


def _number(series, field):
    values = pd.to_numeric(series, errors="coerce")
    if (series.notna() & ~np.isfinite(values)).any():
        raise ValueError(f"{field} must contain finite numbers.")
    return values


def _timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("News timestamps need an explicit offset, for example +05:30 or Z.")
    return stamp.tz_convert("UTC")


def prepare(prices, news=None):
    """Map each headline to the first session cutoff strictly after its availability."""
    if not {"date", "close"}.issubset(prices.columns):
        raise ValueError("Market data needs date and close columns.")
    if not MIN_FORECAST_SESSIONS <= len(prices) <= 4000:
        raise ValueError(f"Market data needs {MIN_FORECAST_SESSIONS} to 4,000 session rows.")
    prices = prices.copy()
    date = prices["date"].astype(str)
    if not date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Use YYYY-MM-DD local NSE session dates.")
    prices["date"] = pd.to_datetime(date, format="%Y-%m-%d")
    if prices["date"].duplicated().any():
        raise ValueError("Supply one row per exchange session for one instrument.")
    prices = prices.set_index("date").sort_index()
    for col in ("close", "open", "volume", "vix"):
        if col in prices:
            prices[col] = _number(prices[col], col)
            if (prices[col].dropna() <= 0).any() and col != "volume":
                raise ValueError(f"{col} must be positive when present.")
            if col == "volume" and (prices[col].dropna() < 0).any():
                raise ValueError("volume cannot be negative.")
    if prices["close"].isna().any():
        raise ValueError("Every session needs a close price.")
    cutoffs = (prices.index + pd.Timedelta(hours=15, minutes=30)).tz_localize(IST).tz_convert("UTC")
    log_prices = np.log(prices["close"])
    returns = log_prices.diff()
    frame = prices.assign(return_1=returns, return_5=log_prices.diff(5),
                          drawdown_22=prices["close"] / prices["close"].rolling(22).max() - 1)
    for window in (1, 5, 22):
        frame[f"rv_{window}"] = returns.pow(2).rolling(window).mean() * TRADING_DAYS
    market_features = MARKET_FEATURES.copy()
    if "volume" in frame and frame["volume"].notna().any():
        frame["relative_volume"] = np.log1p(frame["volume"]) - np.log1p(frame["volume"]).rolling(22).mean()
        market_features.append("relative_volume")
    if "vix" in frame and frame["vix"].notna().any():
        frame["vix_change"] = np.log(frame["vix"]).diff()
        market_features.extend(["vix", "vix_change"])

    frame[TEXT_FEATURES] = 0.0
    if news is not None and len(news):
        if not {"published_at", "headline"}.issubset(news.columns) or len(news) > 30000:
            raise ValueError("News needs published_at and headline columns and up to 30,000 rows.")
        news = news.copy()
        news["headline"] = news["headline"].fillna("").astype(str).str.strip()
        if news["headline"].str.len().gt(600).any() or news["headline"].eq("").any():
            raise ValueError("Headlines must contain 1 to 600 characters.")
        published = pd.to_datetime(news["published_at"].map(_timestamp), utc=True)
        available = published.copy()
        for timestamp in ("available_at", "sentiment_available_at"):
            if timestamp in news:
                observed = pd.to_datetime(news[timestamp].dropna().map(_timestamp), utc=True)
                available.loc[observed.index] = available.loc[observed.index].where(
                    available.loc[observed.index] >= observed, observed
                )
        news["mapped_session"] = cutoffs.searchsorted(available, side="right")
        news["usable_at"] = available
        news["headline_key"] = news["headline"].str.casefold().str.replace(r"\s+", " ", regex=True)
        news = news.sort_values("usable_at", kind="stable").drop_duplicates(
            subset=["mapped_session", "headline_key"]
        )
        # The first session has no prior cutoff in the supplied calendar.
        news = news.loc[news["mapped_session"].between(1, len(frame) - 1)].copy()
        signals = news["headline"].map(analyze_headline)
        lex_scores = signals.map(lambda signal: signal["score"])
        if "sentiment" in news:
            external = _number(news["sentiment"], "sentiment")
            if (external.abs() > 1).any():
                raise ValueError("Sentiment scores must be in [-1, 1].")
            news["score"] = external.fillna(lex_scores)
            news["has_score"] = external.notna() | signals.map(lambda signal: bool(signal["evidence"]))
        else:
            news["score"] = lex_scores
            news["has_score"] = signals.map(lambda signal: bool(signal["evidence"]))
        news["event"] = signals.map(lambda signal: bool(signal["events"]))
        news["code_mix"] = signals.map(lambda signal: signal["language"] == "Code-mixed cues")
        news["absolute_score"] = news["score"].abs()
        news["negative"] = news["score"].lt(0)
        aggregates = news.groupby("mapped_session").agg(
            headlines=("score", "size"), scored_share=("has_score", "mean"),
            sentiment=("score", "mean"), mean_abs_sentiment=("absolute_score", "mean"),
            negative_share=("negative", "mean"), event_count=("event", "sum"), code_mix_share=("code_mix", "mean")
        )
        frame.loc[frame.index[aggregates.index], TEXT_FEATURES] = aggregates.astype(float).to_numpy()
    return frame, market_features


def synthetic_data():
    """Reproducible, invented sessions and headlines with an injected text signal."""
    rng = np.random.default_rng(9047)
    dates = pd.bdate_range("2021-01-04", periods=1070)
    risk = np.zeros(len(dates))
    close = np.empty(len(dates))
    opening = np.empty(len(dates))
    volume = np.empty(len(dates))
    price, latent = 14000.0, 0.0
    for i in range(len(dates)):
        sigma = 0.007 * np.exp(0.35 * latent + 0.65 * risk[i - 1]) if i else 0.007
        opening[i] = price * np.exp(rng.normal(0, 0.42 * sigma))
        price = opening[i] * np.exp(rng.normal(0.00022, 0.91 * sigma))
        close[i] = price
        volume[i] = int(rng.lognormal(17 + 0.2 * latent, 0.28))
        latent = 0.9 * latent + rng.normal(0, 0.35)
        risk[i] = rng.choice([0.0, 0.6, 1.45], p=[0.6, 0.29, 0.11])
    prices = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": opening, "close": close,
                           "volume": volume, "vix": 15 + rng.uniform(0, 4, len(dates)) + 2 * risk})
    templates = {
        0.0: ["Index constituents trade in a narrow range", "बाजार स्थिर, निवेशकों की नजर नतीजे पर"],
        0.6: ["Earnings results show revenue growth", "Large-cap shares mein tezi after earnings"],
        1.45: ["Rating downgrade and guidance misses hit shares", "Policy fallout ke baad भारी गिरावट"],
    }
    news = pd.DataFrame([
        {"published_at": f"{date:%Y-%m-%d}T14:{i % 60:02d}:00+05:30",
         "headline": templates[level][i % 2]}
        for i, (date, level) in enumerate(zip(dates, risk)) if level or i % 3 == 0
    ])
    return prices, news
