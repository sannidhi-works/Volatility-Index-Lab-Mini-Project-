from io import BytesIO
from pathlib import Path
import json
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from marketlab.data import MIN_FORECAST_SESSIONS, analyze_headline, prepare, synthetic_data
from marketlab.forecast import FUSED, GARCH, HAR, PRICE, TEXT, dm_test, evaluate, volatility_backtest
from marketlab.nse import (MAX_REPORT_BATCH_BYTES, MAX_REPORT_BATCH_MB, MAX_REPORT_MB,
                           NSE_INDEX_HISTORY, NSE_REPORTS, normalize_index_reports)
from marketlab.nse_view import render_nse_reports
from marketlab.options import black_scholes, implied_volatility, monte_carlo
from marketlab.news_impact import forecast_news_impact, load_archive

st.set_page_config(page_title="NIFTY Volatility Terminal", layout="wide")

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #080d13; color: #d8e1e8; }
[data-testid="stHeader"] { background: rgba(8,13,19,.94); }
[data-testid="stSidebar"] { background: #0d151e; border-right: 1px solid #263442; }
[data-testid="stMetric"] { background: #101b25; border: 1px solid #263746; padding: 14px 16px; border-radius: 4px; }
[data-testid="stMetricLabel"] { color: #8fa6b8; }
[data-testid="stMetricValue"] { color: #f1f5f8; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #263746; }
.stTabs [data-baseweb="tab"] { color: #91a7b8; background: #101923; border-radius: 3px 3px 0 0; }
.stTabs [aria-selected="true"] { color: #ffb84d !important; border-bottom: 2px solid #ffb84d; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #263746; }
.stButton button, .stDownloadButton button, .stLinkButton a { border-radius: 3px; }
hr { border-color: #263746; }
h1, h2, h3 { letter-spacing: .01em; }
.terminal-kicker { color: #ffb84d; font: 600 11px ui-monospace, monospace; letter-spacing: .14em; text-transform: uppercase; }
.news-meta { color: #8fa6b8; font: 11px ui-monospace, monospace; text-transform: uppercase; letter-spacing: .08em; }
.st-key-price_scroll, .st-key-rsi_scroll, .st-key-volatility_scroll { width: 100%; max-width: 100%; overflow-x: auto !important; overflow-y: hidden; border: 1px solid #263746; padding: 6px; background: #0b121a; }
.st-key-price_scroll [data-testid="stVegaLiteChart"], .st-key-rsi_scroll [data-testid="stVegaLiteChart"], .st-key-volatility_scroll [data-testid="stVegaLiteChart"] { min-width: 1500px !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(max_entries=3, show_spinner="Preparing sessions and fitting forecasts…")
def compute(prices, news_bytes, horizon, refit_interval):
    if prices is None:
        prices, news = synthetic_data()
    else:
        news = pd.read_csv(BytesIO(news_bytes), nrows=30001) if news_bytes else None
    market, columns = prepare(prices, news)
    if news is None or news.empty:
        signal_source = "No historical headline archive — market-data-only mode"
    elif "sentiment" in news and news["sentiment"].notna().any():
        signal_source = "Historical headlines with sentiment scores and lexicon fallback"
    else:
        signal_source = "Historical English, Hindi and Hinglish headline keyword baseline"
    # Evaluate every eligible walk-forward origin, not just the final 30% of history.
    return market, evaluate(market, columns, horizon, refit_interval, holdout_fraction=1.0), signal_source


def source_archive():
    root = Path(__file__).resolve().parent
    files = [root / name for name in ("app.py", "README.md", "render.yaml", "requirements.txt",
                                     "requirements-nlp.txt", ".python-version", ".gitignore",
                                     ".streamlit/config.toml", ".github/workflows/pages.yml",
                                     "browser/index.html")]
    files.extend(sorted((root / "marketlab").glob("*.py")))
    files.extend(sorted((root / "scripts").glob("*.py")))
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            if path.is_file():
                archive.write(path, "market-volatility/" + path.relative_to(root).as_posix())
    return buffer.getvalue()


def read_upload(upload):
    if upload is None:
        return None
    if upload.size > 8 * 1024 * 1024:
        raise ValueError("Upload files of up to 8 MB each.")
    return upload.getvalue()


@st.cache_data(max_entries=2, show_spinner="Normalizing NSE index reports…")
def load_index_reports(reports):
    return normalize_index_reports(reports)


def render_forecast(market, evaluation, signal_source, horizon):
    predictions, latest = evaluation.predictions, evaluation.latest
    last_date = market.index[-1]
    close = market["close"].astype(float)
    spot = float(close.iloc[-1])
    has_historical_news = not signal_source.startswith("No historical headline")
    forecast_model = FUSED if has_historical_news else PRICE
    forecast_label = "Combined market + headline model" if has_historical_news else "Market-data model"
    annualized_vol = float(np.sqrt(latest[forecast_model]))
    probability_up = float(latest[f"{forecast_model} up"])
    expected_move_pct = annualized_vol * np.sqrt(horizon / 252)
    expected_move_points = spot * expected_move_pct

    st.subheader(f"{horizon}-session market outlook")
    st.caption(
        f"Based on data through {last_date:%d %b %Y} · {len(market):,} imported NSE sessions · "
        f"{forecast_label}. This is the last date in your uploaded file, not necessarily today's live market price."
    )
    if not has_historical_news:
        st.info(
            "This run uses NIFTY price history only. Live headlines in the Market News tab are not backfilled "
            "into historical dates, so the dashboard does not claim that news influenced this forecast."
        )

    # Simple price-action indicators for a beginner-friendly market read.
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    change = close.diff()
    avg_gain = change.clip(lower=0).rolling(14).mean()
    avg_loss = (-change.clip(upper=0)).rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi14 = 100 - (100 / (1 + rs))
    rsi14 = rsi14.where(avg_loss.ne(0), 100.0)
    rsi14 = rsi14.where(~(avg_gain.eq(0) & avg_loss.eq(0)), 50.0)
    rsi_now = float(rsi14.iloc[-1])
    sma20_now = float(sma20.iloc[-1])
    sma50_now = float(sma50.iloc[-1])
    one_day_pct = float(close.pct_change().iloc[-1] * 100)
    five_day_pct = float(close.pct_change(5).iloc[-1] * 100)
    twenty_day_pct = float(close.pct_change(20).iloc[-1] * 100)

    if spot > sma20_now and sma20_now > sma50_now:
        trend_label = "Positive trend"
        trend_explanation = "NIFTY is above both its 20-session and 50-session averages. That suggests the recent and medium-term trend is positive, although short-term falls can still happen."
    elif spot < sma20_now and sma20_now < sma50_now:
        trend_label = "Weak trend"
        trend_explanation = "NIFTY is below both its 20-session and 50-session averages. That suggests the recent and medium-term trend is weak, although rebounds can still happen."
    else:
        trend_label = "Mixed trend"
        trend_explanation = "The price and moving averages do not all point in the same direction. Treat the trend as mixed rather than forcing a bullish or bearish conclusion."

    if rsi_now >= 70:
        momentum_label = "Strong / potentially stretched"
        momentum_explanation = "RSI is above 70. The market has had strong recent upward momentum and may be stretched; this is not, by itself, a sell signal."
    elif rsi_now <= 30:
        momentum_label = "Weak / potentially stretched"
        momentum_explanation = "RSI is below 30. The market has had strong recent downward momentum and may be stretched; this is not, by itself, a buy signal."
    else:
        momentum_label = "Neutral momentum"
        momentum_explanation = "RSI is between 30 and 70, so it is not at either commonly watched extreme."

    st.markdown("### NIFTY at a glance")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Latest close", f"{spot:,.2f} pts", help=f"Last close available in the uploaded file: {last_date:%d %b %Y}.")
    c2.metric("Previous session", f"{one_day_pct:+.2f}%", help="Percentage change from the previous trading session.")
    c3.metric("Last 5 sessions", f"{five_day_pct:+.2f}%", help="Percentage change over approximately one trading week.")
    c4.metric("Last 20 sessions", f"{twenty_day_pct:+.2f}%", help="Percentage change over approximately one trading month.")
    c5.metric("RSI (14)", f"{rsi_now:.1f}", help="Momentum indicator from 0 to 100. Common reference levels are 30 and 70; it is not a standalone trading signal.")

    st.markdown("### Price chart — actual NIFTY history")
    st.caption("Blue line = NIFTY close. The moving averages smooth out daily noise: 20 sessions is about one month; 50 sessions is about one quarter.")
    price_chart = pd.DataFrame({
        "NIFTY closing level": close,
        "20-session average": sma20,
        "50-session average": sma50,
    }, index=market.index)
    with st.container(key="price_scroll"):
        st.line_chart(price_chart, y_label="NIFTY index level", x_label="Trading date",
                      width=max(1500, min(3200, len(price_chart) * 9)), height=390)
    st.caption(f"Price history: {market.index[0]:%d %b %Y} → {last_date:%d %b %Y}. Use the horizontal scrollbar below the graph to move across the full period.")

    # RSI time series.
    st.markdown("### Momentum chart — RSI")
    rsi_chart = pd.DataFrame({"RSI (14 sessions)": rsi14, "Neutral reference (50)": 50.0,
                              "Upper reference (70)": 70.0, "Lower reference (30)": 30.0},
                             index=market.index)
    with st.container(key="rsi_scroll"):
        st.line_chart(rsi_chart, y_label="RSI (0–100)", x_label="Trading date",
                      width=max(1500, min(3200, len(rsi_chart) * 9)), height=250)
    st.caption("RSI is a momentum gauge, not a prediction. Above 70 is commonly called overbought; below 30 is commonly called oversold. Neither level guarantees a reversal.")

    recent = market.tail(20)
    recent_high = float(recent["high"].max()) if "high" in recent and recent["high"].notna().any() else float(recent["close"].max())
    recent_low = float(recent["low"].min()) if "low" in recent and recent["low"].notna().any() else float(recent["close"].min())
    st.markdown("### What the indicators are saying")
    st.markdown(f"**Trend: {trend_label}.** {trend_explanation}")
    st.markdown(f"**Momentum: {momentum_label}.** {momentum_explanation}")
    st.markdown(
        f"**Recent trading range:** during the last 20 sessions, the recorded high was {recent_high:,.2f} pts "
        f"and the low was {recent_low:,.2f} pts. These are recent extremes, not guaranteed support or resistance levels."
    )

    # Model direction classifier: distinguish probability from a guaranteed call.
    if probability_up >= 0.55:
        direction_read = "Slight upward statistical tilt"
        direction_detail = "The model assigns a probability above 55% to a higher close over the selected horizon. This is only a modest statistical edge, not a strong signal."
    elif probability_up <= 0.45:
        direction_read = "Slight downward statistical tilt"
        direction_detail = "The model assigns a probability below 45% to a higher close over the selected horizon. This is only a modest statistical edge, not a strong signal."
    else:
        direction_read = "No clear directional edge"
        direction_detail = "The model's up/down probability is close to an even chance. It is more useful here as a volatility estimate than as a directional call."

    st.markdown(f"### {horizon}-session forecast — what could happen next")
    up_col, vol_col, move_col = st.columns(3)
    up_col.metric(f"Model chance of a higher close ({horizon} sessions)", f"{probability_up:.1%}")
    vol_col.metric("Forecast annualized volatility", f"{annualized_vol:.1%}")
    move_col.metric(f"Approx. 1σ move scale ({horizon} sessions)", f"±{expected_move_pct:.2%} / ±{expected_move_points:,.0f} pts")
    st.markdown(f"**Directional read: {direction_read}.** {direction_detail}")
    st.caption("The probability is produced by a historical classifier; it is not a guaranteed chance of profit. The volatility forecast estimates the size of possible moves, not their direction.")

    steps = np.arange(1, horizon + 1)
    daily_sigma = annualized_vol / np.sqrt(252)
    one_sigma = spot * daily_sigma * np.sqrt(steps)
    two_sigma = 2 * one_sigma
    labels = [f"Session +{n}" for n in steps]
    forward = pd.DataFrame({
        "Reference close (not a target)": np.repeat(spot, horizon),
        "Upper approx. 68% range": spot + one_sigma,
        "Lower approx. 68% range": spot - one_sigma,
        "Upper approx. 95% range": spot + two_sigma,
        "Lower approx. 95% range": spot - two_sigma,
    }, index=labels)
    st.markdown("#### Forecast risk-range graph")
    st.caption("The middle line is the latest close. The outer lines show illustrative possible movement bands. This is a risk range, not a predicted path that NIFTY is expected to follow.")
    st.line_chart(forward, y_label="Illustrative NIFTY level (index points)", x_label="Future trading session",
                  height=360)
    range_table = pd.DataFrame({
        "Trading session": labels,
        "Lower 68% range": spot - one_sigma,
        "Upper 68% range": spot + one_sigma,
        "Lower 95% range": spot - two_sigma,
        "Upper 95% range": spot + two_sigma,
    })
    st.dataframe(range_table.style.format({
        "Lower 68% range": "{:,.0f} pts", "Upper 68% range": "{:,.0f} pts",
        "Lower 95% range": "{:,.0f} pts", "Upper 95% range": "{:,.0f} pts",
    }), hide_index=True, width="stretch")
    st.caption(
        "The ranges assume volatility stays broadly similar and the expected return is zero. "
        "Actual market moves can fall outside them; they should not be used as stop-loss or target prices."
    )

    st.markdown("### Historical forecast quality")
    st.caption("This section checks how well each method estimated volatility in the past. It is a model test, not the forward forecast.")
    if has_historical_news:
        visible_models = [HAR, GARCH, PRICE, TEXT, FUSED]
        visible_direction = ["Historical up rate", f"{PRICE} up", f"{TEXT} up", f"{FUSED} up"]
    else:
        visible_models = [HAR, GARCH, PRICE]
        visible_direction = ["Historical up rate", f"{PRICE} up"]
    friendly = {
        HAR: "Recent-pattern model",
        GARCH: "Volatility-clustering model",
        PRICE: "Market-data machine learning",
        TEXT: "Headline-signal machine learning",
        FUSED: "Combined market + headline model",
    }
    hist_variance = market["return_1"].pow(2).rolling(horizon).mean().shift(-horizon) * 252
    hist = pd.DataFrame({"Later observed volatility": np.sqrt(hist_variance.clip(lower=0)) * 100},
                        index=market.index)
    for model in visible_models:
        hist[f"Forecast · {friendly[model]}"] = np.sqrt(predictions[model].reindex(hist.index).clip(lower=0)) * 100
    st.markdown("#### Actual future volatility vs what models estimated")
    st.caption("The observed line becomes known only later. Forecast lines begin after the initial training warm-up.")
    with st.container(key="volatility_scroll"):
        st.line_chart(hist, y_label="Annualized volatility (%)", x_label="Trading date",
                      width=max(1500, min(3200, len(hist) * 9)), height=360)
    metrics = evaluation.metrics.loc[visible_models].rename(index=friendly).sort_values("QLIKE")
    metric_col, direction_col = st.columns(2)
    metric_col.markdown("#### Volatility forecast errors")
    metric_col.caption("Lower values are better. RMSE and MAE are average errors in annualized volatility percentage points; QLIKE evaluates variance forecasts.")
    metric_col.dataframe(metrics.round(4), width="stretch")
    direction = evaluation.direction.loc[visible_direction].rename(index={
        "Historical up rate": "Always use historical up frequency",
        f"{PRICE} up": "Market-data model",
        f"{TEXT} up": "Headline-signal model",
        f"{FUSED} up": "Combined model",
    })
    direction_col.markdown("#### Historical direction test")
    direction_col.caption("Accuracy is the share of correct up/down classifications. Lower Brier score is better.")
    direction_col.dataframe(direction.round(4), width="stretch")
    best_model = evaluation.metrics.loc[visible_models, "QLIKE"].idxmin()
    st.success(f"Best historical volatility estimate by QLIKE: **{friendly[best_model]}**. This does not mean it will be best in future sessions.")

    with st.expander("Model names explained without the jargon"):
        st.markdown("""
        - **Recent-pattern model (HAR-RV):** checks whether the market has been calm or jumpy over recent days, weeks and months.
        - **Volatility-clustering model (GARCH):** learns that big price swings often come in clusters; a turbulent market can remain turbulent for a while.
        - **Market-data machine learning:** looks for patterns in historical NIFTY prices and available market indicators.
        - **Headline-signal machine learning:** uses historical headline counts and sentiment/event clues. It is shown only when a historical news file was supplied.
        - **Combined model:** combines market history with historical headline clues. It is not the same thing as displaying today's live news.
        """)

    if has_historical_news:
        with st.expander("Are the combined and market-only models meaningfully different?"):
            test = dm_test(predictions["Actual variance"], predictions[PRICE], predictions[FUSED], horizon, refit)
            if test is None:
                st.write("There are not enough usable forecast comparisons for this statistical test.")
            else:
                st.dataframe(pd.DataFrame([test]).round(5), hide_index=True, width="stretch")
    else:
        st.caption("News-model comparison is hidden because this upload contains market prices but no timestamped historical headlines. That avoids showing a meaningless text-only comparison.")

def render_headline(prices=None):
    st.subheader("News-to-Index Outlook")
    st.write(
        "A simple trading-day briefing: what the latest Indian headlines appear to signal for NIFTY, "
        "why they may matter, and what a volatility-based move range looks like over the next 1, 2 and 5 sessions."
    )
    path = Path(__file__).resolve().parent / "news.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("items", [])
        updated = payload.get("updated_at", "Not available")
    except (OSError, ValueError, TypeError):
        items, updated = [], "Feed unavailable"

    st.markdown(f'<div class="terminal-kicker">LIVE HEADLINES · UPDATED {updated}</div>', unsafe_allow_html=True)
    if not items:
        st.error("The scheduled news collector has not supplied any headlines. Try again after its next refresh.")
        return

    # Score headlines in their original script; keep the language-specific cues visible.
    positive = {
        "gain", "gains", "rise", "rises", "rally", "surge", "record high", "upgrade", "growth",
        "beats", "profit", "eases", "cuts rates", "inflows", "buying", "तेजी", "बढ़त", "उछाल",
        "मुनाफा", "वृद्धि", "राहत", "कटौती", "खरीदारी", "मजबूत", "सकारात्मक",
        "teji", "badht", "munafa", "vriddhi", "rahat", "majboot", "positive", "bullish"
    }
    negative = {
        "fall", "falls", "crash", "decline", "selloff", "slump", "loss", "losses", "downgrade",
        "fraud", "probe", "ban", "sanction", "war", "tariff", "inflation", "hike", "outflow",
        "selling", "weak", "misses", "warning", "गिरावट", "गिरा", "टूटा", "कमजोर", "घाटा",
        "जांच", "धोखाधड़ी", "प्रतिबंध", "युद्ध", "महंगाई", "बढ़ोतरी", "बिकवाली", "नुकसान",
        "girawat", "kamzor", "ghata", "jaanch", "dhokhadhadi", "mehngai", "bikvaali",
        "negative", "bearish"
    }
    events = {
        "Corporate / constituent": ("adani", "reliance", "hdfc", "icici", "infosys", "tcs", "company", "shares", "कंपनी", "शेयर", "stock"),
        "RBI / rates / inflation": ("rbi", "repo", "rate", "inflation", "cpi", "महंगाई", "रेपो", "ब्याज", "आरबीआई"),
        "Government / regulation": ("government", "policy", "sebi", "tax", "budget", "सरकार", "नीति", "सेबी", "टैक्स"),
        "Weather / agriculture / energy": ("monsoon", "rain", "cyclone", "flood", "drought", "heatwave", "मॉनसून", "बारिश", "चक्रवात", "बाढ़", "सूखा"),
        "Global / geopolitical / crude": ("war", "tariff", "sanction", "crude", "oil", "geopolitical", "युद्ध", "टैरिफ", "कच्चा तेल"),
        "Flows / positioning": ("fii", "fpi", "dii", "foreign investor", "fund flow", "विदेशी निवेशक"),
    }
    def score_text(text):
        lowered = str(text).casefold()
        pos = sum(1 for word in positive if word in lowered)
        neg = sum(1 for word in negative if word in lowered)
        # Bound the dictionary signal; it is a rough text cue, not a trained NLP model.
        return (pos - neg) / max(pos + neg, 1), pos, neg

    scored = []
    for item in items[:48]:
        text = f"{item.get('title', '')} {item.get('summary', '')}"
        score, pos, neg = score_text(text)
        matched = [name for name, words in events.items() if any(word in text.casefold() for word in words)]
        scored.append({**item, "_score": score, "_pos": pos, "_neg": neg, "_events": matched})
    scored.sort(key=lambda x: (abs(x["_score"]), x.get("published_at", "")), reverse=True)
    relevant = scored[:20]
    total_pos = sum(x["_pos"] for x in relevant)
    total_neg = sum(x["_neg"] for x in relevant)
    balance = (total_pos - total_neg) / max(total_pos + total_neg, 1)
    if balance > 0.12:
        bias = "Mild positive headline bias"
        plain = "More positive than negative language was detected in the selected headlines."
    elif balance < -0.12:
        bias = "Mild negative headline bias"
        plain = "More negative than positive language was detected in the selected headlines."
    else:
        bias = "Mixed / unclear headline bias"
        plain = "The current headlines do not point clearly in one direction."
    st.markdown("### What the headlines are saying")
    # A full-width tone card keeps the complete explanation visible instead of
    # allowing Streamlit's metric component to ellipsize long sentiment labels.
    if balance > 0.12:
        tone_color = "46, 204, 113"
        tone_border = "rgba(46, 204, 113, .58)"
        tone_background = "rgba(46, 204, 113, .13)"
        tone_icon = "▲"
    elif balance < -0.12:
        tone_color = "255, 92, 92"
        tone_border = "rgba(255, 92, 92, .58)"
        tone_background = "rgba(255, 92, 92, .13)"
        tone_icon = "▼"
    else:
        tone_color = "255, 184, 77"
        tone_border = "rgba(255, 184, 77, .58)"
        tone_background = "rgba(255, 184, 77, .13)"
        tone_icon = "◆"
    st.markdown(
        f"""
        <div style="
            width:100%; box-sizing:border-box; padding:18px 22px;
            border:1px solid {tone_border}; border-left:5px solid rgb({tone_color});
            border-radius:7px; background:{tone_background};
            white-space:normal; overflow-wrap:anywhere;
        ">
          <div style="display:flex; flex-wrap:wrap; align-items:center; gap:10px 16px;">
            <span style="font-size:15px; font-weight:700; color:rgb({tone_color});">
              {tone_icon}&nbsp; HEADLINE TONE
            </span>
            <span style="font-size:21px; line-height:1.35; font-weight:700;
                         color:#f1f5f8; white-space:normal; overflow-wrap:anywhere;">
              {bias}
            </span>
          </div>
          <div style="margin-top:9px; font-size:15px; line-height:1.6;
                      color:#d8e1e8; white-space:normal; overflow-wrap:anywhere;">
            {plain}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    a, b = st.columns(2)
    a.metric("Positive cues detected", total_pos)
    b.metric("Negative cues detected", total_neg)
    st.caption("This is a transparent Hindi/English/Hinglish keyword screen, not a trained or validated sentiment model. Headlines may be duplicated, sarcastic, stale or already priced in.")

    # Show the balance of detected directional cues as an intuitive likelihood-style
    # indicator. These percentages are cue shares, NOT calibrated probabilities
    # that NIFTY will rise or fall.
    cue_total = total_pos + total_neg
    if cue_total:
        positive_share = 100.0 * total_pos / cue_total
        adverse_share = 100.0 * total_neg / cue_total
    else:
        positive_share = adverse_share = 0.0

    st.markdown("### Directional impact indicators")
    st.caption(
        "How the detected headline cues are split. These are sentiment shares, "
        "not statistical odds or a guaranteed prediction of the next NIFTY move."
    )
    pos_col, neg_col = st.columns(2)
    with pos_col:
        st.markdown(
            f"""
            <div style="box-sizing:border-box;padding:16px 18px;border-radius:8px;
                        border:1px solid rgba(46,204,113,.58);
                        border-left:5px solid rgb(46,204,113);
                        background:rgba(46,204,113,.13);">
              <div style="color:#46cc71;font-size:14px;font-weight:700;">
                ▲ POSITIVE IMPACT CUES
              </div>
              <div style="font-size:30px;font-weight:750;color:#f1f5f8;margin:5px 0;">
                {positive_share:.1f}%
              </div>
              <div style="color:#d8e1e8;font-size:13px;">
                {total_pos} positive cues out of {cue_total} directional cues
              </div>
              <div style="height:9px;background:rgba(255,255,255,.12);border-radius:8px;margin-top:12px;overflow:hidden;">
                <div style="height:9px;width:{positive_share:.2f}%;background:#46cc71;border-radius:8px;"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with neg_col:
        st.markdown(
            f"""
            <div style="box-sizing:border-box;padding:16px 18px;border-radius:8px;
                        border:1px solid rgba(255,92,92,.58);
                        border-left:5px solid rgb(255,92,92);
                        background:rgba(255,92,92,.13);">
              <div style="color:#ff5c5c;font-size:14px;font-weight:700;">
                ▼ ADVERSE IMPACT CUES
              </div>
              <div style="font-size:30px;font-weight:750;color:#f1f5f8;margin:5px 0;">
                {adverse_share:.1f}%
              </div>
              <div style="color:#d8e1e8;font-size:13px;">
                {total_neg} adverse cues out of {cue_total} directional cues
              </div>
              <div style="height:9px;background:rgba(255,255,255,.12);border-radius:8px;margin-top:12px;overflow:hidden;">
                <div style="height:9px;width:{adverse_share:.2f}%;background:#ff5c5c;border-radius:8px;"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if cue_total == 0:
        st.info("No positive or adverse keywords were detected. There is not enough directional headline evidence to calculate a cue split.")

    with st.expander("How should I read these indicators?", expanded=False):
        st.markdown(
            "- **Positive share:** proportion of detected directional words classified as positive.\n"
            "- **Adverse share:** proportion classified as negative or risk-related.\n"
            "- A 60% / 40% split means the headline language leans positive; it does **not** mean there is a 60% chance NIFTY will rise.\n"
            "- Headline impact depends on the event's importance, affected index constituents, market expectations, timing and whether the news is already priced in."
        )

    with st.expander("Headlines contributing to this view", expanded=True):
        for item in relevant[:12]:
            title = str(item.get("title", "Untitled"))
            source = str(item.get("source", "News"))
            stamp = str(item.get("published_at", "Time unavailable"))
            label = "Positive cue" if item["_score"] > 0 else "Negative cue" if item["_score"] < 0 else "Neutral / mixed"
            st.markdown(f"**{title}**")
            st.caption(f"{source} · {stamp} · {label}" + (f" · {', '.join(item['_events'])}" if item["_events"] else ""))
            link = str(item.get("link", ""))
            if link.startswith("https://"):
                st.link_button("Read original report", link, key=f"impact_original_{abs(hash(link))}")
            st.divider()

    st.markdown("### Why could this matter to the index?")
    event_counts = {}
    for item in relevant:
        for event in item["_events"]:
            event_counts[event] = event_counts.get(event, 0) + 1
    if event_counts:
        st.write("Detected themes: " + " · ".join(f"{name} ({count})" for name, count in sorted(event_counts.items(), key=lambda x: -x[1])))
    else:
        st.write("No clear market event category was identified. Check the original reports before drawing conclusions.")
    st.info(
        "A company headline affects NIFTY only if the named listed company is a constituent and its current index weight / "
        "sector link is material. Weather matters through agriculture, power, logistics, insurance and inflation. RBI and "
        "government policy can affect rates, banks, currency and valuations. A group name alone does not establish index exposure."
    )

    st.markdown("### Possible NIFTY move range")
    if prices is None or len(prices) < 60:
        st.warning(
            "Choose **NSE index reports** or **Upload CSV** in Research inputs to calculate point ranges from actual NIFTY history. "
            "The headline tone above remains available, but a point range without a real latest close and volatility estimate would be misleading."
        )
        return
    closes = pd.to_numeric(prices["close"], errors="coerce").dropna()
    spot = float(closes.iloc[-1])
    returns = np.log(closes).diff().dropna()
    daily_sigma = float(returns.tail(60).std(ddof=1))
    if not np.isfinite(daily_sigma) or daily_sigma <= 0:
        st.warning("There is not enough clean price history to estimate a recent daily move range.")
        return
    # Treat the text balance as a small directional tilt inside the observed volatility envelope.
    # This is explicitly a scenario aid, not a trained return forecast.
    tilt = float(np.clip(balance, -0.25, 0.25))
    st.caption(
        f"Reference close: {spot:,.2f} NIFTY points · recent 60-session daily volatility: {daily_sigma * 100:.2f}%."
    )
    cards = st.columns(3)
    for col, horizon in zip(cards, (1, 2, 5)):
        sigma = daily_sigma * np.sqrt(horizon)
        centre_return = tilt * sigma * 0.35
        lower = spot * (np.exp(centre_return - 1.0 * sigma) - 1.0)
        upper = spot * (np.exp(centre_return + 1.0 * sigma) - 1.0)
        centre = spot * (np.exp(centre_return) - 1.0)
        with col:
            col.metric(f"{horizon} trading session{'s' if horizon > 1 else ''}", f"{centre:+,.0f} pts", delta=f"{centre / spot * 100:+.2f}%")
            col.caption(f"Illustrative 1σ range: {lower:+,.0f} to {upper:+,.0f} points from the reference close.")
    st.warning(
        "Read this as a volatility-based scenario range with a small headline-tone tilt — NOT a statistically trained "
        "prediction or a probability of profit. The range comes from recent NIFTY price volatility; the headline score "
        "only nudges its centre. It does not prove that news caused or will cause the move."
    )
    st.markdown("### What should a trader check next?")
    st.write(
        "Confirm the publication time and original source; check whether the news is genuinely new; identify affected "
        "NIFTY constituents and their current weights; then compare price/volume, market breadth, India VIX, FII/DII "
        "flows and the relevant sector index. If these disagree with the headline tone, treat the signal as mixed."
    )
    first = relevant[0] if relevant else None
    if first:
        render_translation_widget(
            str(first.get("title", "")), str(first.get("summary", "")),
            source_language="hi" if str(first.get("language", "")).lower().startswith("hi") else "en",
            key="impact_translation_live"
        )


def render_translation_widget(title, summary="", source_language="en", key="translation"):
    """Render an in-page translation control; text is sent only after a language is chosen."""
    payload = json.dumps({
        "title": str(title or ""),
        "summary": str(summary or ""),
        "source": "hi" if str(source_language).lower().startswith("hi") else "en",
    }, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    html = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 10px 12px 14px; color: #d8e1e8; background: #0b121a; font: 14px system-ui, sans-serif; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; margin-bottom: 10px; }
  button { border: 1px solid #34495b; background: #13212d; color: #dce7ef; padding: 7px 12px; border-radius: 4px; cursor: pointer; font: 600 13px system-ui, sans-serif; }
  button:hover { border-color: #ffb84d; color: #ffcf83; }
  button.active { background: #3b2c17; border-color: #ffb84d; color: #ffd18a; }
  button:disabled { opacity: .5; cursor: wait; }
  #status { color: #9fb1bf; font-size: 12px; min-height: 18px; margin: 2px 0 8px; }
  #title { font-size: 16px; font-weight: 700; line-height: 1.45; margin: 0 0 8px; color: #f1f5f8; }
  #summary { margin: 0; color: #c0ccd5; line-height: 1.6; white-space: pre-wrap; }
  .foot { color: #8296a6; font-size: 11px; margin-top: 12px; }
  .hidden { display:none; }
</style>
</head>
<body>
  <div class="toolbar">
    <button type="button" data-lang="hi">हिन्दी</button>
    <button type="button" data-lang="kn">ಕನ್ನಡ</button>
    <button type="button" data-lang="ta">தமிழ்</button>
    <button type="button" data-lang="te">తెలుగు</button>
    <button type="button" id="original" class="active">View original</button>
  </div>
  <div id="status" aria-live="polite">Showing the publisher's original headline and excerpt.</div>
  <h3 id="title"></h3>
  <p id="summary"></p>
  <div class="foot">In-page translation by MyMemory. The selected headline and excerpt are sent only when you choose a language. Anonymous use is limited to 5,000 characters/day; very long text is split into safe-size segments. The publisher link remains available above.</div>

<script>
(function () {
  const item = __PAYLOAD__;
  const titleNode = document.getElementById("title");
  const summaryNode = document.getElementById("summary");
  const statusNode = document.getElementById("status");
  const originalButton = document.getElementById("original");
  const buttons = Array.from(document.querySelectorAll("[data-lang]"));
  const names = {hi:"Hindi", kn:"Kannada", ta:"Tamil", te:"Telugu"};

  function decodeEntities(value) {
    const area = document.createElement("textarea");
    area.innerHTML = value;
    return area.value;
  }
  function setText(title, summary) {
    titleNode.textContent = title || "";
    summaryNode.textContent = summary || "";
    summaryNode.classList.toggle("hidden", !summary);
  }
  function activate(target) {
    buttons.forEach(button => button.classList.toggle("active", button.dataset.lang === target));
    originalButton.classList.toggle("active", !target);
  }
  setText(item.title, item.summary);

  function utf8Length(value) {
    return new TextEncoder().encode(value).length;
  }
  function splitText(value, maxBytes=430) {
    const words = value.match(/\s+|[^\s]+/gu) || [];
    const output = [];
    let current = "";
    for (const word of words) {
      if (utf8Length(current + word) <= maxBytes) {
        current += word;
        continue;
      }
      if (current.trim()) output.push(current.trim());
      current = "";
      if (utf8Length(word) <= maxBytes) {
        current = word;
        continue;
      }
      let part = "";
      for (const character of Array.from(word)) {
        if (utf8Length(part + character) > maxBytes && part) {
          output.push(part);
          part = "";
        }
        part += character;
      }
      current = part;
    }
    if (current.trim()) output.push(current.trim());
    return output;
  }

  async function translateSegment(segment, target) {
    const params = new URLSearchParams({
      q: segment,
      langpair: item.source + "|" + target
    });
    const response = await fetch("https://api.mymemory.translated.net/get?" + params.toString(), {
      method: "GET",
      mode: "cors",
      cache: "no-store"
    });
    if (!response.ok) throw new Error("Translation service returned HTTP " + response.status + ".");
    const result = await response.json();
    if (Number(result.responseStatus) !== 200 || !result.responseData || !result.responseData.translatedText) {
      throw new Error(result.responseDetails || "The translation service could not translate this text.");
    }
    return decodeEntities(result.responseData.translatedText);
  }

  async function translateText(text, target) {
    if (!text) return "";
    const chunks = splitText(text);
    const translated = [];
    for (let index = 0; index < chunks.length; index++) {
      statusNode.textContent = "Translating " + names[target] + "… part " + (index + 1) + " of " + chunks.length;
      translated.push(await translateSegment(chunks[index], target));
    }
    return translated.join(" ");
  }

  buttons.forEach(button => {
    button.addEventListener("click", async () => {
      const target = button.dataset.lang;
      activate(target);
      if (target === item.source) {
        activate("");
        setText(item.title, item.summary);
        statusNode.textContent = "This story is already labelled in " + names[target] + "; showing the original.";
        return;
      }
      buttons.forEach(control => control.disabled = true);
      originalButton.disabled = true;
      statusNode.textContent = "Connecting to the translation service…";
      try {
        const translatedTitle = await translateText(item.title, target);
        const translatedSummary = await translateText(item.summary, target);
        setText(translatedTitle, translatedSummary);
        statusNode.textContent = "Translated into " + names[target] + ".";
      } catch (error) {
        setText(item.title, item.summary);
        activate("");
        statusNode.textContent = "Translation unavailable: " + (error && error.message ? error.message : "please try again later.") +
          " The free service has a daily usage limit; the original remains available.";
      } finally {
        buttons.forEach(control => control.disabled = false);
        originalButton.disabled = false;
      }
    });
  });

  originalButton.addEventListener("click", () => {
    setText(item.title, item.summary);
    statusNode.textContent = "Showing the publisher's original headline and excerpt.";
    activate("");
  });
})();
</script>
</body>
</html>'''.replace("__PAYLOAD__", payload)

    components.html(html, height=400, scrolling=False)

def render_news():
    st.subheader("Live market headlines")
    st.caption(
        "Select a publisher headline, read its short excerpt, and translate it here without leaving the dashboard. "
        "The complete report remains available from the publisher."
    )
    path = Path(__file__).resolve().parent / "news.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("items", [])
        updated = payload.get("updated_at", "Update time unavailable")
    except (OSError, ValueError, TypeError):
        items, updated = [], "Feed file not available in this deployment"
    st.markdown(f'<div class="terminal-kicker">FEED STATUS · {updated}</div>', unsafe_allow_html=True)
    if not items:
        st.warning("No feed items are available yet. The panel will populate after the scheduled collector runs.")
        return

    sources = sorted({item.get("source", "News feed") for item in items})
    selected_source = st.selectbox("Publisher", ["All sources"] + sources, key="news_source_filter")
    filtered = [
        item for item in items
        if selected_source == "All sources" or item.get("source") == selected_source
    ][:48]
    st.caption(f"{len(filtered)} available headlines · RSS excerpts only · Feed refresh time is shown above.")

    selected_index = st.selectbox(
        "Choose a headline",
        list(range(len(filtered))),
        format_func=lambda i: (
            f"{filtered[i].get('source', 'News')} · "
            f"{str(filtered[i].get('title', 'Untitled headline'))[:115]}"
        ),
        key="news_story_selection",
    )
    item = filtered[selected_index]
    title = str(item.get("title", "Untitled headline"))[:300]
    summary = str(item.get("summary", "")).strip()[:650]
    source = str(item.get("source", "News feed"))
    language = str(item.get("language", "English"))
    published = str(item.get("published_at", "Time not supplied"))
    link = str(item.get("link", ""))

    st.markdown(f'<div class="news-meta">{source} · {language} · {published}</div>', unsafe_allow_html=True)
    if link.startswith("https://"):
        st.link_button("Open original publisher article ↗", link)
    render_translation_widget(
        title,
        summary,
        source_language="hi" if language.lower().startswith("hi") else "en",
        key=f"news_translation_{selected_index}",
    )
    st.markdown("### What this headline may mean")
    st.write(
        "Check whether the story names a listed NIFTY constituent, changes expected earnings or policy, "
        "or affects a broad sector. A headline alone cannot establish the direction or size of an index move."
    )
    st.caption(
        "Educational context only. Check the original report and official exchange filing before interpreting the story."
    )

def render_options(spot, forecast_inputs):
    st.subheader("Index options workbench")
    st.caption(
        "Use this as an educational pricing and payoff laboratory. Index levels and strikes are in points; "
        "option premiums and P&L are in ₹ per index unit. This is not a live quote or an order-routing tool."
    )
    instrument = st.selectbox(
        "Underlying index",
        ["NIFTY 50", "BSE SENSEX"],
        help="The model works with either index. SENSEX spot and option premiums must be entered from a BSE source; the NSE NIFTY bhavcopy does not supply SENSEX contracts."
    )
    default_spot = float(spot) if instrument == "NIFTY 50" else 80000.0
    spot = st.number_input(
        f"{instrument} latest spot (index points)",
        min_value=0.01, value=default_spot, step=1.0,
        help=("For NIFTY, use the latest close from your uploaded NSE index data. "
              "For SENSEX, replace the illustrative starting value with the latest BSE close.")
    )
    if instrument == "BSE SENSEX":
        st.warning(
            "SENSEX mode is a manual scenario calculator, not a connected BSE option-chain feed. "
            "Do not treat the prefilled spot as a live market value."
        )
    tabs = st.tabs(["Option value & Greeks", "Strategy payoff lab", "How to read this"])

    with tabs[0]:
        st.markdown("#### What is one option worth under these assumptions?")
        left, middle, right = st.columns(3)
        kind = left.selectbox("Contract side", ["Call", "Put"])
        strike = left.number_input("Strike (index points)", min_value=max(spot * 0.001, 1e-12),
                                   max_value=spot * 100, value=float(spot), step=50.0)
        days = middle.number_input("Calendar days to expiry", min_value=1, max_value=730, value=30)
        rate = middle.number_input("Risk-free rate (%)", min_value=-10.0, max_value=35.0, value=6.5) / 100
        yield_rate = right.number_input("Dividend yield (%)", min_value=0.0, max_value=35.0, value=1.2) / 100
        volatility_modes = ["Manual assumption", "Market option premium (implied volatility)"]
        if forecast_inputs is not None:
            volatility_modes.insert(1, "Volatility forecast (physical-world estimate)")
        vol_source = right.selectbox(
            "Where should volatility come from?",
            volatility_modes,
            help="Implied volatility is backed out of a traded premium. A market forecast is a different, physical-world estimate; it is not automatically the market's implied volatility."
        )
        sigma = None
        if vol_source == "Manual assumption":
            sigma = right.number_input("Annualized volatility (%)", min_value=0.1, max_value=250.0, value=20.0) / 100
        elif vol_source == "Volatility forecast (physical-world estimate)":
            prices, news_upload, horizon, refit = forecast_inputs
            try:
                news_bytes = read_upload(news_upload) if prices is not None else None
                _, evaluation, _ = compute(prices, news_bytes, horizon, refit)
                sigma = float(np.sqrt(evaluation.latest[FUSED]))
                st.caption("Forecast-derived volatility is being used as a simplifying flat-volatility scenario for the selected expiry.")
            except (ValueError, TypeError, OverflowError) as error:
                st.error(str(error))
                return
        else:
            market_premium = right.number_input("Observed option premium (₹ per unit)", min_value=0.0, value=spot * 0.02)
            try:
                sigma = implied_volatility(spot, strike, days / 365, rate, yield_rate, market_premium, kind)
            except ValueError as error:
                st.warning(f"Cannot infer implied volatility from this premium: {error}")

        if sigma is not None:
            years = days / 365
            analytic = black_scholes(spot, strike, years, rate, yield_rate, sigma, kind)
            paths = st.select_slider("Monte Carlo simulation paths", [2000, 10000, 25000, 50000, 100000], value=25000)
            price, martingale = monte_carlo(spot, strike, years, rate, yield_rate, sigma, kind, paths, seed=318)
            option_col, mc_col, sigma_col = st.columns(3)
            option_col.metric("Theoretical premium · BSM", f"₹{analytic['Price']:,.2f}")
            mc_col.metric("Monte Carlo estimate", f"₹{price[0]:,.2f}")
            sigma_col.metric("Volatility assumption", f"{sigma:.2%}")
            st.caption(
                "BSM is the closed-form benchmark. Monte Carlo is a simulation cross-check under the same assumptions; "
                "a close match does not prove the assumptions match the real market."
            )
            st.write(f"Monte Carlo sampling error: ₹{price[1]:,.2f} · approximate 95% simulation interval: ₹{price[2]:,.2f}–₹{price[3]:,.2f}")
            st.markdown("#### Greeks — how the premium may react")
            greek_help = {
                "Delta": "Approximate premium change in ₹ for a 1-point move in the index, for one option unit.",
                "Gamma": "How much Delta may change after another 1-point index move.",
                "Vega / vol point": "Approximate premium change in ₹ for a 1 percentage-point change in volatility.",
                "Theta / calendar day": "Approximate daily time-decay in ₹, holding other inputs constant.",
                "Rho / rate point": "Approximate premium change in ₹ for a 1 percentage-point rate change."
            }
            greek_cols = st.columns(5)
            for col, key in zip(greek_cols, greek_help):
                col.metric(key, f"{analytic[key]:,.4f}", help=greek_help[key])
            st.info(
                f"Plain English: this {kind.lower()} has a model premium of ₹{analytic['Price']:,.2f} per unit. "
                f"Delta is {analytic['Delta']:.3f}; a 100-point index move would imply roughly "
                f"₹{analytic['Delta'] * 100:,.2f} premium change per unit only as a small-move approximation. "
                f"Theta is {analytic['Theta / calendar day']:.3f} per calendar day under unchanged inputs."
            )
            st.markdown("#### Expiry payoff for this single option")
            lot_size = st.number_input("Contract quantity (units)", min_value=1, max_value=100000, value=1,
                                       help="Set this to the current exchange lot size if you want an approximate per-contract P&L. Lot sizes can change; verify the current contract specification.")
            terminal = np.linspace(max(0.0, min(spot, strike) * 0.65), max(spot, strike) * 1.35, 180)
            intrinsic = np.maximum(terminal - strike, 0) if kind == "Call" else np.maximum(strike - terminal, 0)
            pnl_unit = intrinsic - analytic["Price"]
            payoff = pd.DataFrame({
                "Expiry index level (points)": terminal,
                "P&L per unit (₹)": pnl_unit,
                "P&L for entered quantity (₹)": pnl_unit * lot_size,
                "Break-even": np.zeros(len(terminal))
            })
            st.line_chart(payoff, x="Expiry index level (points)", y=["P&L per unit (₹)", "Break-even"])
            breakeven = strike + analytic["Price"] if kind == "Call" else strike - analytic["Price"]
            st.write(f"**Break-even at expiry:** {breakeven:,.2f} index points · **Maximum loss for buyer:** ₹{analytic['Price'] * lot_size:,.2f} (premium paid, excluding costs).")
            st.caption("The payoff chart is at expiry. Before expiry, the option can still have time value and its price also responds to volatility and time.")
            with st.expander("Model diagnostics"):
                st.latex(r"\mathbb{E}_{\mathbb{Q}}[e^{-(r-q)T} S_T] = S_0")
                st.write(f"Discounted total-return estimate {martingale[0]:,.2f} index points · spot {spot:,.2f} points")
                st.write(f"95% simulation interval {martingale[2]:,.2f} to {martingale[3]:,.2f} index points")
                st.caption("Simulation uses antithetic pairs. This diagnostic checks the simulated risk-neutral process, not trading profitability.")

    with tabs[1]:
        st.markdown("#### Build a basic multi-leg strategy")
        strategy = st.selectbox(
            "Strategy",
            ["Long call", "Long put", "Bull call spread", "Bear put spread", "Long straddle", "Long strangle"],
            help="These are defined payoff templates. Premiums are manual inputs unless you separately verify them against an exchange option chain."
        )
        lot_size = st.number_input("Lot quantity (units)", min_value=1, max_value=100000, value=1, key="strategy_lot")
        a, b, c = st.columns(3)
        if strategy in ["Long call", "Long put"]:
            k = a.number_input("Strike (points)", min_value=1.0, value=float(spot), step=50.0, key="single_k")
            premium = b.number_input("Premium paid (₹/unit)", min_value=0.0, value=200.0, key="single_p")
            terminal = np.linspace(max(0.0, min(spot, k) * 0.65), max(spot, k) * 1.35, 220)
            intrinsic = np.maximum(terminal-k, 0) if strategy == "Long call" else np.maximum(k-terminal, 0)
            pnl = intrinsic-premium
            be = [k+premium] if strategy == "Long call" else [k-premium]
            max_loss = premium
            max_profit = "Unlimited" if strategy == "Long call" else f"₹{max(k-premium, 0):,.2f}/unit"
        elif strategy in ["Bull call spread", "Bear put spread"]:
            k1 = a.number_input("Lower strike (points)", min_value=1.0, value=float(spot-100), step=50.0, key="spread_k1")
            k2 = b.number_input("Higher strike (points)", min_value=k1+0.01, value=float(spot+100), step=50.0, key="spread_k2")
            debit_long = c.number_input("Premium paid on long leg (₹/unit)", min_value=0.0, value=250.0, key="spread_debit")
            credit_short = st.number_input("Premium received on short leg (₹/unit)", min_value=0.0, value=150.0, key="spread_credit")
            terminal = np.linspace(max(0.0, k1*0.65), k2*1.35, 220)
            if strategy == "Bull call spread":
                pnl = np.maximum(terminal-k1,0)-np.maximum(terminal-k2,0)-debit_long+credit_short
                be = [k1+debit_long-credit_short]
            else:
                pnl = np.maximum(k2-terminal,0)-np.maximum(k1-terminal,0)-debit_long+credit_short
                be = [k2-(debit_long-credit_short)]
            max_loss = max(debit_long-credit_short, 0)
            max_profit = f"₹{max(k2-k1-(debit_long-credit_short), 0):,.2f}/unit"
        else:
            k = a.number_input("Central / lower strike (points)", min_value=1.0, value=float(spot), step=50.0, key="combo_k1")
            if strategy == "Long straddle":
                call_p = b.number_input("Call premium paid (₹/unit)", min_value=0.0, value=150.0, key="straddle_c")
                put_p = c.number_input("Put premium paid (₹/unit)", min_value=0.0, value=150.0, key="straddle_p")
                terminal = np.linspace(max(0.0,k*0.6), k*1.4, 220)
                pnl = np.maximum(terminal-k,0)+np.maximum(k-terminal,0)-call_p-put_p
                be = [k-(call_p+put_p), k+(call_p+put_p)]
                max_loss = call_p+put_p
            else:
                k2 = b.number_input("Upper strike (points)", min_value=k+0.01, value=float(spot+300), step=50.0, key="strangle_k2")
                put_p = c.number_input("Put premium paid (₹/unit)", min_value=0.0, value=100.0, key="strangle_p")
                call_p = st.number_input("Call premium paid (₹/unit)", min_value=0.0, value=100.0, key="strangle_c")
                terminal = np.linspace(max(0.0,k*0.6), k2*1.4, 220)
                pnl = np.maximum(k-terminal,0)+np.maximum(terminal-k2,0)-put_p-call_p
                be = [k-(put_p+call_p), k2+(put_p+call_p)]
                max_loss = put_p+call_p
            max_profit = "Unlimited"
        chart = pd.DataFrame({
            "Expiry index level (points)": terminal,
            "Strategy P&L (₹ per unit)": pnl,
            "Break-even baseline": np.zeros(len(terminal))
        })
        st.line_chart(chart, x="Expiry index level (points)", y=["Strategy P&L (₹ per unit)", "Break-even baseline"])
        best = float(np.nanmax(pnl))
        worst = float(np.nanmin(pnl))
        m1,m2,m3 = st.columns(3)
        m1.metric("Best result in displayed range", f"₹{best*lot_size:,.2f}", help="Range-limited for strategies with unlimited upside.")
        m2.metric("Worst result in displayed range", f"₹{worst*lot_size:,.2f}")
        m3.metric("Quantity", f"{lot_size:,} units")
        st.write("**Break-even level(s):** " + " · ".join(f"{x:,.2f} pts" for x in be))
        st.write(f"**Maximum loss from premium/debit (theoretical):** ₹{max_loss*lot_size:,.2f} · **Maximum profit:** {max_profit}")
        st.caption("These templates assume all legs are opened at the entered premiums and held to expiry. They exclude brokerage, STT, exchange charges, GST, slippage, margin, early adjustments and liquidity effects. The displayed best/worst values are limited to the chart's price range.")
        if strategy in ["Bull call spread", "Bear put spread"] and debit_long < credit_short:
            st.warning("The entered short-leg credit exceeds the long-leg debit. Check the premiums and leg directions; this template expects a net debit.")

    with tabs[2]:
        st.markdown("#### A quick guide for a newer trader")
        st.write(
            "**Call:** gives the buyer the right to benefit if the index finishes above the strike. "
            "**Put:** gives the buyer the right to benefit if it finishes below the strike. "
            "The buyer pays a premium; that premium is normally the buyer's maximum loss at expiry."
        )
        st.write(
            "**European:** exercise/settlement is determined at expiry, not an instruction to buy a European-market product. "
            "NIFTY and SENSEX index options are index derivatives; the index itself is not delivered."
        )
        st.write(
            "**Black–Scholes–Merton:** a theoretical benchmark using spot, strike, time, rates, dividend yield and volatility. "
            "**Monte Carlo:** simulates many possible expiry levels and averages discounted payoffs. They are two calculations under the same assumptions, not two independent market opinions."
        )
        st.write(
            "**Implied volatility (IV):** the volatility that makes the model price match an observed option premium. "
            "**Greeks:** sensitivities that describe how the theoretical premium may respond to small changes in spot, time, volatility or rates."
        )
        st.warning(
            "A model price is not a buy/sell signal. For expert-grade use, validate the actual bid/ask, volume, open interest, "
            "expiry, lot size, implied-volatility skew, volatility term structure and transaction costs from the exchange. "
            "This page is a research aid, not a broker-connected execution or margin calculator."
        )


def render_backtest(market, predictions):
    st.subheader("Would a risk rule have helped?")
    st.write(
        "This historical simulation compares simple ways of holding NIFTY during each trading day's "
        "open-to-close move. It helps answer: did reducing exposure during weak or high-volatility periods "
        "improve the return-versus-drawdown trade-off?"
    )
    st.info(
        "Important scope: signals are calculated using information available at the previous close. "
        "Positions are entered at the next session's open and exited at that session's close. "
        "Overnight price gaps are excluded from every strategy so the comparison is consistent."
    )

    controls = st.columns(3)
    target_percent = controls[0].select_slider(
        "Desired annual risk level",
        options=[8, 10, 12, 15, 18, 20],
        value=12,
        help="The volatility level the risk-sizing rule aims for. Lower targets usually mean smaller positions.",
    )
    cost = controls[1].number_input(
        "Estimated cost per order (basis points)",
        min_value=0.0, max_value=50.0, value=5.0, step=0.5,
        help="5 basis points = 0.05% for each buy or sell. The simulation charges both sides.",
    )
    cap = controls[2].select_slider(
        "Maximum position size",
        options=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        value=1.0,
        help="1.0 means 100% of the notional capital. Values above 1.0 use leverage and increase risk.",
    )

    if "open" not in market or market["open"].isna().any():
        st.error("Risk backtesting requires a valid Open and Close price for every uploaded NIFTY session.")
        return
    try:
        equity, summary, daily = volatility_backtest(
            market, predictions, target_percent / 100, cost, cap
        )
    except (ValueError, KeyError, TypeError) as error:
        st.warning(str(error))
        return

    st.markdown("### 1. How did the strategies grow ₹100 of starting capital?")
    growth = equity * 100
    st.line_chart(growth, y_label="Hypothetical capital (₹)", x_label="Trading date", height=380)
    st.caption("All strategies start at ₹100. The plotted values show the result of repeated open-to-close positions after the assumed transaction costs.")

    st.markdown("### 2. How large were the falls from previous peaks?")
    drawdown = equity.div(equity.cummax().clip(lower=1)) - 1
    st.line_chart(drawdown * 100, y_label="Fall from previous peak (%)", x_label="Trading date", height=280)
    st.caption("A drawdown shows how far the strategy fell from its previous highest capital value. Smaller negative drawdowns indicate shallower historical losses from a peak.")

    st.markdown("### 3. Compare the results")
    st.caption(
        "Net return = total gain or loss after modeled costs. Maximum drawdown = largest fall from a previous peak. "
        "Sharpe ratio is a rough return-per-unit-of-volatility measure; it is not a guaranteed reward score."
    )
    st.dataframe(summary.style.format({
        "Net return (%)": "{:+.2f}%",
        "Annualized volatility (%)": "{:.2f}%",
        "Maximum drawdown (%)": "{:.2f}%",
        "Sharpe ratio (rough)": "{:.2f}",
        "Winning active sessions (%)": "{:.1f}%",
        "Average exposure (%)": "{:.1f}%",
        "Active sessions": "{:.0f}",
    }), width="stretch")

    st.markdown("### 4. What are the four approaches?")
    st.markdown("""
    - **Always long:** takes a full-size NIFTY position every session. This is the simple intraday benchmark.
    - **20/50 trend filter:** takes a position only when the previous close is above both its 20-session and 50-session moving averages.
    - **Volatility-targeted exposure:** reduces position size when the model expects larger price swings and increases it when expected volatility is lower, subject to the cap.
    - **Trend + volatility sizing:** applies the trend filter and the volatility-based position size together.
    """)
    best_return = summary["Net return (%)"].idxmax()
    lowest_drawdown = summary["Maximum drawdown (%)"].idxmax()
    st.markdown(
        f"**Highest historical net return:** {best_return}.  \n"
        f"**Shallowest historical maximum drawdown:** {lowest_drawdown}."
    )
    st.caption(
        "The highest-return strategy is not automatically the best choice: compare its drawdown, volatility "
        "and exposure as well. Results are historical simulations, not live trading results."
    )

    with st.expander("Inspect recent simulated sessions and position sizes"):
        readable_daily = daily.rename(columns={
            "Next-session intraday return (%)": "Next session Open-to-Close move (%)",
            "Always long exposure": "Always long position (× capital)",
            "Trend filter exposure": "Trend-filter position (× capital)",
            "Volatility-targeted exposure": "Volatility-sized position (× capital)",
            "Trend + volatility exposure": "Combined position (× capital)",
        })
        st.dataframe(readable_daily.tail(15).style.format({
            "Next session Open-to-Close move (%)": "{:+.2f}%",
            "Always long position (× capital)": "{:.2f}×",
            "Trend-filter position (× capital)": "{:.2f}×",
            "Volatility-sized position (× capital)": "{:.2f}×",
            "Combined position (× capital)": "{:.2f}×",
        }), width="stretch")

    with st.expander("What this backtest includes — and leaves out"):
        st.markdown("""
        **Included:** next-session Open-to-Close return, signals formed from the previous close, position-size cap, and a user-set cost on both entry and exit.

        **Not included:** overnight gaps, bid–ask spreads beyond the assumed cost, market impact, taxes, brokerage minimums, futures lot sizes, margin calls, financing, slippage during volatile sessions or real order fills. It is a simplified educational comparison, not a broker-ready strategy.
        """)


with st.sidebar:
    st.header("Research inputs")
    data_mode = st.radio("Data source", ["Synthetic demo", "NSE index reports", "Upload CSVs"])
    market_upload = news_upload = None
    index_reports = []
    if data_mode == "NSE index reports":
        index_reports = st.file_uploader("NSE index CSVs or ZIPs", type=["csv", "zip"],
                                         accept_multiple_files=True, max_upload_size=MAX_REPORT_MB)
        st.link_button("Download NIFTY historical CSV", NSE_INDEX_HISTORY)
        st.caption("Choose Nifty 50, select about a year, then click Submit and csv format.")
        st.link_button("Get NSE Daily Snapshot files", NSE_REPORTS)
    if data_mode == "Upload CSVs":
        market_upload = st.file_uploader("Market CSV", type="csv", max_upload_size=8)
        st.caption("Market needs date and close.")
    if data_mode != "Synthetic demo":
        st.caption("Market history comes from your CSV or official NSE report upload. Live headlines are shown separately in Market News — no News.csv upload is required.")
    horizon = st.select_slider("Forecast horizon (sessions)", [1, 5], value=5)
    st.caption("Choose how far ahead the model estimates volatility. 1 session = the next trading day. 5 sessions = the average daily volatility expected across the next five trading days. It changes the model target, training labels and accuracy scores. It does not predict whether NIFTY will rise or fall.")
    refit = st.select_slider("Refit every (sessions)", [20, 35, 60], value=35)
    st.caption("Controls retraining frequency during the historical simulation. 20 = relearn after every 20 sessions; 35 = every 35; 60 = every 60. Shorter intervals adapt sooner but take longer to calculate. Longer intervals are faster but keep the previous model fit longer. This changes historical estimates and accuracy scores—not your data or forecast horizon.")
    st.divider()
    if sys.platform == "emscripten":
        st.markdown("[Download source code for Open Source](./market-volatility.zip)")
    else:
        st.download_button("Download source code for Open Source", source_archive(), "market-volatility.zip",
                           mime="application/zip")

st.markdown('<div class="terminal-kicker">INDIA MARKETS · VOLATILITY · RISK ANALYTICS</div>', unsafe_allow_html=True)
st.title("NIFTY VOLATILITY TERMINAL")
st.write("A research dashboard for volatility forecasting, multilingual news-to-index impact research, options analytics and exposure backtesting.")

tabs = st.tabs(["Forecast", "News Impact Lab", "Options", "Risk backtest", "NSE Reports", "Market News"], key="sections", on_change="rerun")
active = next(tab for tab in tabs if tab.open)
with active:
    if active is tabs[4]:
        render_nse_reports()
        st.stop()
    if active is tabs[5]:
        render_news()
        st.stop()

    prices = None
    try:
        if index_reports:
            if sum(upload.size for upload in index_reports) > MAX_REPORT_BATCH_BYTES:
                raise ValueError(f"Upload up to {MAX_REPORT_BATCH_MB} MB of NSE index reports at a time.")
            prices = load_index_reports(tuple((upload.name, upload.getvalue()) for upload in index_reports))
            ignored = prices.attrs.get("ignored_reports", 0)
            if ignored:
                st.caption(f"Skipped {ignored} unrelated NSE {'report' if ignored == 1 else 'reports'}.")
            if sys.platform == "emscripten":
                with st.sidebar.expander("Normalized NIFTY sessions"):
                    st.dataframe(prices)
            else:
                st.sidebar.download_button("Download normalized NIFTY CSV", prices.to_csv(index=False),
                                           "nifty-market.csv", mime="text/csv")
        elif market_upload is not None:
            prices = pd.read_csv(BytesIO(read_upload(market_upload)), nrows=4001)
            if not {"date", "close"}.issubset(prices):
                raise ValueError("Market data needs date and close columns.")
    except (ValueError, TypeError, OverflowError) as error:
        st.warning(str(error))
        prices = None

    if active is tabs[1]:
        render_headline(prices)
        st.stop()

    sessions = len(prices) if prices is not None else 0
    has_forecast = sessions >= MIN_FORECAST_SESSIONS
    if active is tabs[2]:
        spot = 25_000.0
        if prices is not None and not prices.empty:
            closes = pd.to_numeric(prices.sort_values("date")["close"], errors="coerce")
            closes = closes.loc[np.isfinite(closes) & closes.gt(0)]
            if not closes.empty:
                spot = float(closes.iloc[-1])
        st.caption("Spot is prefilled from the latest uploaded close when available.")
        forecast_inputs = (prices, news_upload, horizon, refit) if has_forecast or data_mode == "Synthetic demo" else None
        render_options(spot, forecast_inputs)
        st.stop()

    is_backtest = active is tabs[3]
    model_horizon = 1 if is_backtest else horizon
    model_prices = prices if has_forecast else None
    demo_reason = ""
    if not has_forecast and data_mode != "Synthetic demo":
        demo_reason = (f"Imported {sessions} market {'session' if sessions == 1 else 'sessions'}. "
                       f"Forecasts and risk backtests need at least {MIN_FORECAST_SESSIONS} sessions.")
    elif is_backtest and model_prices is not None and (
        "open" not in model_prices or model_prices["open"].isna().any()
    ):
        demo_reason = "The risk backtest needs an opening price for every uploaded session."
        model_prices = None
    if model_prices is None:
        demo_label = "Demo backtest" if is_backtest else "Demo forecast"
        st.info(f"{demo_label} uses synthetic prices and headlines. {demo_reason}".strip())

    try:
        news_bytes = read_upload(news_upload) if model_prices is not None else None
        market, evaluation, signal_source = compute(model_prices, news_bytes, model_horizon, refit)
    except (ValueError, TypeError, OverflowError) as error:
        st.error(str(error))
    else:
        if is_backtest:
            render_backtest(market, evaluation.predictions)
        else:
            render_forecast(market, evaluation, signal_source, model_horizon)
