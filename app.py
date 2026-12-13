from io import BytesIO
from pathlib import Path
import json
import sys
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import streamlit as st

from marketlab.data import MIN_FORECAST_SESSIONS, analyze_headline, prepare, synthetic_data
from marketlab.forecast import FUSED, GARCH, HAR, PRICE, TEXT, dm_test, evaluate, volatility_backtest
from marketlab.nse import (MAX_REPORT_BATCH_BYTES, MAX_REPORT_BATCH_MB, MAX_REPORT_MB,
                           NSE_INDEX_HISTORY, NSE_REPORTS, normalize_index_reports)
from marketlab.nse_view import render_nse_reports
from marketlab.options import black_scholes, implied_volatility, monte_carlo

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
.stApp [data-testid="stElementContainer"]:has([data-testid="stVegaLiteChart"]) { overflow-x: auto; max-width: 100%; }
.stApp [data-testid="stVegaLiteChart"] { min-width: max-content; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(max_entries=3, show_spinner="Preparing sessions and fitting forecasts…")
def compute(prices, news_bytes, horizon, refit_interval):
    if prices is None:
        prices, news = synthetic_data()
    else:
        news = pd.read_csv(BytesIO(news_bytes), nrows=30001) if news_bytes else None
    market, columns = prepare(prices, news)
    if news is not None and "sentiment" in news and news["sentiment"].notna().any():
        signal_source = "Uploaded sentiment scores with lexicon fallback"
    else:
        signal_source = "English, Hindi and Hinglish keyword baseline"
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
    st.subheader(f"{horizon}-session outlook")
    st.caption(f"As of {latest.name:%d %b %Y}, 15:30 IST · {signal_source}")
    if horizon == 5:
        annualized = float(np.sqrt(latest[FUSED]))
        expected_move = annualized * np.sqrt(5 / 252)
        spot = float(market["close"].iloc[-1])
        st.info(
            f"**Beginner guide:** this forecasts how much NIFTY may fluctuate over the next five trading sessions. "
            f"It does not predict whether the index will rise or fall, and it is not a price target. "
            f"At the latest close of ₹{spot:,.2f}, the forecast corresponds to a rough one-standard-deviation "
            f"move scale of {expected_move:.2%} (about ₹{spot * expected_move:,.0f}) over five sessions. "
            f"This is a risk yardstick, not a guaranteed range. Your uploaded market CSV drives the model only "
            f"when it contains at least {MIN_FORECAST_SESSIONS} valid sessions; otherwise the app uses clearly "
            f"labelled synthetic demo data."
        )
    else:
        st.caption("Volatility estimates the size of possible price swings; it does not tell you the direction of the next move.")
    spot_metric, fused_metric, price_metric, direction_metric = st.columns(4)
    spot_metric.metric("Last close", f"₹{market['close'].iloc[-1]:,.2f}")
    fused_metric.metric("Fused annualized volatility", f"{np.sqrt(latest[FUSED]):.1%}")
    price_metric.metric("Price-only annualized volatility", f"{np.sqrt(latest[PRICE]):.1%}")
    direction_metric.metric("Fused probability of an up move", f"{latest[f'{FUSED} up']:.1%}")
    st.markdown("#### 1. Historical volatility — complete uploaded date range")
    st.caption("This chart includes the full market history from your first uploaded session. Model estimates begin later because each model needs earlier sessions to learn its patterns.")
    target_variance = market["return_1"].pow(2).rolling(horizon).mean().shift(-horizon) * 252
    chart = pd.DataFrame(index=market.index)
    chart["Observed volatility (later outcome)"] = np.sqrt(target_variance.clip(lower=0)) * 100
    friendly = [
        (HAR, "Recent-pattern model (HAR-RV)"),
        (GARCH, "Volatility-clustering model (GARCH)"),
        (PRICE, "Market-data machine learning"),
        (TEXT, "Headline-signal machine learning"),
        (FUSED, "Combined market + headline model"),
    ]
    for model, label in friendly:
        chart[label] = np.sqrt(predictions[model].reindex(chart.index).clip(lower=0)) * 100
    chart_width = max(1500, min(3200, len(chart) * 9))
    with st.container(key="history_scroll"):
        st.line_chart(chart, y_label="Annualized volatility (%)", x_label="NIFTY trading date",
                      width=chart_width, height=440)
    first_valid = market.index[market["return_1"].notna()][0]
    st.caption(
        f"Imported data: {market.index[0]:%d %b %Y} → {market.index[-1]:%d %b %Y} · "
        f"{len(market):,} sessions · observed series starts {first_valid:%d %b %Y} · "
        f"first model estimate {predictions.index[0]:%d %b %Y}."
    )

    st.markdown("#### 2. Forward forecast — possible NIFTY movement")
    forecast_vol = float(np.sqrt(latest[FUSED]))
    spot_now = float(market["close"].iloc[-1])
    steps = np.arange(1, 6)
    daily_sigma = forecast_vol / np.sqrt(252)
    one_sigma = spot_now * daily_sigma * np.sqrt(steps)
    two_sigma = 2 * one_sigma
    forward = pd.DataFrame({
        "Reference level (not a price target)": np.repeat(spot_now, horizon),
        "Upper 68% risk boundary": spot_now + one_sigma,
        "Lower 68% risk boundary": spot_now - one_sigma,
        "Upper 95% risk boundary": spot_now + two_sigma,
        "Lower 95% risk boundary": spot_now - two_sigma,
    }, index=[f"Session +{n}" for n in steps])
    with st.container(key="forward_scroll"):
        st.line_chart(forward, y_label="Illustrative NIFTY level (₹)", x_label="Future trading session",
                      width=max(1500, horizon * 260), height=390)
    st.caption(
        f"Latest close ₹{spot_now:,.2f} · combined-model annualized volatility {forecast_vol:.1%}. "
        f"Boundaries show approximate ±1σ (about 68%) and ±2σ (about 95%) risk ranges "
        f"under a zero-drift assumption. They are not guaranteed limits, directional predictions or trading signals."
    )
    st.markdown("#### 3. How to read the model comparison")
    st.caption("A model estimates the likely size of future price swings. Compare its estimate with the volatility that was later observed; lower error scores indicate a closer historical fit.")
    with st.expander("Model names in plain English — what are GARCH and HAR-RV?", expanded=True):
        st.markdown("""
        - **Observed volatility:** how much NIFTY actually moved during the following period. It is the comparison target, not a prediction.
        - **HAR-RV (recent-pattern model):** looks at recent volatility over one day, one week and about one month. Think of it as checking whether the market has recently been calm or jumpy.
        - **GARCH (volatility-clustering model):** learns that unusually large price swings often arrive in clusters. A turbulent market can remain turbulent for a while.
        - **Market-data ML:** a machine-learning model that learns from past NIFTY prices and available market indicators.
        - **Headline-signal ML:** learns from headline counts and simple sentiment/event signals only.
        - **Combined market + headline ML:** combines both kinds of information to test whether headlines add value beyond price history.

        The lines in the historical chart show estimates made on earlier dates. The forward forecast graph above is the separate estimate for the coming sessions.
        """)
    metrics_col, direction_col = st.columns(2)
    metrics_col.markdown("#### Volatility forecast accuracy")
    metrics_col.caption("Lower RMSE, MAE and QLIKE are better. QLIKE scores variance forecasts; RMSE and MAE are in annualized volatility percentage points.")
    friendly_metrics = evaluation.metrics.rename(index={
        "HAR-RV": "Recent-pattern model (HAR-RV)",
        "GARCH(1,1)": "Volatility-clustering model (GARCH)",
        "Price-only": "Market-data machine learning",
        "Text-only": "Headline-signal machine learning",
        "Price + text": "Combined market + headline ML",
    })
    metrics_col.dataframe(friendly_metrics.sort_values("QLIKE").round(4), width="stretch")
    direction_col.markdown("#### Up/down probability accuracy")
    direction_col.caption("Accuracy measures correct up/down classifications; lower Brier score means better-calibrated probabilities.")
    direction_col.dataframe(evaluation.direction.round(4), width="stretch")
    best = evaluation.metrics["QLIKE"].idxmin()
    best_name = {
        "HAR-RV": "Recent-pattern model (HAR-RV)",
        "GARCH(1,1)": "Volatility-clustering model (GARCH)",
        "Price-only": "Market-data machine learning",
        "Text-only": "Headline-signal machine learning",
        "Price + text": "Combined market + headline ML",
    }.get(best, best)
    st.success(f"Best historical volatility model by QLIKE: **{best_name}**. This is a past-performance comparison, not a guarantee.")
    with st.expander("Fused vs price-only significance"):
        test = dm_test(predictions["Actual variance"], predictions[PRICE], predictions[FUSED], horizon, refit)
        st.caption("Two-sided Diebold–Mariano test with HAC standard errors on paired QLIKE losses. A positive mean loss advantage favors the fused model.")
        if test is None:
            st.write("The loss differences have insufficient observations or variation for a test.")
        else:
            st.dataframe(pd.DataFrame([test]).round(5), hide_index=True, width="stretch")


def render_headline():
    st.subheader("Headline signals")
    st.caption("The headline tool uses a keyword baseline. Uploaded transformer scores feed the forecast after timestamp alignment.")
    headline = st.text_input("Financial headline", value="Earnings ke baad shares mein tezi", max_chars=600)
    if headline.strip():
        signal = analyze_headline(headline)
        c1, c2, c3 = st.columns(3)
        score = signal["score"]
        sentiment = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral or no match"
        c1.metric("Sentiment", sentiment)
        c2.metric("Event", ", ".join(signal["events"]) or "No match")
        c3.metric("Language", signal["language"])
        if signal["evidence"]:
            st.write("Matched sentiment cues · " + ", ".join(signal["evidence"]))
        st.write(f"Sentiment score {score:+.2f} on a scale from −1 to +1.")
        cues = pd.DataFrame({
            "Cue": ["Positive", "Negative"],
            "Matched keywords": [signal["positive_count"], signal["negative_count"]],
        })
        st.bar_chart(cues, x="Cue", y="Matched keywords")




def headline_context(title, summary):
    """Conservative rule-based explainer; it does not infer a buy/sell signal."""
    text = (title + " " + summary).casefold()
    rules = [
        (("rbi", "repo rate", "interest rate", "inflation", "monetary policy", "central bank"),
         "Policy and rates: changes in rates or inflation can affect borrowing costs, bond yields and sector valuations. Check the actual policy decision and its effective date."),
        (("earnings", "results", "profit", "revenue", "quarter", "guidance"),
         "Company results: compare revenue, profit margins and management guidance with the previous period and market expectations. A headline alone does not show whether results beat expectations."),
        (("fii", "fpi", "dii", "foreign investors", "fund flows"),
         "Investor flows: institutional buying or selling can influence short-term demand and liquidity. Flow data by itself does not establish a durable trend."),
        (("ipo", "listing", "public issue", "subscription"),
         "IPO activity: distinguish subscription demand, issue pricing and post-listing performance. Strong subscription does not guarantee listing gains."),
        (("crude", "oil price", "commodity", "gold", "metal"),
         "Commodities: price moves can help producers and hurt users of the same input. Check which sectors have direct cost or revenue exposure."),
        (("vix", "volatility", "options", "derivative", "futures"),
         "Market risk: volatility measures the expected or realized size of price swings, not their direction. Check expiry, liquidity and the underlying index before interpreting derivatives data."),
        (("tariff", "trade", "geopolit", "global market", "wall street", "fed"),
         "Global factors: overseas markets, trade policy and currency moves can affect risk appetite and Indian companies differently. Identify the specific transmission channel before drawing a conclusion."),
        (("merger", "acquisition", "buyback", "dividend", "split", "bonus"),
         "Corporate action: verify the exchange filing, record date, terms and funding. The headline may omit conditions that determine the actual shareholder impact."),
    ]
    for terms, explanation in rules:
        if any(term in text for term in terms):
            return explanation
    return "General market context: identify the company or index affected, the reported event, its timing and the source document. The direction and size of any price impact cannot be inferred from this headline alone."


def render_news():
    st.subheader("Live market headlines")
    st.caption("Public RSS headlines and publisher-provided excerpts, refreshed on a schedule. These are not NSE price data or investment recommendations.")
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
    selected = st.selectbox("Source", ["All sources"] + sources, key="news_source_filter")
    filtered = [item for item in items if selected == "All sources" or item.get("source") == selected]
    st.caption(f"{len(filtered)} headlines · RSS excerpts only · Open the publisher page for full reporting")
    for index, item in enumerate(filtered[:24]):
        title = str(item.get("title", "Untitled headline"))[:300]
        summary = str(item.get("summary", "")).strip()[:650]
        source = str(item.get("source", "News feed"))
        language = str(item.get("language", "English"))
        published = str(item.get("published_at", "Time not supplied"))
        link = str(item.get("link", ""))
        st.markdown(f'<div class="news-meta">{source} · {language} · {published}</div>', unsafe_allow_html=True)
        st.markdown(f"**{title}**")
        if summary:
            st.write(summary)
        st.markdown("**What it may mean:** " + headline_context(title, summary))
        st.caption("Rule-based educational context, not a forecast or recommendation. Verify the full report and official exchange filing.")
        if link.startswith("https://"):
            st.link_button("Read original report ↗", link, key=f"news_source_{index}")
        encoded = quote(title + (". " + summary if summary else ""))
        targets = [("हिन्दी", "hi"), ("ಕನ್ನಡ", "kn"), ("தமிழ்", "ta"), ("తెలుగు", "te")]
        cols = st.columns(4)
        for col, (label, code) in zip(cols, targets):
            col.link_button(label, f"https://translate.google.com/?sl=auto&tl={code}&text={encoded}&op=translate")
        st.divider()


def render_options(spot, forecast_inputs):
    st.subheader("European option pricing")
    st.caption("Black–Scholes–Merton uses a continuous dividend yield and calendar-time expiry. Pick an annualized volatility assumption for the pricing scenario.")
    spot = st.number_input("Underlying spot (₹)", min_value=0.01, value=spot)
    left, middle, right = st.columns(3)
    kind = left.selectbox("Option type", ["Call", "Put"])
    strike = left.number_input("Strike (₹)", min_value=max(spot * 0.001, 1e-12),
                               max_value=spot * 100, value=spot)
    days = middle.number_input("Calendar days to expiry", min_value=1, max_value=730, value=30)
    rate = middle.number_input("Risk-free rate (%)", min_value=-10.0, max_value=35.0, value=6.5) / 100
    yield_rate = right.number_input("Continuous dividend yield (%)", min_value=0.0, max_value=35.0, value=1.2) / 100
    volatility_modes = ["Manual", "Market option premium"]
    if forecast_inputs is not None:
        volatility_modes.insert(1, "Fused forecast")
    vol_source = right.selectbox("Volatility assumption", volatility_modes)
    if vol_source == "Manual":
        sigma = right.number_input("Annualized volatility (%)", min_value=0.1, max_value=250.0, value=20.0) / 100
    elif vol_source == "Fused forecast":
        prices, news_upload, horizon, refit = forecast_inputs
        try:
            news_bytes = read_upload(news_upload) if prices is not None else None
            _, evaluation, _ = compute(prices, news_bytes, horizon, refit)
        except (ValueError, TypeError, OverflowError) as error:
            st.error(str(error))
            return
        sigma = float(np.sqrt(evaluation.latest[FUSED]))
        st.caption("The physical forecast is used as a flat option-pricing scenario across this expiry.")
    else:
        market_premium = right.number_input("Observed premium (₹)", min_value=0.0, value=spot * 0.02)
        try:
            sigma = implied_volatility(spot, strike, days / 365, rate, yield_rate, market_premium, kind)
        except ValueError as error:
            sigma = None
            st.warning(str(error))
    paths = st.select_slider("Monte Carlo paths", [2000, 10000, 25000, 50000, 100000], value=25000)
    if sigma is not None:
        years = days / 365
        analytic = black_scholes(spot, strike, years, rate, yield_rate, sigma, kind)
        price, martingale = monte_carlo(spot, strike, years, rate, yield_rate, sigma, kind, paths, seed=318)
        option_col, mc_col, sigma_col = st.columns(3)
        option_col.metric("Black–Scholes–Merton", f"₹{analytic['Price']:,.2f}")
        mc_col.metric("Monte Carlo price", f"₹{price[0]:,.2f}")
        sigma_col.metric("Pricing volatility", f"{sigma:.2%}")
        st.write(f"Monte Carlo standard error ₹{price[1]:,.2f} · 95% interval ₹{price[2]:,.2f} to ₹{price[3]:,.2f}")
        st.dataframe(pd.Series({key: value for key, value in analytic.items() if key != "Price"},
                               name="Estimate").round(6), width="stretch")
        price_range = np.linspace(min(spot, strike) * 0.8, max(spot, strike) * 1.2, 120)
        intrinsic = np.maximum(price_range - strike if kind == "Call" else strike - price_range, 0)
        st.line_chart(pd.DataFrame({
            "Underlying at expiry (₹)": price_range,
            "Payoff less premium (₹)": intrinsic - analytic["Price"],
        }), x="Underlying at expiry (₹)", y="Payoff less premium (₹)")
        with st.expander("Risk-neutral martingale check"):
            st.latex(r"\mathbb{E}_{\mathbb{Q}}[e^{-(r-q)T} S_T] = S_0")
            st.write(f"Discounted total-return estimate ₹{martingale[0]:,.2f} · spot ₹{spot:,.2f}")
            st.write(f"95% interval ₹{martingale[2]:,.2f} to ₹{martingale[3]:,.2f}")
            st.caption("Simulation uses antithetic pairs. Standard errors use the independent pair means.")


def render_backtest(market, predictions):
    st.subheader("Volatility-targeted exposure")
    st.caption("Forecast at the previous close. Enter at the next open and exit at that session’s close. Costs apply at both executions.")
    risk_controls = st.columns(3)
    risk_target = risk_controls[0].number_input("Annualized volatility target (%)", 1.0, 100.0, 12.0) / 100
    cost = risk_controls[1].number_input("Cost per execution (bps)", 0.0, 100.0, 5.0)
    cap = risk_controls[2].number_input("Maximum exposure (× capital)", 0.1, 3.0, 1.0)
    if "open" not in market or market["open"].isna().any():
        st.info("The risk backtest needs an open price for every market session.")
    else:
        try:
            equity, summary = volatility_backtest(market, predictions, risk_target, cost, cap)
        except ValueError as error:
            st.warning(str(error))
        else:
            st.line_chart(equity, y_label="Growth of ₹1")
            st.dataframe(summary.round(4), width="stretch")
            st.caption("Sizing uses the next-session close-to-close forecast as a risk proxy for the intraday position.")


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
        st.markdown("[Download GitHub-ready source](./market-volatility.zip)")
    else:
        st.download_button("Download GitHub-ready source", source_archive(), "market-volatility.zip",
                           mime="application/zip")

st.markdown('<div class="terminal-kicker">INDIA MARKETS · VOLATILITY · RISK ANALYTICS</div>', unsafe_allow_html=True)
st.title("NIFTY VOLATILITY TERMINAL")
st.write("A research dashboard for volatility forecasting, market headlines, European option analytics and exposure backtesting.")

tabs = st.tabs(["Forecast", "Headline", "Options", "Risk backtest", "NSE Reports", "Market News"], key="sections", on_change="rerun")
active = next(tab for tab in tabs if tab.open)
with active:
    if active is tabs[1]:
        render_headline()
        st.stop()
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
