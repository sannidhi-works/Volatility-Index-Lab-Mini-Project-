# NIFTY Volatility Lab

A Streamlit research app for Indian equity volatility forecasting, headline signals, European option analytics and exposure backtesting. The app starts with invented data that deliberately includes a text signal. Measure real-world impact by uploading a point-in-time dataset.

## Run locally

Use Python 3.12 in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy from GitHub

**GitHub Pages.** Put this project at the root of a GitHub repository on the main branch. In the repository settings, choose **Pages → Build and deployment → GitHub Actions**. The included workflow publishes the browser build. It uses the same Streamlit code through Stlite and downloads the Python runtime on first load. The app processes uploads in the browser.

**Render.** Import the GitHub repository into Render as a Blueprint. The included `render.yaml` selects the free plan, binds Streamlit to Render's port and exposes `/_stcore/health`. Render may spin down the service during idle periods. The first visit after inactivity can take longer to load.

## Data inputs

### Official NSE reports

For a forecast, export about a year of **Nifty 50** data from **Historical Index Data** and import the CSV under **NSE index reports**. The same importer also takes NSE **Daily Snapshot** CSVs or ZIPs, which can provide volume and India VIX on matching trading dates. Walk-forward evaluation requires at least 180 sessions. Until then, the Forecast and Risk backtest tabs display labeled synthetic examples. The Headline tab explains current RSS stories or a pasted headline, while the Options tab works with its own inputs. [Nifty Indices historical data](https://www.niftyindices.com/reports/historical-data) · [NSE reports](https://www.nseindia.com/all-reports)

```bash
python scripts/normalize_nse.py ./reports/ind_close_all_*.csv -o nifty-market.csv
```

For options, download a **F&O UDiFF Common Bhavcopy Final** CSV or ZIP and open **NSE Reports**. Select the trading session and expiry to see NIFTY calls and puts, closing and settlement prices, volume, and open interest. For traded contracts with an underlying price, the app can derive Black–Scholes implied volatility from the closing price. These reports contain end-of-day observations. The importer works with files you provide. [NSE terms](https://www.nseindia.com/nse-terms-of-use)

NSE report uploads support up to 32 MB per CSV or ZIP. You can submit up to 64 MB of index files at a time. ZIPs can contain up to 64 MB of uncompressed CSVs.

The index importer also accepts mixed NSE ZIPs. It skips unrelated CSVs and applies the expanded-size limit to the index reports it reads.

### Historical research data

Market CSV requires `date,close` and supports `open,volume,vix`. Supply 180 to 4,000 rows for a single instrument, one per actual session, with dates in `YYYY-MM-DD` format. Use consistently adjusted opens and closes for single-stock studies. Use same-day volume and India VIX only when the values would have been available at forecast time. Preserve the exchange calendar and earnings or corporate-action timing in the upstream dataset. The app uses the usual 15:30 IST session cutoff, so annotate or exclude atypical sessions upstream.

### Live market headlines

The hosted dashboard no longer asks users to upload a separate News.csv. A scheduled GitHub Actions job collects short, attributed RSS headline/excerpt records from Business Standard Hindi, Moneycontrol Hindi, Zee Business and CNBC Market Insider. The Market News tab displays the publisher, language, publication time, source link and a beginner-oriented verification note. Translation links open Google Translate for Hindi, Kannada, Tamil and Telugu. The scheduled feed refresh runs on weekdays; individual publishers may delay, change or temporarily disable feeds.

Live RSS headlines are displayed as a separate news brief and are **not** silently joined to historical market rows or used as historical model features. A valid text-model backtest still requires a licensed, point-in-time historical headline archive with publication/availability timestamps and story-level deduplication. This separation avoids pretending that today's headlines provide historical coverage for a multi-year forecast evaluation.

Possible inputs include a licensed NSE or vendor session history, Yahoo Finance for exploratory market history, and a point-in-time licensed Indian headline archive. Financial PhraseBank and FiQA can seed sentiment training after checking their terms and harmonizing labels. Collect Indian English, Hindi and Hinglish stories with timestamp provenance and group paraphrases under one story ID before assigning data splits. A comparable benchmark needs coverage from before the first held-out interval.

## Offline sentiment fine-tuning

Install the optional dependencies in a training environment. Use GPU training for the full checkpoints. A labeled CSV needs `headline,label,language,split,story_id`. Use `negative`, `neutral` or `positive` labels and `train`, `validation` or `test` splits. Partition stories by date upstream. Keep near-duplicates and translations together, and preserve a final Indian test period with sufficient support per language. The script checks story-ID and exact normalized headline overlap between splits.

```bash
python -m pip install -r requirements-nlp.txt
python scripts/sentiment.py train --input labeled.csv --output models/xlmr
python scripts/sentiment.py train --input labeled.csv --model ProsusAI/finbert --output models/finbert
python scripts/sentiment.py score --input headlines.csv --output scored.csv --model models/xlmr/model --eligible-from 2024-01-01T00:00:00+05:30
```

Use the actual activation timestamp of a checkpoint that could have existed at that point in a historical replay. A model trained using later data would contaminate the earlier forecasting results. Scoring uses positive probability minus negative probability and leaves earlier rows available to the keyword baseline. Add actual `sentiment_available_at` values when inference latency matters. Compare FinBERT and XLM-RoBERTa on the same held-out groups, with per-language accuracy, macro-F1, class scores, confusion matrices and predictions available for error analysis. Event tagging and the app's pasted-headline preview use a compact lexicon.

## Research methods

- **Volatility.** The target is the square root of 252 times the mean squared close-to-close log returns over the next one or five sessions. Higher-resolution realized variance would require intraday prices. Features use observed returns, realized variance over 1, 5 and 22 sessions, drawdown, optional volume and VIX, and headline aggregates.
- **Evaluation.** HAR-RV, GARCH(1,1) and fixed-parameter gradient boosting share the same final walk-forward window. Expanding fits use labels whose last session has closed. The app reports QLIKE on annualized variance and RMSE and MAE in annualized volatility points. The paired Diebold–Mariano test uses Bartlett HAC standard errors and is exploratory, particularly with overlapping windows or repeated comparisons. Direction uses logistic classifiers on the price-only, text-only and fused features and reports accuracy and Brier score.
- **Derivatives.** Black–Scholes–Merton uses flat risk-free and dividend rates, a 365-day expiry basis and European exercise. The Monte Carlo estimate samples the exact terminal risk-neutral distribution with antithetic pairs. A martingale diagnostic compares the discounted total-return estimate with spot. To distinguish physical forecasts from volatility implied by option prices, the app accepts manual volatility, an observed option premium or the physical forecast as a clearly labeled pricing scenario.
- **Risk backtest.** The educational backtest forms signals at the previous close and applies them to the next session's open-to-close return. It compares an always-long intraday benchmark, a 20/50 moving-average trend filter, volatility-targeted exposure, and trend-plus-volatility sizing. It applies the user's assumed entry and exit cost to each active session and reports net return, annualized volatility, maximum drawdown, a rough Sharpe ratio, win rate and average exposure. Overnight gaps, taxes, margin, financing, market impact, and actual fills are excluded; it is not a broker-ready strategy.

## Follow-up experiments

Freeze the test interval and acquire the headline corpus and point-in-time market history. Run the English-only and multilingual ablations before tuning on nested expanding folds with Optuna. Compare against VIX-only and a volatility persistence baseline, then test the strongest specification across instruments and regimes. Add held-out feature attribution and compare risk targeting with a simple direction rule at the same costs. With timestamped option-chain data, measure implied versus subsequently realized volatility, model term structure and skew, and simulate delta-hedged positions using bid–ask spreads, lot sizes and margin. Heston, jump diffusion, and learned sequence models are extensions once those simpler benchmarks are established.
