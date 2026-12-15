"""News-to-index impact research using point-in-time headlines and walk-forward labels.

The model deliberately refuses to emit numeric predictions until enough matched
headline/market sessions exist. Character n-gram TF-IDF supports English, Devanagari
Hindi and Roman-script Hinglish without translating away the original wording.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.pipeline import make_pipeline


ARCHIVE = Path(__file__).resolve().parents[1] / "news_archive.jsonl"
HORIZONS = (1, 2, 5)
MIN_TRAIN_SESSIONS = 80


def load_archive(path=ARCHIVE):
    rows = []
    try:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                    if item.get("headline") and item.get("published_at"):
                        rows.append(item)
                except (ValueError, TypeError):
                    continue
    except OSError:
        pass
    return rows


def _session_documents(prices, archive):
    frame = prices.copy()
    if "date" in frame.columns:
        dates = pd.to_datetime(frame["date"], errors="coerce")
        closes = pd.to_numeric(frame["close"], errors="coerce")
        frame = pd.DataFrame({"date": dates, "close": closes}).dropna().sort_values("date")
    else:
        frame = pd.DataFrame({"date": pd.to_datetime(frame.index), "close": pd.to_numeric(frame["close"], errors="coerce")}).dropna().sort_values("date")
    frame = frame.drop_duplicates("date").reset_index(drop=True)
    if len(frame) < 100:
        return frame, {}
    cutoffs = pd.DatetimeIndex(frame["date"]).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
    cutoffs = cutoffs.tz_convert("UTC")
    grouped = {}
    for item in archive:
        try:
            stamp = pd.Timestamp(item["published_at"])
            if stamp.tzinfo is None:
                continue
            stamp = stamp.tz_convert("UTC")
            index = int(cutoffs.searchsorted(stamp, side="left"))
            if index >= len(frame):
                continue
            text = str(item.get("headline", "")).strip()
            summary = str(item.get("summary", "")).strip()
            if text:
                grouped.setdefault(index, []).append(text + " " + summary)
        except (ValueError, TypeError, KeyError):
            continue
    docs = {i: " ".join(parts) for i, parts in grouped.items()}
    return frame, docs


def _fit_horizon(x_text, y, current_text):
    valid = np.isfinite(y) & np.array([bool(text.strip()) for text in x_text])
    texts = np.asarray(x_text, dtype=object)[valid]
    target = np.asarray(y, dtype=float)[valid]
    if len(target) < MIN_TRAIN_SESSIONS or len(np.unique(np.sign(target))) < 2:
        return {"ready": False, "samples": int(len(target)), "required": MIN_TRAIN_SESSIONS}
    split = max(int(len(target) * 0.8), MIN_TRAIN_SESSIONS - 1)
    split = min(split, len(target) - 15)
    if split < 40:
        return {"ready": False, "samples": int(len(target)), "required": MIN_TRAIN_SESSIONS}
    def make_vectorizer():
        return TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=2,
            max_features=30000, sublinear_tf=True, strip_accents=None,
        )
    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform(texts[:split])
    x_test = vectorizer.transform(texts[split:])
    regression = Ridge(alpha=4.0)
    regression.fit(x_train, target[:split])
    predicted = regression.predict(x_test)
    baseline = np.full(len(predicted), float(np.mean(target[:split])))
    mae = float(mean_absolute_error(target[split:], predicted))
    baseline_mae = float(mean_absolute_error(target[split:], baseline))
    residual = target[split:] - predicted
    residual_std = float(np.std(residual, ddof=1)) if len(residual) > 1 else float(np.std(target[:split]))
    # Refit only after the chronological holdout has been measured.
    final_vectorizer = make_vectorizer()
    all_x = final_vectorizer.fit_transform(texts)
    final_regression = Ridge(alpha=4.0).fit(all_x, target)
    current_x = final_vectorizer.transform([current_text])
    predicted_return = float(final_regression.predict(current_x)[0])
    labels = (target > 0).astype(int)
    classifier = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
    classifier.fit(all_x, labels)
    probability_up = float(classifier.predict_proba(current_x)[0, list(classifier.classes_).index(1)])
    return {
        "ready": True,
        "samples": int(len(target)),
        "return_pct": predicted_return * 100,
        "probability_up": probability_up,
        "lower_pct": (predicted_return - 1.96 * residual_std) * 100,
        "upper_pct": (predicted_return + 1.96 * residual_std) * 100,
        "mae_pct": mae * 100,
        "baseline_mae_pct": baseline_mae * 100,
        "beats_baseline": mae < baseline_mae,
        "test_sessions": int(len(target) - split),
    }


def forecast_news_impact(prices, current_headlines, archive=None):
    archive = load_archive() if archive is None else archive
    frame, documents = _session_documents(prices, archive)
    current_text = " ".join(
        f"{item.get('title', item.get('headline', ''))} {item.get('summary', '')}"
        for item in current_headlines
    ).strip()
    if not current_text:
        return {"status": "no_headlines", "archive_count": len(archive), "horizons": {}}
    if len(frame) < 100:
        return {"status": "need_market_history", "archive_count": len(archive), "horizons": {}}
    spot = float(frame["close"].iloc[-1])
    results = {}
    for horizon in HORIZONS:
        x, y = [], []
        closes = frame["close"].to_numpy(dtype=float)
        for index in sorted(documents):
            end = index + horizon
            if end >= len(closes) or index >= len(closes) - 1:
                continue
            x.append(documents[index])
            y.append(np.log(closes[end] / closes[index]))
        results[horizon] = _fit_horizon(x, y, current_text) if x else {
            "ready": False, "samples": 0, "required": MIN_TRAIN_SESSIONS
        }
        if results[horizon].get("ready"):
            row = results[horizon]
            row["expected_points"] = spot * row["return_pct"] / 100
            row["lower_points"] = spot * row["lower_pct"] / 100
            row["upper_points"] = spot * row["upper_pct"] / 100
    return {
        "status": "ready" if any(x.get("ready") for x in results.values()) else "warming_up",
        "spot": spot,
        "market_date": str(frame["date"].iloc[-1].date()),
        "archive_count": len(archive),
        "matched_sessions": len(documents),
        "horizons": results,
        "method": "Character n-gram TF-IDF + Ridge return regression + LogisticRegression direction classifier",
    }
