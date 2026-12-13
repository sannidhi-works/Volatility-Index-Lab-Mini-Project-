"""Volatility and direction forecasts with expanding, maturity-aware splits."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import TEXT_FEATURES, TRADING_DAYS

HAR = "HAR-RV"
GARCH = "GARCH(1,1)"
PRICE = "Price-only"
TEXT = "Text-only"
FUSED = "Price + text"
VARIANCE_FLOOR = 1e-8


@dataclass
class Evaluation:
    predictions: pd.DataFrame
    latest: pd.Series
    metrics: pd.DataFrame
    direction: pd.DataFrame


def _conditional_variance(returns, omega, alpha, beta):
    initial = max(np.var(returns[:20]), 1e-6)
    remaining, _ = lfilter([1], [1, -beta], omega + alpha * returns**2, zi=[beta * initial])
    return np.r_[initial, remaining]


def _fit_garch(returns):
    sample_variance = max(np.mean(returns**2), 1e-6)

    def parameters(values):
        scale, persistence, shock_share = values
        alpha = persistence * shock_share
        return scale * sample_variance * (1 - persistence), alpha, persistence - alpha

    def objective(values):
        variance = _conditional_variance(returns, *parameters(values))[:-1]
        return np.mean(np.log(variance) + returns**2 / variance)

    starting = [1, 0.94, 0.08]
    fit = minimize(objective, starting, method="L-BFGS-B",
                   bounds=[(0.02, 15), (0.001, 0.998), (0.001, 0.999)],
                   options={"maxiter": 120})
    return parameters(fit.x if fit.success else starting)


def _garch_prediction(returns, params, horizon):
    omega, alpha, beta = params
    variance = _conditional_variance(returns, omega, alpha, beta)[-1]
    total = variance
    for _ in range(1, horizon):
        variance = omega + (alpha + beta) * variance
        total += variance
    return total / horizon * TRADING_DAYS / 100**2


def qlike(actual, forecast):
    safe_actual = np.maximum(actual, VARIANCE_FLOOR)
    ratio = safe_actual / np.maximum(forecast, VARIANCE_FLOOR)
    return ratio - np.log(ratio) - 1


def dm_test(actual, base, fused, horizon, refit_interval):
    """Asymptotic two-sided DM test on QLIKE with a Bartlett HAC estimator."""
    difference = np.asarray(qlike(actual, base) - qlike(actual, fused))
    n = len(difference)
    if n < 30:
        return None
    lag = min(n - 1, max(horizon - 1, int(4 * (n / 100) ** (2 / 9))))
    centered = difference - difference.mean()
    long_run = centered @ centered / n
    for k in range(1, lag + 1):
        long_run += 2 * (1 - k / (lag + 1)) * (centered[k:] @ centered[:-k]) / n
    if long_run <= 1e-20:
        return None
    statistic = difference.mean() * np.sqrt(n / long_run)
    return {"DM statistic": statistic, "p-value": 2 * norm.sf(abs(statistic)),
            "HAC lags": lag, "Mean loss advantage": difference.mean(),
            "Refit interval": refit_interval}


def evaluate(frame, market_columns, horizon, refit_interval=35, holdout_fraction=0.30):
    """Evaluate forecasts as of each session close and compute the latest forecast."""
    if horizon not in (1, 5) or refit_interval < 1 or not 0 < holdout_fraction <= 1:
        raise ValueError("Use a 1- or 5-session horizon and a valid evaluation window.")
    target = frame["return_1"].pow(2).rolling(horizon).mean().shift(-horizon) * TRADING_DAYS
    future_return = frame["return_1"].rolling(horizon).sum().shift(-horizon)
    first = max(22 + horizon + 100, int(len(frame) * (1 - holdout_fraction)))
    historical_end = len(frame) - horizon
    if historical_end - first < 25:
        raise ValueError("The evaluation needs at least 25 completed forecast origins.")
    refit_origins = list(range(first, historical_end, refit_interval))
    # Include the latest close in a separate refit even when trailing labels are unavailable.
    endpoints = refit_origins[1:] + [historical_end, len(frame)]
    starts = refit_origins + [len(frame) - 1]
    variants = {PRICE: market_columns, TEXT: TEXT_FEATURES, FUSED: market_columns + TEXT_FEATURES}
    har_x = np.column_stack([np.ones(len(frame)), frame[["rv_1", "rv_5", "rv_22"]]])
    percentage_returns = frame["return_1"].to_numpy() * 100
    batches = []
    with threadpool_limits(limits=1):
        for start, end in zip(starts, endpoints):
            # A label from origin i is known at the close of i + horizon.
            training = np.arange(22, start - horizon + 1)
            origins = np.arange(start, end)
            observed = target.iloc[training].to_numpy()
            up = future_return.iloc[training].gt(0).to_numpy()
            output = pd.DataFrame(index=frame.index[origins])
            har_coef = np.linalg.lstsq(har_x[training], observed, rcond=None)[0]
            output[HAR] = har_x[origins] @ har_coef
            params = _fit_garch(percentage_returns[1:start + 1])
            output[GARCH] = [_garch_prediction(percentage_returns[1:i + 1], params, horizon) for i in origins]
            for variant, columns in variants.items():
                x = frame[columns]
                regressor = HistGradientBoostingRegressor(loss="poisson", max_iter=70, max_leaf_nodes=8,
                                                          min_samples_leaf=18, l2_regularization=0.05,
                                                          early_stopping=False, random_state=227)
                if observed.max() > 0:
                    regressor.fit(x.iloc[training], observed)
                    output[variant] = regressor.predict(x.iloc[origins])
                else:
                    output[variant] = VARIANCE_FLOOR
                if up.min() != up.max():
                    classifier = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                                             keep_empty_features=True),
                                               StandardScaler(), LogisticRegression(max_iter=300))
                    classifier.fit(x.iloc[training], up)
                    output[f"{variant} up"] = classifier.predict_proba(x.iloc[origins])[:, 1]
                else:
                    output[f"{variant} up"] = (up.sum() + 1) / (len(up) + 2)
            output["Historical up rate"] = (up.sum() + 1) / (len(up) + 2)
            batches.append(output)
    models = [HAR, GARCH, PRICE, TEXT, FUSED]
    predictions = pd.concat(batches)
    predictions[models] = predictions[models].clip(lower=VARIANCE_FLOOR)
    latest = predictions.iloc[-1]
    predictions = predictions.iloc[:-1].copy()
    predictions["Actual variance"] = target.reindex(predictions.index)
    predictions["Actual up"] = future_return.reindex(predictions.index).gt(0)
    actual = predictions["Actual variance"]
    rows = []
    for model in models:
        error = (np.sqrt(predictions[model]) - np.sqrt(actual)) * 100
        rows.append({"Model": model, "RMSE (vol points)": np.sqrt(np.mean(error**2)),
                     "MAE (vol points)": np.mean(np.abs(error)),
                     "QLIKE": qlike(actual, predictions[model]).mean()})
    direction_rows = []
    for model in ["Historical up rate", f"{PRICE} up", f"{TEXT} up", f"{FUSED} up"]:
        probability = predictions[model]
        observed = predictions["Actual up"]
        direction_rows.append({"Signal": model, "Accuracy": (probability.ge(0.5) == observed).mean(),
                               "Brier score": np.mean((probability - observed.astype(float))**2)})
    return Evaluation(predictions, latest, pd.DataFrame(rows).set_index("Model"),
                      pd.DataFrame(direction_rows).set_index("Signal"))


def volatility_backtest(frame, oneday, target_vol, cost_bps, exposure_cap):
    """Set exposure at the prior close, enter at the next open and exit at the close."""
    if "open" not in frame or frame["open"].isna().any():
        raise ValueError("Supply open prices for every market session to run the backtest.")
    next_intraday = (frame["close"] / frame["open"] - 1).shift(-1).reindex(oneday.index)
    actual_sessions = frame.index.to_series().shift(-1).reindex(oneday.index)
    weights = pd.DataFrame(index=oneday.index)
    weights["Constant exposure"] = min(1.0, exposure_cap)
    weights[PRICE] = (target_vol / np.sqrt(oneday[PRICE])).clip(upper=exposure_cap)
    weights[FUSED] = (target_vol / np.sqrt(oneday[FUSED])).clip(upper=exposure_cap)
    round_trip_cost = (2 + next_intraday) * cost_bps * 1e-4
    returns = weights.mul(next_intraday - round_trip_cost, axis=0)
    if (returns <= -1).any().any():
        raise ValueError("A modeled position lost 100% or more. Reduce exposure or check the input prices.")
    returns.index = actual_sessions.to_numpy()
    equity = (1 + returns).cumprod()
    drawdown = equity / equity.cummax().clip(lower=1) - 1
    standard = returns.std()
    summary = pd.DataFrame({
        "Net cumulative return": equity.iloc[-1] - 1,
        "Annualized volatility": standard * np.sqrt(TRADING_DAYS),
        "Worst drawdown": drawdown.min(),
        "Sharpe (zero cash rate)": returns.mean() / standard.replace(0, np.nan) * np.sqrt(TRADING_DAYS),
        "Mean exposure": weights.mean(),
    })
    return equity, summary
