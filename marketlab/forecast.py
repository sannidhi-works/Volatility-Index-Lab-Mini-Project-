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


def volatility_backtest(frame, forecasts, target_vol, cost_bps, exposure_cap):
    """Compare simple intraday NIFTY exposure rules using only prior-close information.

    Signals are observed at session t close and applied to session t+1 open-to-close
    returns. Overnight gaps are intentionally excluded from every strategy.
    """
    if "open" not in frame or frame["open"].isna().any():
        raise ValueError("Upload valid Open and Close values for every market session to run this backtest.")
    if "close" not in frame or frame["close"].isna().any():
        raise ValueError("Upload valid Close values for every market session to run this backtest.")
    if PRICE not in forecasts:
        raise ValueError("The market-only volatility forecast is not available for this backtest.")
    if target_vol <= 0 or cost_bps < 0 or exposure_cap <= 0:
        raise ValueError("Risk target and exposure cap must be positive; transaction costs cannot be negative.")

    dates = forecasts.index.intersection(frame.index)
    if len(dates) < 25:
        raise ValueError("At least 25 usable forecast dates are needed for this backtest.")

    # Use the next session's intraday move; no same-day information leaks into the signal.
    intraday_return = frame["close"].div(frame["open"]).sub(1)
    next_return = intraday_return.shift(-1).reindex(dates)
    next_session = pd.Series(frame.index, index=frame.index).shift(-1).reindex(dates)
    valid = next_return.notna() & next_session.notna()
    dates = dates[valid.to_numpy()]
    next_return = next_return.loc[dates]
    next_session = next_session.loc[dates]
    if len(dates) < 25:
        raise ValueError("Not enough complete next-session Open/Close observations to compare strategies.")

    close = frame["close"].astype(float)
    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    trend_on = (close.gt(sma20) & sma20.gt(sma50)).reindex(dates).fillna(False).astype(float)

    predicted_sigma = np.sqrt(forecasts.loc[dates, PRICE].clip(lower=1e-8))
    vol_exposure = (target_vol / predicted_sigma).clip(lower=0, upper=exposure_cap)

    weights = pd.DataFrame(index=dates)
    weights["Always long (intraday)"] = 1.0
    weights["20/50 trend filter"] = trend_on
    weights["Volatility-targeted exposure"] = vol_exposure
    weights["Trend + volatility sizing"] = trend_on * vol_exposure

    gross = pd.Series(next_return.to_numpy(dtype=float), index=dates)
    round_trip_cost = 2 * cost_bps * 1e-4
    net_returns = weights.mul(gross, axis=0) - weights * round_trip_cost
    if (net_returns <= -1).any().any():
        raise ValueError("A modeled strategy lost 100% or more in one session. Check the input prices and exposure cap.")

    next_session.index = dates
    net_returns.index = pd.DatetimeIndex(next_session.to_numpy())
    weights.index = net_returns.index
    equity = (1 + net_returns).cumprod()
    drawdown = equity.div(equity.cummax().clip(lower=1)) - 1
    rows = []
    for strategy in weights.columns:
        returns = net_returns[strategy]
        active = weights[strategy].gt(0)
        standard = returns.std(ddof=1)
        rows.append({
            "Strategy": strategy,
            "Net return (%)": (equity[strategy].iloc[-1] - 1) * 100,
            "Annualized volatility (%)": standard * np.sqrt(252) * 100 if pd.notna(standard) else 0.0,
            "Maximum drawdown (%)": drawdown[strategy].min() * 100,
            "Sharpe ratio (rough)": (returns.mean() / standard * np.sqrt(252)) if pd.notna(standard) and standard > 0 else np.nan,
            "Winning active sessions (%)": (returns.loc[active].gt(0).mean() * 100) if active.any() else np.nan,
            "Average exposure (%)": weights[strategy].mean() * 100,
            "Active sessions": int(active.sum()),
        })
    summary = pd.DataFrame(rows).set_index("Strategy")
    details = pd.DataFrame({
        "Next-session intraday return (%)": gross.to_numpy() * 100,
        "Always long exposure": weights["Always long (intraday)"].to_numpy(),
        "Trend filter exposure": weights["20/50 trend filter"].to_numpy(),
        "Volatility-targeted exposure": weights["Volatility-targeted exposure"].to_numpy(),
        "Trend + volatility exposure": weights["Trend + volatility sizing"].to_numpy(),
    }, index=net_returns.index)
    return equity, summary, details
