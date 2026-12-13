"""European option analytics under a constant-parameter lognormal model."""

from math import exp, log, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def black_scholes(spot, strike, years, rate, yield_rate, sigma, kind):
    discount_r = exp(-rate * years)
    discount_q = exp(-yield_rate * years)
    root_t = sqrt(years)
    d1 = (log(spot / strike) + (rate - yield_rate + sigma**2 / 2) * years) / (sigma * root_t)
    d2 = d1 - sigma * root_t
    sign = 1 if kind == "Call" else -1
    density = norm.pdf(d1)
    price = sign * (spot * discount_q * norm.cdf(sign * d1) - strike * discount_r * norm.cdf(sign * d2))
    theta = (-spot * discount_q * density * sigma / (2 * root_t)
             - sign * rate * strike * discount_r * norm.cdf(sign * d2)
             + sign * yield_rate * spot * discount_q * norm.cdf(sign * d1))
    return {
        "Price": max(0.0, price), "Delta": sign * discount_q * norm.cdf(sign * d1),
        "Gamma": discount_q * density / (spot * sigma * root_t),
        "Vega / vol point": spot * discount_q * density * root_t / 100,
        "Theta / calendar day": theta / 365,
        "Rho / rate point": sign * strike * years * discount_r * norm.cdf(sign * d2) / 100,
    }


def implied_volatility(spot, strike, years, rate, yield_rate, premium, kind):
    discounted_spot = spot * exp(-yield_rate * years)
    discounted_strike = strike * exp(-rate * years)
    lower = max(0.0, discounted_spot - discounted_strike) if kind == "Call" else max(0.0, discounted_strike - discounted_spot)
    upper = discounted_spot if kind == "Call" else discounted_strike
    if not lower < premium < upper:
        raise ValueError("Premium must be strictly inside the European arbitrage bounds.")
    def difference(sigma):
        return black_scholes(spot, strike, years, rate, yield_rate, sigma, kind)["Price"] - premium

    low, high = 1e-8, 10.0
    if difference(low) > 0 or difference(high) < 0:
        raise ValueError("Premium implies a volatility outside the supported numerical range.")
    return brentq(difference, low, high, xtol=1e-10)


def monte_carlo(spot, strike, years, rate, yield_rate, sigma, kind, paths, seed):
    """Use independent antithetic pairs when estimating standard errors."""
    if paths < 4 or paths % 2:
        raise ValueError("The path count must be even and at least four.")
    gaussian = np.random.default_rng(seed).standard_normal(paths // 2)
    normals = np.column_stack([gaussian, -gaussian])
    terminal = spot * np.exp((rate - yield_rate - sigma**2 / 2) * years + sigma * sqrt(years) * normals)
    sign = 1 if kind == "Call" else -1
    payoff = exp(-rate * years) * np.maximum(sign * (terminal - strike), 0)
    discounted_total_return = exp(-(rate - yield_rate) * years) * terminal

    def summarize(pair_samples):
        estimates = pair_samples.mean(axis=1)
        mean = estimates.mean()
        error = estimates.std(ddof=1) / sqrt(len(estimates))
        return mean, error, mean - 1.96 * error, mean + 1.96 * error

    return summarize(payoff), summarize(discounted_total_return)
