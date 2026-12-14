"""Explore official end-of-day NIFTY option reports in Streamlit."""

from math import isfinite
import sys

import pandas as pd
import streamlit as st

from .nse import MAX_REPORT_MB, NSE_REPORTS, read_option_reports
from .options import implied_volatility


@st.cache_data(max_entries=3)
def _load_chain(filename, data):
    return read_option_reports(filename, data)


def render_nse_reports():
    st.subheader("NSE end-of-day option chain")
    st.write("Upload an NSE **F&O UDiFF Common Bhavcopy Final** CSV or ZIP to inspect NIFTY calls and puts.")
    st.caption("Exchange closing and settlement prices are shown with volume and open interest.")
    st.link_button("Download official NSE reports", NSE_REPORTS)
    report = st.file_uploader("NSE F&O bhavcopy", type=["csv", "zip"], max_upload_size=MAX_REPORT_MB)
    if report is None:
        return
    try:
        options = _load_chain(report.name, report.getvalue())
    except (ValueError, TypeError) as error:
        st.error(str(error))
        return
    left, right = st.columns(2)
    sessions = sorted(options["session"].unique(), reverse=True)
    session = left.selectbox("Trading session", sessions, format_func=lambda value: f"{value:%d %b %Y}")
    trading_day = options.loc[options["session"].eq(session)]
    expiries = sorted(trading_day["expiry"].unique())
    expiry = right.selectbox("Expiry", expiries, format_func=lambda value: f"{value:%d %b %Y}")
    contracts = trading_day.loc[trading_day["expiry"].eq(expiry)].copy()
    reported_spots = pd.to_numeric(contracts["spot"], errors="coerce").dropna()
    reported_spots = reported_spots.loc[reported_spots.gt(0) & reported_spots.map(isfinite)]
    if not reported_spots.empty:
        st.metric("NIFTY underlying from report", f"{reported_spots.median():,.2f} pts")
    fields = {"close": "Option premium close (₹/unit)", "settlement": "Option settlement (₹/unit)", "volume": "Volume",
              "open_interest": "Open interest"}
    table = pd.concat([
        contracts.loc[contracts["side"].eq(side)].set_index("strike")[list(fields)].rename(
            columns={field: f"{name} {label}" for field, label in fields.items()}
        )
        for side, name in (("CE", "Call"), ("PE", "Put"))
    ], axis=1).sort_index().rename_axis("Strike (index points)")
    st.dataframe(table)
    if sys.platform != "emscripten":
        st.download_button("Download filtered chain", table.to_csv().encode(),
                           f"nifty-options-{session:%Y-%m-%d}-{expiry:%Y-%m-%d}.csv", mime="text/csv")

    days = (expiry - session).days
    if days <= 0:
        return
    traded = contracts.loc[contracts["volume"].gt(0) & contracts["close"].gt(0)]
    if traded.empty:
        return
    with st.expander("Calculate implied volatility from a closing price"):
        # Stable contract IDs preserve the user's selection across cosmetic rerenders.
        rows = list(traded.itertuples(index=False))
        chosen = st.selectbox("Traded contract", range(len(rows)),
                              format_func=lambda i: f"{rows[i].strike:,.2f} {rows[i].side} · ₹{rows[i].close:,.2f}")
        contract = rows[chosen]
        if pd.isna(contract.spot) or not isfinite(contract.spot) or contract.spot <= 0:
            st.info("This contract needs a positive underlying price from the bhavcopy to calculate IV.")
            return
        c1, c2 = st.columns(2)
        rate = c1.number_input("Risk-free rate (%)", -10.0, 35.0, 6.5) / 100
        yield_rate = c2.number_input("Dividend yield (%)", 0.0, 35.0, 1.2) / 100
        kind = "Call" if contract.side == "CE" else "Put"
        try:
            iv = implied_volatility(contract.spot, contract.strike, days / 365, rate, yield_rate, contract.close, kind)
        except ValueError as error:
            st.info(str(error))
        else:
            st.metric("Annualized implied volatility", f"{iv:.2%}")
