"""Normalize official NSE reports that the user has downloaded."""

import csv
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import pandas as pd

NSE_REPORTS = "https://www.nseindia.com/all-reports"
NSE_INDEX_HISTORY = "https://www.niftyindices.com/reports/historical-data"
MAX_REPORT_MB = 32
MAX_REPORT_BYTES = MAX_REPORT_MB * 1024 * 1024
MAX_REPORT_BATCH_MB = 64
MAX_REPORT_BATCH_BYTES = MAX_REPORT_BATCH_MB * 1024 * 1024
MAX_REPORTS = 4000

INDEX_COLUMNS = {
    "Index Date": "date",
    "Open Index Value": "open",
    "Closing Index Value": "close",
    "Volume": "volume",
}
INDEX_HISTORY_COLUMNS = {"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close"}
OPTION_COLUMNS = {
    "TradDt": "session",
    "XpryDt": "expiry",
    "FininstrmActlXpryDt": "actual_expiry",
    "TckrSymb": "underlying",
    "OptnTp": "side",
    "StrkPric": "strike",
    "FinInstrmNm": "contract",
    "ClsPric": "close",
    "SttlmPric": "settlement",
    "UndrlygPric": "spot",
    "TtlTradgVol": "volume",
    "OpnIntrst": "open_interest",
}
REQUIRED_OPTIONS = {"TradDt", "XpryDt", "TckrSymb", "OptnTp", "StrkPric", "ClsPric"}


def _csv_files(data, source, accept=None):
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError(f"{source} exceeds {MAX_REPORT_MB} MB.")
    if not data.startswith(b"PK"):
        handle = BytesIO(data)
        yield source, handle if accept is None or accept(handle) else None
        return
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = [item for item in archive.infolist()
                       if not item.is_dir() and item.filename.lower().endswith(".csv")]
            if not entries or len(entries) > MAX_REPORTS:
                raise ValueError(f"{source} must contain between 1 and {MAX_REPORTS:,} CSVs.")
            remaining = MAX_REPORT_BATCH_BYTES
            for item in entries:
                with archive.open(item) as handle:
                    if accept is not None and not accept(handle):
                        yield item.filename, None
                        continue
                    remaining -= item.file_size
                    if remaining < 0:
                        raise ValueError(f"The selected CSVs in {source} expand beyond {MAX_REPORT_BATCH_MB} MB.")
                    yield item.filename, handle
    except (BadZipFile, NotImplementedError, RuntimeError) as error:
        raise ValueError(f"{source} is an unreadable ZIP archive.") from error


def _read_chunks(handle, columns):
    with pd.read_csv(handle, encoding="utf-8-sig", dtype=str, chunksize=20_000,
                     usecols=lambda col: col.strip() in columns) as rows:
        for chunk in rows:
            chunk.columns = chunk.columns.str.strip()
            yield chunk


def _index_layout(columns):
    if {"Index Name", *INDEX_COLUMNS}.issubset(columns):
        return INDEX_COLUMNS, "%d-%m-%Y"
    if {"Index Name", "Date", "Open", "Close"}.issubset(columns):
        return INDEX_HISTORY_COLUMNS, "mixed"
    return None


def _is_index_csv(handle):
    # NSE's supported exports use a single, short CSV header line.
    line = handle.readline(8192)
    if not line or len(line) == 8192:
        return False
    try:
        columns = [column.strip() for column in next(csv.reader([line.decode("utf-8-sig")]))]
    except (UnicodeDecodeError, csv.Error):
        return False
    if _index_layout(columns) is None:
        return False
    handle.seek(0)
    return True


def _number(series):
    values = series.astype("string").str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(values, errors="coerce")


def _deduplicate(frame, keys, label):
    distinct = frame.drop_duplicates()
    if distinct.duplicated(keys).any():
        raise ValueError(f"Conflicting {label} rows share the same date or contract. Use one final report per session.")
    return distinct


def normalize_index_reports(reports):
    """Read daily snapshots and historical exports, aligning India VIX by date."""
    sessions, volatility = [], []
    supported = {"Index Name", *INDEX_COLUMNS, *INDEX_HISTORY_COLUMNS}
    count = 0
    ignored = 0
    for source, data in reports:
        for name, handle in _csv_files(data, source, accept=_is_index_csv):
            count += 1
            if count > MAX_REPORTS:
                raise ValueError(f"Use up to {MAX_REPORTS:,} NSE index reports per import.")
            if handle is None:
                ignored += 1
                continue
            for raw in _read_chunks(handle, supported):
                rename, date_format = _index_layout(raw.columns)
                raw = raw.rename(columns=rename)
                for optional_column in ("volume", "high", "low"):
                    if optional_column not in raw:
                        raw[optional_column] = pd.NA
                index = raw["Index Name"].str.strip().str.casefold()
                nse = raw.loc[index.isin(["nifty 50", "india vix"])].copy()
                if nse.empty:
                    continue
                nse["date"] = pd.to_datetime(nse["date"].str.strip(), format=date_format,
                                               dayfirst=True).dt.strftime("%Y-%m-%d")
                if nse["date"].isna().any():
                    raise ValueError(f"{name} contains an index row without a trading date.")
                for col in ("open", "high", "low", "close", "volume"):
                    nse[col] = _number(nse[col])
                sessions.append(nse.loc[index.eq("nifty 50"), ["date", "open", "high", "low", "close", "volume"]])
                volatility.append(nse.loc[index.eq("india vix"), ["date", "close"]].rename(columns={"close": "vix"}))
    if not sessions or all(part.empty for part in sessions):
        raise ValueError(
            "No NIFTY 50 history was found in these files. "
            "Upload the Nifty 50 Historical Index Data CSV or an NSE Daily Snapshot CSV."
        )
    market = pd.concat(sessions, ignore_index=True).groupby("date", as_index=False)
    if market.nunique()[["open", "high", "low", "close", "volume"]].gt(1).any().any():
        raise ValueError("Conflicting NIFTY values were found for the same session.")
    market = market.first()
    vix = _deduplicate(pd.concat(volatility, ignore_index=True), ["date"], "India VIX")
    market = market.merge(vix, on="date", how="left", validate="one_to_one").sort_values("date").reset_index(drop=True)
    market.attrs["ignored_reports"] = ignored
    return market


def read_option_reports(source, data):
    """Read final UDiFF F&O files and keep NIFTY calls and puts with their EOD marks."""
    chains = []
    for name, handle in _csv_files(data, source):
        for raw in _read_chunks(handle, OPTION_COLUMNS):
            if not REQUIRED_OPTIONS.issubset(raw):
                raise ValueError(f"{name} is missing columns from the NSE final F&O UDiFF bhavcopy.")
            raw = raw.rename(columns=OPTION_COLUMNS)
            mask = raw["underlying"].str.strip().str.upper().eq("NIFTY") & raw["side"].str.strip().isin(["CE", "PE"])
            options = raw.loc[mask].copy()
            if options.empty:
                continue
            if "actual_expiry" in options:
                actual = options.pop("actual_expiry").str.strip().replace("", pd.NA)
                options["expiry"] = actual.fillna(options["expiry"])
            for col in ("session", "expiry"):
                options[col] = pd.to_datetime(options[col].str.strip(), format="%Y-%m-%d")
            for col in ("strike", "close", "settlement", "spot", "volume", "open_interest"):
                options[col] = _number(options[col]) if col in options else pd.NA
            if "contract" not in options:
                options["contract"] = pd.NA
            chains.append(options)
    if not chains or all(part.empty for part in chains):
        raise ValueError("The bhavcopy contains no NIFTY calls or puts.")
    chain = pd.concat(chains, ignore_index=True)
    chain = chain.loc[chain["strike"].gt(0) & chain["expiry"].ge(chain["session"])].copy()
    if chain.empty:
        raise ValueError("The bhavcopy contains no NIFTY options with usable strikes and expiry dates.")
    keys = ["session", "expiry", "strike", "side"]
    return _deduplicate(chain, keys, "NIFTY option").sort_values(keys).reset_index(drop=True)
