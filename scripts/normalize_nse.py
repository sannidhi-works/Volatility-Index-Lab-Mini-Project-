"""Build a NIFTY forecast CSV from previously downloaded NSE index reports."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketlab.nse import MAX_REPORT_BYTES, MAX_REPORT_MB, normalize_index_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="NSE Daily Snapshot CSV or ZIP files")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output market CSV")
    args = parser.parse_args()
    try:
        for path in args.reports:
            if path.resolve() == args.output.resolve():
                raise ValueError("Choose an output path different from the reports.")
            if path.stat().st_size > MAX_REPORT_BYTES:
                raise ValueError(f"{path.name} exceeds {MAX_REPORT_MB} MB.")
        reports = ((path.name, path.read_bytes()) for path in args.reports)
        market = normalize_index_reports(reports)
        market.to_csv(args.output, index=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(market):,} NIFTY sessions to {args.output}")


if __name__ == "__main__":
    main()
