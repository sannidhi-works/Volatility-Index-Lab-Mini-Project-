"""Append current RSS headlines to a durable, deduplicated research archive."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEED = ROOT / "news.json"
ARCHIVE = ROOT / "news_archive.jsonl"
MAX_AGE = timedelta(days=540)
MAX_ROWS = 60000


def main():
    try:
        payload = json.loads(FEED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("No current news feed to archive.")
        return
    existing = {}
    if ARCHIVE.exists():
        for line in ARCHIVE.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                key = row.get("link") or (row.get("published_at", "") + "|" + row.get("title", "").casefold())
                existing[key] = row
            except (ValueError, TypeError):
                continue
    now = datetime.now(timezone.utc)
    cutoff = now - MAX_AGE
    for item in payload.get("items", []):
        published = item.get("published_at")
        title = str(item.get("title", "")).strip()
        if not published or not title:
            continue
        try:
            stamp = datetime.fromisoformat(published.replace("Z", "+00:00"))
            if stamp.tzinfo is None or stamp < cutoff or stamp > now + timedelta(minutes=10):
                continue
        except ValueError:
            continue
        row = {
            "published_at": stamp.astimezone(timezone.utc).isoformat(timespec="minutes"),
            "headline": title[:280],
            "summary": str(item.get("summary", ""))[:520],
            "source": str(item.get("source", "RSS"))[:100],
            "language": str(item.get("language", "Unknown"))[:30],
            "link": str(item.get("link", ""))[:1000],
            "archived_at": now.isoformat(timespec="minutes"),
        }
        key = row["link"] or (row["published_at"] + "|" + title.casefold())
        existing.setdefault(key, row)
    rows = sorted(existing.values(), key=lambda x: x.get("published_at", ""))[-MAX_ROWS:]
    ARCHIVE.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"News archive contains {len(rows)} deduplicated headlines.")


if __name__ == "__main__":
    main()
