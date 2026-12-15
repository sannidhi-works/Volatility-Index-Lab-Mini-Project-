"""Fetch short, attributed market-news RSS items for the static Pages build."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "news.json"
FEEDS = [
    {"source": "Business Standard Hindi · Markets", "language": "Hindi",
     "url": "https://hindi.business-standard.com/rss/markets/stock-market.xml"},
    {"source": "Business Standard Hindi · Economy", "language": "Hindi",
     "url": "https://hindi.business-standard.com/rss/economy.xml"},
    {"source": "BBC Hindi", "language": "Hindi",
     "url": "https://feeds.bbci.co.uk/hindi/rss.xml"},
    {"source": "Aaj Tak Hindi", "language": "Hindi",
     "url": "https://www.aajtak.in/rssfeeds?id=home"},
    {"source": "Business Standard · Markets", "language": "English",
     "url": "https://www.business-standard.com/rss/markets-106.rss"},
    {"source": "Mint · Markets", "language": "English",
     "url": "https://www.livemint.com/rss/markets"},
    {"source": "CNBC Market Insider", "language": "English",
     "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20409666"},
    {"source": "Zee Business", "language": "English",
     "url": "https://www.zeebiz.com/latest.xml"},
]


class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def clean(value, limit):
    parser = TextOnly()
    parser.feed(value or "")
    text = re.sub(r"\s+", " ", unescape(" ".join(parser.parts))).strip()
    return text[:limit]


def local_name(tag):
    return tag.rsplit("}", 1)[-1].lower()


def child_text(node, names):
    for child in node:
        if local_name(child.tag) in names and child.text:
            return child.text.strip()
    return ""


def item_link(node):
    for child in node:
        if local_name(child.tag) == "link":
            href = child.attrib.get("href")
            if href:
                return href.strip()
            if child.text:
                return child.text.strip()
    return ""


def published(value):
    if not value:
        return ""
    try:
        stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return ""
    return stamp.astimezone(timezone.utc).isoformat(timespec="minutes")


def fetch(feed):
    request = urllib.request.Request(
        feed["url"],
        headers={"User-Agent": "NIFTY-Volatility-Lab/1.0 (RSS headline reader)"},
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        payload = response.read(2_500_000)
    root = ET.fromstring(payload)
    nodes = [node for node in root.iter() if local_name(node.tag) in ("item", "entry")]
    records = []
    for node in nodes[:18]:
        title = clean(child_text(node, {"title"}), 280)
        link = item_link(node)
        summary = clean(child_text(node, {"description", "summary", "encoded", "content"}), 520)
        date = child_text(node, {"pubdate", "published", "updated", "date"})
        if title and link.startswith("https://"):
            records.append({
                "source": feed["source"],
                "language": feed["language"],
                "title": title,
                "summary": summary,
                "link": link,
                "published_at": published(date),
            })
    return records


def main():
    items = []
    errors = []
    for feed in FEEDS:
        try:
            items.extend(fetch(feed))
        except Exception as error:
            errors.append({"source": feed["source"], "error": str(error)[:180]})
    seen = set()
    unique = []
    for item in items:
        key = item["link"] or item["title"].casefold()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    unique.sort(key=lambda item: item["published_at"], reverse=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "items": unique[:48],
        "feed_errors": errors,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Collected {len(unique[:48])} RSS headlines; {len(errors)} feed(s) unavailable.")


if __name__ == "__main__":
    main()
