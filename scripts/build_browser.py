"""Package the Streamlit app for browser execution and static hosting."""

import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    names = [
        "app.py", "README.md", "render.yaml", "requirements.txt", "requirements-nlp.txt",
        ".gitignore", ".python-version", ".streamlit/config.toml", ".github/workflows/pages.yml",
        "browser/index.html", "news.json", "news_archive.jsonl",
    ]
    news_path = root / "news.json"
    if not news_path.exists():
        news_path.write_text(json.dumps({"updated_at": "No scheduled feed refresh yet", "items": [], "feed_errors": []}), encoding="utf-8")
    archive_path = root / "news_archive.jsonl"
    if not archive_path.exists():
        archive_path.write_text("", encoding="utf-8")
    paths = [root / name for name in names]
    paths.extend(sorted((root / "marketlab").glob("*.py")))
    paths.extend(sorted((root / "scripts").glob("*.py")))
    files = {path.relative_to(root).as_posix(): path.read_text(encoding="utf-8") for path in paths}
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "browser/index.html", args.output / "index.html")
    (args.output / "app-files.json").write_text(json.dumps(files, ensure_ascii=False), encoding="utf-8")
    with ZipFile(args.output / "market-volatility.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name, contents in files.items():
            archive.writestr(f"market-volatility/{name}", contents)
    (args.output / ".nojekyll").touch()


if __name__ == "__main__":
    main()
