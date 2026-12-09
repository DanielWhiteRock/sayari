"""Download the held-out test documents listed in data/heldout/sources.json.

    uv run python -I scripts/fetch_heldout.py

Each source becomes data/heldout/documents/<name>.txt: an excerpt of at most MAX_CHARS
characters cut at a sentence end. The files are data from the web, not trusted input:
nothing here executes them, and the pipeline treats them like any submitted document.
Existing files are kept, so the test set stays the same from run to run.
"""

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = ROOT / "data" / "heldout"
MAX_CHARS = 1500
AGENT = "docpipe-eval/0.1"
PAUSE_SECONDS = 5
REGISTER = (
    "https://www.federalregister.gov/api/v1/documents.json?per_page=20&order=oldest"
    "&conditions[type][]=NOTICE&conditions[publication_date][year]=2024"
    "&conditions[term]=meeting"
)


def get(url: str) -> str:
    if not url.startswith("https://"):
        raise ValueError(f"only https sources are allowed: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        body: bytes = response.read(20_000_000)
    return body.decode("utf-8", errors="replace")


def mediawiki(source: dict[str, Any]) -> str:
    query = urllib.parse.urlencode(
        {
            "action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
            "redirects": 1, "titles": source["title"],
        }
    )  # fmt: skip
    pages = json.loads(get(f"https://{source['site']}/w/api.php?{query}"))["query"]["pages"]
    extract: str = next(iter(pages.values()))["extract"]
    return extract


def arxiv(source: dict[str, Any]) -> str:
    feed = get(f"https://export.arxiv.org/api/query?id_list={source['id']}")
    entry = feed[feed.index("<entry>") :]
    title = re.search(r"<title>(.*?)</title>", entry, re.S)
    summary = re.search(r"<summary>(.*?)</summary>", entry, re.S)
    names = re.findall(r"<name>(.*?)</name>", entry)
    published = re.search(r"<published>(\d{4}-\d{2}-\d{2})", entry)
    if not (title and summary and published):
        raise ValueError(f"unexpected arXiv answer for {source['id']}")
    head = f"{title.group(1)}\n\nBy {', '.join(names)}. Submitted on {published.group(1)}."
    return f"{head}\n\n{summary.group(1)}"


def federal_register(source: dict[str, Any]) -> str:
    item = json.loads(get(REGISTER))["results"][source["index"]]
    agencies = ", ".join(a.get("name") or a.get("raw_name", "") for a in item["agencies"])
    lines = [item["title"], f"Agency: {agencies}. Published {item['publication_date']}."]
    return "\n\n".join([*lines, item.get("abstract") or "", item.get("excerpts") or ""])


def text(source: dict[str, Any]) -> str:
    body = get(source["url"])
    return body[body.index(source["anchor"]) :][: MAX_CHARS * 4]


def tidy(raw: str) -> str:
    """Unwrap hard-wrapped lines, drop markup leftovers, and cut at a sentence end."""
    raw = re.sub(r"<[^>]{1,80}>", "", raw.replace("\r\n", "\n").replace("\x00", ""))
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", raw)]
    body = "\n\n".join(p for p in paragraphs if p)
    if len(body) <= MAX_CHARS:
        return body.strip()
    cut = body[:MAX_CHARS]
    end = max(cut.rfind(". "), cut.rfind(".\n"), cut.rfind('." '))
    return cut[: end + 1].strip() if end > MAX_CHARS // 2 else cut.strip()


KINDS = {"mediawiki": mediawiki, "arxiv": arxiv, "federal_register": federal_register, "text": text}


def main() -> int:
    target = HELDOUT / "documents"
    target.mkdir(parents=True, exist_ok=True)
    failed = 0
    for source in json.loads((HELDOUT / "sources.json").read_text(encoding="utf-8")):
        path = target / f"{source['name']}.txt"
        if path.exists():
            continue
        time.sleep(PAUSE_SECONDS)  # public APIs limit the request rate
        try:
            body = tidy(KINDS[source["kind"]](source))
        except Exception as error:
            failed += 1
            print(f"FAILED {source['name']}: {type(error).__name__}: {error}")
            continue
        path.write_text(body + "\n", encoding="utf-8")
        print(f"{source['name']}: {len(body)} characters")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
