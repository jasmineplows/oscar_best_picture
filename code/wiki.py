"""Small cached Wikipedia API client used by fetch_data.py.

Every page is fetched through the MediaWiki parse API (with a descriptive
User-Agent) and cached verbatim under data/raw/ so the pipeline is reproducible
offline. Provenance (resolved URL, revision id, fetch date) is recorded in
FETCH_LOG and written to data/sources.json by fetch_data.py.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
API = "https://en.wikipedia.org/w/api.php"
UA = "OscarBestPictureResearch/1.0 (reproducible research data pipeline; python-requests)"
FETCH_LOG: dict[str, dict] = {}


def _slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")


def page_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")


def fetch(title: str, kind: str = "html", refresh: bool = False) -> str:
    """Return parsed HTML (kind='html') or wikitext (kind='wikitext'); cached in data/raw."""
    ext = "html" if kind == "html" else "wiki"
    path = RAW / f"{_slug(title)}.{ext}"
    meta_path = RAW / f"{_slug(title)}.{ext}.meta.json"
    if path.exists() and not refresh:
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    else:
        prop = "text" if kind == "html" else "wikitext"
        params = dict(action="parse", page=title, prop=prop + "|revid", redirects=1,
                      format="json", formatversion=2)
        r = None
        for attempt in range(4):
            r = requests.get(API, params=params, headers={"User-Agent": UA}, timeout=60)
            if r.status_code == 200:
                break
            time.sleep(2 * (attempt + 1))
        r.raise_for_status()
        js = r.json()
        if "error" in js:
            raise RuntimeError(f"{title}: {js['error']}")
        p = js["parse"]
        path.write_text(p[prop], encoding="utf-8")
        meta = dict(requested_title=title, resolved_title=p["title"], revid=p.get("revid"),
                    fetched=date.today().isoformat())
        meta_path.write_text(json.dumps(meta, indent=1))
        time.sleep(0.3)
    url = page_url(meta.get("resolved_title", title))
    FETCH_LOG[url] = dict(url=url, revid=meta.get("revid"), fetch_date=meta.get("fetched"),
                          api=API, cache_file=str(path.relative_to(ROOT)))
    return path.read_text(encoding="utf-8")
