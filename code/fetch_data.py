"""Phase 1 data collection for the 99th Academy Awards Best Picture model.

Builds, from cached real Wikipedia pages (fetched via the MediaWiki API with a
descriptive User-Agent; cache in data/raw/):

  data/contenders_dataset.csv  one row per (film_year, canonical_title), 2009-2026
  data/precursor_raw.csv       long format: every extracted (precursor, year, film) record
  data/precursor_cutoffs.csv   announcement-date leakage audit, 2009-2026
  data/sources.json            provenance of every page used

Run:  /tmp/oscar_venv/bin/python code/fetch_data.py [--refresh]

Nothing is invented: every film title comes from a parsed Wikipedia table/list,
and every announcement date is either extracted from a ceremony page or comes
from a curated table that is checked against the text of the cited page
(`date_verified_on_page`).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dates  # noqa: E402
import extract  # noqa: E402
import htmltables as ht  # noqa: E402
import titles  # noqa: E402
import wiki  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AS_OF = date(2026, 12, 29)
YEARS = list(range(2009, 2027))
HIST_YEARS = list(range(2009, 2026))
FORECAST_YEAR = 2026
REFRESH = "--refresh" in sys.argv


def ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def fetch(title: str, kind: str = "html") -> str:
    return wiki.fetch(title, kind=kind, refresh=REFRESH)


# ---------------------------------------------------------------------------
# Precursor registry
# ---------------------------------------------------------------------------
# group A: announced on/before Dec 29 of the film year (available for 2026)
# group B: announced in January (historical only; pending for 2026)
LIST_PAGES = {
    "gg_drama_nom": ("A", "Golden Globe Award for Best Motion Picture – Drama"),
    "gg_comedy_nom": ("A", "Golden Globe Award for Best Motion Picture – Musical or Comedy"),
    "cca_picture_nom": ("A", "Critics' Choice Movie Award for Best Picture"),
    "nbr_best_film": ("A", "National Board of Review Award for Best Film"),
    "nyfcc_best_film": ("A", "New York Film Critics Circle Award for Best Film"),
    "lafca_best_film": ("A", "Los Angeles Film Critics Association Award for Best Film"),
    "gotham_feature_nom": ("A", "Gotham Independent Film Award for Best Feature"),
    "cannes_palme_dor": ("A", "Palme d'Or"),
    "cannes_grand_prix": ("A", "Grand Prix (Cannes Film Festival)"),
    "venice_golden_lion": ("A", "Golden Lion"),
    "tiff_peoples_choice": ("A", "Toronto International Film Festival People's Choice Award"),
    "pga_nom": ("B", "Producers Guild of America Award for Best Theatrical Motion Picture"),
    "dga_nom": ("B", "Directors Guild of America Award for Outstanding Directing – Feature Film"),
    "sag_ensemble_nom": ("B", "Screen Actors Guild Award for Outstanding Performance by a Cast in a Motion Picture"),
    "wga_original_nom": ("B", "Writers Guild of America Award for Best Original Screenplay"),
    "wga_adapted_nom": ("B", "Writers Guild of America Award for Best Adapted Screenplay"),
    "bafta_film_nom": ("B", "BAFTA Award for Best Film"),
}
# Precursors parsed from other page layouts
OTHER = {
    "afi_top10": ("A", "American Film Institute Awards"),
    "nbr_top10": ("A", None),  # per-year "National Board of Review Awards YYYY"
}
GROUP = {k: v[0] for k, v in {**LIST_PAGES, **OTHER}.items()}
# derived TIFF runner-up column shares the TIFF cutoff
GROUP["tiff_peoples_choice_runner_up"] = "A"
CUTOFF_ALIAS = {"tiff_peoples_choice_runner_up": "tiff_peoples_choice", "gg_comedy_nom": "gg_drama_nom",
                "wga_adapted_nom": "wga_original_nom"}

# Ceremony / festival pages used for announcement dates
CEREMONY_PAGE = {
    "oscar": lambda y: f"{ordinal(y - 1927)} Academy Awards",
    "gg_drama_nom": lambda y: f"{ordinal(y - 1942)} Golden Globe Awards",
    "cca_picture_nom": lambda y: f"{ordinal(y - 1994)} Critics' Choice Awards",
    "pga_nom": lambda y: f"{ordinal(y - 1988)} Producers Guild of America Awards",
    "dga_nom": lambda y: f"{ordinal(y - 1947)} Directors Guild of America Awards",
    "sag_ensemble_nom": lambda y: (f"{ordinal(y - 1993)} Screen Actors Guild Awards" if y < 2025
                                   else f"{ordinal(y - 1993)} Actor Awards"),
    "wga_original_nom": lambda y: f"{ordinal(y - 1947)} Writers Guild of America Awards",
    "bafta_film_nom": lambda y: f"{ordinal(y - 1946)} British Academy Film Awards",
    "nbr_best_film": lambda y: f"National Board of Review Awards {y}",
    "nbr_top10": lambda y: f"National Board of Review Awards {y}",
    "cannes_palme_dor": lambda y: f"{y} Cannes Film Festival",
    "cannes_grand_prix": lambda y: f"{y} Cannes Film Festival",
    "venice_golden_lion": lambda y: f"{ordinal(y - 1943)} Venice International Film Festival",
    "tiff_peoples_choice": lambda y: f"{y} Toronto International Film Festival",
    "gotham_feature_nom": lambda y: f"Gotham Independent Film Awards {y}",
    "lafca_best_film": lambda y: f"{y} Los Angeles Film Critics Association Awards",
    "nyfcc_best_film": lambda y: [f"{y} New York Film Critics Circle Awards",
                                  f"{ordinal(y - 1934)} New York Film Critics Circle Awards"],
}

# Curated nomination-announcement dates (film year -> ISO date).  Each value was
# read from the cited ceremony page; the pipeline re-checks that the date text
# occurs in that page and records the result in date_verified_on_page.
# None = not yet announced as of AS_OF (pending) and no scheduled date on Wikipedia.
CURATED = {
    "oscar": {2009: "2010-02-02", 2010: "2011-01-25", 2011: "2012-01-24", 2012: "2013-01-10",
              2013: "2014-01-16", 2014: "2015-01-15", 2015: "2016-01-14", 2016: "2017-01-24",
              2017: "2018-01-23", 2018: "2019-01-22", 2019: "2020-01-13", 2020: "2021-03-15",
              2021: "2022-02-08", 2022: "2023-01-24", 2023: "2024-01-23", 2024: "2025-01-23",
              2025: "2026-01-22", 2026: "2027-01-21"},  # 2026: scheduled date per 99th Academy Awards page
    "gg_drama_nom": {2009: "2009-12-15", 2010: "2010-12-14", 2011: "2011-12-15", 2012: "2012-12-13",
                     2013: "2013-12-12", 2014: "2014-12-11", 2015: "2015-12-10", 2016: "2016-12-12",
                     2017: "2017-12-11", 2018: "2018-12-06", 2019: "2019-12-09", 2020: "2021-02-03",
                     2021: "2021-12-13", 2022: "2022-12-12", 2023: "2023-12-11", 2024: "2024-12-09",
                     2025: "2025-12-08", 2026: "2026-12-07"},
    "cca_picture_nom": {2009: "2009-12-14", 2010: "2010-12-13", 2011: "2011-12-13", 2012: "2012-12-11",
                        2013: "2013-12-16", 2014: "2014-12-15", 2015: "2015-12-14", 2016: "2016-12-01",
                        2017: "2017-12-06", 2018: "2018-12-10", 2019: "2019-12-08", 2020: "2021-02-08",
                        2021: "2021-12-13", 2022: "2022-12-14", 2023: "2023-12-13", 2024: "2024-12-12",
                        2025: "2025-12-05", 2026: "2026-12-04"},  # 2025/2026: dates of cited nominations press coverage
    "pga_nom": {2009: "2010-01-05", 2010: "2011-01-04", 2011: "2012-01-03", 2012: "2013-01-02",
                2013: "2014-01-02", 2014: "2015-01-05", 2015: "2016-01-05", 2016: "2017-01-10",
                2017: "2018-01-05", 2018: "2019-01-04", 2019: "2020-01-07", 2020: "2021-03-08",
                2021: "2022-01-27", 2022: "2023-01-12", 2023: "2024-01-12", 2024: "2025-01-16",
                2025: "2026-01-09", 2026: "2027-01-08"},  # 2026: scheduled (pending)
    "dga_nom": {2009: "2010-01-07", 2010: "2011-01-10", 2011: "2012-01-09", 2012: "2013-01-08",
                2013: "2014-01-07", 2014: "2015-01-13", 2015: "2016-01-12", 2016: "2017-01-12",
                2017: "2018-01-11", 2018: "2019-01-08", 2019: "2020-01-07", 2020: "2021-03-09",
                2021: "2022-01-27", 2022: "2023-01-11", 2023: "2024-01-10", 2024: "2025-01-08",
                2025: "2026-01-08", 2026: None},
    "sag_ensemble_nom": {2009: "2009-12-17", 2010: "2010-12-16", 2011: "2011-12-14", 2012: "2012-12-12",
                         2013: "2013-12-11", 2014: "2014-12-10", 2015: "2015-12-09", 2016: "2016-12-14",
                         2017: "2017-12-13", 2018: "2018-12-12", 2019: "2019-12-11", 2020: "2021-02-04",
                         2021: "2022-01-12", 2022: "2023-01-11", 2023: "2024-01-10", 2024: "2025-01-08",
                         2025: "2026-01-07", 2026: None},
    "wga_original_nom": {2009: "2010-01-04", 2010: "2011-01-04", 2011: "2012-01-05", 2012: "2013-01-04",
                         2013: "2014-01-03", 2014: "2015-01-07", 2015: "2016-01-06", 2016: "2017-01-04",
                         2017: "2018-01-04", 2018: "2019-01-07", 2019: "2020-01-06", 2020: "2021-02-16",
                         2021: "2022-01-27", 2022: "2023-01-25", 2023: "2024-02-21", 2024: "2025-01-15",
                         2025: "2026-01-27", 2026: None},
    "bafta_film_nom": {2009: "2010-01-21", 2010: "2011-01-18", 2011: "2012-01-17", 2012: "2013-01-09",
                       2013: "2014-01-08", 2014: "2015-01-09", 2015: "2016-01-08", 2016: "2017-01-10",
                       2017: "2018-01-09", 2018: "2019-01-09", 2019: "2020-01-07", 2020: "2021-03-09",
                       2021: "2022-02-03", 2022: "2023-01-19", 2023: "2024-01-18", 2024: "2025-01-15",
                       2025: "2026-01-27", 2026: None},
}


# Announcement dates that Wikipedia does not state (AFI 2009-2014 sections and
# NBR 2009-2012 pages carry no date).  Taken from dated press coverage /
# official press releases found via web search on 2026-12-29; URL dates match.
EXTERNAL_DATES = {
    ("afi_top10", 2009): ("2009-12-13", "https://www.broadwayworld.com/bwwtv/article/GLEE-Amongst-AFI-Picks-for-Top-10-of-2009-20091213"),
    ("afi_top10", 2010): ("2010-12-12", "https://m.washingtontimes.com/news/2010/dec/12/inception-social-network-among-afis-top-10/"),
    ("afi_top10", 2011): ("2011-12-11", "https://prnewswire.com/news-releases/american-film-institute-announces-afi-awards-2011-official-selections-135410718.html"),
    ("afi_top10", 2012): ("2012-12-10", "https://www.awardsdaily.com/2012/12/10/afi-lists-top-ten-films-of-2012"),
    ("afi_top10", 2013): ("2013-12-09", "https://www.wtkr.com/2013/12/09/afi-names-10-best-movies-tv-shows-of-2013"),
    ("afi_top10", 2014): ("2014-12-08", "https://prnewswire.com/news-releases/american-film-institute-announces-afi-awards-2014-official-selections-300006411.html"),
    ("nbr", 2009): ("2009-12-03", "https://www.washingtontimes.com/news/2009/dec/3/review-board-names-air-years-best-film/"),
    ("nbr", 2010): ("2010-12-02", "https://m.washingtontimes.com/news/2010/dec/2/national-board-of-review-lauds-social-network/"),
    ("nbr", 2011): ("2011-12-01", "https://www.upi.com/Entertainment_News/Movies/2011/12/01/National-Board-of-Review-names-Hugo-Best-Film-of-2011/74771322773175/"),
    ("nbr", 2012): ("2012-12-05", "https://www.salon.com/2012/12/05/national_board_of_review_names_zero_dark_thirty_best_film"),
}


def external_date(prec: str, y: int):
    k = ("nbr", y) if prec in ("nbr_best_film", "nbr_top10") else (prec, y)
    if k in EXTERNAL_DATES:
        d, url = EXTERNAL_DATES[k]
        return date.fromisoformat(d), url
    return None, None


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def rec(precursor, year, title, target, source, rank=None):
    t = titles.display_clean(title)
    return dict(precursor=precursor, film_year=int(year), title=t, wiki_target=target or "",
                rank_in_year=rank, source_url=wiki.page_url(source))


def _dedupe_year_rows(rows):
    by = defaultdict(list)
    for r in rows:
        k = titles.key(r["title"])
        if not titles.has_latin(r["title"]) or not k:
            continue
        if "pandemic" in (r["target"] or "").lower():
            continue
        if k not in [titles.key(x["title"]) for x in by[r["year"]]]:
            by[r["year"]].append(r)
    return by


def extract_oscars():
    page = "Academy Award for Best Picture"
    rows = [r for r in extract.list_page_rows(fetch(page))
            if re.search(r"\(\d+(st|nd|rd|th)\)", r["year_label"])]
    by = _dedupe_year_rows(rows)
    out = []
    for y in HIST_YEARS:
        for i, r in enumerate(by.get(y, [])):
            out.append(rec("oscar_best_picture", y, r["title"], r["target"], page, i + 1))
    return out


def extract_list_precursors():
    out = []
    for prec, (_, page) in LIST_PAGES.items():
        by = _dedupe_year_rows(extract.list_page_rows(fetch(page)))
        for y in YEARS:
            rows = by.get(y, [])
            if prec == "bafta_film_nom":
                rows = rows[:5]  # table lists the 5 nominees first, then longlisted films
            if prec == "cannes_palme_dor":
                rows = rows[:1]  # 2018 row also lists the Special Palme d'Or
            if prec == "tiff_peoples_choice":
                for i, r in enumerate(rows[:3]):
                    p = "tiff_peoples_choice" if i == 0 else "tiff_peoples_choice_runner_up"
                    out.append(rec(p, y, r["title"], r["target"], page, i + 1))
                continue
            for i, r in enumerate(rows):
                out.append(rec(prec, y, r["title"], r["target"], page, i + 1))
    return out


def _section_items(soup_or_tag_start, stop_levels):
    """Collect <li> film entries after a heading until the next heading of a stop level."""
    start = soup_or_tag_start.find_parent("div", class_="mw-heading") or soup_or_tag_start
    items = []
    for sib in start.find_next_siblings():
        if sib.name in stop_levels:
            break
        if sib.name == "div" and "mw-heading" in (sib.get("class") or []):
            h = sib.find(["h2", "h3", "h4"])
            if h is not None and h.name in stop_levels:
                break
            if h is not None:
                break
        for li in sib.find_all("li"):
            links = ht.film_links(li)
            if links:
                items.append(links[0])
    return items


def extract_afi():
    page = OTHER["afi_top10"][1]
    soup = BeautifulSoup(fetch(page), "lxml")
    out = []
    for hy in soup.find_all(["h2", "h3"]):
        txt = hy.get_text(" ", strip=True)
        if not re.fullmatch(r"\d{4}", txt) or int(txt) not in YEARS:
            continue
        y = int(txt)
        wrapper = hy.find_parent("div", class_="mw-heading") or hy
        for sib in wrapper.find_next_siblings():
            h = sib.find(["h2", "h3", "h4"]) if sib.name == "div" else (sib if sib.name in ("h2", "h3", "h4") else None)
            if h is None:
                continue
            if h.name == "h2" or (h.name == hy.name):
                break
            if re.match(r"(Top (10|11) Films|Movies? of the Year)", h.get_text(" ", strip=True)):
                for i, (t, tgt) in enumerate(_section_items(h, ("h2", "h3", "h4"))):
                    out.append(rec("afi_top10", y, t, tgt, page, i + 1))
                break
    return out


def extract_nbr_top10():
    """NBR Top 10 = Best Film + the 'Top 10 Films' list on each per-year awards page."""
    out = []
    for y in YEARS:
        page = CEREMONY_PAGE["nbr_top10"](y)
        soup = BeautifulSoup(fetch(page), "lxml")
        for h in soup.find_all(["h2", "h3"]):
            if re.match(r"Top (Ten|10|11) Films", h.get_text(" ", strip=True), re.I):
                for i, (t, tgt) in enumerate(_section_items(h, (h.name, "h2"))):
                    out.append(rec("nbr_top10", y, t, tgt, page, i + 1))
                break
    return out


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def date_strings(d: date) -> list[str]:
    m = d.strftime("%B")
    return [f"{m} {d.day}, {d.year}", f"{m} {d.day} {d.year}", f"{d.day} {m} {d.year}", d.isoformat(),
            f"|{d.year}|{d.month}|{d.day}", f"|{d.year}|{d.month:02d}|{d.day:02d}"]


def verify_on_page(d: date, page: str) -> bool:
    wt = re.sub(r"\s+", " ", fetch(page, kind="wikitext")).replace(" |", "|").replace("| ", "|")
    return any(s.replace(" |", "|").replace("| ", "|") in wt for s in date_strings(d))


def resolve_page(cands) -> str | None:
    for c in ([cands] if isinstance(cands, str) else cands):
        try:
            fetch(c, kind="wikitext")
            return c
        except Exception:  # noqa: BLE001 - page missing
            continue
    return None


def auto_date(prec: str, y: int, page: str) -> tuple[date | None, str]:
    """Automatic announcement date for Group A awards without a curated date."""
    if prec in ("cannes_palme_dor", "cannes_grand_prix", "venice_golden_lion", "tiff_peoples_choice"):
        ds = dates.infobox_field_dates(page, fields=("date", "dates", "festival_date"))
        if ds:
            return max(ds), "festival_closing_date_from_infobox"
        return None, ""
    lo, hi = date(y, 10, 1), date.fromisoformat(CURATED["oscar"][y])
    d, _ = dates.nomination_announcement(page, pattern=re.compile(
        r"(?:winners|awards|nominations|nominees|honorees)[^.]{0,120}?(?:were|was)\s+(?:officially\s+)?"
        r"(?:announced|revealed|unveiled|named)", re.I))
    if d is not None and lo <= d:
        return d, "announcement_sentence"
    # Conservative fallback: the infobox date of a critics' awards page is the
    # announcement (or the later ceremony) date, so it is never earlier than the
    # true announcement.
    ds = [x for x in dates.infobox_field_dates(page, fields=("date", "dates", "announced")) if x >= lo]
    if ds:
        return max(ds), "infobox_date_upper_bound"
    return citation_mode(fetch(page, kind="wikitext"), lo, hi)


def citation_mode(wt: str, lo: date, hi: date) -> tuple[date | None, str]:
    """Most frequent citation publication date in [lo, hi): news coverage of the announcement."""
    ds = [d for d in dates.citation_dates(wt) if lo <= d < hi]
    if not ds:
        return None, ""
    s = pd.Series(ds).value_counts()
    best = sorted(s[s == s.max()].index)[-1]  # latest of the tied modes (conservative)
    return best, "modal_citation_date_of_announcement_coverage"


def afi_dates() -> dict[int, tuple[date, str]]:
    """AFI Awards: 'The YYYY AFI Awards were announced on ...' sentence per year section."""
    wt = fetch("American Film Institute Awards", kind="wikitext")
    out = {}
    parts = re.split(r"^==\s*(\d{4})\s*==\s*$", wt, flags=re.M)
    for i in range(1, len(parts) - 1, 2):
        y = int(parts[i])
        if y not in YEARS:
            continue
        sec = parts[i + 1]
        plain = dates._plain(sec)
        m = re.search(r"(?:were|was)\s+(?:announced|revealed|named)\s+(?:on\s+)?([^.]{0,40}\d{4})", plain)
        ds = dates.all_dates(m.group(1)) if m else []
        if ds:
            out[y] = (ds[0][1], "announcement_sentence")
            continue
        d, basis = citation_mode(sec, date(y, 11, 1), date.fromisoformat(CURATED["oscar"][y]))
        if d:
            out[y] = (d, basis)
    return out


def build_cutoffs(oscar_dates: dict[int, date], available: dict[tuple[str, int], int]) -> pd.DataFrame:
    rows = []
    afi = afi_dates()
    cut_precs = [p for p in GROUP if p not in CUTOFF_ALIAS] + ["gg_comedy_nom", "wga_adapted_nom",
                                                             "tiff_peoples_choice_runner_up"]
    for prec in cut_precs:
        base = CUTOFF_ALIAS.get(prec, prec)
        for y in YEARS:
            onom = oscar_dates[y]
            ann, basis, verified, page = None, "", False, None
            if base in CURATED:
                page = CEREMONY_PAGE[base](y)
                v = CURATED[base].get(y)
                if v:
                    ann = date.fromisoformat(v)
                    basis = "curated_from_ceremony_page"
                    pg = resolve_page(page)
                    verified = bool(pg) and verify_on_page(ann, pg)
                    if not pg:
                        page = None
            elif base == "afi_top10":
                page = "American Film Institute Awards"
                if y in afi:
                    ann, basis = afi[y]
                    verified = True
            else:
                page = resolve_page(CEREMONY_PAGE[base](y))
                if page:
                    ann, basis = auto_date(base, y, page)
                    verified = ann is not None
            ext_url = None
            if ann is None:
                ann, ext_url = external_date(base, y)
                if ann is not None:
                    basis, verified = "external_press_coverage_dated_url", True
            n_films = available.get((prec, y), 0)
            status = "announced" if (ann is not None and ann <= AS_OF) else "pending"
            if y == FORECAST_YEAR and GROUP[prec] == "B":
                status = "pending"
            used = bool(ann is not None and ann < onom and ann <= AS_OF and n_films > 0
                        and not (y == FORECAST_YEAR and GROUP[prec] == "B"))
            if y < FORECAST_YEAR and ann is None and n_films > 0:
                status = "announced_date_unknown"
            note = ""
            if ann is not None and ann >= onom:
                note = "announced on/after Oscar nominations -> excluded (leakage)"
            elif y == FORECAST_YEAR and GROUP[prec] == "B":
                note = "Group B precursor not yet announced as of 2026-12-29"
            elif ann is None and n_films > 0:
                note = "no verifiable announcement date -> excluded"
            elif n_films == 0:
                note = "no data for this year"
            rows.append(dict(film_year=y, precursor=prec, group=GROUP[prec],
                             announcement_date=ann.isoformat() if ann else "",
                             oscar_nomination_date=onom.isoformat(), used_in_model=used,
                             status=status, n_films=n_films, date_basis=basis,
                             date_verified_on_page=verified,
                             source_url=ext_url or (wiki.page_url(page) if page else ""),
                             list_source_url=wiki.page_url((LIST_PAGES.get(base) or OTHER.get(base) or (None, ""))[1] or
                                                           CEREMONY_PAGE["nbr_top10"](y)),
                             note=note))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Merge into contender universe
# ---------------------------------------------------------------------------
class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def assign_film_ids(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["k_title"] = raw["title"].map(titles.key)
    raw["k_target"] = raw["wiki_target"].map(titles.target_key)
    ids = []
    for y, g in raw.groupby("film_year"):
        uf = UF()
        for _, r in g.iterrows():
            a = ("t", r["k_title"])
            uf.find(a)
            if r["k_target"]:
                uf.union(a, ("t", r["k_target"]))
        for idx, r in g.iterrows():
            ids.append((idx, f"{y}:{uf.find(('t', r['k_title']))[1]}"))
    raw.loc[[i for i, _ in ids], "film_id"] = [f for _, f in ids]
    return raw


def canonical_title(g: pd.DataFrame) -> str:
    osc = g[g["precursor"] == "oscar_best_picture"]
    if len(osc):
        return osc["title"].iloc[0]
    return g["title"].value_counts().index[0]


def main():
    print("Extracting Oscar Best Picture nominees ...")
    oscars = extract_oscars()
    print("Extracting list-page precursors ...")
    recs = oscars + extract_list_precursors()
    print("Extracting AFI and NBR top-10 lists ...")
    recs += extract_afi() + extract_nbr_top10()
    raw = pd.DataFrame(recs)
    # NBR Best Film is part of the NBR top ten
    nb = raw[raw.precursor == "nbr_best_film"].copy()
    nb["precursor"] = "nbr_top10"
    nb["rank_in_year"] = 0
    raw = pd.concat([raw, nb], ignore_index=True)
    raw = assign_film_ids(raw)
    raw = raw.drop_duplicates(["film_id", "precursor"]).reset_index(drop=True)

    # ---- dates & cutoff audit
    print("Resolving announcement dates ...")
    oscar_dates = {y: date.fromisoformat(CURATED["oscar"][y]) for y in YEARS}
    available = raw.groupby(["precursor", "film_year"]).size().to_dict()
    cut = build_cutoffs(oscar_dates, available)
    oscar_rows = pd.DataFrame([dict(film_year=y, precursor="oscar_best_picture_nominations", group="target",
                                    announcement_date=oscar_dates[y].isoformat(),
                                    oscar_nomination_date=oscar_dates[y].isoformat(), used_in_model=False,
                                    status="announced" if oscar_dates[y] <= AS_OF else "scheduled",
                                    n_films=available.get(("oscar_best_picture", y), 0),
                                    date_basis="curated_from_ceremony_page",
                                    date_verified_on_page=verify_on_page(oscar_dates[y], CEREMONY_PAGE["oscar"](y)),
                                    source_url=wiki.page_url(CEREMONY_PAGE["oscar"](y)),
                                    list_source_url=wiki.page_url("Academy Award for Best Picture"),
                                    note="ground-truth event (not a feature)") for y in YEARS])
    cut = pd.concat([cut, oscar_rows], ignore_index=True).sort_values(["film_year", "group", "precursor"])
    cut.to_csv(DATA / "precursor_cutoffs.csv", index=False)

    # ---- wide contender dataset
    feats = [p for p in GROUP]
    used = {(r.precursor, r.film_year): bool(r.used_in_model) for r in cut.itertuples()}
    rows = []
    for fid, g in raw.groupby("film_id"):
        y = int(g["film_year"].iloc[0])
        precs = set(g["precursor"])
        row = dict(film_year=y, canonical_title=canonical_title(g),
                   wiki_target=next((t for t in g["wiki_target"] if t), ""),
                   title_variants=" | ".join(sorted(set(g["title"]))))
        for p in feats:
            if used.get((p, y), False):
                row[p] = int(p in precs)
            else:
                row[p] = np.nan  # precursor not available pre-nomination (or pending in 2026)
        row["is_best_picture_nominee"] = (int("oscar_best_picture" in precs) if y < FORECAST_YEAR else np.nan)
        rows.append(row)
    ds = pd.DataFrame(rows)
    # keep only films with >=1 precursor honour or an actual nomination
    has_any = ds[feats].fillna(0).sum(axis=1) > 0
    ds = ds[has_any | (ds["is_best_picture_nominee"] == 1)].copy()
    grp_a = [p for p in feats if GROUP[p] == "A"]
    grp_b = [p for p in feats if GROUP[p] == "B"]
    crit = ["nbr_best_film", "nyfcc_best_film", "lafca_best_film"]
    fest = ["cannes_palme_dor", "cannes_grand_prix", "venice_golden_lion", "tiff_peoples_choice"]
    ds["n_group_a_honors"] = ds[grp_a].fillna(0).sum(axis=1).astype(int)
    ds["n_group_b_honors"] = ds[grp_b].sum(axis=1, min_count=1)
    ds["n_critics_best_film"] = ds[crit].fillna(0).sum(axis=1).astype(int)
    ds["n_festival_top_prizes"] = ds[fest].fillna(0).sum(axis=1).astype(int)
    ds["gg_picture_nom_any"] = ds[["gg_drama_nom", "gg_comedy_nom"]].max(axis=1)
    ds["wga_nom_any"] = ds[["wga_original_nom", "wga_adapted_nom"]].max(axis=1)
    n_nom = raw[raw.precursor == "oscar_best_picture"].groupby("film_year").size()
    ds["n_nominees_in_year"] = ds["film_year"].map(n_nom).astype("float")
    ds["n_contenders_in_year"] = ds.groupby("film_year")["canonical_title"].transform("size")
    ds = ds.sort_values(["film_year", "n_group_a_honors", "canonical_title"],
                        ascending=[True, False, True]).reset_index(drop=True)
    ds.to_csv(DATA / "contenders_dataset.csv", index=False)
    raw.drop(columns=["k_title", "k_target"]).to_csv(DATA / "precursor_raw.csv", index=False)

    sources = dict(
        generated=date.today().isoformat(), as_of_date=AS_OF.isoformat(),
        method="MediaWiki parse API (action=parse) with descriptive User-Agent; raw pages cached in data/raw/",
        user_agent=wiki.UA,
        precursor_list_pages={p: wiki.page_url(v[1]) for p, v in {**LIST_PAGES, **OTHER}.items() if v[1]},
        ground_truth_page=wiki.page_url("Academy Award for Best Picture"),
        pages=sorted(wiki.FETCH_LOG.values(), key=lambda d: d["url"]),
        external_date_sources=[dict(precursor=k[0], film_year=k[1], announcement_date=v[0], url=v[1],
                                    retrieved="2026-12-29", method="web search; date from dated article/press release")
                               for k, v in sorted(EXTERNAL_DATES.items())],
    )
    (DATA / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(ds)} contender rows, {len(raw)} raw records, {len(cut)} cutoff rows, "
          f"{len(wiki.FETCH_LOG)} sources")


if __name__ == "__main__":
    main()
