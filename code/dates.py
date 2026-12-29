"""Announcement-date extraction from Wikipedia ceremony / festival pages."""
from __future__ import annotations

import re
from datetime import date

import wiki

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                       "august", "september", "october", "november", "december"], 1)}
MON = "(January|February|March|April|May|June|July|August|September|October|November|December)"
DATE_MDY = re.compile(MON + r"\s+(\d{1,2}),?\s+(\d{4})")
DATE_DMY = re.compile(r"(\d{1,2})\s+" + MON + r",?\s+(\d{4})")
RANGE_DMY = re.compile(r"(\d{1,2})\s*(?:–|-|&ndash;|to)\s*(\d{1,2})\s+" + MON + r",?\s+(\d{4})")
RANGE_MDY = re.compile(MON + r"\s+(\d{1,2})\s*(?:–|-|&ndash;|to)\s*(\d{1,2}),?\s+(\d{4})")
RANGE_X = re.compile(r"(\d{1,2})\s+" + MON + r"\s*(?:–|-|&ndash;|to)\s*(\d{1,2})\s+" + MON + r",?\s+(\d{4})")
START_DATE = re.compile(r"\{\{\s*(?:start|end)[ _]date\s*(?:\|[a-z]+=[a-z]+)*\|\s*(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", re.I)


def _d(y, m, d) -> date | None:
    try:
        return date(int(y), MONTHS[m.lower()] if isinstance(m, str) and not m.isdigit() else int(m), int(d))
    except (ValueError, KeyError):
        return None


def all_dates(text: str) -> list[tuple[int, date]]:
    out = []
    for m in DATE_MDY.finditer(text):
        out.append((m.start(), _d(m.group(3), m.group(1), m.group(2))))
    for m in DATE_DMY.finditer(text):
        out.append((m.start(), _d(m.group(3), m.group(2), m.group(1))))
    for m in START_DATE.finditer(text):
        out.append((m.start(), _d(m.group(1), m.group(2), m.group(3))))
    return sorted((p, d) for p, d in out if d is not None)


def strip_refs(wt: str) -> str:
    wt = re.sub(r"<ref[^>/]*/>", "", wt)
    wt = re.sub(r"<ref[^>]*>.*?</ref>", "", wt, flags=re.S)
    return wt


NOM_PAT = re.compile(
    r"(nominations?|nominees|shortlist)\W+(?:\w+\W+){0,12}?(?:were|was|had been|being)?\s*"
    r"(?:officially\s+)?(?:announced|revealed|unveiled|released|read)|"
    r"(?:announced|revealed|unveiled)\s+(?:the\s+)?(?:\w+\s+){0,4}(nominations|nominees)", re.I)
ANN_PAT = re.compile(r"(were|was)\s+(?:officially\s+)?(announced|revealed|named|unveiled)", re.I)


def _plain(wt: str) -> str:
    wt = strip_refs(wt)
    wt = re.sub(r"<!--.*?-->", "", wt, flags=re.S)
    wt = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", wt)
    wt = wt.replace("&nbsp;", " ").replace("'''", "").replace("''", "")
    return wt


def nomination_announcement(title: str, pattern=NOM_PAT, window=200) -> tuple[date | None, str]:
    """Date of the (film) nominations announcement.

    Strategy: split article prose into sentences; among sentences mentioning that
    nominations/nominees were announced, prefer ones about *film* nominations,
    skip ones only about television; return the first date in that sentence.
    Falls back to the nearest date around the phrase.
    """
    wt = _plain(wiki.fetch(title, kind="wikitext"))
    sents = re.split(r"(?<=[.;])\s+(?=[A-Z])|\n", wt)
    cands = []
    for s in sents:
        if not NOM_PAT.search(s) or not all_dates(s):
            continue
        # split into clauses so "TV noms on X, while film noms on Y" picks Y
        for cl in re.split(r",\s*(?:and|while|whereas)\s+|;\s*|\s+while\s+", s):
            ds = all_dates(cl)
            if not ds or not re.search(r"announc|reveal|unveil|nominat|nominee", cl, re.I):
                continue
            low = cl.lower()
            bad = re.search(r"television|documentar|short|sports|children|digital|tv |"
                            r"ceremony|held|broadcast|took place|host", low)
            good = re.search(r"film|theatrical|motion picture|feature|film categor", low)
            if bad and not good:
                continue
            if re.search(r"documentar|short-form|television", low) and not re.search(
                    r"remaining|theatrical|feature film|other nominations|film nominations", low):
                continue
            prio = 0 if good else 1
            cands.append((prio, ds[0][1], cl.strip()[:200]))
    if cands:
        cands.sort(key=lambda c: c[0])
        return cands[0][1], cands[0][2]
    for m in pattern.finditer(wt):
        lo, hi = max(0, m.start() - window), m.end() + window
        seg = wt[lo:hi]
        ds = all_dates(seg)
        if ds:
            # prefer the date closest to the phrase
            anchor = m.start() - lo
            p, d = min(ds, key=lambda pd: abs(pd[0] - anchor))
            return d, re.sub(r"\s+", " ", seg[max(0, p - 80):p + 30])
    return None, ""


def infobox_field_dates(title: str, fields=("date", "dates", "announced")) -> list[date]:
    wt = wiki.fetch(title, kind="wikitext")
    for f in fields:
        m = re.search(r"^\s*\|\s*" + f + r"\s*=\s*(.+)$", wt, flags=re.M | re.I)
        if not m:
            continue
        line = strip_refs(m.group(1))
        line = re.sub(r"(\d{1,2})(?:st|nd|rd|th)\b(?:\s+of)?", r"\1", line)
        ds = []
        for r in re.finditer(r"\{\{\s*date range\s*\|(\d{4})\|(\d{1,2})\|(\d{1,2})\|(\d{4})\|(\d{1,2})\|(\d{1,2})",
                             line, re.I):
            ds += [_d(r.group(1), r.group(2), r.group(3)), _d(r.group(4), r.group(5), r.group(6))]
        for r in RANGE_DMY.finditer(line):
            ds += [_d(r.group(4), r.group(3), r.group(1)), _d(r.group(4), r.group(3), r.group(2))]
        for r in RANGE_MDY.finditer(line):
            ds += [_d(r.group(4), r.group(1), r.group(2)), _d(r.group(4), r.group(1), r.group(3))]
        for r in RANGE_X.finditer(line):
            ds += [_d(r.group(5), r.group(2), r.group(1)), _d(r.group(5), r.group(4), r.group(3))]
        ds += [d for _, d in all_dates(line)]
        ds = sorted({d for d in ds if d})
        if ds:
            return ds
    # fallback: a date range in the lead ("took place from 13 to 24 May 2025")
    lead = _plain(wt)[:6000]
    for pat, fn in ((RANGE_DMY, lambda r: [_d(r.group(4), r.group(3), r.group(1)), _d(r.group(4), r.group(3), r.group(2))]),
                    (RANGE_MDY, lambda r: [_d(r.group(4), r.group(1), r.group(2)), _d(r.group(4), r.group(1), r.group(3))]),
                    (RANGE_X, lambda r: [_d(r.group(5), r.group(2), r.group(1)), _d(r.group(5), r.group(4), r.group(3))])):
        for r in pat.finditer(lead):
            ctx = lead[max(0, r.start() - 120):r.start()].lower()
            if re.search(r"took place|held|ran|running|place from|from$|between", ctx):
                ds = [d for d in fn(r) if d]
                if ds:
                    return sorted(ds)
    return []


def citation_dates(wt: str) -> list[date]:
    out = []
    for m in re.finditer(r"\|\s*date\s*=\s*([^|}]+)", wt):
        out += [d for _, d in all_dates(m.group(1))]
    return out
