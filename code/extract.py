"""Extraction of (year, film) rows from Wikipedia award list pages."""
from __future__ import annotations

import re

import htmltables as ht

FILM_HEADERS = ("film", "picture", "title", "winner", "nominee", "recipient", "english title")
YEAR_RE = re.compile(r"^\s*(\d{4})(?:\s|$|\(|\[|/|–|-)")


def _is_winner_row(cells) -> bool:
    for c in cells:
        if c is None:
            continue
        style = (c.get("style") or "").lower().replace(" ", "")
        if "background" in style and ("#faeb86" in style or "#b0c4de" in style or "gold" in style
                                     or "#eedd82" in style or "#f9f9b0" in style or "#ffd700" in style):
            return True
        tr = c.find_parent("tr")
        if tr is not None:
            st = (tr.get("style") or "").lower().replace(" ", "")
            if "background" in st and any(k in st for k in ("#faeb86", "#b0c4de", "gold", "#eedd82", "#ffd700")):
                return True
    return False


def list_page_rows(html: str, film_col_hint: str | None = None) -> list[dict]:
    """Extract rows from every wikitable whose first column is a year.

    Returns dicts: year (int, as labelled in the table), title, target, winner, table_index.
    """
    out = []
    for ti, tab in enumerate(ht.tables(html)):
        grid = ht.expand_table(tab)
        if not grid:
            continue
        header = [ht.clean_text(c.get_text(" ")).lower() if c is not None else "" for c in grid[0]]
        film_idx = None
        hints = (film_col_hint,) if film_col_hint else FILM_HEADERS
        for h in hints:
            for i, txt in enumerate(header):
                if i > 0 and h in txt:
                    film_idx = i
                    break
            if film_idx is not None:
                break
        for row in grid[1:]:
            if not row or row[0] is None:
                continue
            first = ht.clean_text(row[0].get_text(" "))
            m = YEAR_RE.match(first)
            if not m:
                continue
            year = int(m.group(1))
            cand_idx = [film_idx] if film_idx is not None and film_idx < len(row) else range(1, len(row))
            got = None
            for i in cand_idx:
                c = row[i]
                if c is None or c is row[0]:
                    continue
                links = ht.film_links(c)
                if links:
                    got = (i, links)
                    break
            if got is None:
                continue
            i, links = got
            winner = _is_winner_row(row) or bool(row[i].find(["b"]) and row[i].find("b").find("i") is not None)
            for text, target in links:
                out.append(dict(year=year, year_label=first, title=text, target=target,
                                winner=winner, table_index=ti))
    return out
