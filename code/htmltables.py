"""Generic Wikipedia wikitable extraction with rowspan/colspan expansion."""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, Tag


def _int(v, default=1):
    m = re.match(r"\d+", str(v or ""))
    return int(m.group()) if m else default


def clean_text(s: str) -> str:
    s = re.sub(r"\[[^\]]*\]", "", s)  # footnote markers
    s = s.replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def expand_table(table: Tag) -> list[list[Tag]]:
    """Return a grid (list of rows) of <td>/<th> Tags with rowspans/colspans expanded."""
    grid: list[list[Tag | None]] = []
    pending: dict[int, tuple[Tag, int]] = {}  # col -> (cell, remaining rows)
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        row: list[Tag | None] = []
        cells = [c for c in tr.find_all(["td", "th"], recursive=False)]
        col = 0
        ci = 0
        while ci < len(cells) or col in pending:
            if col in pending:
                cell, rem = pending[col]
                row.append(cell)
                if rem - 1 > 0:
                    pending[col] = (cell, rem - 1)
                else:
                    del pending[col]
                col += 1
                continue
            c = cells[ci]
            ci += 1
            rs, cs = _int(c.get("rowspan")), _int(c.get("colspan"))
            for _ in range(cs):
                row.append(c)
                if rs > 1:
                    pending[col] = (c, rs - 1)
                col += 1
        grid.append(row)
    return grid


def film_links(cell: Tag) -> list[tuple[str, str]]:
    """Italicised film titles in a cell: list of (display_text, link_target_title)."""
    out = []
    for i in cell.find_all("i"):
        a = i.find("a")
        if a is None and i.parent is not None and i.parent.name == "a":
            a = i.parent
        text = clean_text(i.get_text(" "))
        if not text:
            continue
        target = ""
        if a is not None and a.get("href", "").startswith("/wiki/"):
            target = a.get("title") or ""
        out.append((text, target))
    if not out:  # some tables don't italicise; fall back to the first wiki link
        a = cell.find("a", href=re.compile(r"^/wiki/"))
        if a is not None:
            out.append((clean_text(a.get_text(" ")), a.get("title") or ""))
    return out


def tables(html: str) -> list[Tag]:
    soup = BeautifulSoup(html, "lxml")
    return soup.find_all("table", class_=re.compile("wikitable"))
