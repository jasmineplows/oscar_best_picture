"""Film-title normalisation and alias handling for cross-award merging."""
from __future__ import annotations

import re
import unicodedata

# Explicit aliases: normalised key -> canonical normalised key.
ALIASES = {
    "birdmanor": "birdman",
    "birdmanortheunexpectedvirtueofignorance": "birdman",
    "preciousbasedonthenovelpushbysapphire": "precious",
    "boratsubsequentmoviefilmdeliveryofprodigiousbribetoamericanregimeformakebenefitonceglorious"
    "nationofkazakhstan": "boratsubsequentmoviefilm",
    "gisaengchung": "parasite",
    "imwestennichtsneues": "allquietonthewesternfront",
    "anatomiedunechute": "anatomyofafall",
    "labolanegra": "labolanegra",
    "thebolanegra": "labolanegra",
    "starwarsepisodeviitheforceawakens": "starwarstheforceawakens",
}

_DISAMBIG = re.compile(r"\s*\((?:[^()]*\b(?:film|movie|miniseries|documentary)\b[^()]*)\)\s*$", re.I)
_TRAILING_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_LEADING_ART = re.compile(r"^(the|a|an)\s+", re.I)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def has_latin(s: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", strip_accents(s)))


def display_clean(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\s+", " ", s).strip().strip(",;")
    # BAFTA etc. append the original-language title, e.g. "Anatomy of a Fall (Anatomie d'une chute)"
    if not s.startswith("("):
        s = _TRAILING_PAREN.sub("", s)
    return s.strip()


def key(s: str) -> str:
    """Aggressive normalisation: accents, case, '&', leading article, punctuation, whitespace."""
    if not s:
        return ""
    s = _DISAMBIG.sub("", s)
    s = display_clean(s)
    s = strip_accents(s).lower().replace("&", " and ")
    s = _LEADING_ART.sub("", s)
    k = re.sub(r"[^a-z0-9]", "", s)
    return ALIASES.get(k, k)


def target_key(target: str) -> str:
    if not target:
        return ""
    t = _DISAMBIG.sub("", target)
    return key(t)
