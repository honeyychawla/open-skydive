"""Click by number: "show numbers", then "click 7". No model, key or network.

The idea comes from Opensky (MIT, github.com/saadkamal/opensky), written anew
for Freefall. It helps with buttons that have no name, with names that are hard
to say, and for people who control the computer by voice alone.

    match("show numbers")  -> Ask("show")      not "show me the numbers": that is about a sheet
    match("click 7")       -> Ask("click", 7)     also double click, right click
    match("hide numbers")  -> Ask("hide")
    number(elements, w, h) -> {1: element, 2: ...} in reading order
    find_again(el, elements) -> the same element now, or None when it is gone

A number is only a shorter way to name an element. The click goes through the
same safety gate as any other, with the element's name, so number 7 on "Delete"
asks first. The element is looked up again right before the click: when it moved
or changed, nothing is clicked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .elements import ACTIONABLE

MAX_NUMBERS = 60
SHOWN_S = 45.0  # how long the numbers stay on screen and count
MOVED_PX = 6
MIN_PX = 6  # smaller than this is no target a person could mean

_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60}
_SPOKEN = {w: i for i, w in enumerate(_UNITS)} | {"to": 2, "too": 2, "for": 4}

_POLITE = r"(?:please\s+|can\s+you\s+|could\s+you\s+|freefall[,\s]+)*"
_THE = r"(?:the\s+|all\s+|all\s+the\s+)?"
_SHOW = re.compile(
    rf"^{_POLITE}(?:show|display)\s+(?:button\s+)?numbers(?:\s+please)?$"
    rf"|^{_POLITE}number\s+(?:{_THE})(?:buttons|controls|elements|everything|things)$",
    re.I,
)
_HIDE = re.compile(rf"^{_POLITE}(?:hide|clear|remove|close)\s+{_THE}numbers?(?:\s+please)?$", re.I)
_CLICK = re.compile(
    rf"^{_POLITE}(?:(?P<how>double|right)[\s-]+)?(?:click|tap|choose|pick|select)(?:\s+on)?(?:\s+(?:the\s+)?number|\s+#)?"
    r"\s*(?P<n>[\w -]+?)(?:\s+please)?$",
    re.I,
)
_ALONE = re.compile(r"^number\s+(?P<n>[\w -]+?)(?:\s+please)?$", re.I)


@dataclass(frozen=True)
class Ask:
    what: str  # show | hide | click | double | right
    n: int = 0


def spoken_number(text: str) -> int | None:
    """ "7", "seven", "twenty one", "twenty-one" -> int; anything else None."""
    t = text.strip().lower().replace("-", " ")
    if t.isascii() and t.isdigit():
        return int(t) if len(t) <= 3 else None
    parts = t.split()
    if len(parts) == 1:
        return _SPOKEN.get(parts[0], _TENS.get(parts[0]))
    if len(parts) == 2 and parts[0] in _TENS and parts[1] in _UNITS[1:10]:
        return _TENS[parts[0]] + _UNITS.index(parts[1])
    return None


def match(text: str, *, shown: bool) -> Ask | None:
    """What `text` asks for, or None. "click 7" counts only while numbers are
    on screen (`shown`): otherwise it may mean a 7 on a calculator."""
    t = " ".join(text.replace("’", "'").split()).rstrip(" .!?")
    if not t or len(t) > 60:
        return None
    if _SHOW.match(t):
        return Ask("show")
    if not shown:
        return None
    if _HIDE.match(t):
        return Ask("hide")
    m = _CLICK.match(t) or _ALONE.match(t)
    if m is None:
        return None
    n = spoken_number(m["n"])
    if n is None or n < 1:
        return None
    return Ask((m.groupdict().get("how") or "click").lower(), n)


def _names(el: dict) -> tuple[str, ...]:
    return tuple(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id"))


def _rect(el: dict) -> tuple[int, int, int, int] | None:
    try:
        x, y, w, h = (int(el[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return None
    return (x, y, w, h) if w >= MIN_PX and h >= MIN_PX else None


def centre(el: dict) -> tuple[int, int]:
    return el["x"] + el["w"] // 2, el["y"] + el["h"] // 2


def number(elements: Iterable[dict], width: int, height: int, limit: int = MAX_NUMBERS) -> dict[int, dict]:
    """The elements a person can click, numbered in reading order. Two that
    share a centre (a row and the one button filling it) are one: the smaller."""
    found: dict[tuple[int, int], dict] = {}
    for el in elements:
        r = _rect(el) if isinstance(el, dict) else None
        if r is None or el.get("role") not in ACTIONABLE or el.get("enabled") is False:
            continue
        el = {**el, "x": r[0], "y": r[1], "w": r[2], "h": r[3]}
        cx, cy = centre(el)
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        key = (cx // 4, cy // 4)
        old = found.get(key)
        if old is None or r[2] * r[3] < old["w"] * old["h"]:
            found[key] = el
    # Rows of about a text line, then left to right.
    ordered = sorted(found.values(), key=lambda e: (centre(e)[1] // 16, centre(e)[0]))
    return dict(enumerate(ordered[:limit], 1))


def find_again(el: dict, elements: Iterable[dict]) -> dict | None:
    """The element `el` was, as it is now: same role, same names, same place."""
    x, y = centre(el)
    for now in elements:
        r = _rect(now) if isinstance(now, dict) else None
        if r is None or now.get("role") != el.get("role") or _names(now) != _names(el):
            continue
        now = {**now, "x": r[0], "y": r[1], "w": r[2], "h": r[3]}
        nx, ny = centre(now)
        if abs(nx - x) <= MOVED_PX and abs(ny - y) <= MOVED_PX and now.get("enabled") is not False:
            return now
    return None
