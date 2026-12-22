"""Which parts of the screen changed between two frames.

Live mode sends a model only what changed. The first version shrank both
frames to 160 px wide and compared them there, which lost small changes (one
typed letter, a selection outline) and, with two small changes far apart, sent
the one box around both: nearly the whole screen. This compares every pixel,
groups the changed 16 px tiles into regions, and returns a few tight boxes.

    regions(prev, cur) -> Changes(fraction, boxes)

A blinking text caret is a thin line that comes and goes all day. It is not a
change worth sending, so a region at most `CARET_PX` wide is left out.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageChops

TILE = 16
# A channel must move this much to count: above JPEG noise, below a light
# grey outline turning blue.
THRESHOLD = 24
CARET_PX = 3
CARET_MAX_H = 64
MAX_REGIONS = 3
MAX_GROUPS = 40

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in the current frame's pixels


@dataclass(frozen=True)
class Changes:
    fraction: float  # of the screen's area, all boxes together, 0..1
    boxes: tuple[Box, ...]  # largest first

    def __bool__(self) -> bool:
        return bool(self.boxes)


NOTHING = Changes(0.0, ())


def _area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _mask(prev: Image.Image, cur: Image.Image) -> Image.Image:
    """255 where any colour channel moved by more than THRESHOLD, else 0.
    Per channel, not luma: grey to blue can keep the same brightness."""
    diff = ImageChops.difference(prev, cur)
    if diff.mode != "L":
        bands = diff.split()
        most = bands[0]
        for band in bands[1:]:
            most = ImageChops.lighter(most, band)
        diff = most
    return diff.point(lambda v: 255 if v > THRESHOLD else 0)


def _groups(tiles: Image.Image) -> list[tuple[int, int, int, int]]:
    """Boxes (in tiles, end exclusive) around changed tiles that touch or are
    at most one tile apart, so a line of text is one region."""
    w, h = tiles.size
    left = {i for i, v in enumerate(tiles.tobytes()) if v}
    out = []
    while left:
        start = left.pop()
        todo = [start]
        x0 = x1 = start % w
        y0 = y1 = start // w
        while todo:
            i = todo.pop()
            x, y = i % w, i // w
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            for ny in range(max(0, y - 2), min(h, y + 3)):
                for nx in range(max(0, x - 2), min(w, x + 3)):
                    j = ny * w + nx
                    if j in left:
                        left.remove(j)
                        todo.append(j)
        out.append((x0, y0, x1 + 1, y1 + 1))
    return out


def _merge(boxes: list[Box], limit: int) -> list[Box]:
    """Join overlapping boxes, then the pairs that add the least area, until
    at most `limit` are left."""
    boxes = list(boxes)
    while len(boxes) > 1:
        extra, i, j = min(
            (_area(_union(a, b)) - _area(a) - _area(b), i, j)
            for i, a in enumerate(boxes)
            for j, b in enumerate(boxes[i + 1 :], i + 1)
        )
        if len(boxes) <= limit and extra >= 0:
            break
        joined = _union(boxes[i], boxes[j])
        boxes = [b for k, b in enumerate(boxes) if k not in (i, j)] + [joined]
    return boxes


def regions(prev: Image.Image | None, cur: Image.Image, *, limit: int = MAX_REGIONS) -> Changes:
    """The changed regions of `cur` against `prev`. No previous frame, or one
    of another size, is a change of the whole screen."""
    whole = (0, 0, cur.width, cur.height)
    if prev is None or prev.size != cur.size:
        return Changes(1.0, (whole,))
    if prev.mode != cur.mode:
        prev, cur = prev.convert("RGB"), cur.convert("RGB")
    mask = _mask(prev, cur)
    tight = mask.getbbox()
    if tight is None:
        return NOTHING
    # The mean of a tile's 0/255 pixels: 2 changed pixels of 256 round to 2.
    tiles = mask.reduce(TILE).point(lambda v: 255 if v >= 2 else 0)
    groups = _groups(tiles)
    if len(groups) > MAX_GROUPS:
        # Noise, a busy table or a new picture: one box is the honest answer,
        # and joining hundreds of boxes pair by pair would hold up the brain.
        return Changes(_area(tight) / _area(whole), (tight,))
    boxes = []
    for tx0, ty0, tx1, ty1 in groups:
        area = (tx0 * TILE, ty0 * TILE, min(cur.width, tx1 * TILE), min(cur.height, ty1 * TILE))
        inner = mask.crop(area).getbbox()
        if inner is None:
            continue
        box = (area[0] + inner[0], area[1] + inner[1], area[0] + inner[2], area[1] + inner[3])
        if box[2] - box[0] <= CARET_PX and box[3] - box[1] <= CARET_MAX_H:
            continue  # a text caret blinking
        boxes.append(box)
    if not boxes:
        return NOTHING
    boxes = sorted(_merge(boxes, limit), key=_area, reverse=True)
    return Changes(min(1.0, sum(map(_area, boxes)) / _area(whole)), tuple(boxes))
