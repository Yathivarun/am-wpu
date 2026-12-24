"""Geometry for slide transitions (no GTK here, so it is testable anywhere).

TransitionPicture (transition_picture.py) draws; this module decides where.
"""

import math
from typing import NamedTuple

# Transition names accepted by `slideshow.transition`.
DIRECTIONAL = ("slide", "push", "wipe")
DIRECTIONS = ("left", "right", "up", "down")
TRANSITIONS = (
    ("none", "fade", "fade-black", "zoom", "rotate", "flip", "cube", "page-turn")
    + tuple(f"{kind}-{d}" for kind in DIRECTIONAL for d in DIRECTIONS)
    + ("random",)
)
DEFAULT_TRANSITION = "page-turn"
# What `random` picks from: everything that moves.
RANDOM_POOL = tuple(t for t in TRANSITIONS if t not in ("none", "random"))


def ease_in_out(t: float) -> float:
    """Cubic ease-in-out on 0..1."""
    t = min(1.0, max(0.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def fit_rect(cw: float, ch: float, bw: float, bh: float, mode: str) -> tuple[float, float, float, float]:
    """Where content of size cw x ch goes in a bw x bh box: (x, y, w, h).

    fill = stretch to the box (aspect ignored), fit = letterbox, crop = cover the box
    (the overflow is clipped by the caller). The same rules as Gtk.ContentFit.
    """
    if mode == "fill" or cw <= 0 or ch <= 0:
        return (0.0, 0.0, float(bw), float(bh))
    scale = (min if mode == "fit" else max)(bw / cw, bh / ch)
    w, h = cw * scale, ch * scale
    return ((bw - w) / 2, (bh - h) / 2, w, h)


def direction_vector(direction: str) -> tuple[int, int]:
    """Unit vector the NEW slide travels along: `slide-left` comes in from the right, moving left."""
    return {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[direction]


class Column(NamedTuple):
    """A fixed vertical band of the outgoing page (page columns src0..src1) and where
    it lands on screen (dst0..dst1; dst1 < dst0 = mirrored). `back` = the paper's
    reverse side faces the viewer; `shade` = how much darker (0..1) it is drawn."""

    src0: float
    src1: float
    dst0: float
    dst1: float
    back: bool
    shade: float


class PageTurn(NamedTuple):
    fold: float  # screen x of the fold line (left of it the old page lies flat)
    radius: float  # radius of the paper cylinder
    columns: list  # Column, left to right = back to front
    shadow: tuple[float, float]  # screen x range of the curl's shadow on the new slide


def curl_x(x: float, fold: float, radius: float) -> float:
    """Screen x of page column x when the page is curled at `fold` around a cylinder."""
    d = x - fold
    if d <= 0:
        return x
    if d <= math.pi * radius:
        return fold + radius * math.sin(d / radius)
    return fold - (d - math.pi * radius)


def page_turn(progress: float, width: float, columns: int = 96, radius_frac: float = 0.11) -> PageTurn:
    """The old page curling off to the left around a cylinder, uncovering the new one.

    The page is wrapped around a vertical cylinder of radius R whose contact line (the
    fold) moves from the right edge (progress 0, nothing turned) to -R (progress 1,
    the page has left the screen). Page columns left of the fold lie flat; a column at
    distance d past the fold is at angle d/R on the cylinder and lands at
    fold + R sin(d/R); past half a turn (d > pi R) the paper lies flat again, reverse
    side up, going back to the left.

    The page is cut into `columns` fixed bands (the drawing caches one texture each),
    mapped edge by edge; left to right is also back to front, so drawing in order
    covers correctly.
    """
    W = float(width)
    R = max(1.0, radius_frac * W)
    p = min(1.0, max(0.0, progress))
    fold = W - p * (W + R)
    n = max(2, columns)
    out = []
    for i in range(n):
        a, b = W * i / n, W * (i + 1) / n
        theta = ((a + b) / 2 - fold) / R
        back = theta > math.pi / 2
        if theta <= 0:
            shade = 0.0
        elif theta <= math.pi:
            # front: darker as it turns away from the light; reverse side: lit, then
            # shaded again as it lies back down
            shade = (0.45 if not back else 0.25) * math.sin(theta)
        else:
            shade = 0.0
        out.append(Column(a, b, curl_x(a, fold, R), curl_x(b, fold, R), back, shade))
    edge = min(W, fold + R)
    shadow = (edge, edge + 0.07 * W) if 0 < p < 1 else (edge, edge)
    return PageTurn(fold, R, out, shadow)


class Band(NamedTuple):
    """One band of the plain paper sheet on screen: x lo..hi, shade 0..1, back side?"""

    lo: float
    hi: float
    shade: float
    back: bool


def paper_curl(progress: float, width: float, steps: int = 24, radius_frac: float = 0.11):
    """The plain paper sheet of the page turn, for drawing: (bands, turned_over).

    `bands` = the curled part, in `steps` equal angles from the fold round the
    cylinder (front side first, reverse side on top), clipped where the sheet ends;
    `turned_over` = the screen x range (lo, hi) of the sheet lying flat again,
    reverse side up, left of the fold (empty until more than half a turn is past it).
    """
    pt = page_turn(progress, width, columns=2, radius_frac=radius_frac)
    W, fold, R = float(width), pt.fold, pt.radius
    theta_end = (W - fold) / R  # where the sheet's right edge is on the cylinder
    bands = []
    for i in range(max(2, steps)):
        a = math.pi * i / steps
        if a >= theta_end:
            break
        b = min(math.pi * (i + 1) / steps, theta_end)
        xa, xb = fold + R * math.sin(a), fold + R * math.sin(b)
        mid = (a + b) / 2
        back = mid > math.pi / 2
        shade = (0.45 if not back else 0.22) * math.sin(mid)
        bands.append(Band(min(xa, xb), max(xa, xb), shade, back))
    over = max(0.0, (W - fold) - math.pi * R)
    turned_over = (fold - over, fold) if over > 0 else (fold, fold)
    return bands, turned_over
