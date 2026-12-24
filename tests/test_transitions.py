import math

import pytest
from pydantic import ValidationError

from wpu_client.config.settings import SlideshowConfig
from wpu_client.services.slideshow.transition_geometry import (
    RANDOM_POOL,
    TRANSITIONS,
    curl_x,
    ease_in_out,
    fit_rect,
    page_turn,
    paper_curl,
)

W = 1920.0


def test_config_defaults_and_validation():
    c = SlideshowConfig()
    assert c.transition == "page-turn" and c.transition_duration_ms == 1200
    assert (c.camera_preview_width, c.camera_preview_height) == (320, 240)
    for name in TRANSITIONS:
        SlideshowConfig(transition=name)
    with pytest.raises(ValidationError):
        SlideshowConfig(transition="spin-wildly")


def test_transition_names():
    for kind in ("slide", "push", "wipe"):
        for d in ("left", "right", "up", "down"):
            assert f"{kind}-{d}" in TRANSITIONS
    assert "none" not in RANDOM_POOL and "random" not in RANDOM_POOL and "page-turn" in RANDOM_POOL


def test_ease():
    assert ease_in_out(0) == 0 and ease_in_out(1) == 1 and ease_in_out(0.5) == pytest.approx(0.5)
    xs = [ease_in_out(i / 20) for i in range(21)]
    assert xs == sorted(xs)


def test_fit_rect():
    assert fit_rect(1000, 1000, 1920, 1080, "fill") == (0, 0, 1920, 1080)
    x, y, w, h = fit_rect(1000, 1000, 1920, 1080, "fit")
    assert (w, h) == (1080, 1080) and x == 420 and y == 0
    x, y, w, h = fit_rect(1000, 1000, 1920, 1080, "crop")
    assert (w, h) == (1920, 1920) and y == -420


def test_page_turn_start_and_end():
    start = page_turn(0.0, W)
    assert all(c.dst0 == c.src0 and c.dst1 == c.src1 and not c.back for c in start.columns)  # flat
    end = page_turn(1.0, W)
    assert all(max(c.dst0, c.dst1) <= 0.5 for c in end.columns)  # page gone off screen


def test_page_turn_middle():
    pt = page_turn(0.5, W)
    # fixed columns tile the whole page
    assert sum(c.src1 - c.src0 for c in pt.columns) == pytest.approx(W)
    # nothing lands right of the curl
    assert max(max(c.dst0, c.dst1) for c in pt.columns) <= pt.fold + pt.radius + 1e-6
    # left to right: flat front, curl, reverse side; reverse side mirrored
    backs = [c.back for c in pt.columns]
    assert backs == sorted(backs)
    assert all(c.dst1 <= c.dst0 for c in pt.columns if c.back and c.src0 > pt.fold + 2 * pt.radius)
    # flat columns untouched
    assert all(c.dst0 == c.src0 for c in pt.columns if c.src1 <= pt.fold)


def test_curl_is_continuous():
    fold, r = 1000.0, 200.0
    xs = [fold - 50 + i for i in range(1500)]
    ys = [curl_x(x, fold, r) for x in xs]
    assert max(abs(b - a) for a, b in zip(ys, ys[1:], strict=False)) <= 1.0 + 1e-9


def test_page_turn_moves_monotonically():
    folds = [page_turn(p / 10, W).fold for p in range(11)]
    assert folds == sorted(folds, reverse=True)
    assert folds[0] == W and folds[-1] == pytest.approx(-0.11 * W)
    assert math.isfinite(sum(folds))


def test_paper_curl():
    bands, over = paper_curl(0.0, W)
    assert bands == [] or all(b.hi <= W + 1e-6 for b in bands)
    bands, over = paper_curl(0.5, W)
    pt = page_turn(0.5, W)
    assert len(bands) == 24
    assert all(pt.fold - 1e-6 <= b.lo <= b.hi <= pt.fold + pt.radius + 1e-6 for b in bands)
    assert [b.back for b in bands] == sorted(b.back for b in bands)  # front first, reverse on top
    assert over[1] == pytest.approx(pt.fold) and over[0] < over[1]
    bands, over = paper_curl(1.0, W)
    assert all(b.hi <= 0.5 for b in bands) and over[1] <= 0.5
