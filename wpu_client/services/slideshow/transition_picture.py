"""A Gtk.Picture stand-in that animates between slides.

    picture.show(texture)          next image, with the configured transition
    picture.set_paintable(frame)   immediate (video frames; cancels a transition)
    picture.set_content_fit(fit)   fill / contain / cover, as Gtk.Picture

Drawn with GtkSnapshot on the GPU: each frame of a transition is a few textured
quads and colour rectangles, no per-pixel work in Python. Avoid clips and
transforms per band: on GTK 4.8 each one renders offscreen, and a few dozen a
frame drop a Pi 4 to 2-3 fps.
Transitions are listed in transition_geometry.TRANSITIONS.
"""

import random
from typing import Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Graphene", "1.0")
from gi.repository import Gdk, Graphene, Gtk  # noqa: E402

from wpu_client.services.slideshow.transition_geometry import (  # noqa: E402
    DEFAULT_TRANSITION,
    RANDOM_POOL,
    TRANSITIONS,
    direction_vector,
    ease_in_out,
    fit_rect,
    page_turn,
    paper_curl,
)

_FIT_MODES = {Gtk.ContentFit.FILL: "fill", Gtk.ContentFit.CONTAIN: "fit", Gtk.ContentFit.COVER: "crop"}


def _rect(x, y, w, h) -> Graphene.Rect:
    return Graphene.Rect().init(x, y, w, h)


def _point(x, y) -> Graphene.Point:
    return Graphene.Point().init(x, y)


def _rgba(spec: str, alpha: Optional[float] = None) -> Gdk.RGBA:
    c = Gdk.RGBA()
    if not c.parse(spec):
        c.parse("black")
    if alpha is not None:
        c.alpha = alpha
    return c


class TransitionPicture(Gtk.Widget):
    def __init__(
        self, transition: str = DEFAULT_TRANSITION, duration_ms: int = 1000, background: str = "black"
    ):
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.set_overflow(Gtk.Overflow.HIDDEN)
        self._paintable: Optional[Gdk.Paintable] = None
        self._previous: Optional[Gdk.Paintable] = None
        self._fit = "fill"
        self._transition = transition if transition in TRANSITIONS else DEFAULT_TRANSITION
        self._duration_us = max(0, int(duration_ms)) * 1000
        self._bg = _rgba(background)
        self._paper = _rgba("#f4efe4")  # reverse side of the page
        self._black = _rgba("black")
        self._active: Optional[str] = None  # transition being drawn
        self._start_us = 0
        self._progress = 1.0
        self._tick_id = 0

    # ── Gtk.Picture-compatible surface ──────────────────────────────────
    def set_content_fit(self, fit: Gtk.ContentFit) -> None:
        self._fit = _FIT_MODES.get(fit, "fill")
        self.queue_draw()

    def get_paintable(self) -> Optional[Gdk.Paintable]:
        return self._paintable

    def set_paintable(self, paintable: Optional[Gdk.Paintable]) -> None:
        """Show `paintable` now, no transition (video frames come through here)."""
        self._stop()
        self._paintable = paintable
        self.queue_draw()

    # ── transitions ─────────────────────────────────────────────────────
    def show(self, paintable: Gdk.Paintable, transition: Optional[str] = None) -> None:
        """Move to `paintable` with `transition` (default: the configured one)."""
        name = transition or self._transition
        if name == "random":
            name = random.choice(RANDOM_POOL)
        if self._paintable is None or name == "none" or self._duration_us == 0 or not self.get_mapped():
            self.set_paintable(paintable)
            return
        # A transition still running: start the next from what is on screen now.
        self._stop()
        self._previous, self._paintable = self._paintable, paintable
        self._active = name
        self._progress = 0.0
        self._start_us = 0
        self._tick_id = self.add_tick_callback(self._on_tick)
        self.queue_draw()

    def _on_tick(self, _widget, clock) -> bool:
        now = clock.get_frame_time()
        if not self._start_us:
            self._start_us = now
        self._progress = min(1.0, (now - self._start_us) / self._duration_us)
        self.queue_draw()
        if self._progress >= 1.0:
            self._tick_id = 0
            self._active = None
            self._previous = None
            return False
        return True

    def _stop(self) -> None:
        if self._tick_id:
            self.remove_tick_callback(self._tick_id)
            self._tick_id = 0
        self._active = None
        self._previous = None

    # ── drawing ─────────────────────────────────────────────────────────
    def do_measure(self, orientation, for_size):
        return (0, 0, -1, -1)

    def _draw(self, s, paintable, w: float, h: float, page: bool = False) -> None:
        """`paintable` fitted into the w x h box at the current origin. `page`: also
        paint the background under it, so letterbox bars move with the slide."""
        if page:
            s.append_color(self._bg, _rect(0, 0, w, h))
        if paintable is None:
            return
        x, y, pw, ph = fit_rect(
            paintable.get_intrinsic_width(), paintable.get_intrinsic_height(), w, h, self._fit
        )
        s.save()
        s.translate(_point(x, y))
        paintable.snapshot(s, pw, ph)
        s.restore()

    def do_snapshot(self, s) -> None:
        w, h = float(self.get_width()), float(self.get_height())
        if w <= 0 or h <= 0:
            return
        s.push_clip(_rect(0, 0, w, h))
        if self._active is None or self._previous is None:
            self._draw(s, self._paintable, w, h)
        else:
            t = ease_in_out(self._progress)
            draw = getattr(self, "_t_" + self._active.split("-")[0].replace("page", "page_turn"), None)
            if self._active == "fade-black":
                draw = self._t_fade_black
            (draw or self._t_fade)(s, w, h, t, self._active)
        s.pop()

    def _with_opacity(self, s, alpha: float, fn) -> None:
        s.push_opacity(min(1.0, max(0.0, alpha)))
        fn()
        s.pop()

    def _t_fade(self, s, w, h, t, _name) -> None:
        self._draw(s, self._previous, w, h)
        self._with_opacity(s, t, lambda: self._draw(s, self._paintable, w, h, page=True))

    def _t_fade_black(self, s, w, h, t, _name) -> None:
        s.append_color(self._black, _rect(0, 0, w, h))
        if t < 0.5:
            self._with_opacity(s, 1 - 2 * t, lambda: self._draw(s, self._previous, w, h))
        else:
            self._with_opacity(s, 2 * t - 1, lambda: self._draw(s, self._paintable, w, h))

    def _shifted(self, s, dx, dy, paintable, w, h) -> None:
        s.save()
        s.translate(_point(dx, dy))
        self._draw(s, paintable, w, h, page=True)
        s.restore()

    def _t_slide(self, s, w, h, t, name) -> None:
        vx, vy = direction_vector(name.split("-", 1)[1])
        self._draw(s, self._previous, w, h)
        self._shifted(s, -vx * (1 - t) * w, -vy * (1 - t) * h, self._paintable, w, h)

    def _t_push(self, s, w, h, t, name) -> None:
        vx, vy = direction_vector(name.split("-", 1)[1])
        self._shifted(s, vx * t * w, vy * t * h, self._previous, w, h)
        self._shifted(s, -vx * (1 - t) * w, -vy * (1 - t) * h, self._paintable, w, h)

    def _t_wipe(self, s, w, h, t, name) -> None:
        vx, vy = direction_vector(name.split("-", 1)[1])
        self._draw(s, self._previous, w, h)
        if vx:
            cw = w * t
            clip = _rect(0 if vx > 0 else w - cw, 0, cw, h)
        else:
            ch = h * t
            clip = _rect(0, 0 if vy > 0 else h - ch, w, ch)
        s.push_clip(clip)
        self._draw(s, self._paintable, w, h, page=True)
        s.pop()

    def _about_centre(self, s, w, h, fn) -> None:
        s.save()
        s.translate(_point(w / 2, h / 2))
        fn()
        s.translate(_point(-w / 2, -h / 2))
        s.restore()

    def _t_zoom(self, s, w, h, t, _name) -> None:
        def old():
            k = 1 + 0.12 * t
            s.scale(k, k)
            s.translate(_point(-w / 2, -h / 2))
            self._with_opacity(s, 1 - t, lambda: self._draw(s, self._previous, w, h))

        def new():
            k = 0.82 + 0.18 * t
            s.scale(k, k)
            s.translate(_point(-w / 2, -h / 2))
            self._with_opacity(s, t, lambda: self._draw(s, self._paintable, w, h, page=True))

        self._about_centre(s, w, h, old)
        self._about_centre(s, w, h, new)

    def _t_rotate(self, s, w, h, t, _name) -> None:
        self._with_opacity(s, 1 - t, lambda: self._draw(s, self._previous, w, h))

        def new():
            s.rotate(-90 * (1 - t))
            k = 0.3 + 0.7 * t
            s.scale(k, k)
            s.translate(_point(-w / 2, -h / 2))
            self._with_opacity(s, min(1.0, 2 * t), lambda: self._draw(s, self._paintable, w, h, page=True))

        self._about_centre(s, w, h, new)

    def _t_flip(self, s, w, h, t, _name) -> None:
        first = t < 0.5
        angle = 180 * t if first else -180 * (1 - t)
        paintable = self._previous if first else self._paintable

        def card():
            s.perspective(2.0 * w)
            s.rotate_3d(angle, Graphene.Vec3.y_axis())
            s.translate(_point(-w / 2, -h / 2))
            self._draw(s, paintable, w, h, page=True)

        self._about_centre(s, w, h, card)

    def _t_cube(self, s, w, h, t, _name) -> None:
        half = w / 2

        def face(paintable, angle):
            def draw():
                s.perspective(2.5 * w)
                s.translate_3d(Graphene.Point3D().init(0, 0, -half))
                s.rotate_3d(angle, Graphene.Vec3.y_axis())
                s.translate_3d(Graphene.Point3D().init(0, 0, half))
                s.translate(_point(-w / 2, -h / 2))
                self._draw(s, paintable, w, h, page=True)

            self._about_centre(s, w, h, draw)

        a = -90 * t  # old face turns away to the left, new one comes from the right
        faces = [(self._previous, a), (self._paintable, a + 90)]
        faces.sort(key=lambda f: -abs(f[1]))  # the face turned further away first
        for paintable, angle in faces:
            if abs(angle) < 90:
                face(paintable, angle)

    def _t_page_turn(self, s, w, h, t, _name) -> None:
        """A plain sheet of paper curls off from the right edge to the left while the
        new slide fades in underneath. The sheet is drawn without the image on it:
        the curl in fine shaded bands, and the part already turned over as translucent
        paper that clears as the turn completes. Only colour rectangles, which the
        Pi 4's GPU draws at full rate."""
        self._t_fade(s, w, h, t, _name)
        pt = page_turn(t, w, columns=2)
        bands, (o0, o1) = paper_curl(t, w)
        # Shadow of the curl on the slide, fading to the right.
        x0, x1 = pt.shadow
        if x1 > x0:
            steps = 8
            for i in range(steps):
                a = x0 + (x1 - x0) * i / steps
                s.append_color(
                    _rgba("black", 0.25 * (1 - i / steps)), _rect(a, 0, (x1 - x0) / steps + 0.5, h)
                )
        for b in bands:
            band = _rect(b.lo - 0.5, 0, b.hi - b.lo + 1.0, h)
            s.append_color(self._paper, band)
            if b.shade > 0:
                s.append_color(_rgba("black", b.shade), band)
        if o1 > o0:
            # The turned-over sheet, reverse side up: translucent, fading as it goes.
            s.append_color(_rgba(self._paper.to_string(), 0.85 * (1 - t)), _rect(o0, 0, o1 - o0, h))
