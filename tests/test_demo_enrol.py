"""Demo mode enroller: captures kept in memory, triggers, the gallery entry it writes, retention."""

import base64
import io
import json
import os
import stat
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from wpu_client.services.face_recognition import demo_enrol
from wpu_client.services.face_recognition.asset_fetcher import load_cached_character_art
from wpu_client.services.face_recognition.demo_enrol import DemoEnroller
from wpu_client.services.face_recognition.diagnostic_gallery import DiagnosticGallery


def _cfg(**kw):
    base = dict(demo_service_url="http://svc:18090", demo_auto_enrol_s=2.0, demo_frames=3,
                demo_gender=None, demo_retention_h=24.0, demo_timeout_s=5.0)
    base.update(kw)
    return SimpleNamespace(**base)


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)


def _webp():
    buf = io.BytesIO()
    Image.new("RGBA", (16, 20), (10, 20, 30, 255)).save(buf, "WEBP")
    return base64.b64encode(buf.getvalue()).decode()


def _response():
    geo = {"character_id": "M01", "registry_version": "stock-v2", "crop_box": [1, 2, 17, 22],
           "scene_size": [100, 100], "art_size": [16, 20]}
    return {"characters": [{"character_id": "M01", "artifact": "character_M01.webp", "geometry": geo}],
            "artifacts": [{"name": "character_M01.webp", "data": _webp()}],
            "generation": {"gender": "male", "gender_source": "estimated", "registry_version": "stock-v2"}}


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._body, self.text = code, body, json.dumps(body)

    def json(self):
        return self._body


@pytest.fixture
def posted(monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append((url, json))
        return _Resp(200, _response())

    monkeypatch.setattr(demo_enrol.httpx, "post", fake_post)
    return calls


def _wait(pred, s=5.0):
    end = time.time() + s
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_keeps_only_the_best_captures(tmp_path):
    e = DemoEnroller(_cfg(), str(tmp_path), "mobilenet")
    for i in range(12):
        e.offer("t1", _frame(i), (10, 10, 40 + i * 5, 40 + i * 5), np.ones(512))
    kept = e._samples["t1"]
    assert len(kept) == demo_enrol.KEEP and kept[0][0] >= kept[-1][0]


def test_auto_trigger_waits_for_time_and_captures(tmp_path, posted):
    e = DemoEnroller(_cfg(), str(tmp_path), "mobilenet")
    for i in range(3):
        e.offer("t1", _frame(i), (10, 10, 80, 80), np.ones(512))
    e.tick(["t1"])
    assert posted == []                                # held < 2 s
    e._first_seen["t1"] -= 5
    e.tick(["t1"])
    assert _wait(lambda: (tmp_path / "x").exists() or any(p.name.startswith("demo-") for p in tmp_path.iterdir()))
    url, body = posted[0]
    assert url == "http://svc:18090/v1/sketch/character/frames"
    assert len(body["frames"]) == 3 and "gender" not in body


def test_entry_is_a_private_gallery_entry_with_character_art(tmp_path, posted):
    e = DemoEnroller(_cfg(demo_gender="male"), str(tmp_path), "mobilenet")
    e.offer("t1", _frame(), (10, 10, 80, 80), np.ones(512))
    assert e.enrol("t1", reason="key")
    assert _wait(lambda: any(p.name.startswith("demo-") for p in tmp_path.iterdir()))
    entry = next(p for p in tmp_path.iterdir() if p.name.startswith("demo-"))
    assert posted[0][1]["gender"] == "male"
    assert stat.S_IMODE(os.stat(entry).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(entry / "meta.json").st_mode) == 0o600
    g = DiagnosticGallery(str(tmp_path))
    assert g.load() == 1
    ge = g.entries()[0]
    assert ge.gender == "male" and "mobilenet" in ge.vectors
    arts = load_cached_character_art(entry / "characters")
    assert [a["character_id"] for a in arts] == ["M01"]
    assert not list(tmp_path.glob("*.jpg")) and not list(entry.rglob("*.jpg"))   # captures never on disk


def test_failed_request_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_enrol.httpx, "post", lambda *a, **k: _Resp(422, {"error": "NO_FACE"}))
    e = DemoEnroller(_cfg(), str(tmp_path), "mobilenet")
    e.offer("t1", _frame(), (10, 10, 80, 80), np.ones(512))
    e.enrol("t1")
    assert _wait(lambda: "t1" not in e._busy)
    assert not any(p.name.startswith(("demo-", ".demo-")) for p in tmp_path.iterdir())


def test_purge_removes_old_and_all(tmp_path):
    old, new = tmp_path / "demo-old", tmp_path / "demo-new"
    old.mkdir()
    new.mkdir()
    (tmp_path / "seeded").mkdir()                      # not a demo entry: never touched
    past = time.time() - 48 * 3600
    os.utime(old, (past, past))
    e = DemoEnroller(_cfg(), str(tmp_path), "mobilenet")   # purges > 24 h at start
    assert not old.exists() and new.exists()
    e.purge()
    assert not new.exists() and (tmp_path / "seeded").exists()


def test_service_reads_demo_art_and_duo_follows_setting(tmp_path, posted, monkeypatch):
    from wpu_client.services.face_recognition import face_service as fs

    e = DemoEnroller(_cfg(), str(tmp_path), "mobilenet")
    e.offer("t1", _frame(), (10, 10, 80, 80), np.ones(512))
    e.enrol("t1")
    assert _wait(lambda: any(p.name.startswith("demo-") for p in tmp_path.iterdir()))
    s = object.__new__(fs.FaceRecognitionService)
    s._diagnostic_mode = True
    s._gallery = DiagnosticGallery(str(tmp_path))
    s._gallery.load()
    s._demo = e
    s.config = SimpleNamespace(scene_source="compose", scene_source_fallback=False, demo_duo=False)
    slug = s._gallery.entries()[0].slug
    cut = s._cutouts_for(slug)
    assert [a["character_id"] for a in cut["characters"]] == ["M01"] and cut["sau"] is None
    assert s._build_duo_sketch_dir({}, {}, slug, slug) is None       # demo_duo off: singles only

    calls = []

    def fake_duo(arts_a, arts_b, g_a, g_b, scenes, cfg, out):
        calls.append((len(arts_a), len(arts_b)))
        out.mkdir(parents=True, exist_ok=True)
        (out / "character_scene_d1f.jpg").write_bytes(b"x")

    monkeypatch.setattr(fs, "compose_duo_character", fake_duo)
    s.config.demo_duo = True
    s._duo_assets_root = tmp_path / "assets" / "duo"
    s._assets_dir = lambda rid: tmp_path / "assets" / rid
    s._enforce_asset_budget = lambda protect=None: None
    out = s._build_duo_sketch_dir({"gender": "male"}, {"gender": "male"}, slug, slug)
    assert out is not None and calls == [(1, 1)]


def test_purge_removes_composed_single_and_duo_slides(tmp_path):
    gal, assets = tmp_path / "gal", tmp_path / "assets"
    duo = assets / "duo"
    for d in (gal / "demo-a", gal / "demo-b", assets / "demo-a", assets / "demo-gone", assets / "seeded",
              duo / "demo-a__demo-b", duo / "demo-a__demo-gone", duo / "seeded__other"):
        d.mkdir(parents=True)
    e = DemoEnroller(_cfg(), str(gal), "mobilenet", asset_dirs=(assets, duo))   # start: orphans go
    assert (assets / "demo-a").exists() and (duo / "demo-a__demo-b").exists()
    assert not (assets / "demo-gone").exists() and not (duo / "demo-a__demo-gone").exists()
    e.purge()                                                                     # stop: all demo go
    assert not (assets / "demo-a").exists() and not (duo / "demo-a__demo-b").exists()
    assert (assets / "seeded").exists() and (duo / "seeded__other").exists()


# ── on-screen status for the visitor (2026-12-17) ─────────────────────────────

def test_status_enrolling_then_done(tmp_path, posted):
    seen = []
    e = DemoEnroller(_cfg(), str(tmp_path), "mobilenet", on_status=seen.append)
    e.offer("t1", _frame(), (10, 10, 80, 80), np.ones(512))
    e.enrol("t1")
    assert _wait(lambda: seen[-1:] == ["done"])
    assert seen == ["enrolling", "done"]


def test_status_failed_and_a_broken_callback_does_not_break_enrolment(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_enrol.httpx, "post", lambda *a, **k: _Resp(500, {}))
    seen = []
    e = DemoEnroller(_cfg(), str(tmp_path), "mobilenet", on_status=seen.append)
    e.offer("t1", _frame(), (10, 10, 80, 80), np.ones(512))
    e.enrol("t1")
    assert _wait(lambda: seen[-1:] == ["failed"])

    def boom(_state):
        raise RuntimeError("display gone")
    e2 = DemoEnroller(_cfg(), str(tmp_path), "mobilenet", on_status=boom)
    e2.offer("t2", _frame(), (10, 10, 80, 80), np.ones(512))
    assert e2.enrol("t2")
    assert _wait(lambda: "t2" not in e2._busy)


def test_slideshow_banner_shows_then_expires(monkeypatch):
    from wpu_client.core.events import Event
    from wpu_client.services.slideshow import slideshow_service as ss
    svc = ss.SlideshowService.__new__(ss.SlideshowService)
    import threading
    svc._overlay_lock, svc._banner_text, svc._banner_hide_time = threading.Lock(), None, 0
    now = [1000.0]
    monkeypatch.setattr(ss.time, "time", lambda: now[0])
    svc._on_demo_status(Event("demo.status", {"state": "done", "text": "Done!", "seconds": 6}))
    assert svc.get_banner_text() == "Done!"
    now[0] += 7
    assert svc.get_banner_text() is None
    svc._on_demo_status(Event("demo.status", {"state": "enrolling", "text": "", "seconds": 60}))
    assert svc.get_banner_text() is None                      # empty text = no banner
