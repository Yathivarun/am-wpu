"""Demo mode: enrol a visitor at the wall unit and get their character art on the spot.

Demo mode is diagnostic mode (local gallery, local slides, no master server) whose
gallery fills itself: a face nobody knows is held in front of the camera, the unit
picks its best captures, sends them to sketch-service's demo endpoint
(POST /v1/sketch/character/frames), and writes what comes back as a new gallery entry:

    <demo_gallery_dir>/<slug>/
        meta.json                 {"name", "gender", "models", "demo": true, "created"}
        embedding_<model>.npy     the unit's own recognition vector (mean of the captures)
        sketches/                 empty: no SAU/FRU cutouts in demo mode
        characters/chr_<id>.webp  + characters.json (the same layout base mode caches)

The gallery reload then releases the "Not recognized" face, and the next frame matches
the new entry and shows the character slides. Captures stay in memory only and are
never written to disk; nothing goes to the master server or MinIO. Entries are removed
when the service stops and once they are older than `demo_retention_h`, together with
the slides composed from them (single and duo).

Duo: two demo visitors in view together get the character_duo scenes (each roster already
holds the duo figures of the visitor's gender); `demo_duo: false` keeps single slides only.

Triggers: automatic (an unrecognised face held for `demo_auto_enrol_s`) and the
operator's key on the wall display (event "demo.enrol").

The visitor is told what is happening: `on_status(state)` is called with "enrolling" when
a request starts, then "done" or "failed"; the face service turns it into on-screen text.
"""

import base64
import json
import logging
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import cv2
import httpx
import numpy as np

logger = logging.getLogger(__name__)

DEMO_PREFIX = "demo-"
FRAMES_PATH = "/v1/sketch/character/frames"
MAX_SIDE = 1280          # captures are downscaled to this before upload
KEEP = 8                 # candidate captures kept per face (the best `frames` are sent)


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _encode(frame_bgr: np.ndarray) -> bytes:
    h, w = frame_bgr.shape[:2]
    s = min(1.0, MAX_SIDE / float(max(h, w)))
    if s < 1.0:
        frame_bgr = cv2.resize(frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes()


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _private_write(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    os.chmod(path, 0o600)


class DemoEnroller:
    """Collects captures of unrecognised faces and turns them into gallery entries."""

    def __init__(self, config, gallery_dir: str, model_name: str,
                 on_enrolled: Optional[Callable[[str], None]] = None,
                 on_status: Optional[Callable[[str], None]] = None,
                 asset_dirs=()):
        self.cfg = config
        # Folders where slides composed from demo entries are cached (single: <slug>/,
        # duo: <slug a>__<slug b>/). Purged with the entries they were made from.
        self.asset_dirs = [Path(d) for d in asset_dirs]
        self.dir = Path(gallery_dir)
        self.model = model_name
        self.on_enrolled = on_enrolled
        self.on_status = on_status
        self._lock = threading.Lock()
        self._samples: dict[str, list] = {}       # track id -> [(score, jpeg, vector)]
        self._first_seen: dict[str, float] = {}
        self._busy: set[str] = set()
        self._done: set[str] = set()
        self._count = 0
        _private_dir(self.dir)
        self.purge(older_than_h=float(getattr(config, "demo_retention_h", 24.0)))

    # ── captures ────────────────────────────────────────────────────────────
    def offer(self, track_id: str, frame_bgr: np.ndarray, box, vector) -> None:
        """One frame of an unrecognised face; keeps the best few per face, in memory."""
        if track_id in self._done:
            return
        x, y, w, h = (int(v) for v in box)
        fh, fw = frame_bgr.shape[:2]
        crop = frame_bgr[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)]
        if crop.size == 0:
            return
        score = float(w * h) * min(1.0, _sharpness(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)) / 100.0)
        with self._lock:
            self._first_seen.setdefault(track_id, time.time())
            kept = self._samples.setdefault(track_id, [])
            if len(kept) >= KEEP and score <= kept[-1][0]:
                return
        jpeg = _encode(frame_bgr)
        with self._lock:
            kept = self._samples.setdefault(track_id, [])
            kept.append((score, jpeg, np.asarray(vector, np.float32)))
            kept.sort(key=lambda s: -s[0])
            del kept[KEEP:]

    def forget(self, live_ids) -> None:
        """Drop captures of faces no longer tracked (they left, or were recognised)."""
        live = set(live_ids)
        with self._lock:
            for tid in list(self._samples):
                if tid not in live and tid not in self._busy:
                    self._samples.pop(tid, None)
                    self._first_seen.pop(tid, None)

    # ── triggers ────────────────────────────────────────────────────────────
    def tick(self, unrecognised_ids) -> None:
        """Auto trigger: an unrecognised face held long enough, with enough captures."""
        after = float(getattr(self.cfg, "demo_auto_enrol_s", 2.0) or 0)
        if after <= 0:
            return
        now = time.time()
        for tid in unrecognised_ids:
            with self._lock:
                ready = (tid in self._first_seen and now - self._first_seen[tid] >= after
                         and len(self._samples.get(tid, [])) >= self._frames()
                         and tid not in self._busy and tid not in self._done)
            if ready:
                self.enrol(tid, reason="auto")

    def enrol_best(self, unrecognised_ids) -> Optional[str]:
        """Operator trigger: enrol the unrecognised face with the most captures."""
        with self._lock:
            cands = [t for t in unrecognised_ids if self._samples.get(t) and t not in self._busy]
            if not cands:
                return None
            tid = max(cands, key=lambda t: self._samples[t][0][0])
        self.enrol(tid, reason="key")
        return tid

    def _frames(self) -> int:
        return max(1, min(5, int(getattr(self.cfg, "demo_frames", 3))))

    def enrol(self, track_id: str, reason: str = "") -> bool:
        with self._lock:
            if track_id in self._busy or not self._samples.get(track_id):
                return False
            self._busy.add(track_id)
            samples = list(self._samples[track_id][: self._frames()])
        logger.info(f"Demo enrol started ({reason}): {len(samples)} capture(s)")
        self._status("enrolling")
        threading.Thread(target=self._enrol, args=(track_id, samples), daemon=True,
                         name="demo-enrol").start()
        return True

    # ── the request and the gallery entry ───────────────────────────────────
    def _enrol(self, track_id: str, samples) -> None:
        t0 = time.time()
        slug = f"{DEMO_PREFIX}{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        try:
            body = {
                "job_id": f"wpu-{slug}",
                "registration_id": slug,
                "frames": [base64.b64encode(j).decode() for _, j, _ in samples],
            }
            gender = getattr(self.cfg, "demo_gender", None)
            if gender:
                body["gender"] = gender
            url = str(self.cfg.demo_service_url).rstrip("/") + FRAMES_PATH
            r = httpx.post(url, json=body, timeout=float(getattr(self.cfg, "demo_timeout_s", 60)))
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            resp = r.json()
            vec = np.mean([v for _, _, v in samples], axis=0)
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            self._write_entry(slug, resp, vec)
            with self._lock:
                self._done.add(track_id)
                self._samples.pop(track_id, None)
            logger.info(f"Demo enrol done: {slug}, {len(resp.get('characters') or [])} character art(s), "
                        f"gender {resp.get('generation', {}).get('gender')} "
                        f"({resp.get('generation', {}).get('gender_source')}), {time.time() - t0:.1f}s")
            if self.on_enrolled:
                self.on_enrolled(slug)
            self._status("done")
        except Exception as e:
            logger.error(f"Demo enrol failed after {time.time() - t0:.1f}s: {e}")
            self._status("failed")
        finally:
            with self._lock:
                self._busy.discard(track_id)

    def _status(self, state: str) -> None:
        if self.on_status is None:
            return
        try:
            self.on_status(state)
        except Exception:              # the on-screen text must never break an enrolment
            logger.exception("demo status callback failed")

    def _write_entry(self, slug: str, resp: dict, vec: np.ndarray) -> None:
        arts = {a["name"]: a for a in resp.get("artifacts") or []}
        chars = resp.get("characters") or []
        if not chars:
            raise RuntimeError("the service returned no character art")
        gen = resp.get("generation") or {}
        tmp = self.dir / f".{slug}.tmp"          # dot-folders are skipped by the gallery
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        _private_dir(tmp)
        _private_dir(tmp / "sketches")
        _private_dir(tmp / "characters")
        index = []
        for c in chars:
            a = arts.get(c["artifact"])
            if a is None:
                continue
            _private_write(tmp / "characters" / f"chr_{c['character_id']}.webp", base64.b64decode(a["data"]))
            index.append({"character_id": c["character_id"], "geometry": c["geometry"]})
        _private_write(tmp / "characters" / "characters.json", json.dumps(index).encode())
        buf = tmp / f"embedding_{self.model}.npy"
        np.save(buf, vec.astype(np.float32))
        os.chmod(buf, 0o600)
        with self._lock:
            self._count += 1
            n = self._count
        meta = {"name": f"Demo visitor {n}", "gender": gen.get("gender"), "models": [self.model],
                "demo": True, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "gender_source": gen.get("gender_source"), "registry_version": gen.get("registry_version")}
        _private_write(tmp / "meta.json", json.dumps(meta, indent=1).encode())
        os.rename(tmp, self.dir / slug)

    # ── retention ───────────────────────────────────────────────────────────
    def purge(self, older_than_h: Optional[float] = None) -> int:
        """Remove demo entries (all, or those older than `older_than_h` hours)."""
        if not self.dir.is_dir():
            return 0
        cutoff = None if older_than_h is None else time.time() - older_than_h * 3600
        removed = 0
        for p in self.dir.iterdir():
            name = p.name.lstrip(".")
            if not p.is_dir() or not name.startswith(DEMO_PREFIX):
                continue
            if cutoff is not None and p.stat().st_mtime > cutoff and not p.name.startswith("."):
                continue
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
        if removed:
            logger.info(f"Demo gallery: removed {removed} entr{'y' if removed == 1 else 'ies'}")
        self._purge_assets()
        return removed

    def _purge_assets(self) -> None:
        """Remove composed slides (single and duo) of demo entries that no longer exist."""
        alive = ({p.name for p in self.dir.iterdir() if p.is_dir() and p.name.startswith(DEMO_PREFIX)}
                 if self.dir.is_dir() else set())
        removed = 0
        for root in self.asset_dirs:
            if not root.is_dir():
                continue
            for p in root.iterdir():
                demo = [n for n in p.name.split("__") if n.startswith(DEMO_PREFIX)]
                if p.is_dir() and demo and any(n not in alive for n in demo):
                    shutil.rmtree(p, ignore_errors=True)
                    removed += 1
        if removed:
            logger.info(f"Demo slides: removed {removed} composed folder(s)")
