"""Face recognition service - captures, recognizes, and identifies faces."""

import csv
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from picamera2 import Picamera2
from scipy.spatial.distance import cosine

from wpu_client.config.settings import FaceRecognitionConfig
from wpu_client.core.events import Event, EventBus
from wpu_client.core.service_base import ServiceBase
from wpu_client.models.api import IdentifyRequest, IdentifyResponse
from wpu_client.paths import DATA_DIR, MODELS_DIR
from wpu_client.services.face_recognition.asset_fetcher import (
    DISPLAY_DIR_NAME,
    FRU_LOCAL_NAME,
    IMAGE_SUFFIXES,
    RAW_DIR_NAME,
    SAU_LOCAL_NAME,
    clear_precomposed,
    enforce_disk_budget,
    fetch_person_assets,
    fetch_precomposed_scenes,
    link_precomposed_into,
    link_videos_into,
    load_cached_character_art,
    load_cached_sau_poses,
    touch,
)
from wpu_client.services.face_recognition.base_composer import (
    BODY_PREFIX,
    CHAR_PREFIX,
    FACE_PREFIX,
    compose_duo_body,
    compose_duo_character,
    compose_duo_face,
    compose_single_body,
    compose_single_character,
    compose_single_face,
)
from wpu_client.services.face_recognition.capture_store import build_from_config as build_capture_store
from wpu_client.services.face_recognition.demo_enrol import DemoEnroller
from wpu_client.services.face_recognition.diagnostic_gallery import DiagnosticGallery
from wpu_client.services.face_recognition.local_assets import resolve_local_cutouts
from wpu_client.utils.http import HTTPClient

logger = logging.getLogger(__name__)

DATASET_DIR = str(DATA_DIR / "dataset")
DATASET_MAX_BYTES = 30 * 1024 * 1024 * 1024  # 30 GB hard cap
DATASET_MAX_FRAMES_PER_VISIT = 50             # max frames saved per visit

# Diagnostic mode's pre-composed scenes: data/embeddings/<slug>/scenes/,
# beside the person's sketches/ cutouts folder (scene_source: precomposed).
PRECOMPOSED_GALLERY_DIR = "scenes"

# ── Local composition (both modes) ──────────────────────────────────────────
# Every visitor's slides are composed ON THE PI from two raw alpha cutouts —
# SAU (body) and FRU (face) — pasted onto the backgrounds under
# BASE_SCENES_DIR. The two modes differ only in where those cutouts come from:
#
#   base mode        downloaded from the server, cached under
#                    BASE_ASSETS_DIR/<registration_id>/raw/
#   diagnostic mode  read straight out of the seeded gallery folder
#                    data/embeddings/<slug>/sketches/ (see local_assets.py)
#
# Composed output is cached per person under <assets root>/<id>/display/ and
# per pair under <assets root>/duo/<id_a>__<id_b>/display/. The two modes get
# separate roots so an offline test run never evicts or is mistaken for real
# visitor data.
BASE_ASSETS_DIR = DATA_DIR / "base_assets"
BASE_DUO_ASSETS_DIR = BASE_ASSETS_DIR / "duo"
DIAGNOSTIC_ASSETS_DIR = DATA_DIR / "diagnostic_assets"
DIAGNOSTIC_DUO_ASSETS_DIR = DIAGNOSTIC_ASSETS_DIR / "duo"
BASE_SCENES_DIR = DATA_DIR / "base_scenes"

SAU_SINGLE_DIR = BASE_SCENES_DIR / "sau_single"
SAU_SINGLE_CONFIG_PATH = SAU_SINGLE_DIR / "scenes_config.json"
FRU_SINGLE_DIR = BASE_SCENES_DIR / "fru_single"
FRU_SINGLE_CONFIG_PATH = FRU_SINGLE_DIR / "scenes_config.json"
SAU_DUO_DIR = BASE_SCENES_DIR / "sau_duo"
SAU_DUO_CONFIG_PATH = SAU_DUO_DIR / "scenes_config.json"
FRU_DUO_DIR = BASE_SCENES_DIR / "fru_duo"
FRU_DUO_CONFIG_PATH = FRU_DUO_DIR / "scenes_config.json"
# Character scenes are the drawn-face stock images (the same art as fru_*);
# only their configs live under base_scenes/.
CHARACTER_SCENES_DIR = DATA_DIR / "stock_images"
CHARACTER_SINGLE_CONFIG_PATH = BASE_SCENES_DIR / "character_single" / "scenes_config.json"
CHARACTER_DUO_CONFIG_PATH = BASE_SCENES_DIR / "character_duo" / "scenes_config.json"

# Enable debug frame saving by setting environment variable: SAVE_DEBUG_FRAMES=1
SAVE_DEBUG_FRAMES = os.getenv("SAVE_DEBUG_FRAMES", "0") == "1"
DEBUG_FRAME_DIR = "/tmp/face_detection_debug"

# Model paths
YUNET_MODEL_PATH = str(MODELS_DIR / "face_detection_yunet_2023mar.onnx")

SFACE_MODEL_PATH = str(MODELS_DIR / "face_recognition_sface_2021dec.onnx")

# Distilled MobileFaceNet (512-D) — the alternative recognition model, selected
# with `model: mobilenet` in config.yaml. Matches the registration server's
# `auraface` gallery (YuNet 5-pt align → 112×112 → (x-127.5)/128 → L2-norm).
MOBILEFACENET_MODEL_PATH = str(MODELS_DIR / "mobilefacenet.onnx")

# ArcFace 5-point reference template (112×112) used to align faces for the
# MobileFaceNet embedder — identical to the server's auraface alignment.
_ARCFACE_REF_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# config `model` value → server gallery id sent in the identify request.
_SERVER_MODEL_ID = {"sface": "sface", "mobilenet": "auraface"}

# Used when `model` is absent or unrecognised. Must stay the gallery the server
# actually enrols into, or an unnoticed typo in config.yaml silently downgrades
# a device to querying an empty collection and it recognises nobody.
DEFAULT_MODEL = "mobilenet"

# Maximum number of faces processed per captured frame (largest-first). Caps
# per-frame CPU cost when a crowd is in view; raise/lower freely.
MAX_FACES_PER_FRAME = 2

# ─── Camera configuration (imx219) ──────────────────────────────────────────
# `rpicam-hello --list-cameras` shows the 1640x1232 sensor mode is read out
# with a (0,0)/3280x2464 crop — i.e. it uses the FULL sensor array (full
# field of view), just binned 2x2, unlike 1920x1080 (which crops the sensor)
# or 3280x2464 (full FOV but far heavier to process).
#
# Picamera2 derives every configured stream from ONE selected sensor mode, so
# `main` and `lores` below share the same full-FOV sensor readout — `lores`
# is just a cheap, small, ISP-downscaled copy of it. Lowering CAMERA_LORES_SIZE
# only reduces preview resolution/cost, it never crops the field of view.
#
#   main  -> full-FOV, decent resolution -> used for detection/recognition
#            and saved dataset frames (needs enough detail to embed/match).
#   lores -> full-FOV, tiny/cheap        -> used only for the on-screen live
#            camera preview widget, where quality doesn't matter but keeping
#            the Pi responsive does.
CAMERA_MAIN_SIZE = (1640, 1232)      # detection / dataset capture — full FOV
CAMERA_MAIN_FORMAT = "RGB888"
CAMERA_LORES_SIZE = (320, 240)       # live preview — full FOV, cheap to pull
CAMERA_LORES_FORMAT = "YUV420"

# ─── Field of view (config: camera_fov, camera_fov_offset) ──────────────────
# camera_fov < 1.0 narrows the view by cropping the sensor (libcamera ScalerCrop),
# and the crop is read from the FULL-RESOLUTION sensor mode (3280x2464), not the
# binned 1640x1232 one: cropping a binned readout would upscale fewer pixels into
# `main` and lose detail. At 0.7 the crop is 2296x1725 sensor pixels, scaled down
# by the ISP to CAMERA_MAIN_SIZE, so faces are ~1.4x larger and at least as sharp.
# Both streams come from the same crop: the preview shows exactly what is detected.


def fov_crop(max_rect, fov: float, offset=(0.0, 0.0)) -> tuple[int, int, int, int]:
    """The ScalerCrop rectangle (x, y, w, h) for a field-of-view fraction of `max_rect`.

    `max_rect` is the camera's largest crop (x0, y0, W, H); `fov` the kept fraction of
    width and height (aspect unchanged); `offset` (-1..1, -1..1) moves the crop from the
    centre towards the left/top (-1) or right/bottom (+1) edge.
    """
    x0, y0, W, H = (int(v) for v in max_rect)
    fov = min(1.0, max(0.05, float(fov)))
    cw, ch = max(2, int(W * fov) & ~1), max(2, int(H * fov) & ~1)
    ox, oy = (min(1.0, max(-1.0, float(v))) for v in offset)
    x = x0 + round((W - cw) / 2 * (1 + ox))
    y = y0 + round((H - ch) / 2 * (1 + oy))
    return (x & ~1, y & ~1, cw, ch)


def _has_composed_slides(display_dir: Path) -> bool:
    """Whether the composer wrote any scene slide (videos don't count)."""
    try:
        return display_dir.is_dir() and any(
            p.name.startswith((BODY_PREFIX, FACE_PREFIX, CHAR_PREFIX)) for p in display_dir.iterdir()
        )
    except OSError:
        return False


def _cutouts_of(assets: dict) -> dict:
    """The compose inputs out of a fetch_person_assets result."""
    return {"sau": assets["sau"], "fru": assets["fru"], "characters": assets.get("characters") or [],
            "sau_poses": assets.get("sau_poses") or {}}


def _composed_inputs_changed(changed: set) -> bool:
    """Whether a refetch replaced anything slides are composed from (a cutout
    or a character art; videos are linked, not composed)."""
    return any(not k.startswith("video_") for k in changed)


def _clear_composed(display_dir: Path) -> None:
    """Remove composed slides (and their stamps) — used when pre-composed
    scenes take over, so the two sets are never shown together."""
    try:
        for p in display_dir.iterdir():
            if p.name.startswith((BODY_PREFIX, FACE_PREFIX, CHAR_PREFIX,
                                  f".{BODY_PREFIX}", f".{FACE_PREFIX}", f".{CHAR_PREFIX}")):
                p.unlink()
    except OSError:
        pass


def _has_content(path: Path) -> bool:
    """Whether `path` is a directory with at least one file in it.

    Used to confirm a cached sketch_dir still exists before handing it out:
    the base-asset disk cap can evict a directory that an in-memory cache
    still points at.
    """
    try:
        return path.is_dir() and any(path.iterdir())
    except OSError:
        return False


class FaceRecognitionService(ServiceBase):
    """
    Face recognition service that continuously captures images,
    detects faces, and identifies them via API.

    Detects and identifies EVERY face visible in a frame (capped by
    MAX_FACES_PER_FRAME, largest-first). Each visible face gets its own
    tracking entry, its own local dataset-saving counter, and its own line
    in the on-screen overlay ("Alice (92.3%)", "Not recognized", ...).

    Image fetching / the slideshow, however, is still driven by exactly ONE
    person at a time via the existing person.detected/person.left events —
    which of the currently-visible faces produces that pair is decided by
    the single, clearly-marked _select_person_for_display() method. Nothing
    else about image fetching changes when faces are added or removed from
    frame; only that one method needs editing if a real selection
    requirement (round-robin, random, closest-face, ...) is defined later.

    Embeddings are generated locally on the Pi: YuNet detects and locates the
    face, then the configured embedder turns it into a vector. Each embedder
    mirrors its server-side counterpart exactly, so the probe vectors are
    directly comparable to the stored gallery vectors:

      mobilenet (default) → ArcFace 5-point align → 112x112 → (x-127.5)/128 →
                            MobileFaceNet → L2 → `face_vectors_auraface`
      sface               → alignCrop + feature + L2 → `face_vectors_sface`

    Only the embedding is sent to the server, and only for identity lookup;
    detection and embedding both happen on-device.

    Each visible face is first checked against the cached vectors of every
    currently-tracked person (cheap, local cosine match); only faces that
    don't match anyone already tracked fall back to the diagnostic gallery
    or a server /identify call.
    """

    def __init__(self, config: FaceRecognitionConfig, event_bus: EventBus):
        """
        Initialize the face recognition service.

        Args:
            config: Face recognition configuration
            event_bus: Event bus for inter-service communication
        """
        import os

        import psutil
        self._process = psutil.Process(os.getpid())

        super().__init__("face_recognition")
        self.config = config
        self.event_bus = event_bus
        self._camera: Optional[Picamera2] = None
        self._http_client: Optional[HTTPClient] = None

        # ── Multi-face tracking ─────────────────────────────────────────
        # registration_id (server visit id / gallery slug / a generated
        # "__unrecognized__<hex>" pseudo-id) -> per-person tracking state:
        #   person_name, face_vector, confidence, sketch_dir, unrecognized,
        #   last_seen, visit_start_time, visit_frame_count, bbox_area
        self._tracked_faces: dict[str, dict] = {}
        self._person_lock = threading.Lock()

        # Which currently-tracked face is driving the image-fetch/slideshow
        # person.detected/person.left pair. Chosen every frame by
        # _select_person_for_display() — that is the ONLY place to touch to
        # change which person's images get fetched when several are visible.
        self._displayed_registration_id: Optional[str] = None
        # Snapshot of whatever is currently displayed (person_name, confidence,
        # visit_start_time, visit_frame_count) — needed because a displayed
        # "duo" has a synthetic registration_id that isn't a key in
        # _tracked_faces, so _emit_person_left_event can't look it up there.
        self._displayed_meta: Optional[dict] = None

        # Duo composition cache: frozenset({slug_a, slug_b}) -> sketch_dir
        # (the folder of composed scene images). Built once per pair, reused
        # for as long as that exact pair stays tracked together. Both modes
        # take the same path; only the cutout source underneath differs.
        self._duo_cache: dict[frozenset, str] = {}

        # Single-person composition cache:
        # registration_id -> display/ dir of composed slides. Mirrors
        # _duo_cache; the on-disk display/ dir is the second-level cache
        # that survives restarts.
        self._single_cache: dict[str, str] = {}

        # Similarity threshold for local matching (lower = more strict)
        # Cosine distance: 0 = identical, 1 = completely different
        self._similarity_threshold = 0.4

        # Dataset / visit-log setup
        os.makedirs(DATASET_DIR, exist_ok=True)
        self._visit_log_path = os.path.join(DATASET_DIR, "visit_log.csv")
        self._init_visit_log()

        # Debug frame saving
        self._frame_save_counter = 0
        self._frames_since_last_save = 0
        self._max_debug_frames = 50
        self._save_every_n_frames = 2
        if SAVE_DEBUG_FRAMES:
            os.makedirs(DEBUG_FRAME_DIR, exist_ok=True)
            logger.info(
                f"Debug frame saving enabled. Saving every {self._save_every_n_frames} "
                f"frames (max {self._max_debug_frames} total)"
            )
            logger.info(f"Debug frames will be saved to {DEBUG_FRAME_DIR}")

        # Recognition model selection (config.yaml: "mobilenet" | "sface").
        # "mobilenet" → distilled MobileFaceNet 512-D → server's `auraface`
        #               gallery. The default, and the only gallery the live
        #               cluster actually enrols registrations into.
        # "sface"     → OpenCV SFace 128-D → server's `sface` gallery. Lighter,
        #               but that gallery is empty upstream; diagnostic use only.
        self._model_name: str = str(getattr(config, "model", DEFAULT_MODEL)).lower()
        if self._model_name not in _SERVER_MODEL_ID:
            logger.warning(
                f"Unknown recognition model '{self._model_name}' — "
                f"falling back to '{DEFAULT_MODEL}'"
            )
            self._model_name = DEFAULT_MODEL
        self._server_model_id: str = _SERVER_MODEL_ID[self._model_name]

        # Models (initialised in start())
        self._yunet_detector: Optional[cv2.FaceDetectorYN] = None
        self._sface_recognizer: Optional[cv2.FaceRecognizerSF] = None
        self._mfn_session = None          # onnxruntime session (mobilenet only)
        self._mfn_input_name: Optional[str] = None

        # Diagnostic (offline) mode — local gallery instead of server /identify
        self._diagnostic_mode: bool = getattr(config, "diagnostic_mode", False)
        self._gallery: Optional[DiagnosticGallery] = None

        # Where composed slides are cached. Separate roots per mode so a
        # diagnostic run never evicts real visitor assets under its disk cap,
        # and a gallery slug can never collide with a server registration id.
        if self._diagnostic_mode:
            self._assets_root = DIAGNOSTIC_ASSETS_DIR
            self._duo_assets_root = DIAGNOSTIC_DUO_ASSETS_DIR
        else:
            self._assets_root = BASE_ASSETS_DIR
            self._duo_assets_root = BASE_DUO_ASSETS_DIR

        # Full-frame + face-crop storage (config `capture_store`, off by
        # default). Built here, started with the camera.
        self._capture_store = build_capture_store(config)
        # How the face just handed to _process_face_vector was resolved —
        # "cache" | "gallery" | "server" — for the capture record.
        self._last_match_source: Optional[str] = None
        self._last_gallery_check = 0.0
        # Demo mode (diagnostic + self-filling gallery); see demo_enrol.py.
        self._demo: Optional[DemoEnroller] = None

    def start(self) -> None:
        """Start the face recognition service."""
        if self._running:
            logger.warning("Face recognition service is already running")
            return

        logger.info("Starting face recognition service")
        logger.info(
            f"Configuration: detection_interval={self.config.detection_interval}s, "
            f"min_face_size={self.config.min_face_size}px, n={self.config.n}"
        )
        logger.info(f"API endpoint: {self.config.api_endpoint}")
        self._running = True
        self._stop_event.clear()

        # Initialize HTTP client
        self._http_client = HTTPClient(timeout=10.0, max_retries=3)

        # Initialize camera
        # `main` (detection/dataset) and `lores` (live preview) are both
        # derived from the same sensor readout and the same crop — see the
        # CAMERA_* and FOV notes at the top. They can be resized independently
        # without affecting each other's field of view.
        try:
            self._camera = Picamera2()
            fov = float(getattr(self.config, "camera_fov", 1.0))
            streams = {
                "main": {"size": CAMERA_MAIN_SIZE, "format": CAMERA_MAIN_FORMAT},
                "lores": {"size": CAMERA_LORES_SIZE, "format": CAMERA_LORES_FORMAT},
            }
            sensor_size = None
            if fov < 1.0:
                # Full-resolution readout for the crop (see the FOV note at the top).
                sensor_size = tuple(self._camera.camera_properties["PixelArraySize"])
                try:
                    config = self._camera.create_preview_configuration(
                        **streams, sensor={"output_size": sensor_size}
                    )
                    self._camera.configure(config)
                except Exception as e:
                    logger.warning(f"Full-resolution sensor mode unavailable ({e}); cropping the binned mode")
                    sensor_size = None
            if sensor_size is None:
                config = self._camera.create_preview_configuration(**streams)
                self._camera.configure(config)
            self._camera.start()
            logger.info(
                f"Picamera2 started successfully "
                f"(main={CAMERA_MAIN_SIZE[0]}x{CAMERA_MAIN_SIZE[1]} {CAMERA_MAIN_FORMAT}, "
                f"lores={CAMERA_LORES_SIZE[0]}x{CAMERA_LORES_SIZE[1]} {CAMERA_LORES_FORMAT})"
            )
            if fov < 1.0:
                try:
                    full = self._camera.camera_controls["ScalerCrop"][1]
                    crop = fov_crop(full, fov, getattr(self.config, "camera_fov_offset", (0.0, 0.0)))
                    self._camera.set_controls({"ScalerCrop": crop})
                    logger.info(
                        f"Field of view {fov:.0%} of full: sensor crop {crop[2]}x{crop[3]} at "
                        f"({crop[0]},{crop[1]}), sensor mode "
                        f"{'x'.join(map(str, sensor_size)) if sensor_size else 'binned'}"
                    )
                except Exception as e:
                    logger.warning(f"Failed to set field of view {fov}: {e}; using the full view")

            # +15% brighter than auto-exposure's own target, so low-light
            # scenes still detect. This is exposure COMPENSATION (EV bias on
            # top of AE), not a fixed/manual exposure — AE stays on and keeps
            # adapting as light changes, just biased brighter by log2(1.15)
            # ≈ 0.2 stops. Both `main` and `lores` come from one sensor
            # readout (see CAMERA_* comment above), so this affects both.
            try:
                self._camera.set_controls({"ExposureValue": 0.2})
                logger.info("Exposure compensation set: +0.2 EV (~+15% brightness)")
            except Exception as e:
                logger.warning(f"Failed to set exposure compensation: {e}")
        except Exception as e:
            logger.error(f"Failed to start Picamera2: {e}")
            self._running = False
            return

        # Initialize YuNet detector
        try:
            self._yunet_detector = cv2.FaceDetectorYN.create(
                model=YUNET_MODEL_PATH,
                config="",
                input_size=(320, 320),
                score_threshold=0.6,
                nms_threshold=0.3,
                top_k=5000,
            )
            logger.info(f"YuNet detector initialised: {os.path.basename(YUNET_MODEL_PATH)}")
        except Exception as e:
            logger.error(f"Failed to initialise YuNet: {e}")
            self._running = False
            return

        # Initialize the configured recogniser. Both paths must match the
        # registration server's corresponding backend EXACTLY so the probe
        # embeddings are comparable to the gallery vectors:
        #   • sface     → cv2.FaceRecognizerSF.alignCrop(BGR, YuNet row) →
        #                 feature() → L2 → `face_vectors_sface` (128-D). Light on Pi CPU.
        #   • mobilenet → YuNet 5-pt align to the ArcFace template → 112×112 →
        #                 (x-127.5)/128 → MobileFaceNet ONNX → L2 →
        #                 `face_vectors_auraface` (512-D).
        try:
            if self._model_name == "mobilenet":
                import onnxruntime as ort
                # Cap the embedder at 2 cores. On the Pi 4 the unbounded session
                # grabs all 4 (~390% CPU) and starves YuNet detection + the
                # slideshow UI, queueing frames. 2 intra-op threads keep embed
                # latency ~76ms (vs ~65ms at 4) while leaving 2 cores for the
                # rest of the pipeline to run/overlap smoothly.
                so = ort.SessionOptions()
                so.intra_op_num_threads = 2
                so.inter_op_num_threads = 1
                self._mfn_session = ort.InferenceSession(
                    MOBILEFACENET_MODEL_PATH,
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )
                self._mfn_input_name = self._mfn_session.get_inputs()[0].name
                out_dim = self._mfn_session.get_outputs()[0].shape[-1]
                logger.info(
                    f"MobileFaceNet recogniser initialised: "
                    f"{os.path.basename(MOBILEFACENET_MODEL_PATH)} "
                    f"({out_dim}-D, server gallery '{self._server_model_id}')"
                )
            else:
                self._sface_recognizer = cv2.FaceRecognizerSF.create(SFACE_MODEL_PATH, "")
                logger.info(
                    f"SFace recogniser initialised: {os.path.basename(SFACE_MODEL_PATH)} "
                    f"(128-D, server gallery '{self._server_model_id}')"
                )
        except Exception as e:
            logger.error(f"Failed to initialise recogniser '{self._model_name}': {e}")
            self._running = False
            return

        # Diagnostic (offline) mode: load the local seeded gallery. Recognition
        # then happens entirely on-device — no server /identify calls.
        if self._diagnostic_mode:
            if getattr(self.config, "demo_mode", False):
                self._demo = DemoEnroller(self.config, self.config.diagnostic_gallery_dir,
                                          self._model_name, on_enrolled=self._on_demo_enrolled,
                                          on_status=self._on_demo_status,
                                          asset_dirs=(self._assets_root, self._duo_assets_root))
                self.event_bus.subscribe("display.key", self._on_demo_enrol_key)
                logger.info(
                    f"DEMO MODE ON — unrecognised faces are enrolled here (auto after "
                    f"{self.config.demo_auto_enrol_s}s, or the '{self.config.demo_enrol_key}' key); "
                    f"character art from {self.config.demo_service_url}; "
                    f"{'duo slides on' if getattr(self.config, 'demo_duo', True) else 'single slides only'}"
                )
            self._gallery = DiagnosticGallery(self.config.diagnostic_gallery_dir)
            count = self._gallery.load()
            logger.info(
                f"DIAGNOSTIC MODE ON — matching locally against {count} seeded "
                f"face(s) (threshold={self.config.diagnostic_match_threshold} cosine). "
                f"Server /identify is disabled."
            )
            if count == 0:
                logger.warning(
                    "Diagnostic gallery is empty — no one will be recognised. "
                    "Seed faces with: python scripts/seed_face.py --name ... --face ..."
                )

        if self._capture_store is not None:
            try:
                self._capture_store.start()
            except Exception as e:
                logger.error(f"Capture store failed to start — continuing without it: {e}")
                self._capture_store = None

        # Run the recognition loop in a background thread
        self._run_in_thread(self._recognition_loop)

    def stop(self) -> None:
        """Stop the face recognition service."""
        if not self._running:
            return

        logger.info("Stopping face recognition service")
        self._running = False
        self._stop_event.set()

        self._wait_for_thread(timeout=5.0)

        if self._camera:
            self._camera.stop()
            self._camera.close()
            self._camera = None

        if self._capture_store is not None:
            self._capture_store.stop()

        if self._http_client:
            self._http_client.close()
            self._http_client = None

        if getattr(self, "_demo", None) is not None:
            # Demo visitors are not kept: their art and vectors go with the session.
            self._demo.purge()

        logger.info("Face recognition service stopped")

    def get_preview_frame(self, max_size: Optional[tuple[int, int]] = None) -> Optional[np.ndarray]:
        """
        Return a live RGB frame from the low-resolution preview stream.

        Reads the `lores` stream, which is derived from the same full-FOV
        sensor mode as `main` (see the CAMERA_* constants at the top of this
        file) — so the preview keeps the camera's full field of view, it's
        just downscaled by the ISP to CAMERA_LORES_SIZE, which is cheap and
        keeps the Pi responsive.

        `max_size` (w, h) optionally downscales the returned copy further to
        fit within that box, preserving aspect ratio, if the widget needs
        something even smaller than CAMERA_LORES_SIZE. Only this display copy
        is scaled — recognition captures its own frames from the `main` stream.

        Returns None if camera is not ready.
        """
        if not self._camera or not self._running:
            return None
        try:
            yuv = self._camera.capture_array("lores")
            # lores stream is YUV420 — convert straight to RGB for display
            rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
            if max_size is not None:
                h, w = rgb.shape[:2]
                scale = min(max_size[0] / w, max_size[1] / h)
                if scale < 1.0:
                    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
                    rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
            return cv2.flip(rgb, 1)
        except Exception as e:
            logger.debug(f"Live preview capture failed: {e}")
            return None

    def _recognition_loop(self) -> None:
        """Main recognition loop - runs in background thread.

        Nothing on the per-frame path logs at INFO. The loop runs once every
        `detection_interval` (1s) whether or not anyone is in front of the
        camera, so an INFO line here is ~86k lines/day on one unit and millions
        across a fleet whose logs are shipped to a single Loki. INFO is
        reserved for transitions — a person arriving, being identified, timing
        out, leaving — which are bounded by how many visitors there are. The
        per-frame detail is all still there at DEBUG, one `log_level` away.
        """
        logger.info("Face recognition loop started")
        loop_count = 0

        while self._running and not self._stop_event.is_set():
            try:
                loop_count += 1
                logger.debug(f"[Loop #{loop_count}] Starting face detection cycle...")
                self._reload_gallery_if_changed()
                self._capture_and_process()
                self._demo_tick()
                self._check_person_timeout()
                self._publish_overlay()
            except Exception as e:
                logger.error(f"Error in recognition loop: {e}", exc_info=True)

            self._stop_event.wait(self.config.detection_interval)

        # Emit person.left for whoever was being displayed when we stopped
        with self._person_lock:
            displayed = self._displayed_registration_id
        if displayed:
            self._emit_person_left_event(displayed)
            self._displayed_registration_id = None

        logger.info("Face recognition loop ended")

    # ─────────────────────────────────────────────────────────────────────
    # Capture + per-frame detection/identification
    # ─────────────────────────────────────────────────────────────────────

    def _capture_and_process(self) -> None:
        """Capture one frame, detect all faces in it, and identify each."""
        if not self._camera:
            logger.warning("Camera is not available")
            return

        try:
            frame = self._camera.capture_array("main")
        except Exception as e:
            logger.warning(f"Failed to capture frame: {e}")
            return

        logger.debug(
            f"Frame captured: {frame.shape[1]}x{frame.shape[0]} px, "
            f"dtype={frame.dtype}, range=[{frame.min():.1f}, {frame.max():.1f}]"
        )

        # capture_array("main") gives BGR despite RGB888 config
        bgr_frame = frame
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        # ── Face detection: YuNet ──────────────────────────────────────────
        logger.debug("Running YuNet face detection...")
        h, w = bgr_frame.shape[:2]
        self._yunet_detector.setInputSize((w, h))

        cpu_before = self._process.cpu_times()
        wall_start = time.time()

        start_time = time.time()
        _, faces = self._yunet_detector.detect(bgr_frame)

        wall_end = time.time()
        cpu_after = self._process.cpu_times()
        yunet_wall_ms = (wall_end - wall_start) * 1000
        yunet_user_ms = (cpu_after.user - cpu_before.user) * 1000
        yunet_system_ms = (cpu_after.system - cpu_before.system) * 1000

        logger.debug(
            f"[YuNet] wall={yunet_wall_ms:.1f}ms | "
            f"cpu_user={yunet_user_ms:.1f}ms | "
            f"cpu_sys={yunet_system_ms:.1f}ms | "
            f"cpu_util={((yunet_user_ms + yunet_system_ms) / yunet_wall_ms * 100):.1f}%"
        )

        detection_time = time.time() - start_time

        # Keep the RAW YuNet rows (bbox + 5 landmarks). SFace.alignCrop needs
        # the landmarks, so we must NOT reduce detections to bbox-only tuples.
        # face_locations (CSS top/right/bottom/left) is built in parallel purely
        # for logging and the debug-frame overlay.
        valid_faces = []
        face_locations = []
        if faces is not None:
            coord_limit = 10 * max(h, w)
            for row in faces:
                arr = np.asarray(row, dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    continue
                if float(np.max(np.abs(arr[:14]))) > coord_limit:
                    continue
                valid_faces.append(row)
                x, y, fw, fh = arr[:4]
                face_locations.append((int(y), int(x + fw), int(y + fh), int(x)))

        store = self._capture_store
        capture_now = time.time()
        records = None
        if store is not None and store.wants(bool(valid_faces), capture_now):
            records = [self._face_record(i, row) for i, row in enumerate(valid_faces)]

        if not valid_faces:
            logger.debug(f"No faces detected (took {detection_time:.2f}s)")
            if records is not None:
                store.submit(bgr_frame, self._capture_record(capture_now, bgr_frame, yunet_wall_ms, []))
            if SAVE_DEBUG_FRAMES:
                self._frames_since_last_save += 1
                if self._frames_since_last_save >= self._save_every_n_frames:
                    if self._frame_save_counter < self._max_debug_frames:
                        self._save_debug_frame(rgb_frame, face_locations)
                    else:
                        logger.debug(
                            f"Reached max debug frames ({self._max_debug_frames}), not saving more"
                        )
                    self._frames_since_last_save = 0
            return

        logger.debug(f"Detected {len(valid_faces)} face(s) (took {detection_time:.2f}s)")

        if SAVE_DEBUG_FRAMES and self._frame_save_counter < self._max_debug_frames:
            self._save_debug_frame(rgb_frame, face_locations)

        # Largest-first, capped at MAX_FACES_PER_FRAME — process every face
        # in frame (not just the biggest one) up to that cap.
        order = sorted(
            range(len(valid_faces)),
            key=lambda i: float(valid_faces[i][2]) * float(valid_faces[i][3]),
            reverse=True,
        )[:MAX_FACES_PER_FRAME]

        processed_count = 0
        for idx in order:
            row = valid_faces[idx]
            x, y, face_width, face_height = (
                int(row[0]), int(row[1]), int(row[2]), int(row[3]),
            )

            rec = records[idx] if records is not None else {}
            if face_width < self.config.min_face_size or face_height < self.config.min_face_size:
                logger.debug(f"Skipping face too small: {face_width}x{face_height}")
                rec["status"] = "too_small"
                continue

            logger.debug(f"Processing face at ({x},{y}), size: {face_width}x{face_height}")

            # ── Embedding: configured recogniser ──────────────────────────
            # Mirrors the matching server backend EXACTLY and feeds the raw
            # YuNet detection row (bbox + 5 landmarks). BGR is required:
            # registration decodes its gallery images with cv2.imdecode
            # (BGR), so feeding RGB would shift the embedding.
            embed_start = time.time()
            try:
                face_array = self._embed_face(bgr_frame, row)
            except Exception as e:
                logger.error(f"{self._model_name} embedding failed: {e}", exc_info=True)
                rec["status"] = "embed_failed"
                continue
            rec["embed_ms"] = round((time.time() - embed_start) * 1000, 1)

            # L2-normalise (EUCLID collection convention — matches registration)
            face_array = face_array / (np.linalg.norm(face_array) + 1e-8)
            face_vector = face_array.tolist()
            bbox_area = float(face_width) * float(face_height)

            self._last_match_source = None
            if self._process_face_vector(face_vector, bgr_frame, bbox_area):
                processed_count += 1
            if getattr(self, "_demo", None) is not None:
                self._demo_offer(face_vector, bgr_frame, (x, y, face_width, face_height))
            if records is not None:
                self._fill_identity(rec, face_vector)

        logger.debug(f"Identified {processed_count}/{len(order)} processed face(s) this frame")
        self._update_display_selection()

        if records is not None:
            store.submit(
                bgr_frame, self._capture_record(capture_now, bgr_frame, yunet_wall_ms, records)
            )

    def _embed_face(self, bgr_frame: np.ndarray, yunet_row: np.ndarray) -> np.ndarray:
        """Embed the detected face with the configured model (RAW, un-normalised).

        The caller L2-normalises. `yunet_row` is the raw OpenCV YuNet detection
        row: [x, y, w, h, 5×(landmark_x, landmark_y), score].
        """
        if self._model_name == "mobilenet":
            # YuNet's 5 landmarks (indices 4:14) are already in the ArcFace
            # template order; align → 112×112 → RGB → (x-127.5)/128 → ONNX.
            lmk = np.asarray(yunet_row[4:14], dtype=np.float32).reshape(5, 2)
            matrix, _ = cv2.estimateAffinePartial2D(
                lmk, _ARCFACE_REF_LANDMARKS, method=cv2.LMEDS
            )
            if matrix is None:
                raise RuntimeError("face alignment failed (no affine transform)")
            aligned = cv2.warpAffine(
                bgr_frame, matrix, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0
            )
            rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
            blob = ((rgb.astype(np.float32) - 127.5) * 0.0078125).transpose(2, 0, 1)[
                None, ...
            ]
            out = self._mfn_session.run(None, {self._mfn_input_name: blob})
            return out[0][0].astype(np.float32)

        # Default: OpenCV SFace (alignCrop handles alignment internally).
        aligned = self._sface_recognizer.alignCrop(bgr_frame, yunet_row)
        return self._sface_recognizer.feature(aligned).flatten().astype(np.float32)

    # ─────────────────────────────────────────────────────────────────────
    # Per-face identification
    # ─────────────────────────────────────────────────────────────────────

    def _process_face_vector(
        self, face_vector: list[float], frame: np.ndarray, bbox_area: float
    ) -> bool:
        """
        Identify ONE detected face.

        Cheap path first: compare against the cached vector of every
        currently-tracked person (people already seen this session/visit).
        Only a face that matches nobody already tracked falls through to the
        diagnostic gallery or a server /identify call.

        On every match — cached or fresh — the tracked entry's confidence
        and distance are (re)written to this frame's values, so the overlay
        (built separately, continuously, by _publish_overlay) always shows
        a live match% and distance rather than a stale one-time value.

        Returns True if this face is now tracked (matched or newly
        identified, recognized or not), False only on a hard failure (e.g.
        HTTP error) where nothing could be tracked at all.
        """
        with self._person_lock:
            match = self._match_cached_faces(face_vector)
            if match is not None:
                match_id, distance = match
                entry = self._tracked_faces[match_id]
                entry["face_vector"] = face_vector
                entry["last_seen"] = time.time()
                entry["bbox_area"] = bbox_area
                if not entry["unrecognized"]:
                    entry["confidence"] = (1.0 - distance) * 100
                    entry["distance"] = distance
                    self._save_dataset_frame_for(entry, frame)
                logger.debug(
                    f"Matched cached face: {entry['person_name']} ({match_id}) dist={distance:.4f}"
                )
                self._last_match_source = "cache"
                return True

        logger.info("No cached match for this face — identifying...")
        if self._diagnostic_mode:
            self._last_match_source = "gallery"
            return self._match_local_gallery(face_vector, frame, bbox_area)
        else:
            self._last_match_source = "server"
            return self._send_identification_request(face_vector, frame, bbox_area)

    def _match_cached_faces(self, face_vector: list[float]) -> Optional[tuple[str, float]]:
        """
        Cheap local cosine match of `face_vector` against every currently
        tracked person's cached vector. Must be called with _person_lock
        already held. Returns (registration_id, distance) for the closest
        tracked person within threshold, or None if nobody is close enough.
        """
        best_id: Optional[str] = None
        best_dist = self._similarity_threshold
        for reg_id, entry in self._tracked_faces.items():
            dist = self._compute_face_similarity(face_vector, entry["face_vector"])
            if dist < best_dist:
                best_id, best_dist = reg_id, dist
        return (best_id, best_dist) if best_id is not None else None

    def _compute_face_similarity(self, face_vector1: list[float], face_vector2: list[float]) -> float:
        """
        Compute cosine distance between two face vectors.

        Returns:
            Cosine distance (0 = identical, 1 = completely different)
        """
        try:
            return cosine(face_vector1, face_vector2)
        except Exception as e:
            logger.error(f"Error computing face similarity: {e}")
            return 1.0  # Return max distance on error

    def _match_local_gallery(
        self, face_vector: list[float], frame: np.ndarray, bbox_area: float
    ) -> bool:
        """Diagnostic mode: identify one face against the local seeded gallery
        (no server). On a match, starts tracking that person under their own
        registration_id (the gallery slug), carrying the display dir composed
        from their local cutouts — the same slides base mode would build, just
        from a gallery folder instead of a download."""
        if not self._gallery or len(self._gallery) == 0:
            logger.info("Diagnostic gallery empty — no local match possible")
            self._handle_unrecognized(face_vector, bbox_area)
            return True

        nearest = self._gallery.nearest(face_vector, self._model_name)
        threshold = self.config.diagnostic_match_threshold
        match = nearest if nearest is not None and nearest.distance < threshold else None
        if match is None:
            closest = (
                f"nearest {nearest.entry.name} dist={nearest.distance:.4f}"
                if nearest is not None else "gallery has no vectors for this model"
            )
            logger.info(
                f"No local match within threshold ({threshold} cosine) — "
                f"not recognized ({closest})"
            )
            self._handle_unrecognized(face_vector, bbox_area)
            return True

        confidence = (1.0 - match.distance) * 100
        logger.info(
            f"Local match: {match.entry.name} "
            f"dist={match.distance:.4f} conf={confidence:.1f}% cutouts={match.entry.sketch_dir}"
        )
        # Same call the server path makes — composes this person's slides from
        # their SAU/FRU cutouts onto data/base_scenes/, so sketch_dir is
        # already populated on the tracked entry for the duo path and the
        # single-person fallback alike.
        # Height comes from the gallery's meta.json here, as it comes from the
        # identify response in base mode; absent means the scene default.
        height_cm = match.entry.meta.get("height_cm") if match.entry.meta else None
        sketch_dir = self._ensure_single_assets(match.entry.slug, match.entry.gender, height_cm)
        entry = self._track_new_face(
            registration_id=match.entry.slug,
            face_vector=face_vector,
            person_name=match.entry.name,
            confidence=confidence,
            distance=match.distance,
            sketch_dir=sketch_dir,
            bbox_area=bbox_area,
            gender=match.entry.gender,
            height_cm=height_cm,
        )
        self._save_dataset_frame_for(entry, frame, distance=match.distance)
        return True

    def _send_identification_request(
        self, face_vector: list[float], frame: np.ndarray, bbox_area: float
    ) -> bool:
        """
        Send one locally-generated face embedding to the server API for
        identity lookup. No face recognition happens server-side — it only
        matches the vector against its known-faces database and returns a
        name + confidence score.
        """
        if not self._http_client:
            logger.warning("HTTP client not available")
            return False

        try:
            request = IdentifyRequest.from_vector_list(
                type="face",
                n=self.config.n,
                face_vector=face_vector,
                model=self._server_model_id,
            )
            request_data = request.model_dump()

            vector_preview = (
                f"{len(face_vector)}D vector, "
                f"first 3: [{face_vector[0]:.4f}, {face_vector[1]:.4f}, {face_vector[2]:.4f}]"
            )
            logger.debug(f"Sending POST request to {self.config.api_endpoint}")
            logger.debug(
                f"Request: type={request_data['type']}, n={request_data['n']}, "
                f"vector={vector_preview}"
            )

            response_data = self._http_client.post(
                self.config.api_endpoint,
                data=request_data,
            )
            logger.debug(f"Raw response body: {response_data}")

            response = IdentifyResponse(**response_data)

            # API may return confidence as 0–1 or 0–100; normalise to 0–100
            confidence = response.confidence or 0.0
            if confidence <= 1.0:
                confidence = confidence * 100

            logger.info(
                f"Identification result: {response.name} ({confidence:.1f}%) | "
                f"match_type={response.match_type}, distance={response.distance}"
            )

            if not response.success or not response.registration_id:
                self._handle_unrecognized(face_vector, bbox_area)
                return True

            # Scene configs key gender in lowercase ("male"/"female"), same
            # normalisation the diagnostic gallery applies to its own
            # metadata. A server that doesn't return gender yet leaves this
            # None, which never excludes a scene.
            gender = response.gender.lower() if response.gender else None

            # Fetch this person's cutouts and compose their slides now, so
            # sketch_dir is already populated on the tracked entry — the duo
            # path and the single-person fallback both read it from there
            # rather than recomposing.
            sketch_dir = self._ensure_single_assets(
                response.registration_id, gender, response.height_cm
            )

            entry = self._track_new_face(
                registration_id=response.registration_id,
                face_vector=face_vector,
                person_name=response.person_name,
                confidence=confidence,
                distance=response.distance or 0.0,
                sketch_dir=sketch_dir,
                bbox_area=bbox_area,
                gender=gender,
                height_cm=response.height_cm,
            )
            self._save_dataset_frame_for(entry, frame, distance=response.distance or 0.0)

            return True

        except Exception as e:
            logger.error(
                f"Failed to send identification request: {type(e).__name__}: {e}",
                exc_info=True,
            )
            return False

    def _handle_unrecognized(self, face_vector: list[float], bbox_area: float) -> None:
        """
        A detected face matched nobody in the cache, gallery, or server.

        Tracked under a freshly generated pseudo registration-id so this
        stays "the same not-recognized face" across frames (re-matched via
        the cheap cache check) without merging it with any OTHER
        unrecognized face simultaneously in frame. No dataset frame is
        saved for unrecognized faces.
        """
        reg_id = f"__unrecognized__{uuid.uuid4().hex[:8]}"
        self._track_new_face(
            registration_id=reg_id,
            face_vector=face_vector,
            person_name="Not recognized",
            confidence=0.0,
            sketch_dir=None,
            bbox_area=bbox_area,
            unrecognized=True,
        )

    def _track_new_face(
        self,
        registration_id: str,
        face_vector: list[float],
        person_name: str,
        confidence: float,
        distance: float = 0.0,
        sketch_dir: Optional[str] = None,
        bbox_area: float = 0.0,
        unrecognized: bool = False,
        gender: Optional[str] = None,
        height_cm: Optional[float] = None,
    ) -> dict:
        """Start tracking a newly-identified face under its own registration_id."""
        with self._person_lock:
            now = time.time()
            entry = {
                "person_name": person_name,
                "face_vector": face_vector,
                "confidence": confidence,
                "distance": distance,
                "sketch_dir": sketch_dir,
                # Carried so duo composition can gender-filter scenes later
                # without re-querying the server.
                "gender": gender,
                # Likewise for duo body scaling.
                "height_cm": height_cm,
                "unrecognized": unrecognized,
                # Flips to True the first time the overlay shows this
                # person — that first line is a one-time "Welcome!", every
                # line after is the live name/match%/distance readout.
                "welcomed": False,
                "last_seen": now,
                "visit_start_time": now,
                "visit_frame_count": 0,
                "bbox_area": bbox_area,
            }
            self._tracked_faces[registration_id] = entry
            return entry

    # ─────────────────────────────────────────────────────────────────────
    # Capture store records + live gallery reload
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _face_record(i: int, row) -> dict:
        """The detector's view of one face, before recognition. Faces the
        loop never reaches (past MAX_FACES_PER_FRAME) keep this status."""
        x, y, fw, fh = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
        return {
            "i": i,
            "bbox": [x, y, fw, fh],
            "size": min(fw, fh),
            "score": round(float(row[14]), 3) if len(row) > 14 else None,
            "landmarks": [round(float(v), 1) for v in row[4:14]],
            "status": "not_processed",
        }

    def _fill_identity(self, rec: dict, face_vector: list[float]) -> None:
        """Record what recognition made of this face: the tracked entry it
        now belongs to, and (diagnostic mode) the nearest gallery person."""
        with self._person_lock:
            found = next(
                ((rid, e) for rid, e in self._tracked_faces.items() if e["face_vector"] is face_vector),
                None,
            )
            if found is not None:
                rid, entry = found
                rec.update({
                    "status": "unrecognized" if entry["unrecognized"] else "recognized",
                    "source": self._last_match_source,
                    "registration_id": rid,
                    "name": entry["person_name"],
                    "distance": round(float(entry.get("distance", 0.0)), 4),
                })
            else:
                rec["status"] = "failed"
        if self._diagnostic_mode and self._gallery is not None:
            nearest = self._gallery.nearest(face_vector, self._model_name)
            if nearest is not None:
                rec["nearest"] = {
                    "slug": nearest.entry.slug,
                    "name": nearest.entry.name,
                    "distance": round(nearest.distance, 4),
                }

    def _capture_record(self, t: float, frame: np.ndarray, detect_ms: float, faces: list) -> dict:
        with self._person_lock:
            tracked = len(self._tracked_faces)
            displayed = self._displayed_registration_id
        return {
            "t": round(t, 3),
            "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
            "detect_ms": round(detect_ms, 1),
            "mode": "diagnostic" if self._diagnostic_mode else "base",
            "model": self._model_name,
            "threshold": (
                self.config.diagnostic_match_threshold if self._diagnostic_mode else None
            ),
            "min_face_size": self.config.min_face_size,
            "camera_fov": getattr(self.config, "camera_fov", 1.0),
            "faces": faces,
            "tracked": tracked,
            "displayed": displayed,
        }

    # ─────────────────────────────────────────────────────────────────────
    # Demo mode hooks (see demo_enrol.py)
    # ─────────────────────────────────────────────────────────────────────

    def _unrecognised_ids(self) -> list[str]:
        with self._person_lock:
            return [rid for rid, e in self._tracked_faces.items() if e["unrecognized"]]

    def _demo_offer(self, face_vector: list[float], frame: np.ndarray, box) -> None:
        """Hand this frame to the enroller if the face is tracked as unrecognised."""
        with self._person_lock:
            match = self._match_cached_faces(face_vector)
            if match is None or not self._tracked_faces[match[0]]["unrecognized"]:
                return
            rid = match[0]
        try:
            self._demo.offer(rid, frame, box, face_vector)
        except Exception as e:
            logger.debug(f"Demo capture skipped: {e}")

    def _demo_tick(self) -> None:
        if getattr(self, "_demo", None) is None:
            return
        ids = self._unrecognised_ids()
        self._demo.forget(ids)
        self._demo.tick(ids)

    def _on_demo_enrol_key(self, event) -> None:
        key = str((getattr(event, "data", None) or {}).get("key", ""))
        if self._demo is None or key.lower() != str(self.config.demo_enrol_key).lower():
            return
        tid = self._demo.enrol_best(self._unrecognised_ids())
        if tid is None:
            logger.info("Enrol key: no unrecognised face with captures in view")

    def _on_demo_status(self, state: str) -> None:
        """Tell the visitor what the demo enrolment is doing (slideshow shows it as a banner)."""
        text = str(getattr(self.config, f"demo_text_{state}", "") or "")
        hold = float(getattr(self.config, "demo_timeout_s", 60.0)) if state == "enrolling" \
            else float(getattr(self.config, "demo_text_done_s", 6.0))
        self.event_bus.publish(Event(event_type="demo.status",
                                     data={"state": state, "text": text, "seconds": hold}))

    def _on_demo_enrolled(self, slug: str) -> None:
        # Re-read the gallery on the next loop: the new entry is picked up and the
        # "Not recognized" face is released, so it matches on the next frame.
        self._last_gallery_check = 0.0

    def _reload_gallery_if_changed(self) -> None:
        """Diagnostic mode: pick up people seeded (or re-seeded) while running.

        Checked at most every `diagnostic_gallery_reload_s`. A changed person's
        cached slides and duo pairs are dropped so they recompose from the new
        cutouts, and every face currently tracked as "Not recognized" is
        released, so whoever was just seeded while standing in front of the
        camera is identified on the next frame rather than after they leave.
        """
        interval = float(getattr(self.config, "diagnostic_gallery_reload_s", 0) or 0)
        if not self._diagnostic_mode or self._gallery is None or interval <= 0:
            return
        now = time.time()
        if now - self._last_gallery_check < interval:
            return
        self._last_gallery_check = now
        try:
            changed = self._gallery.reload_if_changed()
        except Exception as e:
            logger.error(f"Gallery reload failed: {e}")
            return
        if not changed:
            return
        for slug in changed:
            self._single_cache.pop(slug, None)
            self._invalidate_duo_caches_for(slug)
        with self._person_lock:
            released = [rid for rid, e in self._tracked_faces.items() if e["unrecognized"]]
            for rid in released:
                self._tracked_faces.pop(rid)
        logger.info(
            f"Gallery reloaded: {len(self._gallery)} person(s); changed: "
            f"{', '.join(sorted(changed))}; released {len(released)} unrecognized face(s)"
        )
        if released:
            self._update_display_selection()

    # ─────────────────────────────────────────────────────────────────────
    # Local composition (both modes)
    # ─────────────────────────────────────────────────────────────────────

    def _assets_dir(self, registration_id: str) -> Path:
        """Per-person asset root under whichever mode's cache is active."""
        return self._assets_root / registration_id

    def _enforce_asset_budget(self, protect: Optional[set] = None) -> None:
        """Trim the active asset cache back under its configured size cap."""
        enforce_disk_budget(
            self._assets_root,
            getattr(self.config, "base_assets_max_bytes", 0),
            protect=protect,
        )

    def _cutouts_for(self, registration_id: str) -> dict:
        """This person's raw SAU/FRU cutouts, wherever this mode keeps them.

        Base mode reads the copies asset_fetcher downloaded into raw/;
        diagnostic mode resolves them out of the seeded gallery folder. Both
        return {"sau": Path | None, "fru": Path | None}, so everything
        downstream is mode-agnostic.

        Deliberately re-derived from disk rather than remembered from the
        fetch: a warm on-disk cache lets the single-person path return early
        without fetching anything, and the duo path still has to find the
        cutouts after a restart.
        """
        if self._diagnostic_mode:
            entry = self._gallery.get_entry(registration_id) if self._gallery else None
            if entry is None:
                return {"sau": None, "fru": None}
            cutouts = resolve_local_cutouts(entry.sketch_dir, entry.meta)
            # Character art kept beside the gallery entry (demo mode writes it there,
            # in the same layout base mode caches downloads in).
            cutouts["characters"] = load_cached_character_art(Path(entry.sketch_dir).parent / "characters")
            return cutouts

        raw_dir = self._assets_dir(registration_id) / RAW_DIR_NAME
        cutouts = {}
        for key, name in (("sau", SAU_LOCAL_NAME), ("fru", FRU_LOCAL_NAME)):
            path = raw_dir / name
            cutouts[key] = path if path.exists() else None
        cutouts["characters"] = load_cached_character_art(raw_dir)
        cutouts["sau_poses"] = load_cached_sau_poses(raw_dir)
        return cutouts

    def _cutouts_are_newer_than(self, cutouts: dict, display_dir: Path) -> bool:
        """Whether a cutout has been replaced since the slides were composed.

        Diagnostic mode's equivalent of base mode's ETag revalidation. The
        gallery folder is hand-edited — swapping in a better `person.png` is
        the normal way to iterate — and without this the stale composed slides
        would be served forever from the on-disk cache.
        """
        try:
            composed = [p.stat().st_mtime for p in display_dir.iterdir() if p.is_file()]
            if not composed:
                return False
            sources = [
                Path(path).stat().st_mtime
                for path in (cutouts.get("sau"), cutouts.get("fru")) if path
            ]
            return bool(sources) and max(sources) > min(composed)
        except OSError:
            return False

    def _ensure_single_assets(
        self, registration_id: str, gender: Optional[str], height_cm: Optional[float] = None
    ) -> Optional[str]:
        """Obtain + compose this person's own slides, returning their display dir.

        Two cache layers before any work happens: an in-memory dict (mirrors
        _duo_cache) and the on-disk display/ dir, which survives restarts. A
        repeat visitor therefore costs nothing beyond a cheap revalidation;
        only a brand-new visitor pays the fetch+compose latency, on this
        (recognition-loop) thread.

        Returns None when nothing composable came back, in which case the
        caller simply has no sketch_dir and the slideshow falls back.
        """
        if not registration_id:
            return None

        cached = self._single_cache.get(registration_id)
        if cached:
            # The cap can evict a dir that's still in this cache, so a hit is
            # only trusted while the files are actually there — otherwise fall
            # through and rebuild rather than hand out a dangling path.
            if _has_content(Path(cached)):
                touch(Path(cached).parent)
                return cached
            logger.info(f"Cached slides for {registration_id} were evicted — rebuilding")
            self._single_cache.pop(registration_id, None)

        assets_dir = self._assets_dir(registration_id)
        display_dir = assets_dir / DISPLAY_DIR_NAME
        sources = self._scene_sources()

        try:
            if self._diagnostic_mode:
                cutouts = self._cutouts_for(registration_id)
                videos: list[Path] = []
                stale = self._cutouts_are_newer_than(cutouts, display_dir)
                have_cutouts = True
            else:
                # Cutouts are only worth downloading up front when composing
                # comes first; a fallback to composing fetches them then.
                have_cutouts = sources[0] == "compose"
                assets = self._fetch_assets(registration_id, assets_dir, have_cutouts)
                cutouts = _cutouts_of(assets)
                videos = assets["videos"]
                stale = bool(assets["changed"])

            # A cutout that changed underneath us invalidates everything
            # composed from the old one — including every duo pair this
            # person appears in.
            if stale and display_dir.is_dir():
                logger.info(
                    f"Cutouts changed for {registration_id} — discarding stale composed slides"
                )
                shutil.rmtree(display_dir, ignore_errors=True)
                self._invalidate_duo_caches_for(registration_id)

            for source in sources:
                if source == "compose":
                    if not have_cutouts:
                        assets = self._fetch_assets(registration_id, assets_dir, True)
                        cutouts = _cutouts_of(assets)
                        if _composed_inputs_changed(assets["changed"]):
                            _clear_composed(display_dir)
                            self._invalidate_duo_caches_for(registration_id)
                    compose_single_body(
                        cutouts["sau"], SAU_SINGLE_DIR, SAU_SINGLE_CONFIG_PATH, display_dir,
                        height_cm=height_cm, poses=cutouts.get("sau_poses"),
                    )
                    compose_single_face(
                        self._yunet_detector, cutouts["fru"], gender,
                        FRU_SINGLE_DIR, FRU_SINGLE_CONFIG_PATH, display_dir,
                    )
                    if cutouts.get("characters"):
                        compose_single_character(
                            cutouts["characters"], gender,
                            CHARACTER_SCENES_DIR, CHARACTER_SINGLE_CONFIG_PATH, display_dir,
                        )
                    if _has_composed_slides(display_dir):
                        clear_precomposed(display_dir)
                        break
                else:
                    scenes = self._precomposed_scenes(registration_id, assets_dir)
                    if scenes:
                        _clear_composed(display_dir)
                        link_precomposed_into(scenes, display_dir)
                        break
                if len(sources) > 1:
                    logger.info(f"No {source} slides for {registration_id} — trying the next source")
            link_videos_into(videos, display_dir)
        except Exception as e:
            logger.error(
                f"Asset preparation failed for {registration_id}: {e}", exc_info=True
            )

        # Whatever ended up in display/ — composed slides, videos, or both —
        # is what the slideshow will show. Nothing there means nothing to show.
        if not _has_content(display_dir):
            logger.info(f"No composed slides available for {registration_id}")
            return None

        sketch_dir = str(display_dir)
        self._single_cache[registration_id] = sketch_dir
        touch(assets_dir)
        # Pin this person's whole asset dir, not just display/ — eviction
        # operates on the person dir, and deleting it would pull the slides
        # out from under the slideshow that is about to show them.
        self._enforce_asset_budget(protect={str(assets_dir)})
        return sketch_dir

    def _scene_sources(self) -> list[str]:
        """Scene sources to try, in order: the configured one, then (with the
        fallback on) the other."""
        primary = getattr(self.config, "scene_source", "compose")
        if primary not in ("compose", "precomposed"):
            primary = "compose"
        other = "precomposed" if primary == "compose" else "compose"
        return [primary, other] if getattr(self.config, "scene_source_fallback", True) else [primary]

    def _fetch_assets(self, registration_id: str, assets_dir: Path, fetch_cutouts: bool) -> dict:
        return fetch_person_assets(
            self._http_client,
            self.config.wpu_endpoint,
            getattr(self.config, "sau_media_endpoint", ""),
            registration_id,
            getattr(self.config, "sau_cutout_filename", "sau_cutout.png"),
            getattr(self.config, "fru_cutout_filename", "fru_cutout.png"),
            int(getattr(self.config, "video_count", 1) or 0),
            assets_dir,
            fetch_cutouts=fetch_cutouts,
        )

    def _precomposed_scenes(self, registration_id: str, assets_dir: Path) -> list[Path]:
        """This person's already-composed scenes, wherever this mode keeps them.

        Diagnostic mode reads data/embeddings/<slug>/scenes/ and never touches
        the server; base mode fetches the server's (cached in raw/scenes/).
        """
        if self._diagnostic_mode:
            entry = self._gallery.get_entry(registration_id) if self._gallery else None
            if entry is None or not entry.sketch_dir:
                return []
            scenes_dir = Path(entry.sketch_dir).parent / PRECOMPOSED_GALLERY_DIR
            if not scenes_dir.is_dir():
                return []
            return sorted(p for p in scenes_dir.iterdir()
                          if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        return fetch_precomposed_scenes(
            self._http_client, self.config.wpu_endpoint, registration_id, assets_dir
        )

    def _invalidate_duo_caches_for(self, registration_id: str) -> None:
        """Drop every cached duo pairing involving this person.

        Called when their cutouts change, since each composed pair scene
        embeds the old copy.
        """
        stale = [key for key in self._duo_cache if registration_id in key]
        for key in stale:
            self._duo_cache.pop(key, None)
        for pair_dir in (self._duo_assets_root.glob(f"*{registration_id}*")
                         if self._duo_assets_root.is_dir() else []):
            shutil.rmtree(pair_dir, ignore_errors=True)
        if stale:
            logger.info(f"Invalidated {len(stale)} cached duo pairing(s) for {registration_id}")

    def _build_duo_sketch_dir(
        self, entry_a: dict, entry_b: dict, id_a: str, id_b: str
    ) -> Optional[str]:
        """Compose a duo display dir for this pair, in either mode.

        Reuses the cutouts already located when each person was first
        identified — nothing is refetched here. Videos are single-person
        only, so none are linked in.
        """
        # Nobody pre-composes pairs, so a duo slide only ever comes from
        # composing here. A unit configured never to compose (precomposed,
        # no fallback) shows each person's own slides instead.
        if "compose" not in self._scene_sources():
            return None
        # Demo mode: duo slides unless turned off (demo_duo: false).
        if getattr(self, "_demo", None) is not None and not getattr(self.config, "demo_duo", True):
            return None

        cutouts_a = self._cutouts_for(id_a)
        cutouts_b = self._cutouts_for(id_b)

        output_dir = self._duo_assets_root / f"{id_a}__{id_b}" / DISPLAY_DIR_NAME

        if (cutouts_a["sau"] or cutouts_a.get("sau_poses")) and (
                cutouts_b["sau"] or cutouts_b.get("sau_poses")):
            compose_duo_body(
                cutouts_a["sau"], cutouts_b["sau"],
                SAU_DUO_DIR, SAU_DUO_CONFIG_PATH, output_dir,
                height_a=entry_a.get("height_cm"), height_b=entry_b.get("height_cm"),
                poses_a=cutouts_a.get("sau_poses"), poses_b=cutouts_b.get("sau_poses"),
            )
        if cutouts_a["fru"] and cutouts_b["fru"]:
            compose_duo_face(
                self._yunet_detector, cutouts_a["fru"], cutouts_b["fru"],
                entry_a.get("gender"), entry_b.get("gender"),
                FRU_DUO_DIR, FRU_DUO_CONFIG_PATH, output_dir,
            )
        if cutouts_a.get("characters") and cutouts_b.get("characters"):
            compose_duo_character(
                cutouts_a["characters"], cutouts_b["characters"],
                entry_a.get("gender"), entry_b.get("gender"),
                CHARACTER_SCENES_DIR, CHARACTER_DUO_CONFIG_PATH, output_dir,
            )

        if not _has_content(output_dir):
            return None

        sketch_dir = str(output_dir)
        touch(output_dir.parent)
        # Pin the pair dir itself, plus both people's dirs — the pair was
        # composed from their cutouts and would have to rebuild if evicted
        # while still on screen.
        self._enforce_asset_budget(protect={
            str(output_dir.parent),
            str(self._assets_dir(id_a)),
            str(self._assets_dir(id_b)),
        })
        return sketch_dir

    # ─────────────────────────────────────────────────────────────────────
    # Per-frame wrap-up: overlay (all faces) + display selection (one face)
    # ─────────────────────────────────────────────────────────────────────

    def _publish_overlay(self) -> None:
        """
        Refresh the on-screen name/details overlay from current tracking
        state. Called once per loop tick — every ~detection_interval
        seconds — independent of whether this exact frame detected any
        faces, so a name doesn't blink off just because a single frame
        missed a detection during someone's tracking cycle.

        Per tracked person:
          - First time they're shown: "{name} - Welcome!" (once).
          - Every tick after that, for as long as they're tracked (i.e.
            for as long their tracking cycle — and therefore their
            images/sketches on the slideshow — is active): a live
            "{name} ({confidence:.1f}%, dist={distance:.3f})" line, so
            it's always visible whose images are currently on screen.
          - An unrecognized face always reads "Not recognized".
        Multiple simultaneously-tracked people each get their own line.
        When nobody is tracked, an empty line list is published so the
        overlay clears back to normal.
        """
        if not self.config.display_result:
            return

        with self._person_lock:
            lines = []
            for entry in self._tracked_faces.values():
                if entry["unrecognized"]:
                    lines.append("Not recognized")
                elif not entry["welcomed"]:
                    lines.append(f"{entry['person_name']} - Welcome!")
                    entry["welcomed"] = True
                else:
                    lines.append(
                        f"{entry['person_name']} "
                        f"({entry['confidence']:.1f}%, dist={entry['distance']:.3f})"
                    )

        self.event_bus.publish(Event(
            event_type="faces.recognized",
            data={
                "lines": lines,
                "hide_delay": self.config.overlay_hide_delay,
            },
        ))

    def _select_person_for_display(self, tracked_faces: dict) -> Optional[str]:
        """
        ⚠️ EDIT HERE to change which visible person's images/sketches the
        slideshow fetches when multiple faces are in frame. This is the
        ONLY place that decides which single registration_id drives the
        person.detected/person.left pair — slideshow_service.py and the
        rest of the image-fetch pipeline are untouched by multi-face
        support and don't need to change when this logic changes.

        No specific selection requirement exists yet, so this defaults to
        "whoever currently has the biggest face in frame" — swap for
        round-robin, random.choice(...), closest-face-to-camera-center, a
        priority list of registration_ids, etc. as needed.

        Args:
            tracked_faces: registration_id -> tracking entry (dict) for
                every currently-tracked (non-timed-out) person.

        Returns:
            The chosen registration_id, or None if nobody is tracked.
        """
        if not tracked_faces:
            return None
        return max(tracked_faces.items(), key=lambda kv: kv[1].get("bbox_area", 0.0))[0]

    def _update_display_selection(self) -> None:
        """Re-run selection and emit person.left/person.detected if the
        selected display target changed.

        Diagnostic mode only: when exactly two currently-tracked faces are
        both recognized (neither is "Not recognized"), that pair drives the
        display via a composed duo scene instead of the usual single
        biggest-face rule — see _get_or_build_duo_sketch_dir(). Any other
        combination (0, 1, or >2 faces; or 2 faces where either is
        unrecognized) uses the existing _select_person_for_display() path
        unchanged.
        """
        with self._person_lock:
            recognized_ids = [
                rid for rid, e in self._tracked_faces.items() if not e["unrecognized"]
            ]
            # Duo display works in both modes off the same code path —
            # only the cutout source differs, and that is resolved inside
            # _cutouts_for, not in this gate.
            duo_mode = len(self._tracked_faces) == 2 and len(recognized_ids) == 2

            if duo_mode:
                id_a, id_b = sorted(recognized_ids)
                pair_key = frozenset((id_a, id_b))
                selected_id = f"duo::{id_a}::{id_b}"
                entry_a, entry_b = self._tracked_faces[id_a], self._tracked_faces[id_b]
            else:
                pair_key = None
                selected_id = self._select_person_for_display(self._tracked_faces)
                entry_a = entry_b = None

            if selected_id == self._displayed_registration_id:
                return

            previous_id = self._displayed_registration_id
            previous_meta = self._displayed_meta
            self._displayed_registration_id = selected_id

            if duo_mode:
                new_meta = {
                    "person_name": f"{entry_a['person_name']} & {entry_b['person_name']}",
                    "confidence": min(entry_a["confidence"], entry_b["confidence"]),
                    "visit_start_time": time.time(),
                    "visit_frame_count": 0,
                }
            elif selected_id is not None:
                single_entry = self._tracked_faces.get(selected_id)
                new_meta = dict(single_entry) if single_entry else None
            else:
                new_meta = None
            self._displayed_meta = new_meta

        if previous_id is not None:
            pm = previous_meta or {}
            self._emit_person_left_event(
                previous_id,
                person_name=pm.get("person_name"),
                confidence=pm.get("confidence", 0.0),
                visit_start_time=pm.get("visit_start_time"),
                visit_frame_count=pm.get("visit_frame_count", 0),
            )

        if duo_mode:
            sketch_dir = self._get_or_build_duo_sketch_dir(pair_key, entry_a, entry_b, id_a, id_b)
            if sketch_dir:
                self._emit_person_detected_event(
                    selected_id, new_meta["person_name"], new_meta["confidence"],
                    sketch_dir=sketch_dir, unrecognized=False,
                )
                return
            # Composition unavailable (missing cutouts/alpha images/scenes/
            # eyes) — fall back to showing ONE of the pair. Prefer whichever
            # of the two actually has usable slides already on their tracked
            # entry, so "one person has assets and the other doesn't" shows
            # the one who does, deterministically rather than by accident of
            # which face happens to be bigger. Both single-person composes
            # already ran at track time, so this costs nothing.
            logger.warning(
                "Duo composition unavailable for this pair — falling back to "
                "single-face display"
            )
            with self._person_lock:
                fallback_id = None
                for rid, entry in sorted(
                    [(id_a, entry_a), (id_b, entry_b)],
                    key=lambda t: t[1].get("bbox_area", 0),
                    reverse=True,
                ):
                    if entry.get("sketch_dir"):
                        fallback_id = rid
                        break
                if fallback_id is None:
                    fallback_id = self._select_person_for_display(self._tracked_faces)
                self._displayed_registration_id = fallback_id
                fb_entry = self._tracked_faces.get(fallback_id) if fallback_id else None
                self._displayed_meta = dict(fb_entry) if fb_entry else None
            if fallback_id is not None and fb_entry is not None:
                self._emit_person_detected_event(
                    fallback_id, fb_entry["person_name"], fb_entry["confidence"],
                    fb_entry.get("sketch_dir"), fb_entry.get("unrecognized", False),
                )
            return

        if selected_id is not None:
            entry = self._tracked_faces.get(selected_id)
            if entry is not None:
                self._emit_person_detected_event(
                    selected_id, entry["person_name"], entry["confidence"],
                    entry.get("sketch_dir"), entry.get("unrecognized", False),
                )

    def _get_or_build_duo_sketch_dir(
        self, pair_key: frozenset, entry_a: dict, entry_b: dict, id_a: str, id_b: str
    ) -> Optional[str]:
        """Return the composed-scenes folder for this pair, building it once
        and caching thereafter (in memory here; on disk inside the composer).
        Returns None if composition isn't possible — caller falls back.

        Mode-agnostic: _build_duo_sketch_dir composes from whichever cutouts
        _cutouts_for turns up, so a diagnostic pair and a server pair take the
        identical path onto the same data/base_scenes/ backgrounds.
        """
        cached = self._duo_cache.get(pair_key)
        if cached:
            if _has_content(Path(cached)):
                return cached
            # Evicted under the disk cap (pairs are evicted first) — drop the
            # stale entry and recompose below.
            self._duo_cache.pop(pair_key, None)

        sketch_dir = self._build_duo_sketch_dir(entry_a, entry_b, id_a, id_b)
        if sketch_dir:
            self._duo_cache[pair_key] = sketch_dir
        return sketch_dir

    def _check_person_timeout(self) -> None:
        """Drop any tracked face not seen within the timeout window. If the
        currently-displayed person's entry is dropped, re-run selection so
        the slideshow moves on (to another visible face, or none)."""
        with self._person_lock:
            now = time.time()
            expired = [
                reg_id for reg_id, entry in self._tracked_faces.items()
                if now - entry["last_seen"] >= self.config.person_timeout
            ]
            for reg_id in expired:
                entry = self._tracked_faces.pop(reg_id)
                logger.info(
                    f"Person timeout: {entry['person_name']} "
                    f"not seen for {now - entry['last_seen']:.1f}s"
                )

        if expired:
            self._update_display_selection()

    # ─────────────────────────────────────────────────────────────────────
    # Event emission (image-fetch side — unchanged shape, per-entry data)
    # ─────────────────────────────────────────────────────────────────────

    def _emit_person_detected_event(
        self, registration_id: str, person_name: str, confidence: float,
        sketch_dir: Optional[str] = None, unrecognized: bool = False,
    ) -> None:
        """Emit person.detected for the single face chosen by
        _select_person_for_display() — this is what the slideshow's image
        fetch reacts to."""
        self.event_bus.publish(Event(
            event_type="person.detected",
            data={
                "registration_id": registration_id,
                "person_name": person_name,
                "confidence": confidence,
                "sketch_dir": sketch_dir,
                "unrecognized": unrecognized,
            },
        ))
        logger.info(
            f"Emitted person.detected: {person_name} "
            f"(registration_id: {registration_id}, sketches: {sketch_dir})"
        )

    def _emit_person_left_event(
        self,
        registration_id: str,
        person_name: Optional[str] = None,
        confidence: float = 0.0,
        visit_start_time: Optional[float] = None,
        visit_frame_count: int = 0,
    ) -> None:
        """Emit person.left for the previously-displayed face/pair and write
        its visit log row. Called when display-selection changes, or that
        face's tracking entry times out, or the service is stopping.

        `person_name`/etc. can be passed explicitly (used for a duo's
        synthetic registration_id, which is not a key in _tracked_faces);
        if omitted, they're looked up from _tracked_faces as before.
        """
        if person_name is None:
            with self._person_lock:
                entry = self._tracked_faces.get(registration_id)
            person_name = entry["person_name"] if entry else "unknown"
            confidence = entry["confidence"] if entry else 0.0
            visit_start_time = entry["visit_start_time"] if entry else time.time()
            visit_frame_count = entry["visit_frame_count"] if entry else 0

        self._log_visit(
            person_name=person_name,
            registration_id=registration_id,
            confidence=confidence,
            visit_start_time=visit_start_time if visit_start_time is not None else time.time(),
            visit_frame_count=visit_frame_count,
        )

        self.event_bus.publish(Event(
            event_type="person.left",
            data={"registration_id": registration_id, "person_name": person_name},
        ))
        logger.info(f"Emitted person.left: {person_name} (registration_id: {registration_id})")

    def _init_visit_log(self) -> None:
        """Create visit_log.csv with header row if it does not already exist."""
        if not os.path.exists(self._visit_log_path):
            with open(self._visit_log_path, "w", newline="") as f:
                csv.writer(f).writerow([
                    "person_name", "registration_id",
                    "timestamp_in", "timestamp_out",
                    "confidence", "frames_seen", "duration_seconds",
                ])
            logger.info(f"Created visit log: {self._visit_log_path}")

    def _log_visit(
        self, person_name: str, registration_id: str, confidence: float,
        visit_start_time: float, visit_frame_count: int,
    ) -> None:
        """Append one completed-visit row to visit_log.csv."""
        try:
            now = time.time()
            ts_in = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(visit_start_time or now))
            ts_out = time.strftime("%Y-%m-%d %H:%M:%S")
            duration = round(now - (visit_start_time or now), 1)
            with open(self._visit_log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    person_name, registration_id,
                    ts_in, ts_out,
                    f"{confidence:.1f}", visit_frame_count, duration,
                ])
            logger.info(
                f"Visit logged: {person_name} | {visit_frame_count} frames | "
                f"{duration}s | conf={confidence:.1f}%"
            )
        except Exception as e:
            logger.error(f"Failed to write visit log: {e}")

    def _get_dataset_size(self) -> int:
        """Return total bytes used under DATASET_DIR."""
        total = 0
        for dirpath, _, filenames in os.walk(DATASET_DIR):
            for fname in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, fname))
                except OSError:
                    pass
        return total

    def _save_dataset_frame_for(self, entry: dict, frame: np.ndarray, distance: float = 0.0) -> None:
        """
        Save one face-detected BGR frame to dataset/{person_name}/, using
        THIS tracked face's own per-visit frame counter — independent of
        every other currently-tracked face, so several people being
        recognised in the same frame each get their own dataset-saving
        cadence and 50-frame-per-visit cap.
        """
        try:
            person_name = entry["person_name"]
            confidence = entry["confidence"]

            if entry["visit_frame_count"] >= DATASET_MAX_FRAMES_PER_VISIT:
                logger.debug("Per-visit frame limit reached, skipping save")
                return

            if entry["visit_frame_count"] % 10 == 0:
                if self._get_dataset_size() >= DATASET_MAX_BYTES:
                    logger.warning("Dataset 30 GB cap reached — stopping frame saves")
                    return

            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in person_name)
            person_dir = os.path.join(DATASET_DIR, safe_name)
            os.makedirs(person_dir, exist_ok=True)

            ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}ms"
            filename = f"{ts}_conf{confidence:.0f}.jpg"
            filepath = os.path.join(person_dir, filename)

            # frame is BGR — write directly so colours are correct
            cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            entry["visit_frame_count"] += 1
            logger.info(f"Dataset frame saved: {filepath} (conf={confidence:.1f}%, dist={distance:.4f})")
        except Exception as e:
            logger.error(f"Failed to save dataset frame: {e}")

    def _save_debug_frame(self, frame: np.ndarray, face_locations: list) -> None:
        """
        Save a debug frame with face bounding boxes drawn on it.

        Args:
            frame: RGB frame from camera
            face_locations: List of (top, right, bottom, left) tuples
        """
        logger.debug(f"_save_debug_frame: frame={frame.shape}, faces={len(face_locations)}")
        self._frame_save_counter += 1

        try:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            for top, right, bottom, left in face_locations:
                cv2.rectangle(frame_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(
                    frame_bgr,
                    f"Face {right - left}x{bottom - top}",
                    (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
                )

            cv2.putText(
                frame_bgr,
                f"Frame #{self._frame_save_counter} - Faces: {len(face_locations)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )

            filepath = os.path.join(DEBUG_FRAME_DIR, f"frame_{self._frame_save_counter:04d}.jpg")
            cv2.imwrite(filepath, frame_bgr)
            logger.info(f"Saved debug frame: {filepath}")
        except Exception as e:
            logger.error(f"Failed to save debug frame: {e}", exc_info=True)
