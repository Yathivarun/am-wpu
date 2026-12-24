"""Configuration management for WPU Client."""

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

from wpu_client.paths import CONFIG_DIR


class SlideshowConfig(BaseModel):
    """Configuration for slideshow service."""

    enabled: bool = True
    full_screen: bool = True
    advance_time: int = 5  # seconds per image slide, transition included
    image_directory: str = "data/stock_images"
    image_extensions: list[str] = Field(
        default_factory=lambda: ["*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.webp"]
    )
    # Video slides mixed in alongside images (stock and per-person sketches).
    # Played via Gtk.MediaFile; always muted, since this is a kiosk display.
    video_extensions: list[str] = Field(default_factory=lambda: ["*.mov", "*.mp4"])
    background_color: str = "black"
    scale_mode: str = "fill"  # fill, fit, crop
    sort_mode: str = "alphabetical"  # numeric, alphabetical
    # Animation between image slides (videos start without one). One of:
    #   page-turn (default: the old slide curls off like a page), fade, fade-black,
    #   slide-left/right/up/down (new slide moves in over the old),
    #   push-left/right/up/down (both move), wipe-left/right/up/down,
    #   zoom, rotate, flip, cube (3D), random (a different one each time), none.
    transition: str = "page-turn"
    transition_duration_ms: int = Field(1600, ge=0, le=5000)
    # Live camera preview in a corner of the screen.
    camera_preview_enabled: bool = True
    camera_preview_width: int = Field(320, ge=40, le=1640)
    camera_preview_height: int = Field(240, ge=30, le=1232)
    camera_preview_position: Literal["bottom-left", "bottom-right", "top-left", "top-right"] = "bottom-left"

    @model_validator(mode="after")
    def _known_transition(self):
        from wpu_client.services.slideshow.transition_geometry import TRANSITIONS

        if self.transition not in TRANSITIONS:
            raise ValueError(f"slideshow.transition {self.transition!r}: one of {', '.join(TRANSITIONS)}")
        return self


class CaptureStoreConfig(BaseModel):
    """Full-frame + face-crop capture storage (see capture_store.py).

    Off by default: it writes every frame that has a face in it, at up to one
    per `min_interval_s`, which is several GB a day at a busy unit.
    """

    enabled: bool = False
    dir: str = "data/captures"  # relative to the app directory unless absolute
    save_full_frame: bool = True
    save_faces: bool = True
    min_interval_s: float = 1.0  # at most one saved frame per this many seconds
    # Also keep one frame with nobody in it every N seconds (lighting over the
    # day, false-trigger checks). 0 = only frames with a face.
    save_empty_every_s: float = 0.0
    jpeg_quality: int = 90
    face_margin: float = 0.25  # crop grows the face box by this fraction per side
    max_bytes: int = 20 * 1024 * 1024 * 1024  # oldest captures evicted beyond this


class FaceRecognitionConfig(BaseModel):
    """Configuration for face recognition service."""

    enabled: bool = True
    camera_id: int = 0
    # Camera field of view, as a fraction of the sensor's full width and height
    # (1.0 = full, about 62 degrees across on the standard imx219 lens). Below 1.0
    # the camera reads the sensor at full resolution and crops the centre, so a
    # narrower view does not cost detail. 0.49 (default, half the full width): a face
    # is about 2x larger and comes from 1606x1206 sensor pixels, about the detection
    # frame's own size; much below that the crop is upscaled and detail drops.
    camera_fov: float = Field(0.49, ge=0.3, le=1.0)
    # Where the narrower view sits on the sensor: (x, y), each -1..1, 0 = centred;
    # -1/1 = against the left/right (x) or top/bottom (y) edge. A camera mounted
    # high looking at people below centre: y > 0.
    camera_fov_offset: list[float] = Field(default_factory=lambda: [0.0, 0.0], min_length=2, max_length=2)
    n: int = 3
    # Recognition model — selects both the on-device embedder and the server
    # gallery the identify request queries. These are two disjoint vector
    # spaces, so a mismatch here doesn't degrade accuracy, it returns nothing.
    #   "mobilenet"  MobileFaceNet 512-D → server's `auraface` gallery. DEFAULT,
    #                and the only one registrations are actually enrolled into.
    #   "sface"      OpenCV SFace 128-D → server's `sface` gallery. Lighter on
    #                CPU, but that gallery is empty on the live cluster, so this
    #                matches nobody. Kept for the local diagnostic gallery and
    #                for re-testing if enrolment ever moves back to 128-D.
    model: str = "mobilenet"
    # Live cluster host. Every endpoint below points at the same server; only
    # the host needs changing for a different deployment.
    api_endpoint: str = "http://192.168.1.19:8000/api/v1/identify/"
    wpu_endpoint: str = "http://192.168.1.19:8000/api/v1/wpu/images"
    detection_interval: int = 5  # seconds between captures

    # ── Base-mode local composition ─────────────────────────────────────
    # Base (server-recognition) mode composes each visitor's slides ON THE PI
    # from two raw alpha cutouts the server serves via wpu_endpoint — a body
    # cutout ("SAU") and a face cutout ("FRU") — instead of downloading
    # pre-composed final images. Backgrounds/placement come from the local
    # data/base_scenes/ configs.
    #
    # The server labels the two cutouts explicitly in its response; these
    # filenames are only the fallback used to pick them out of the older
    # unlabelled `signed_urls` list, and match what it uploads today
    # (<registration_id>/wpu/<name>).
    sau_cutout_filename: str = "sau_cutout.png"
    fru_cutout_filename: str = "fru_cutout.png"

    # SAU videos. Base of the media route — the registration id is appended as
    # a path segment (/api/v1/sau/media/<registration_id>), unlike every other
    # endpoint here, which takes it as a query param.
    #
    # Videos are identified by POSITION, not by name: the server stores each
    # upload under a generated {uuid}{ext} key, so the capture station's
    # filename never reaches us. The station uploads the composited clip
    # first, so video_count=1 takes exactly that one and skips the raw
    # captures behind it. Raise it only to show those too.
    sau_media_endpoint: str = "http://192.168.1.19:8000/api/v1/sau/media"
    video_count: int = 1
    # Where a visitor's scene slides come from:
    #   "compose"      compose them on the Pi from the two cutouts (default)
    #   "precomposed"  show scenes already composed elsewhere — in base mode
    #                  the server's (the optional `scene_signed_urls` list on
    #                  wpu_endpoint); in diagnostic mode the images in the
    #                  person's data/embeddings/<slug>/scenes/ folder. Never
    #                  the server in diagnostic mode.
    # With scene_source_fallback on, a source that yields no slides for a
    # person falls through to the other one.
    scene_source: Literal["compose", "precomposed"] = "compose"
    scene_source_fallback: bool = True
    # Deprecated alias for scene_source: precomposed (it used to make the
    # slideshow fetch the server's final images directly).
    use_legacy_final_images: bool = False

    @model_validator(mode="after")
    def _legacy_valve_means_precomposed(self):
        if self.use_legacy_final_images:
            self.scene_source = "precomposed"
        return self
    # Disk budget for data/base_assets (fetched cutouts + composed slides +
    # videos). Composed output is regenerable, so once this is exceeded the
    # least-recently-used entries are evicted — duo pairs first, since they
    # grow quadratically with visitor count and rebuild from the retained
    # per-person cutouts.
    base_assets_max_bytes: int = 5 * 1024 * 1024 * 1024  # 5 GB

    min_face_size: int = 100  # minimum face size in pixels
    display_result: bool = True  # show result on screen overlay
    overlay_hide_delay: int = 3  # seconds to hide overlay
    person_timeout: int = 10  # seconds without face before person is considered left

    # Diagnostic (offline) mode — match faces against a LOCAL seeded gallery
    # instead of the server /identify API. See scripts/seed_face.py.
    diagnostic_mode: bool = False
    diagnostic_gallery_dir: str = "data/embeddings"
    # Cosine-distance gate for a local match. For unit vectors cosine_distance =
    # L2^2 / 2, so the server's L2 threshold of 1.08 corresponds to ~0.58 here;
    # 0.5 is a slightly stricter default. Tune per camera/lighting.
    diagnostic_match_threshold: float = 0.5
    # Re-read the gallery when its folders change, at most this often, so a
    # person seeded while the unit runs is recognised without a restart.
    # 0 = load once at start.
    diagnostic_gallery_reload_s: float = 5.0

    # Demo mode (main.py --demo): diagnostic mode whose gallery fills itself. An
    # unrecognised face is enrolled at the unit; sketch-service makes character art from
    # the unit's own captures (POST /v1/sketch/character/frames). Captures stay in memory,
    # art stays on the unit; the master server and MinIO are never used. Two demo
    # visitors in view together get duo character slides (demo_duo).
    # See services/face_recognition/demo_enrol.py.
    demo_mode: bool = False
    demo_service_url: str = "http://192.168.1.11:18080"   # the sketch-service (same stack as server mode)
    demo_gallery_dir: str = "data/demo_gallery"
    demo_auto_enrol_s: float = 2.0    # unrecognised face held this long -> enrol; 0 = key only
    demo_enrol_key: str = "e"         # key on the wall display that enrols the face in view
    demo_frames: int = 3              # best captures sent (1-5)
    demo_gender: Optional[Literal["male", "female"]] = None   # None: the service estimates it
    demo_retention_h: float = 24.0    # entries older than this are removed at start
    demo_duo: bool = True             # two demo visitors in view -> character_duo slides
    demo_timeout_s: float = 60.0
    # On-screen text for the visitor during a demo enrolment (empty string = no banner).
    demo_text_enrolling: str = "Hold still — we're drawing you as a character…"
    demo_text_done: str = "Done! Your character art is on the screen now."
    demo_text_failed: str = "Sorry, that didn't work. Please step back and try again."
    demo_text_done_s: float = 6.0     # how long the done / failed text stays

    capture_store: CaptureStoreConfig = Field(default_factory=CaptureStoreConfig)


class ServicesConfig(BaseModel):
    """Configuration for all services."""

    slideshow: SlideshowConfig = Field(default_factory=SlideshowConfig)
    face_recognition: FaceRecognitionConfig = Field(default_factory=FaceRecognitionConfig)


class MonitorConfig(BaseModel):
    """Hardware monitor (wpu_client/monitor.py, unit wpu-monitor.service).

    Runs beside whichever slideshow unit is active (or none) and never touches the
    camera or the screen: one CSV row per interval, an events log, and a read-only
    status page on the LAN.
    """

    enabled: bool = True
    interval_s: float = 10.0
    dir: str = "data/monitor"         # relative to the app directory unless absolute
    keep_days: int = 14               # daily CSVs older than this are deleted
    http_port: int = 8099             # status page http://<pi>:8099/ ; 0 = no page
    temp_warn_c: float = 75.0         # Pi 4/5 soft limit ~80, hard throttle 85
    temp_alert_c: float = 80.0
    disk_warn_gb: float = 2.0
    mem_warn_pct: float = 90.0
    check_sketch_server: bool = True  # demo mode: is demo_service_url answering?


class Settings(BaseModel):
    """Global application settings."""

    log_level: str = "INFO"
    services: ServicesConfig = Field(default_factory=ServicesConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)

    @classmethod
    def load(cls, config_path: Optional[str | Path] = None) -> "Settings":
        """
        Load settings from YAML file.

        Args:
            config_path: Path to config file. Defaults to config.yaml in current directory.

        Returns:
            Settings instance with values from file or defaults.
        """
        if config_path is None:
            config_path = CONFIG_DIR / "config.yaml"
        else:
            config_path = Path(config_path)

        config_data = {}

        if config_path.exists():
            try:
                with open(config_path, "r") as f:
                    config_data = yaml.safe_load(f) or {}
                print(f"Loaded configuration from {config_path}")
            except Exception as e:
                print(f"Error loading config from {config_path}: {e}. Using defaults.")
        else:
            print(f"Config file not found at {config_path}. Using defaults.")
            print("Creating default config file...")
            cls.create_default_config(config_path)

        return cls(**config_data)

    @classmethod
    def create_default_config(cls, path: Path) -> None:
        """Write a config file containing this schema's defaults, verbatim.

        Dumped from the models rather than a hand-written literal. The literal
        that used to live here silently drifted: it still said `model: sface`
        and pointed both endpoints at localhost long after the defaults moved
        to mobilenet and the live cluster, so any device that auto-generated
        its config came up querying an empty gallery on the wrong host.

        This is the fallback for a device with no config at all. The documented
        starting point is config/config.yaml.example, which carries the same
        values plus the comments explaining them.
        """
        with open(path, "w") as f:
            f.write("# Auto-generated from the built-in defaults.\n")
            f.write("# See config/config.yaml.example for the commented template.\n")
            yaml.dump(cls().model_dump(), f, default_flow_style=False, sort_keys=False)

        print(f"Created default config at {path}")

    def get_service_config(self, service_name: str) -> Any:
        """
        Get configuration for a specific service.

        Args:
            service_name: Name of the service (e.g., 'slideshow', 'face_recognition')

        Returns:
            Service-specific configuration object.
        """
        return getattr(self.services, service_name, None)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the global settings instance, loading if necessary."""
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings


def reload_settings(config_path: Optional[str | Path] = None) -> Settings:
    """Reload settings from file."""
    global _settings
    _settings = Settings.load(config_path)
    return _settings