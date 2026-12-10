"""Base-mode scene composition — compose a person's SAU (body) and FRU
(face) alpha cutouts onto local scene backgrounds, for one or two people.

This is the on-device replacement for the server pre-rendering every
person×scene combination: the server stores one cutout pair per person, and
the Pi composes on demand. The placement is a cv2/numpy port of the server
pipeline's own scene composition (am-ml-fullbody-sketch dev/pipeline/
{sau,fru}_postprocess.py `_compose_*_single_scene`), including the fixes made
there — so a slide composed here matches the one the server would render:

  SAU (body)  Height-aware scaling of the subject's CANVAS (the postprocessed
              sketch, padding included): the canvas is sized to
              ``scale x 3941 px x (height_cm / ref_height_cm)`` whatever the
              photo's resolution, and its BOTTOM edge sits on `anchor` (the
              feet line). Soft mask edge (dilate + blur), soft ground shadow,
              optional outline ring.
  FRU (face)  Eye-anchored affine warp (scale + rotate + translate), sized by
              head height when the scene provides one and eye distance
              otherwise, with a smooth outline ring drawn at on-scene scale.

The geometry both need — the canvas a SAU cutout came from, the face
landmarks and face box of a FRU cutout — is embedded in the cutout PNG by the
server (see png_meta.py). Cutouts without it (older server builds, hand-made
gallery cutouts) still compose: the SAU canvas is estimated from the
pipeline's 5% content padding, and FRU eyes fall back to YuNet detection.

SAU and FRU are different composition mechanics and are NEVER cross-composed
— each produces its own separate slides.

Character (FRU's character form, kept beside it for now): the server's
character pipeline draws the visitor's head in the style of a premade
character, one RGBA art per character, already in that character's pose. The
geometry the server sends with each art (`crop_box` in the character's scene,
`scene_size`) is all the placement there is: resize the art to the box and
alpha-blend it, no landmarks or warp. The scenes are the drawn-face stock
images (data/stock_images/), the same art as fru_single / fru_duo:
    character_single/ scenes_config.json  {"<stock stem>": {"gender": [...],
                                                            "character": "<id>"}}
    character_duo/    scenes_config.json  {"<stock stem>": {"gender": [...],
                                                            "character_1": "<id>",
                                                            "character_2": "<id>",
                                                            "gender_1": "male"?}}
A duo scene has one character per figure; each visitor gets art for every
figure of their gender, so either person can stand on either side.

Scene assets (supplied separately — code must not assume they exist):
    data/base_scenes/
        sau_single/  scenes_config.json  {"<id>": {"scale": f, "anchor": [x, y],
                                                   "height_cm": f?, "pose": p?}}
        sau_duo/     scenes_config.json  {"<id>": {"scale_1": f, "anchor_1": [x, y],
                                                   "scale_2": f, "anchor_2": [x, y],
                                                   "height_cm": f?,
                                                   "pose_1": p?, "pose_2": p?}}
        fru_single/  scenes_config.json  {"<id>": {"gender": [...],
                                                   "face_anchor": {...}}}
        fru_duo/     scenes_config.json  {"<id>": {"gender": [...],
                                                   "face_anchor_1": {...},
                                                   "face_anchor_2": {...}}}
        <id>.png     scene backgrounds, filename stem == json key

SAU poses: the server sketches every pose the visitor was captured in (pose1,
pose2, pose3). A body scene's `pose` ("pose2", or a list) picks which poses it
is composed with; without it the scene is composed with every pose, one slide
each. A duo scene takes `pose_1` / `pose_2` per figure; without them each
visitor appears in the same pose on both sides (pose1 with pose1, ...). A
visitor with one cutout (an older registration) gets the same slides as before.

`height_cm` on a body scene is the reference height its `scale` was
calibrated for (default 170); `face_anchor` may carry `target_head_height`.

Every entry point returns the output directory on success or None when
nothing was composable, and logs rather than raising — a missing asset must
never take down the recognition loop.
"""

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wpu_client.services.face_recognition.png_meta import read_geometry

logger = logging.getLogger(__name__)

# Composed slides are photographic full-screen backgrounds, so JPEG is a far
# better fit than PNG here: ~6x smaller on a real 2240x1918 scene with no
# visible difference at projection distance, which matters on a kiosk that
# caches per-person AND per-pair output.
OUTPUT_SUFFIX = ".jpg"
JPEG_QUALITY = 90

_SCENE_EXTENSIONS = (".png", ".jpg", ".jpeg")

# Output filename prefixes. SAU and FRU slides share one flat display/ dir
# (that flatness is what lets the slideshow's existing glob-a-directory
# mechanism pick them up unmodified), so each composer's on-disk cache check
# must look only at its OWN prefix. Checking "is the dir non-empty" instead
# would make whichever composer runs second mistake the first one's output
# for its own and skip composing altogether.
BODY_PREFIX = "sau_scene_"
FACE_PREFIX = "fru_scene_"
CHAR_PREFIX = "chr_scene_"

# Bump whenever composition output changes for the same inputs, so slides
# already cached on deployed units are recomposed instead of shown stale.
COMPOSE_VERSION = 2


# ─────────────────────────────────────────────────────────────────────────
# Tuning — mirrors the server pipeline's config.py (am-ml-fullbody-sketch
# dev/config.py). Keep in step with it: these are what make a Pi-composed
# slide match a server-composed one.
# ─────────────────────────────────────────────────────────────────────────

# The reference cutout the body `scale` values were calibrated against:
# a person of SAU_REFERENCE_HEIGHT_CM rendered at this canvas pixel height.
SAU_REFERENCE_HEIGHT_CM = 170.0
SAU_REFERENCE_CANVAS_HEIGHT_PX = 3941

# Preprocessing pads the subject's content box by this fraction per side to
# form the canvas. Only used to estimate the canvas for cutouts that carry no
# embedded geometry.
SAU_CANVAS_PADDING_PCT = 0.05

# Soft edge on the body mask: dilate (elliptical kernel) then Gaussian blur,
# applied at the cutout's native resolution before scaling.
SAU_MASK_DILATE_PX = 5
SAU_MASK_BLUR_PX = 11

SAU_SHADOW_PARAMS = {
    "enabled": True,
    "width_ratio": 0.6,       # ellipse width  = ratio x scaled canvas width
    "height_ratio": 0.6,      # ellipse height = ratio x scaled canvas width
    "opacity": 0.40,
    "blur_radius": 25,        # Gaussian sigma, px
    "vertical_offset": -30,   # px; negative lifts the ellipse centre above the feet line
}

SAU_OUTLINE_PARAMS = {
    "enabled": False,
    "thickness": 6,
    "color": (10, 10, 10),    # RGB
    "opacity": 1.0,
    "blur_radius": 1.5,
    "threshold": 240,
}

FRU_OUTLINE_PARAMS = {
    "enabled": True,
    "thickness": 4,
    "color": (10, 10, 10),    # RGB
    "opacity": 1.0,
    "blur_radius": 1.5,
    "threshold": 240,
}


# ─────────────────────────────────────────────────────────────────────────
# Cutouts
# ─────────────────────────────────────────────────────────────────────────


@dataclass
class Cutout:
    """A decoded cutout plus whatever geometry the server embedded in it."""

    bgra: np.ndarray
    geometry: dict | None = None


def load_alpha_bgra(path: Path) -> np.ndarray | None:
    """Read an image as 4-channel BGRA, whatever it was stored as."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def load_cutout(path: Path | None, modality: str) -> Cutout | None:
    if path is None or not Path(path).exists():
        return None
    bgra = load_alpha_bgra(Path(path))
    if bgra is None:
        return None
    geometry = read_geometry(path)
    if geometry is not None and geometry.get("modality") != modality:
        logger.warning(f"{path}: embedded geometry is for {geometry.get('modality')!r}, "
                       f"not {modality!r} — ignoring it")
        geometry = None
    return Cutout(bgra, geometry)


def detect_eye_kps(detector: cv2.FaceDetectorYN, face_bgr: np.ndarray) -> np.ndarray | None:
    """Row layout: [x,y,w,h, 5x(lm_x,lm_y), score]; first two landmarks = eyes."""
    h, w = face_bgr.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(face_bgr)
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda row: float(row[2]) * float(row[3]))
    return np.asarray(best[4:8], dtype=np.float32).reshape(2, 2)


def face_kps(cutout: Cutout, detector: cv2.FaceDetectorYN | None) -> np.ndarray | None:
    """The two eye points (image-left first) in cutout pixels.

    Prefers the server's landmarks — mapped from the source photo, so always
    present when the server produced the cutout — and only runs YuNet on the
    sketch for cutouts that carry none.
    """
    kps = (cutout.geometry or {}).get("kps")
    if kps:
        try:
            arr = np.asarray(kps, dtype=np.float32).reshape(-1, 2)
            if len(arr) >= 2 and np.isfinite(arr[:2]).all():
                return arr[:2]
        except (TypeError, ValueError):
            pass
    if detector is None:
        return None
    return detect_eye_kps(detector, np.ascontiguousarray(cutout.bgra[:, :, :3]))


def _face_bbox(cutout: Cutout) -> tuple[float, float, float, float] | None:
    box = (cutout.geometry or {}).get("face_bbox")
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    return (x1, y1, x2, y2) if y2 > y1 and x2 > x1 else None


def _body_canvas(cutout: Cutout) -> tuple[int, int, int, int]:
    """(canvas_w, canvas_h, cutout_x, cutout_y): the canvas the server's
    compositor scales and anchors, and where the cutout sits inside it."""
    h, w = cutout.bgra.shape[:2]
    g = cutout.geometry or {}
    try:
        cw, ch = (int(v) for v in g["canvas_size"])
        x1, y1, x2, y2 = (int(v) for v in g["cutout_box"])
        if cw > 0 and ch > 0 and (x2 - x1, y2 - y1) == (w, h):
            return cw, ch, x1, y1
        logger.warning("Embedded SAU geometry doesn't match the cutout — estimating the canvas")
    except (KeyError, TypeError, ValueError):
        pass
    pad_w, pad_h = int(w * SAU_CANVAS_PADDING_PCT), int(h * SAU_CANVAS_PADDING_PCT)
    return w + 2 * pad_w, h + 2 * pad_h, pad_w, pad_h


# ─────────────────────────────────────────────────────────────────────────
# Pixel primitives
# ─────────────────────────────────────────────────────────────────────────


def _blend(scene_bgra: np.ndarray, bgr: np.ndarray, alpha: np.ndarray, x: int, y: int) -> bool:
    """Alpha-blend `bgr` (float/uint8 HxWx3) with `alpha` (float 0-1, HxW) onto
    the scene at (x, y), clipped to the scene. Returns False if nothing overlaps.

    cv2 has no PIL-style auto-clipping paste — an origin off the scene edge
    would raise a shape mismatch — so the rect is intersected by hand.
    """
    sh, sw = scene_bgra.shape[:2]
    h, w = alpha.shape[:2]
    dx1, dy1 = max(0, x), max(0, y)
    dx2, dy2 = min(sw, x + w), min(sh, y + h)
    if dx1 >= dx2 or dy1 >= dy2:
        return False
    sx1, sy1 = dx1 - x, dy1 - y
    sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
    a = alpha[sy1:sy2, sx1:sx2, None]
    roi = scene_bgra[dy1:dy2, dx1:dx2, :3].astype(np.float32)
    src = bgr[sy1:sy2, sx1:sx2].astype(np.float32)
    scene_bgra[dy1:dy2, dx1:dx2, :3] = (roi * (1.0 - a) + src * a + 0.5).astype(np.uint8)
    return True


def _outline_ring(alpha_u8: np.ndarray, params: dict) -> np.ndarray | None:
    """Ring alpha (float 0-1) around a mask — port of the server's
    build_outline_layer: threshold, dilate, subtract, blur, opacity."""
    if not params.get("enabled", True) or alpha_u8.size == 0:
        return None
    opacity = float(params.get("opacity", 1.0))
    if opacity <= 0:
        return None
    thickness = max(1, int(params.get("thickness", 3)))
    binary = (alpha_u8 > int(params.get("threshold", 20))).astype(np.uint8) * 255
    if not binary.any():
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness * 2 + 1, thickness * 2 + 1))
    ring = cv2.subtract(cv2.dilate(binary, kernel), binary)
    blur = float(params.get("blur_radius", 0))
    if blur > 0:
        k = int(round(blur))
        k = max(1, k + 1 if k % 2 == 0 else k)
        ring = cv2.GaussianBlur(ring, (k, k), 0)
    return np.clip(ring.astype(np.float32) * opacity / 255.0, 0.0, 1.0)


def _paint(scene_bgra: np.ndarray, ring: np.ndarray, color_rgb, x: int, y: int) -> None:
    """Blend a solid colour through `ring` alpha at (x, y)."""
    r, g, b = color_rgb
    solid = np.empty((*ring.shape, 3), np.float32)
    solid[...] = (b, g, r)
    _blend(scene_bgra, solid, ring, x, y)


def _draw_ground_shadow(scene_bgra: np.ndarray, center: tuple[float, float],
                        width: float, height: float, params: dict) -> None:
    """Soft elliptical contact shadow — port of the server's PIL ellipse +
    GaussianBlur(radius) + opacity, rendered only over its own neighbourhood."""
    if not params.get("enabled", True) or width < 1 or height < 1:
        return
    sigma = float(params.get("blur_radius", 20))
    margin = int(math.ceil(3 * sigma)) + 2
    cx, cy = center
    x1 = int(math.floor(cx - width / 2)) - margin
    y1 = int(math.floor(cy - height / 2)) - margin
    x2 = int(math.ceil(cx + width / 2)) + margin
    y2 = int(math.ceil(cy + height / 2)) + margin
    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.ellipse(mask, (int(round(cx - x1)), int(round(cy - y1))),
                (max(1, int(round(width / 2))), max(1, int(round(height / 2)))),
                0, 0, 360, 255, -1, cv2.LINE_AA)
    if sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
    shadow = mask.astype(np.float32) / 255.0 * float(params.get("opacity", 0.4))
    _blend(scene_bgra, np.zeros((*shadow.shape, 3), np.float32), shadow, x1, y1)


def _valid_height(height_cm) -> float | None:
    try:
        h = float(height_cm)
    except (TypeError, ValueError):
        return None
    return h if math.isfinite(h) and 50.0 <= h <= 272.0 else None


# ─────────────────────────────────────────────────────────────────────────
# Placement — one person onto one scene
# ─────────────────────────────────────────────────────────────────────────


def place_body(scene_bgra: np.ndarray, cutout: Cutout, scale, anchor,
               height_cm=None, ref_height_cm=None) -> bool:
    """Place one body cutout onto `scene_bgra` in place.

    Port of the server's _compose_sau_single_scene. The subject's CANVAS is
    sized so its height is ``scale x SAU_REFERENCE_CANVAS_HEIGHT_PX x
    (height_cm / ref_height_cm)`` — the photo's own resolution and crop cancel
    out — centred on anchor[0] with its bottom edge on anchor[1]. Unknown or
    implausible heights fall back to the reference height.

    Returns False (scene untouched) for a malformed scale/anchor or a subject
    landing entirely off-scene.
    """
    try:
        scale = float(scale)
        ax, ay = float(anchor[0]), float(anchor[1])
    except (TypeError, ValueError, IndexError):
        return False
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(ax) and math.isfinite(ay)):
        return False
    ref = _valid_height(ref_height_cm) or SAU_REFERENCE_HEIGHT_CM
    person = _valid_height(height_cm) or ref

    canvas_w, canvas_h, box_x, box_y = _body_canvas(cutout)
    eff = scale * SAU_REFERENCE_CANVAS_HEIGHT_PX * (person / ref) / canvas_h
    resized_w, resized_h = int(canvas_w * eff), int(canvas_h * eff)
    if resized_w < 1 or resized_h < 1:
        return False
    paste_x = int(ax - resized_w / 2)
    paste_y = int(ay - resized_h)

    sh, sw = scene_bgra.shape[:2]
    if paste_x >= sw or paste_y >= sh or paste_x + resized_w <= 0 or paste_y + resized_h <= 0:
        logger.debug("Body paste fully outside scene bounds — skipping")
        return False

    # Rebuild the full canvas and resize IT to (resized_w, resized_h), exactly
    # as the server does: resizing only the subject region lands its pixel
    # grid up to half a pixel off, which on fine pencil lines is visible.
    # Colour is replicated outward from the cutout so the soft mask fringe
    # never pulls in black.
    h, w = cutout.bgra.shape[:2]
    top, bottom = box_y, canvas_h - box_y - h
    left, right = box_x, canvas_w - box_x - w
    bgr = cv2.copyMakeBorder(np.ascontiguousarray(cutout.bgra[:, :, :3]),
                             top, bottom, left, right, cv2.BORDER_REPLICATE)
    alpha = cv2.copyMakeBorder(np.ascontiguousarray(cutout.bgra[:, :, 3]),
                               top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    # Soft mask edge at native resolution, like the server.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SAU_MASK_DILATE_PX, SAU_MASK_DILATE_PX))
    alpha = cv2.GaussianBlur(cv2.dilate(alpha, kernel), (SAU_MASK_BLUR_PX, SAU_MASK_BLUR_PX), 0)

    interp = cv2.INTER_AREA if eff < 1 else cv2.INTER_LANCZOS4
    bgr = cv2.resize(bgr, (resized_w, resized_h), interpolation=interp)
    alpha = cv2.resize(alpha, (resized_w, resized_h), interpolation=interp)
    x, y = paste_x, paste_y

    _draw_ground_shadow(
        scene_bgra,
        (ax, ay + SAU_SHADOW_PARAMS.get("vertical_offset", 0)),
        resized_w * SAU_SHADOW_PARAMS.get("width_ratio", 0.5),
        resized_w * SAU_SHADOW_PARAMS.get("height_ratio", 0.12),
        SAU_SHADOW_PARAMS,
    )
    ring = _outline_ring(alpha, SAU_OUTLINE_PARAMS)
    if ring is not None:
        _paint(scene_bgra, ring, SAU_OUTLINE_PARAMS.get("color", (20, 20, 20)), x, y)
    return _blend(scene_bgra, bgr, alpha.astype(np.float32) / 255.0, x, y)


def place_face(scene_bgra: np.ndarray, cutout: Cutout, kps: np.ndarray, anchor: dict) -> bool:
    """Place one face cutout onto `scene_bgra` in place, eye-anchored.

    Port of the server's _compose_fru_single_scene as one affine warp: scale
    (by head height when the anchor has `target_head_height` and the cutout
    carries its face box, eye distance otherwise), rotate to the target tilt
    about the eye midpoint, translate that midpoint onto the target. The
    outline ring is built from the warped mask, i.e. at on-scene scale.

    Raises KeyError/TypeError/ValueError on a malformed anchor (callers log
    and skip the scene).
    """
    tgt_x, tgt_y = (float(v) for v in anchor["target_eye_midpoint"])
    target_eye_distance = float(anchor["target_eye_distance"])
    target_tilt = float(anchor["target_tilt_angle"])
    target_head = anchor.get("target_head_height")

    left, right = kps[0].astype(np.float64), kps[1].astype(np.float64)
    eye_dist = max(1.0, float(np.linalg.norm(right - left)))
    mid = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
    face_angle = math.degrees(math.atan2(-(right[1] - left[1]), right[0] - left[0]))

    scale = None
    bbox = _face_bbox(cutout)
    if bbox is not None and target_head is not None and float(target_head) > 0:
        head_h = bbox[3] - bbox[1]
        if head_h > 1.0:
            scale = float(target_head) / head_h
    if scale is None:
        scale = target_eye_distance / eye_dist

    # Shrinking is done by an antialiased resize first, then the warp only
    # rotates + translates — as the server does (LANCZOS resize, then rotate).
    # A single warpAffine that also downscales samples without antialiasing,
    # which aliases fine pencil lines into moiré on small scene faces.
    src = cutout.bgra
    warp_scale = scale
    if scale < 1.0:
        h0, w0 = src.shape[:2]
        new_w, new_h = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
        src = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_AREA)
        sx, sy = new_w / w0, new_h / h0
        mid = (mid[0] * sx, mid[1] * sy)
        warp_scale = 1.0

    M = cv2.getRotationMatrix2D(center=mid, angle=target_tilt - face_angle, scale=warp_scale)
    M[0, 2] += tgt_x - mid[0]
    M[1, 2] += tgt_y - mid[1]

    # Warp into just the face's on-scene footprint (plus room for the ring)
    # rather than a full-scene canvas — the scenes are ~2300x2700.
    h, w = src.shape[:2]
    corners = cv2.transform(np.float32([[[0, 0], [w, 0], [0, h], [w, h]]]), M)[0]
    pad = (int(FRU_OUTLINE_PARAMS.get("thickness", 4))
           + int(math.ceil(FRU_OUTLINE_PARAMS.get("blur_radius", 0))) + 2)
    sh, sw = scene_bgra.shape[:2]
    x1 = max(0, int(math.floor(corners[:, 0].min())) - pad)
    y1 = max(0, int(math.floor(corners[:, 1].min())) - pad)
    x2 = min(sw, int(math.ceil(corners[:, 0].max())) + pad)
    y2 = min(sh, int(math.ceil(corners[:, 1].max())) + pad)
    if x1 >= x2 or y1 >= y2:
        return False
    M[0, 2] -= x1
    M[1, 2] -= y1
    warped = cv2.warpAffine(src, M, (x2 - x1, y2 - y1), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha_u8 = warped[:, :, 3]
    if not alpha_u8.any():
        return False

    if not (cutout.geometry or {}).get("outline_baked", False):
        ring = _outline_ring(alpha_u8, FRU_OUTLINE_PARAMS)
        if ring is not None:
            _paint(scene_bgra, ring, FRU_OUTLINE_PARAMS.get("color", (20, 20, 20)), x1, y1)
    return _blend(scene_bgra, warped[:, :, :3], alpha_u8.astype(np.float32) / 255.0, x1, y1)


# ─────────────────────────────────────────────────────────────────────────
# Scene configs, naming, caching
# ─────────────────────────────────────────────────────────────────────────


def _load_scenes_config(scenes_config_path: Path) -> dict:
    """Read a scenes_config.json, or {} if missing/unreadable.

    Missing is the expected state until the scene assets are supplied, so
    this logs at info rather than warning.
    """
    if not scenes_config_path.exists():
        logger.info(f"Base scenes config not present yet: {scenes_config_path}")
        return {}
    try:
        with open(scenes_config_path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError) as e:
        logger.warning(f"Unreadable scenes config {scenes_config_path}: {e}")
        return {}


def find_scene_file(scenes_dir: Path, scene_id: str) -> Path | None:
    """Locate the background image whose stem matches a config key."""
    for ext in _SCENE_EXTENSIONS:
        candidate = scenes_dir / f"{scene_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def derive_scene_name(image_path: Path | str) -> str:
    """A readable scene name from its background's filename.

    The stem, with separators turned into spaces and words capitalised:
    `winter_market.png` -> "Winter Market". A numeric filename has nothing to
    humanise and comes back as-is ("4"), which is what the shipped scenes look
    like today; the value shows up once backgrounds get descriptive names.

    Kept as a pure filename transform so `name` can always be regenerated from
    what is on disk — see scripts/sync_scene_names.py.
    """
    stem = Path(image_path).stem
    words = [w for w in stem.replace("_", " ").replace("-", " ").split() if w]
    return " ".join(w.capitalize() if w.isalpha() else w for w in words) or stem


def scene_label(scene_id: str, meta: dict) -> str:
    """How a scene is named in logs: its `name`, falling back to its id."""
    name = meta.get("name")
    return f"{scene_id} ({name})" if name and name != scene_id else scene_id


def _stamp_path(output_dir: Path, prefix: str) -> Path:
    return output_dir / f".{prefix}stamp.json"


def _cache_hit(output_dir: Path, prefix: str, stamp: dict | None = None) -> bool:
    """Whether THIS composer already has current output in the shared display dir.

    Scoped to `prefix` so body and face composition cache independently even
    though they write side by side (see the *_PREFIX constants above).

    Output is only current if its stamp matches: the composition version plus
    any input that changes the pixels but not the cutout (a visitor's height).
    Stale output — from an older composer or another height — is deleted so
    it can never be shown, and the caller recomposes.
    """
    try:
        if not output_dir.is_dir():
            return False
        existing = [p for p in output_dir.iterdir() if p.name.startswith(prefix)]
        if not existing:
            return False
        expected = {"v": COMPOSE_VERSION, **(stamp or {})}
        try:
            current = json.loads(_stamp_path(output_dir, prefix).read_text())
        except (OSError, ValueError):
            current = None
        if current == expected:
            return True
        logger.info(f"Discarding stale {prefix}* slides in {output_dir} "
                    f"(stamp {current} != {expected})")
        for p in existing:
            p.unlink(missing_ok=True)
        _stamp_path(output_dir, prefix).unlink(missing_ok=True)
        return False
    except OSError:
        return False


def _write_stamp(output_dir: Path, prefix: str, stamp: dict | None = None) -> None:
    try:
        _stamp_path(output_dir, prefix).write_text(json.dumps({"v": COMPOSE_VERSION, **(stamp or {})}))
    except OSError as e:
        logger.warning(f"Could not write composition stamp in {output_dir}: {e}")


def _write_scene(scene_bgra: np.ndarray, output_dir: Path, name: str) -> bool:
    """Write one composed scene as JPEG. Returns whether it was written."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{name}{OUTPUT_SUFFIX}"
        bgr = cv2.cvtColor(scene_bgra, cv2.COLOR_BGRA2BGR)
        return bool(
            cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        )
    except (OSError, cv2.error) as e:
        logger.warning(f"Could not write composed scene {name}: {e}")
        return False


def _gender_allows(gender: str | None, meta: dict) -> bool:
    """Whether a single-person scene accepts this person's gender.

    Permissive when gender is unknown: the server's gender field may not be
    rolled out yet, and a None gender excluding every scene would silently
    hide all slides.

    A scene listing only "mixed" is a duo scene and matches nobody here — one
    person is never a mixed pair — which is the intended outcome.
    """
    if not gender:
        return True
    return gender in meta.get("gender", ["male", "female", "unknown"])


def _duo_gender_allows(gender_a: str | None, gender_b: str | None, meta: dict) -> bool:
    """Whether a duo scene accepts this PAIR.

    A duo scene is art with two people posed in it, so what it constrains is
    the combination, not each person independently:

        ["male"]            two men
        ["female"]          two women
        ["male", "female"]  two men OR two women — same-gender either way
        ["mixed"]           one man and one woman
        ["male", "mixed"]   two men OR a mixed pair (lists combine)

    "mixed" is deliberately NOT the same as listing both genders. Art staged
    for two men rarely works for a man and a woman, so ["male", "female"]
    keeps its established meaning ("either same-gender pairing") and mixed
    pairs need their own opt-in.

    Same permissive fallback as the single-person path: an absent gender key,
    or a pair where either gender is unknown, matches everything rather than
    silently leaving a visitor with no slides.
    """
    allowed = meta.get("gender")
    if not allowed:
        return True
    if not gender_a or not gender_b:
        return True
    if gender_a != gender_b:
        return "mixed" in allowed
    return gender_a in allowed


def _height_stamp(*heights) -> dict:
    return {"height_cm": [_valid_height(h) for h in heights]}


def _body_cutouts(sau_path: Path | None, poses: dict | None) -> list[tuple[str, Cutout]]:
    """This person's readable body cutouts in capture order, as (pose, cutout).

    `poses` maps pose name -> cutout path (the server's sau_poses); without it
    the one `sau_path` is pose1.
    """
    items = list((poses or {}).items()) or ([("pose1", sau_path)] if sau_path else [])
    out = []
    for name, path in items:
        cutout = load_cutout(Path(path), "sau") if path else None
        if cutout is not None:
            out.append((str(name), cutout))
        else:
            logger.info(f"Body compose: no readable cutout for {name}")
    return out


def _wanted_poses(meta: dict, key: str) -> list[str] | None:
    """A scene's pose choice: None (any pose) or the listed pose names."""
    value = meta.get(key)
    if value is None:
        return None
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _body_slide_name(scene_id: str, multi: bool, *poses: str) -> str:
    """sau_scene_<id> for a one-pose visitor (unchanged); with several poses,
    sau_scene_<id>_<pose> (duo: _<pose a> when both match, else _<a>_<b>)."""
    if not multi:
        return f"{BODY_PREFIX}{scene_id}"
    tag = poses[0] if len(set(poses)) == 1 else "_".join(poses)
    return f"{BODY_PREFIX}{scene_id}_{tag}"


# ─────────────────────────────────────────────────────────────────────────
# Entry points
# ─────────────────────────────────────────────────────────────────────────


def compose_single_body(
    sau_path: Path,
    scenes_dir: Path,
    scenes_config_path: Path,
    output_dir: Path,
    height_cm: float | None = None,
    poses: dict | None = None,
) -> str | None:
    """Compose one person's body cutouts onto every sau_single scene.

    `poses` (pose name -> cutout path) gives every captured pose; each scene
    is composed with the poses its `pose` names, or with all of them, one
    slide per pose. Without it `sau_path` is the one pose.

    `height_cm` is the visitor's real height; None (or implausible) renders
    them at each scene's reference height. No gender filtering — the server's
    own body crops config has none, so this ports what actually exists rather
    than inventing a rule.
    """
    pose_names = list(poses) if poses else ["pose1"]
    stamp = _height_stamp(height_cm)
    if len(pose_names) > 1:
        stamp["poses"] = pose_names
    if _cache_hit(output_dir, BODY_PREFIX, stamp):
        logger.info(f"Base body cache hit on disk: {output_dir}")
        return str(output_dir)

    cutouts = _body_cutouts(sau_path, poses)
    if not cutouts:
        logger.info("Base body compose: no readable SAU cutout available")
        return None
    multi = len(pose_names) > 1

    scenes_config = _load_scenes_config(scenes_config_path)
    if not scenes_config:
        return None

    written: list[str] = []
    for scene_id, meta in scenes_config.items():
        wanted = _wanted_poses(meta, "pose")
        chosen = [(n, c) for n, c in cutouts if wanted is None or n in wanted]
        if not chosen:
            continue
        scene_file = find_scene_file(scenes_dir, scene_id)
        if scene_file is None:
            continue
        for pose, cutout in chosen:
            scene = load_alpha_bgra(scene_file)
            if scene is None:
                break
            if not place_body(scene, cutout, meta.get("scale", 1.0), meta.get("anchor", (0, 0)),
                              height_cm, meta.get("height_cm")):
                continue
            if _write_scene(scene, output_dir, _body_slide_name(scene_id, multi, pose)):
                written.append(scene_label(scene_id, meta) + (f" [{pose}]" if multi else ""))

    if not written:
        logger.warning("Base body compose: no scenes produced any output")
        return None
    _write_stamp(output_dir, BODY_PREFIX, stamp)
    logger.info(
        f"Base body compose: {len(written)} scene(s) -> {output_dir} [{', '.join(written)}]"
    )
    return str(output_dir)


def compose_single_face(
    detector: cv2.FaceDetectorYN | None,
    fru_path: Path,
    gender: str | None,
    scenes_dir: Path,
    scenes_config_path: Path,
    output_dir: Path,
) -> str | None:
    """Compose one person's face cutout onto every matching fru_single scene.

    `detector` is only used for cutouts that carry no embedded landmarks.
    """
    if _cache_hit(output_dir, FACE_PREFIX):
        logger.info(f"Base face cache hit on disk: {output_dir}")
        return str(output_dir)

    cutout = load_cutout(fru_path, "fru")
    if cutout is None:
        logger.info("Base face compose: no readable FRU cutout available")
        return None

    kps = face_kps(cutout, detector)
    if kps is None:
        logger.warning("Base face compose: no eye landmarks for the FRU cutout")
        return None

    scenes_config = _load_scenes_config(scenes_config_path)
    if not scenes_config:
        return None

    written: list[str] = []
    for scene_id, meta in scenes_config.items():
        if not _gender_allows(gender, meta):
            continue
        anchor = meta.get("face_anchor")
        if not anchor:
            continue
        scene_file = find_scene_file(scenes_dir, scene_id)
        if scene_file is None:
            continue
        scene = load_alpha_bgra(scene_file)
        if scene is None:
            continue
        try:
            if not place_face(scene, cutout, kps, anchor):
                continue
        except (KeyError, TypeError, ValueError) as e:
            logger.warning(f"Base face compose: bad face_anchor for scene {scene_id}: {e}")
            continue
        if _write_scene(scene, output_dir, f"{FACE_PREFIX}{scene_id}"):
            written.append(scene_label(scene_id, meta))

    if not written:
        logger.warning("Base face compose: no scenes produced any output")
        return None
    _write_stamp(output_dir, FACE_PREFIX)
    logger.info(
        f"Base face compose: {len(written)} scene(s) -> {output_dir} [{', '.join(written)}]"
    )
    return str(output_dir)


def compose_duo_body(
    sau_a: Path,
    sau_b: Path,
    scenes_dir: Path,
    scenes_config_path: Path,
    output_dir: Path,
    height_a: float | None = None,
    height_b: float | None = None,
    poses_a: dict | None = None,
    poses_b: dict | None = None,
) -> str | None:
    """Compose two people's body cutouts onto every sau_duo scene.

    Two-person form of compose_single_body: the same placement per person,
    using scale_1/anchor_1 and scale_2/anchor_2 onto one shared scene copy,
    each at their own height. No gender filter, for the same reason as the
    single-body path.

    Poses: `pose_1` / `pose_2` on a scene pick each figure's pose(s); a scene
    without either shows both visitors in the same pose, one slide per pose
    they both have (falling back to their first poses if they share none).
    """
    names_a = list(poses_a) if poses_a else ["pose1"]
    names_b = list(poses_b) if poses_b else ["pose1"]
    stamp = _height_stamp(height_a, height_b)
    if len(names_a) > 1 or len(names_b) > 1:
        stamp["poses"] = [names_a, names_b]
    if _cache_hit(output_dir, BODY_PREFIX, stamp):
        logger.info(f"Base duo body cache hit on disk: {output_dir}")
        return str(output_dir)

    cutouts_a = dict(_body_cutouts(sau_a, poses_a))
    cutouts_b = dict(_body_cutouts(sau_b, poses_b))
    if not cutouts_a or not cutouts_b:
        logger.info("Base duo body compose: both readable SAU cutouts are required")
        return None
    multi = len(names_a) > 1 or len(names_b) > 1

    scenes_config = _load_scenes_config(scenes_config_path)
    if not scenes_config:
        return None

    written: list[str] = []
    for scene_id, meta in scenes_config.items():
        want_a = _wanted_poses(meta, "pose_1")
        want_b = _wanted_poses(meta, "pose_2")
        if want_a is None and want_b is None:
            pairs = [(p, p) for p in cutouts_a if p in cutouts_b]
            if not pairs:
                pairs = [(next(iter(cutouts_a)), next(iter(cutouts_b)))]
        else:
            pairs = [
                (pa, pb)
                for pa in (want_a or list(cutouts_a)) if pa in cutouts_a
                for pb in (want_b or list(cutouts_b)) if pb in cutouts_b
            ]
        if not pairs:
            continue
        scene_file = find_scene_file(scenes_dir, scene_id)
        if scene_file is None:
            continue
        for pose_a, pose_b in pairs:
            scene = load_alpha_bgra(scene_file)
            if scene is None:
                break

            ref = meta.get("height_cm")
            placed_a = place_body(scene, cutouts_a[pose_a], meta.get("scale_1", 1.0),
                                  meta.get("anchor_1", (0, 0)), height_a, ref)
            placed_b = place_body(scene, cutouts_b[pose_b], meta.get("scale_2", 1.0),
                                  meta.get("anchor_2", (0, 0)), height_b, ref)
            # A duo slide showing only one of the pair would misrepresent the
            # scene — skip it and let the caller fall back to single display.
            if not (placed_a and placed_b):
                logger.debug(f"Base duo body: scene {scene_id} could not place both people")
                continue

            name = _body_slide_name(scene_id, multi, pose_a, pose_b)
            if _write_scene(scene, output_dir, name):
                label = scene_label(scene_id, meta)
                written.append(label + (f" [{pose_a}+{pose_b}]" if multi else ""))

    if not written:
        logger.warning("Base duo body compose: no scenes produced any output")
        return None
    _write_stamp(output_dir, BODY_PREFIX, stamp)
    logger.info(
        f"Base duo body compose: {len(written)} scene(s) -> {output_dir} "
        f"[{', '.join(written)}]"
    )
    return str(output_dir)


def compose_duo_face(
    detector: cv2.FaceDetectorYN | None,
    fru_a: Path,
    fru_b: Path,
    gender_a: str | None,
    gender_b: str | None,
    scenes_dir: Path,
    scenes_config_path: Path,
    output_dir: Path,
) -> str | None:
    """Compose two people's face cutouts onto every matching fru_duo scene.

    The two-person form of compose_single_face: the same warp per person,
    against face_anchor_1 and face_anchor_2. Unlike the single path it
    gender-filters on the PAIR — see _duo_gender_allows.
    """
    if _cache_hit(output_dir, FACE_PREFIX):
        logger.info(f"Base duo face cache hit on disk: {output_dir}")
        return str(output_dir)

    face_a = load_cutout(fru_a, "fru")
    face_b = load_cutout(fru_b, "fru")
    if face_a is None or face_b is None:
        logger.info("Base duo face compose: both readable FRU cutouts are required")
        return None

    kps_a = face_kps(face_a, detector)
    kps_b = face_kps(face_b, detector)
    if kps_a is None or kps_b is None:
        logger.warning("Base duo face compose: no eye landmarks for one or both cutouts")
        return None

    scenes_config = _load_scenes_config(scenes_config_path)
    if not scenes_config:
        return None

    written: list[str] = []
    for scene_id, meta in scenes_config.items():
        if not _duo_gender_allows(gender_a, gender_b, meta):
            continue

        anchor_a = meta.get("face_anchor_1")
        anchor_b = meta.get("face_anchor_2")
        if anchor_a is None or anchor_b is None:
            continue

        # The pair arrives in slug order, not by gender. In a mixed scene an
        # anchor may name the gender its figure is drawn as; swap the two
        # people when they arrive the wrong way round for it.
        pair = ((face_a, kps_a), (face_b, kps_b))
        want = str(anchor_a.get("gender") or "").lower()
        ga, gb = (gender_a or "").lower(), (gender_b or "").lower()
        if want and ga and gb and ga != gb and ga != want:
            pair = pair[::-1]

        scene_file = find_scene_file(scenes_dir, scene_id)
        if scene_file is None:
            continue
        scene = load_alpha_bgra(scene_file)
        if scene is None:
            continue

        try:
            placed = [place_face(scene, face, kps, anchor)
                      for (face, kps), anchor in zip(pair, (anchor_a, anchor_b), strict=True)]
        except (KeyError, TypeError, ValueError) as e:
            logger.warning(f"Base duo face compose: bad anchor for scene {scene_id}: {e}")
            continue
        if not all(placed):
            logger.debug(f"Base duo face: scene {scene_id} could not place both faces")
            continue

        if _write_scene(scene, output_dir, f"{FACE_PREFIX}{scene_id}"):
            written.append(scene_label(scene_id, meta))

    if not written:
        logger.warning("Base duo face compose: no scenes produced any output")
        return None
    _write_stamp(output_dir, FACE_PREFIX)
    logger.info(
        f"Base duo face compose: {len(written)} scene(s) -> {output_dir} "
        f"[{', '.join(written)}]"
    )
    return str(output_dir)


# ─────────────────────────────────────────────────────────────────────────
# Character (FRU character form)
# ─────────────────────────────────────────────────────────────────────────


# Scale factor below which character art is shrunk by area averaging (see
# place_character). Measured on real character art against the server's PIL
# blend: 0.9 keeps every size from 1/3 to 1.2x within 35.8 dB of it.
CHARACTER_AREA_BELOW = 0.9


def load_character_art(path: Path | str | None) -> np.ndarray | None:
    """A character art (RGBA WebP/PNG from the server) as BGRA, or None."""
    if not path:
        return None
    try:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        img = None
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        logger.warning(f"Unreadable or alpha-less character art: {path}")
        return None
    return img


def place_character(scene_bgra: np.ndarray, art_bgra: np.ndarray, geometry: dict) -> bool:
    """Resize the art to its crop box and alpha-blend it there.

    The cv2 form of the server's own compose (sketch-service
    character_postprocess.compose: Lanczos colour, bilinear alpha). A scene that
    is a uniformly scaled copy of the one the art was drawn for (same aspect
    within 1%, e.g. a higher-resolution display asset) gets the crop box scaled
    with it; any other size is a registry/scene mismatch: raise rather than
    place it somewhere wrong.
    """
    sh, sw = scene_bgra.shape[:2]
    size = geometry.get("scene_size")
    box = [float(v) for v in geometry["crop_box"]]
    if size is not None and (int(size[0]), int(size[1])) != (sw, sh):
        fx, fy = sw / float(size[0]), sh / float(size[1])
        if abs(fx - fy) > 0.01 * max(fx, fy):
            raise ValueError(f"scene is {sw}x{sh}, art was drawn for {size[0]}x{size[1]}")
        box = [box[0] * fx, box[1] * fy, box[2] * fx, box[3] * fy]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError(f"empty crop_box {geometry['crop_box']}")
    # PIL's Lanczos/bilinear smooth before shrinking; cv2's don't, which
    # aliases small (duo) heads. Below CHARACTER_AREA_BELOW use area
    # averaging for both, which stays within ~36 dB of the server's PIL
    # output (vs ~27 dB for cv2 Lanczos at 1/3 size); above it Lanczos +
    # bilinear match it to ~48 dB.
    ah, aw = art_bgra.shape[:2]
    if min(w / aw, h / ah) < CHARACTER_AREA_BELOW:
        colour_mode = alpha_mode = cv2.INTER_AREA
    else:
        colour_mode, alpha_mode = cv2.INTER_LANCZOS4, cv2.INTER_LINEAR
    bgr = cv2.resize(art_bgra[..., :3], (w, h), interpolation=colour_mode)
    alpha = cv2.resize(art_bgra[..., 3], (w, h), interpolation=alpha_mode)
    return _blend(scene_bgra, bgr, alpha.astype(np.float32) / 255.0, x0, y0)


def _arts_by_id(arts) -> dict:
    """{character_id: art item} from the fetcher's list of
    {"character_id", "path", "geometry"} dicts."""
    out = {}
    for a in arts or []:
        try:
            out[str(a["character_id"])] = a
        except (KeyError, TypeError):
            continue
    return out


def _character_stamp(*arts_lists) -> dict:
    """What a character slide depends on besides the art bytes (which the
    fetcher's change tracking covers): the set of arts and their registry."""
    return {"chars": [sorted(f"{a['character_id']}@{(a.get('geometry') or {}).get('registry_version')}"
                             for a in arts) for arts in arts_lists]}


def _place_art(scene: np.ndarray, art: dict, scene_id: str) -> bool:
    bgra = load_character_art(art.get("path"))
    if bgra is None:
        return False
    try:
        return place_character(scene, bgra, art.get("geometry") or {})
    except (KeyError, TypeError, ValueError) as e:
        logger.warning(f"Character compose: cannot place {art.get('character_id')} "
                       f"on scene {scene_id}: {e}")
        return False


def compose_single_character(
    arts: list,
    gender: str | None,
    scenes_dir: Path,
    scenes_config_path: Path,
    output_dir: Path,
) -> str | None:
    """Compose one person's character arts onto every character_single scene
    they have art for. All of them: one slide per character."""
    by_id = _arts_by_id(arts)
    if not by_id:
        logger.info("Character compose: no character art for this person")
        return None
    stamp = _character_stamp(by_id.values())
    if _cache_hit(output_dir, CHAR_PREFIX, stamp):
        logger.info(f"Character cache hit on disk: {output_dir}")
        return str(output_dir)

    scenes_config = _load_scenes_config(scenes_config_path)
    if not scenes_config:
        return None

    written: list[str] = []
    for scene_id, meta in scenes_config.items():
        art = by_id.get(str(meta.get("character")))
        if art is None or not _gender_allows(gender, meta):
            continue
        scene_file = find_scene_file(scenes_dir, scene_id)
        if scene_file is None:
            continue
        scene = load_alpha_bgra(scene_file)
        if scene is None or not _place_art(scene, art, scene_id):
            continue
        if _write_scene(scene, output_dir, f"{CHAR_PREFIX}{scene_id}"):
            written.append(scene_label(scene_id, meta))

    if not written:
        logger.warning("Character compose: no scenes produced any output")
        return None
    _write_stamp(output_dir, CHAR_PREFIX, stamp)
    logger.info(f"Character compose: {len(written)} scene(s) -> {output_dir} [{', '.join(written)}]")
    return str(output_dir)


def compose_duo_character(
    arts_a: list,
    arts_b: list,
    gender_a: str | None,
    gender_b: str | None,
    scenes_dir: Path,
    scenes_config_path: Path,
    output_dir: Path,
) -> str | None:
    """Compose two people's character arts onto every matching character_duo scene.

    The character form of compose_duo_face: the pair is gender-filtered the
    same way (_duo_gender_allows), person A takes figure 1 and B figure 2, and
    in a mixed scene the two swap when figure 1 (`gender_1`) is drawn as the
    other gender. Each person needs their own art for the figure they land on.
    """
    by_a, by_b = _arts_by_id(arts_a), _arts_by_id(arts_b)
    if not by_a or not by_b:
        logger.info("Duo character compose: both people need character art")
        return None
    stamp = _character_stamp(by_a.values(), by_b.values())
    if _cache_hit(output_dir, CHAR_PREFIX, stamp):
        logger.info(f"Duo character cache hit on disk: {output_dir}")
        return str(output_dir)

    scenes_config = _load_scenes_config(scenes_config_path)
    if not scenes_config:
        return None

    written: list[str] = []
    for scene_id, meta in scenes_config.items():
        if not _duo_gender_allows(gender_a, gender_b, meta):
            continue
        first, second = by_a, by_b
        want = str(meta.get("gender_1") or "").lower()
        ga, gb = (gender_a or "").lower(), (gender_b or "").lower()
        if want and ga and gb and ga != gb and ga != want:
            first, second = by_b, by_a
        art_1 = first.get(str(meta.get("character_1")))
        art_2 = second.get(str(meta.get("character_2")))
        if art_1 is None or art_2 is None:
            continue
        scene_file = find_scene_file(scenes_dir, scene_id)
        if scene_file is None:
            continue
        scene = load_alpha_bgra(scene_file)
        if scene is None:
            continue
        # A duo slide with one figure still the stock character would
        # misrepresent the pair: both must place.
        if not (_place_art(scene, art_1, scene_id) and _place_art(scene, art_2, scene_id)):
            continue
        if _write_scene(scene, output_dir, f"{CHAR_PREFIX}{scene_id}"):
            written.append(scene_label(scene_id, meta))

    if not written:
        logger.warning("Duo character compose: no scenes produced any output")
        return None
    _write_stamp(output_dir, CHAR_PREFIX, stamp)
    logger.info(f"Duo character compose: {len(written)} scene(s) -> {output_dir} [{', '.join(written)}]")
    return str(output_dir)
