import sys
from unittest.mock import MagicMock

sys.modules.setdefault("picamera2", MagicMock())  # face_service imports it; no camera here

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from wpu_client.config.settings import FaceRecognitionConfig  # noqa: E402
from wpu_client.services.face_recognition.face_service import fov_crop  # noqa: E402

FULL = (0, 0, 3280, 2464)  # imx219 ScalerCropMaximum


def test_full_view_is_the_whole_sensor():
    assert fov_crop(FULL, 1.0) == FULL


def test_seventy_percent_is_centred_and_keeps_aspect():
    x, y, w, h = fov_crop(FULL, 0.7)
    assert (w, h) == (2296, 1724)
    assert abs(w / h - 3280 / 2464) < 0.002
    assert abs((x + w / 2) - 1640) <= 2 and abs((y + h / 2) - 1232) <= 2
    assert x % 2 == y % 2 == w % 2 == h % 2 == 0


def test_offset_moves_to_the_edges_and_stays_inside():
    x, y, w, h = fov_crop(FULL, 0.7, (-1, 1))
    assert x == 0 and y + h == 2464
    x, y, w, h = fov_crop(FULL, 0.7, (5, -5))  # clamped
    assert x + w == 3280 and y == 0


def test_offset_of_a_non_zero_origin():
    x, y, w, h = fov_crop((16, 8, 3264, 2448), 0.5)
    assert x >= 16 and y >= 8 and x + w <= 16 + 3264 and y + h <= 8 + 2448


def test_config_default_and_limits():
    assert FaceRecognitionConfig().camera_fov == 0.49
    assert FaceRecognitionConfig(camera_fov=1.0).camera_fov == 1.0
    with pytest.raises(ValidationError):
        FaceRecognitionConfig(camera_fov=1.2)
    with pytest.raises(ValidationError):
        FaceRecognitionConfig(camera_fov=0.1)
