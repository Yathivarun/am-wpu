"""
SAU poses: the server sketches every captured pose (sau_poses). The WPU
fetches each pose's cutout and composes body scenes with the poses a scene
names (`pose`, duo `pose_1`/`pose_2`), or with every pose when it names none.
A visitor with one cutout gets exactly the slides it got before.
"""

import json

from test_asset_fetcher import RID, FakeHTTP, _fetch
from test_base_composer import _red, _write_cutout, _write_scenes

from wpu_client.services.face_recognition.asset_fetcher import load_cached_sau_poses
from wpu_client.services.face_recognition.base_composer import (
    BODY_PREFIX,
    compose_duo_body,
    compose_single_body,
)

A = {"scale": 0.03, "anchor": [200, 250]}


def _slides(out):
    return sorted(p.name for p in out.iterdir() if not p.name.startswith("."))


def _poses(tmp_path, *names, prefix=""):
    return {n: _write_cutout(tmp_path / f"{prefix}{n}.png", _red(100, 200)) for n in names}


# ── single ───────────────────────────────────────────────────────────────


def test_scene_without_pose_is_composed_with_every_pose(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": A, "2": A})
    poses = _poses(tmp_path, "pose1", "pose2", "pose3")
    out = tmp_path / "display"
    assert compose_single_body(poses["pose1"], scenes_dir, cfg, out, poses=poses) == str(out)
    assert _slides(out) == [
        f"{BODY_PREFIX}{s}_{p}.jpg" for s in ("1", "2") for p in ("pose1", "pose2", "pose3")
    ]


def test_scene_pose_picks_its_pose(tmp_path):
    scenes_dir, cfg = _write_scenes(
        tmp_path, {"1": {**A, "pose": "pose2"}, "2": {**A, "pose": ["pose1", "pose3"]}, "3": A}
    )
    poses = _poses(tmp_path, "pose1", "pose2", "pose3")
    out = tmp_path / "display"
    compose_single_body(poses["pose1"], scenes_dir, cfg, out, poses=poses)
    assert _slides(out) == sorted(
        [f"{BODY_PREFIX}1_pose2.jpg", f"{BODY_PREFIX}2_pose1.jpg", f"{BODY_PREFIX}2_pose3.jpg"]
        + [f"{BODY_PREFIX}3_{p}.jpg" for p in ("pose1", "pose2", "pose3")]
    )


def test_scene_for_a_pose_the_visitor_lacks_is_skipped(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": {**A, "pose": "pose3"}, "2": A})
    poses = _poses(tmp_path, "pose1", "pose2")
    out = tmp_path / "display"
    compose_single_body(poses["pose1"], scenes_dir, cfg, out, poses=poses)
    assert _slides(out) == [f"{BODY_PREFIX}2_pose1.jpg", f"{BODY_PREFIX}2_pose2.jpg"]


def test_one_pose_visitor_keeps_the_old_slide_names(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": A, "2": {**A, "pose": "pose2"}})
    sau = _write_cutout(tmp_path / "sau.png", _red(100, 200))
    out = tmp_path / "display"
    compose_single_body(sau, scenes_dir, cfg, out)
    assert _slides(out) == [f"{BODY_PREFIX}1.jpg"]  # scene 2 wants a pose it doesn't have


def test_new_poses_recompose_the_slides(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": A})
    sau = _write_cutout(tmp_path / "sau.png", _red(100, 200))
    out = tmp_path / "display"
    compose_single_body(sau, scenes_dir, cfg, out)
    assert _slides(out) == [f"{BODY_PREFIX}1.jpg"]
    poses = {"pose1": sau, **_poses(tmp_path, "pose2")}
    compose_single_body(sau, scenes_dir, cfg, out, poses=poses)
    assert _slides(out) == [f"{BODY_PREFIX}1_pose1.jpg", f"{BODY_PREFIX}1_pose2.jpg"]


def test_unreadable_pose_is_left_out(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": A})
    poses = _poses(tmp_path, "pose1", "pose2")
    poses["pose3"] = tmp_path / "missing.png"
    out = tmp_path / "display"
    compose_single_body(poses["pose1"], scenes_dir, cfg, out, poses=poses)
    assert _slides(out) == [f"{BODY_PREFIX}1_pose1.jpg", f"{BODY_PREFIX}1_pose2.jpg"]


# ── duo ──────────────────────────────────────────────────────────────────

D = {"scale_1": 0.03, "anchor_1": [150, 250], "scale_2": 0.03, "anchor_2": [250, 250]}


def test_duo_without_pose_pairs_the_same_pose(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": D}, "sau_duo")
    a = _poses(tmp_path, "pose1", "pose2", "pose3", prefix="a_")
    b = _poses(tmp_path, "pose1", "pose2", "pose3", prefix="b_")
    out = tmp_path / "duo"
    compose_duo_body(a["pose1"], b["pose1"], scenes_dir, cfg, out, poses_a=a, poses_b=b)
    assert _slides(out) == [f"{BODY_PREFIX}1_{p}.jpg" for p in ("pose1", "pose2", "pose3")]


def test_duo_scene_poses_pick_each_figure(tmp_path):
    scenes_dir, cfg = _write_scenes(
        tmp_path, {"1": {**D, "pose_1": "pose2", "pose_2": "pose3"}}, "sau_duo"
    )
    a = _poses(tmp_path, "pose1", "pose2", "pose3", prefix="a_")
    b = _poses(tmp_path, "pose1", "pose2", "pose3", prefix="b_")
    out = tmp_path / "duo"
    compose_duo_body(a["pose1"], b["pose1"], scenes_dir, cfg, out, poses_a=a, poses_b=b)
    assert _slides(out) == [f"{BODY_PREFIX}1_pose2_pose3.jpg"]


def test_duo_with_an_older_one_pose_visitor(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": D}, "sau_duo")
    a = _poses(tmp_path, "pose1", "pose2", prefix="a_")
    b_sau = _write_cutout(tmp_path / "b.png", _red(100, 200))
    out = tmp_path / "duo"
    compose_duo_body(a["pose1"], b_sau, scenes_dir, cfg, out, poses_a=a)
    assert _slides(out) == [f"{BODY_PREFIX}1_pose1.jpg"]


def test_duo_of_one_pose_visitors_keeps_the_old_names(tmp_path):
    scenes_dir, cfg = _write_scenes(tmp_path, {"1": D}, "sau_duo")
    a = _write_cutout(tmp_path / "a.png", _red(100, 200))
    b = _write_cutout(tmp_path / "b.png", _red(100, 200))
    out = tmp_path / "duo"
    compose_duo_body(a, b, scenes_dir, cfg, out)
    assert _slides(out) == [f"{BODY_PREFIX}1.jpg"]


# ── fetching ─────────────────────────────────────────────────────────────


class PosesHTTP(FakeHTTP):
    def __init__(self, poses=("pose1", "pose2", "pose3"), **kw):
        super().__init__(**kw)
        self.poses = list(poses)

    def get_json_once(self, url, params=None, headers=None):
        body = super().get_json_once(url, params, headers)
        if body is not None and "/sau/media" not in url:
            body["sau_poses"] = [
                {
                    "pose": p,
                    "signed_url": body["sau_signed_url"]
                    if i == 0
                    else f"http://minio/visits/{RID}/wpu/sau_{p}_cutout.png",
                }
                for i, p in enumerate(self.poses)
            ]
        return body


def test_every_pose_is_fetched_and_recorded(tmp_path):
    http = PosesHTTP()
    result = _fetch(http, tmp_path)
    raw = tmp_path / "raw"
    assert {k: v.name for k, v in result["sau_poses"].items()} == {
        "pose1": "sau.png",
        "pose2": "sau_pose_pose2.png",
        "pose3": "sau_pose_pose3.png",
    }
    assert http.downloads == 4  # sau (pose1) + fru + pose2 + pose3
    assert {"sau_pose_pose2", "sau_pose_pose3"} <= result["changed"]
    assert load_cached_sau_poses(raw) == result["sau_poses"]
    assert list(load_cached_sau_poses(raw)) == ["pose1", "pose2", "pose3"]


def test_a_pose_no_longer_listed_is_removed(tmp_path):
    _fetch(PosesHTTP(), tmp_path)
    result = _fetch(PosesHTTP(poses=("pose1", "pose2")), tmp_path)
    raw = tmp_path / "raw"
    assert list(result["sau_poses"]) == ["pose1", "pose2"]
    assert not (raw / "sau_pose_pose3.png").exists()
    assert "sau_pose_pose3" in result["changed"]
    assert list(load_cached_sau_poses(raw)) == ["pose1", "pose2"]


def test_older_server_gives_the_one_cutout_as_pose1(tmp_path):
    result = _fetch(FakeHTTP(), tmp_path)
    assert {k: v.name for k, v in result["sau_poses"].items()} == {"pose1": "sau.png"}


def test_unsafe_pose_names_are_skipped(tmp_path):
    result = _fetch(PosesHTTP(poses=("pose1", "../evil", "pose2")), tmp_path)
    assert list(result["sau_poses"]) == ["pose1", "pose2"]
    assert not any("evil" in p.name for p in (tmp_path / "raw").iterdir())


def test_tampered_index_is_not_trusted(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sau.png").write_bytes(b"x")
    (raw / "sau_poses.json").write_text(json.dumps([["pose1", "sau.png"], ["pose2", "../../etc/passwd"]]))
    assert list(load_cached_sau_poses(raw)) == ["pose1"]
