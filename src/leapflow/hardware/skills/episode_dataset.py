# Copyright (c) Alibaba, Inc. and its affiliates.
"""Recorded skill episodes read back as training frames (the dataset side of ``episodes``).

A training machine copies a node's episode directory and turns it into a
dataset; this module is everything that conversion needs short of the dataset
writer itself, so no converter re-implements the format, the labels or the
adapter; dataset-specific exporters only own the writer:

* ``read_episodes`` selects episodes by their *effective* verdict -- the newest
  ``labels.jsonl`` label (S2's verification) when one exists, else the run's
  own -- and can insist on a verified success;
* ``resample`` puts an episode on a fixed-rate grid by zero-order hold; each
  frame's *target* is what was commanded (the latest target per channel,
  holding the observed value of a channel nothing commanded) or, for a
  demonstration nothing commanded (``episode.record``), the next frame's
  observed state;
* a ``TrainingSpace`` turns a frame into state and action vectors:
  ``ChannelSpace`` keeps raw channel values (flange pose or joints, then the
  gripper); ``ModelSpace`` runs the recorded policy binding's adapter in the
  inverse direction (``adapt.encode``), so the vectors are in the model's own
  normalised space, exactly what it consumes and emits on this embodiment.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from leapflow.hardware.skills.adapt.encode import EpisodeEncoder
from leapflow.hardware.skills.adapt.spec import ImageSpec
from leapflow.hardware.skills.episodes import (
    EPISODE_FORMAT,
    EPISODE_FORMAT_VERSION,
    latest_labels,
)
from leapflow.hardware.skills.workcell import GRIPPER_POSITION, POSE_CHANNELS

SPACE_EE = "ee"
SPACE_JOINT = "joint"
SPACE_MODEL = "model"
SPACES = (SPACE_EE, SPACE_JOINT, SPACE_MODEL)
_GRID_EPS = 1e-9

Sample = Mapping[str, float]


@dataclass(frozen=True)
class EpisodeFilter:
    """Which episodes a dataset takes."""

    skills: tuple[str, ...] = ()  # skill id globs; empty takes every skill
    workcell: str = ""
    min_rows: int = 1
    include_failures: bool = False
    verified_only: bool = False  # only episodes S2 (or an operator) labelled a success


@dataclass(frozen=True)
class RecordedEpisode:
    entry: Mapping[str, Any]
    rows: tuple[Mapping[str, Any], ...]
    success: bool  # the effective verdict: the newest label, else the run's own
    verified: bool | None = None  # the newest label's verdict, None when unlabelled
    label: Mapping[str, Any] | None = None
    command_events: Mapping[str, Any] | None = None
    source_hashes: Mapping[str, str] = field(default_factory=dict)
    features: Mapping[str, Any] = field(default_factory=dict)
    frame_metadata: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def episode_id(self) -> str:
        return str(self.entry["episode_id"])

    @property
    def commanded(self) -> bool:
        return bool(self.entry.get("commanded", True))

    @property
    def task(self) -> str:
        return str(self.entry.get("task") or self.entry.get("summary") or "")

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(self.entry.get("cameras") or ())

    @property
    def encoding(self) -> Mapping[str, Any] | None:
        """The policy binding the run was adapted under, when it ran one."""
        policy = (self.entry.get("annotations") or {}).get("policy") or {}
        return policy.get("encoding")

    @property
    def policy_cameras(self) -> Mapping[str, str]:
        """The policy's camera names to the device ids that fed them, when it ran one."""
        policy = (self.entry.get("annotations") or {}).get("policy") or {}
        return dict(policy.get("cameras") or {})


@dataclass(frozen=True)
class Frame:
    """One grid tick: the observed sample, the action target and each camera's frame path."""

    sample: Sample
    target: Sample
    images: Mapping[str, str] = field(default_factory=dict)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_episodes(root: Path, filters: EpisodeFilter) -> list[RecordedEpisode]:
    """The episodes under *root* that *filters* takes; ``ValueError`` for another format."""
    info = _load(root / "meta" / "info.json")
    if info.get("format") != EPISODE_FORMAT or info.get("format_version") != (
        EPISODE_FORMAT_VERSION
    ):
        raise ValueError(f"{root} is not a {EPISODE_FORMAT} v{EPISODE_FORMAT_VERSION} dataset")
    labels = latest_labels(root)
    episodes: list[RecordedEpisode] = []
    for line in (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        label = labels.get(str(entry.get("episode_id")))
        verified = None if label is None else bool(label.get("success"))
        success = bool(entry.get("success")) if verified is None else verified
        if filters.verified_only and verified is not True:
            continue
        if not success and not filters.include_failures:
            continue
        if filters.skills and not any(
            fnmatch.fnmatch(str(entry.get("skill_id")), pattern) for pattern in filters.skills
        ):
            continue
        if filters.workcell and entry.get("workcell") != filters.workcell:
            continue
        data_path = _owned_path(root, entry["data"])
        data = data_path.read_bytes()
        rows = tuple(json.loads(data))
        if len(rows) >= filters.min_rows:
            command_data = None
            hashes = {"rows": hashlib.sha256(data).hexdigest(),
                      "manifest": hashlib.sha256(line.encode()).hexdigest()}
            if entry.get("commands"):
                raw_commands = _owned_path(root, entry["commands"]).read_bytes()
                command_data = json.loads(raw_commands)
                hashes["commands"] = hashlib.sha256(raw_commands).hexdigest()
            if label is not None:
                hashes["label"] = _digest(label)
            frame_metadata = {}
            for index, row in enumerate(rows):
                for camera, reference in (row.get("camera_frames") or {}).items():
                    path = _owned_path(root, reference)
                    if path.is_file():
                        frame_metadata[f"{index}:{camera}"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "capture_timestamp": None, "timestamp_basis": "row_time_only_not_capture_time"}
            episodes.append(RecordedEpisode(entry, rows, success, verified, label, command_data, hashes,
                                             info.get("features", {}), frame_metadata))
    return episodes


def _owned_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Episode reference escapes its admitted dataset root")
    return path


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class EpisodeQuality:
    """Explicit offline masks; no implicit interpolation or physical acceptance thresholds."""

    max_gap_s: float
    max_camera_skew_ms: float

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value < 0 for value in (self.max_gap_s, self.max_camera_skew_ms)):
            raise ValueError("Export quality bounds must be finite and nonnegative")


def neutral_episode(episode: RecordedEpisode, *, quality: EpisodeQuality) -> dict[str, Any]:
    """Native rows with validity and label provenance, never a behavior-cloning assertion."""
    channels = sorted({key for row in episode.rows for key in _neutral_state(row)})
    action_channels = sorted({key for row in episode.rows for key in (row.get("action") or {})}
        | {key for event in (episode.command_events or {}).get("commands", ()) for key in (event.get("commands") or {})})
    rows = []
    previous = None
    for index, row in enumerate(episode.rows):
        at = _finite(row.get("t"))
        gap = at - previous if at is not None and previous is not None else None
        ordered = at is not None and at >= 0 and (index == 0 or previous is not None and at > previous)
        contiguous = ordered and (gap is None or gap <= quality.max_gap_s)
        measured = {name: _finite(_neutral_state(row).get(name)) for name in channels}
        commands = {name: _finite((row.get("action") or {}).get(name)) for name in action_channels}
        command_times = _command_times(episode, at, commands)
        proxy = _neutral_state(episode.rows[index + 1]) if not episode.commanded and index + 1 < len(episode.rows) else {}
        next_at = _finite(episode.rows[index + 1].get("t")) if proxy else None
        proxy_timing = contiguous and next_at is not None and at is not None and 0 < next_at - at <= quality.max_gap_s
        proxy_mask = {key: proxy_timing and _finite(proxy.get(key)) is not None for key in channels}
        proxy_valid = bool(proxy) and all(proxy_mask.values())
        skew = _finite(row.get("camera_skew_ms"))
        images = {name: {"reference": f"frame:{episode.episode_id}:{index}:{name}",
                         "available": bool(episode.frame_metadata.get(f"{index}:{name}", {}).get("sha256")),
                         "sha256": episode.frame_metadata.get(f"{index}:{name}", {}).get("sha256"),
                         "capture_timestamp": None, "timestamp_basis": "row_time_only_not_capture_time",
                         "valid": False,
                         "group_skew_valid": bool((row.get("camera_frames") or {}).get(name)) and contiguous
                                  and skew is not None and 0 <= skew <= quality.max_camera_skew_ms}
                  for name in episode.cameras}
        rows.append({"sequence": row.get("sequence", index), "timestamp": _finite(row.get("timestamp")),
            "t": at, "gap_s": gap, "camera_skew_ms": skew, "measured_state": measured,
            "state_valid": {key: value is not None and contiguous for key, value in measured.items()},
            "commanded_target": commands, "command_timestamps": command_times,
            "command_valid": {key: value is not None and contiguous and command_times.get(key) is not None
                              and 0 <= at - command_times[key] <= quality.max_gap_s for key, value in commands.items()},
            "proxy_target": {key: _finite(proxy.get(key)) for key in channels} if proxy else {},
            "proxy_channel_valid": proxy_mask, "proxy_valid": proxy_valid,
            "action_provenance": "transport_command" if episode.commanded else "next_observed_state_proxy",
            "images": images, "is_first": index == 0, "is_last": index == len(episode.rows) - 1,
            "is_terminal": None})
        rows[-1]["action_valid"] = not rows[-1]["is_last"] and (
            bool(commands) and all(rows[-1]["command_valid"].values()) if episode.commanded else proxy_valid)
        previous = at
    drops = dict(episode.entry.get("dropped") or {})
    state_complete = bool(rows) and all(bool(row["state_valid"]) and all(row["state_valid"].values()) for row in rows)
    image_complete = all(all(image["valid"] for image in row["images"].values()) for row in rows)
    action_complete = len(rows) > 1 and all(row["action_valid"] for row in rows[:-1])
    complete = (state_complete and image_complete and action_complete and "dropped" in episode.entry
                and not any(drops.values()))
    label = episode.label or {}
    return {"schema_version": "leapflow.dataset.v1", "sample_family": "recorded_execution_episode",
        "episode_id": episode.episode_id, "run_id": episode.episode_id,
        "source_hashes": dict(episode.source_hashes) or {"manifest": _digest(episode.entry), "rows": _digest(episode.rows)},
        "split_group": "run:" + episode.episode_id, "rows": rows, "channel_names": channels,
        "features": dict(episode.features), "encoding": episode.encoding,
        "adapter_digest": (episode.entry.get("annotations") or {}).get("policy", {}).get("adapter_digest"),
        "calibration": episode.entry.get("calibration"), "frame_convention": None,
        "channel_metadata": {key: {"unit": None, "frame": None, "shape": [], "dtype": "float64_or_null",
            "declaration_basis": "per_channel_units_and_frames_not_recorded"} for key in sorted(set(channels) | set(action_channels))},
        "dimensions": {"measured_state": len(channels), "commanded_target": len(action_channels),
                       "proxy_target": len(channels), "expected_embodiment": None},
        "metadata_validity": {"units": "unknown", "frame_convention": "unknown", "calibration": "unassessed"},
        "encoding_digest": _digest(episode.encoding) if episode.encoding is not None else None,
        "resampling": {"policy": "none", "max_gap_s": quality.max_gap_s, "max_camera_skew_ms": quality.max_camera_skew_ms},
        "quality": {"complete": complete, "state_complete": state_complete, "image_complete": image_complete,
                    "action_complete": action_complete, "dropped": drops,
                    "drop_coverage": "recorded" if "dropped" in episode.entry else "unknown",
                    "missing_timing_is_invalid": True, "final_action_valid": False,
                    "capture_timing": "unavailable_row_time_is_not_capture_time"},
        "label": {"success": episode.verified, "basis": "recorded_label_not_independent_verification" if label else "unknown",
                  "source": label.get("source", "unknown"), "timestamp": label.get("timestamp"),
                  "sha256": _digest(label) if label else None},
        "node_status": episode.entry.get("status"), "node_success": episode.entry.get("success"),
        "command_events": _neutral_commands(episode), "positive_control_training_eligible": False,
        "action_mode": "commanded_target" if episode.commanded else "next_state_proxy",
        "normalization": "none_raw_recorded_channels",
        "transformations": {"values": "nonfinite_or_missing_to_null_with_invalid_masks",
                            "policy_encoding": "retained_provenance_only_not_applied",
                            "media": "logical_references_only_no_copy"},
        "target_conformance": {"lerobot_v3": "unassessed", "rlds": "unassessed"}}


def _neutral_state(row: Mapping[str, Any]) -> dict[str, Any]:
    state = dict(row.get("joint_positions") or {})
    state.update(row.get("ee_pose") or {})
    state[GRIPPER_POSITION] = row.get("gripper_state")
    return state


def _command_times(episode: RecordedEpisode, at: float | None, commands: Mapping[str, Any]) -> dict[str, float | None]:
    latest: dict[str, tuple[float, Any]] = {}
    devices: dict[str, set[str]] = {}
    for event in (episode.command_events or {}).get("commands", ()):
        timestamp = _finite(event.get("t"))
        if timestamp is None or at is None or not 0 <= timestamp <= at:
            continue
        for key, value in (event.get("commands") or {}).items():
            devices.setdefault(key, set()).add(str(event.get("device", "")))
            if key not in latest or latest[key][0] <= timestamp:
                latest[key] = (timestamp, _finite(value))
    return {key: latest[key][0] if key in latest and latest[key][1] == value and len(devices[key]) == 1
            and "" not in devices[key] else None for key, value in commands.items()}


def _neutral_commands(episode: RecordedEpisode) -> dict[str, Any]:
    events = episode.command_events or {}
    return {"commands": [{"t": _finite(event.get("t")),
        "device_alias": "device-" + hashlib.sha256(str(event.get("device", "")).encode()).hexdigest()[:16],
        "commands": {key: _finite(value) for key, value in (event.get("commands") or {}).items()}}
        for event in events.get("commands", ())],
        "events": [{"t": _finite(event.get("t")), "kind": event.get("kind"), "payload_sha256": _digest(event)}
                   for event in events.get("events", ())]}


def _finite(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def sample_of(row: Mapping[str, Any]) -> dict[str, float]:
    """A row's observed channel values: joints, the flange pose and the gripper."""
    sample = {str(k): float(v) for k, v in (row.get("joint_positions") or {}).items()}
    sample.update({str(k): float(v) for k, v in (row.get("ee_pose") or {}).items()})
    if row.get("gripper_state") is not None:
        sample[GRIPPER_POSITION] = float(row["gripper_state"])
    return sample


def resample(
    episode: RecordedEpisode, channels: Sequence[str], cameras: Sequence[str], fps: float
) -> list[Frame]:
    """*episode* on a *fps* grid from its first row; ticks before every channel and
    camera has a value are dropped, later gaps hold the previous value."""
    rows = sorted(episode.rows, key=lambda row: float(row["t"]))
    if not rows:
        return []
    sample: dict[str, float] = {}
    action: dict[str, float] = {}
    images: dict[str, str] = {}
    ticks: list[tuple[dict[str, float], dict[str, float], dict[str, str]]] = []
    index, tick = 0, 0
    start, end = float(rows[0]["t"]), float(rows[-1]["t"])
    while start + tick / fps <= end + _GRID_EPS:
        at = start + tick / fps
        tick += 1
        while index < len(rows) and float(rows[index]["t"]) <= at + _GRID_EPS:
            row = rows[index]
            sample.update(sample_of(row))
            action.update({str(k): float(v) for k, v in (row.get("action") or {}).items()})
            images.update(row.get("camera_frames") or {})
            index += 1
        if any(c not in sample for c in channels) or any(c not in images for c in cameras):
            continue
        ticks.append((dict(sample), dict(action), {c: images[c] for c in cameras}))
    frames: list[Frame] = []
    for at, (observed, commanded, shot) in enumerate(ticks):
        if episode.commanded:
            target = {**observed, **commanded}
        else:
            target = ticks[min(at + 1, len(ticks) - 1)][0]
        frames.append(Frame(observed, target, shot))
    return frames


def camera_names(episodes: Sequence[RecordedEpisode]) -> tuple[str, ...]:
    return tuple(sorted({name for episode in episodes for name in episode.cameras}))


def camera_keys(episodes: Sequence[RecordedEpisode], *, model: bool) -> dict[str, str]:
    """Recorded camera device id -> dataset image key.

    A ``model`` dataset keeps the cameras the policy observed, under the names
    it observed them by; otherwise (or with no policy recorded) every camera
    keeps its device id.
    """
    if model:
        keys = {device: name for e in episodes for name, device in e.policy_cameras.items()}
        if keys:
            return dict(sorted(keys.items()))
    return {name: name for name in camera_names(episodes)}


# ── Training spaces ──────────────────────────────────────────────────────────


@runtime_checkable
class TrainingSpace(Protocol):
    """How a frame becomes the dataset's state and action vectors."""

    @property
    def channels(self) -> tuple[str, ...]:
        """The channels every frame must hold."""
        ...

    @property
    def state_names(self) -> tuple[str, ...]: ...

    @property
    def action_names(self) -> tuple[str, ...]: ...

    @property
    def fps(self) -> float | None:
        """The rate the space was declared at (``None``: any)."""
        ...

    @property
    def image_specs(self) -> Mapping[str, ImageSpec]:
        """Model camera name to its inference-time fitting declaration."""
        ...

    def state(self, frame: Frame) -> tuple[float, ...]: ...

    def action(self, frame: Frame) -> tuple[float, ...]: ...


@dataclass(frozen=True)
class ChannelSpace:
    """Raw channel values (mm, deg): the same channels for state and action."""

    channels: tuple[str, ...]

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(channel.removeprefix("ee.") for channel in self.channels)

    @property
    def action_names(self) -> tuple[str, ...]:
        return self.state_names

    @property
    def fps(self) -> float | None:
        return None

    @property
    def image_specs(self) -> Mapping[str, ImageSpec]:
        return {}

    def state(self, frame: Frame) -> tuple[float, ...]:
        return tuple(frame.sample[c] for c in self.channels)

    def action(self, frame: Frame) -> tuple[float, ...]:
        return tuple(frame.target[c] for c in self.channels)


@dataclass(frozen=True)
class ModelSpace:
    """The recorded policy binding's native space, encoded by its own adapter."""

    encoder: EpisodeEncoder

    @property
    def channels(self) -> tuple[str, ...]:
        return self.encoder.channels

    @property
    def state_names(self) -> tuple[str, ...]:
        return self.encoder.state_names

    @property
    def action_names(self) -> tuple[str, ...]:
        return self.encoder.action_names

    @property
    def fps(self) -> float | None:
        return self.encoder.spaces.action.fps

    @property
    def image_specs(self) -> Mapping[str, ImageSpec]:
        return self.encoder.spaces.observation.images

    def state(self, frame: Frame) -> tuple[float, ...]:
        return self.encoder.encode_state(frame.sample)

    def action(self, frame: Frame) -> tuple[float, ...]:
        return self.encoder.encode_action(frame.target, frame.sample)


def training_space(
    kind: str,
    episodes: Sequence[RecordedEpisode],
    *,
    encoding: Mapping[str, Any] | None = None,
) -> TrainingSpace:
    """The space *kind* names for *episodes*; raises ``ValueError`` when they cannot share it.

    ``model`` takes *encoding* when given (a hand-written record for
    demonstrations, or to re-encode every episode under one binding), else each
    episode's recorded binding -- which must then be one and the same.
    """
    if kind == SPACE_EE:
        return ChannelSpace((*POSE_CHANNELS, GRIPPER_POSITION))
    if kind == SPACE_JOINT:
        joints = sorted({c for e in episodes for r in e.rows for c in r.get("joint_positions", {})})
        if not joints:
            raise ValueError("no episode recorded joint positions")
        return ChannelSpace((*joints, GRIPPER_POSITION))
    if kind != SPACE_MODEL:
        raise ValueError(f"the training space must be one of {', '.join(SPACES)}, not {kind!r}")
    if encoding is None:
        missing = [e.episode_id for e in episodes if e.encoding is None]
        if missing:
            raise ValueError(
                f"episodes {missing} ran no policy, so they pin no encoding; pass one explicitly"
            )
        distinct = {json.dumps(e.encoding, sort_keys=True) for e in episodes}
        if len(distinct) > 1:
            raise ValueError(
                "the episodes ran under different policy bindings; convert them separately or "
                "pass one encoding for all"
            )
        encoding = episodes[0].encoding if episodes else None
    if encoding is None:
        raise ValueError("no episode to take the encoding from")
    return ModelSpace(EpisodeEncoder.from_record(encoding))


__all__ = [
    "SPACES",
    "SPACE_EE",
    "SPACE_JOINT",
    "SPACE_MODEL",
    "ChannelSpace",
    "EpisodeFilter",
    "EpisodeQuality",
    "neutral_episode",
    "Frame",
    "ModelSpace",
    "RecordedEpisode",
    "TrainingSpace",
    "camera_keys",
    "camera_names",
    "read_episodes",
    "resample",
    "sample_of",
    "training_space",
]
