# Copyright (c) Alibaba, Inc. and its affiliates.
"""Eye-in-hand lateral centring: where the object sits between the jaws, before they close.

The grasp the planner proposes descends on the footprint centre the main camera's
depth fit reports. For a dark top face that centre sits several millimetres off
the physical one -- the returns cluster on the light print -- and every pick then
pushes the object by that bias along the jaws, cycle after cycle, because the
next cycle anchors on the next biased measurement. From the wrist camera the
object's own silhouette against the jaws is the direct reading: the jaws close
symmetrically about their midpoint, so the object's lateral offset from that
midpoint is what closing would push, and shifting the TCP by the same amount
along the jaws first makes the close a no-op.

Pure: a frame, the camera mount and the TCP go in; a :class:`Centering` comes
out. Colour only -- a dark object and black jaws return no depth -- and read
from the image itself: the mount only says where to look. The jaw bodies are
found as black runs outward of where the mount projects the faces, followed up
to their tips; the object's edges are found in the rows just beyond the tips,
against the table on either side. Every reading names what it saw (``status``)
and a reading it could not ground corrects nothing. Two scales are at
play: the jaws' (their faces' separation over the gripper's opening) and the
object's, which is the jaws' scaled by how much farther the depth says the
object is -- from a hover the object is half the size it is beside the tips.
The range that scales it is read off the table beside the object's edges (a dark
top returns little depth, and the table it stands on is at its base's range),
else off the object itself, else from the height the caller says its base sits
at; a range no farther than the tips is none of these and is not used.
``scale_px_per_mm`` replaces the object's scale outright, so a caller that
shifts and looks again can put in the response it measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from leapflow.hardware.rgbd import RgbdFrame
from leapflow.hardware.skills.geometry import Pose, Transform, Vec3

STATUS_MEASURED = "measured"
STATUS_CENTERED = "centered"
STATUS_CLAMPED = "clamped"
STATUS_JAWS_NOT_FOUND = "jaws_not_found"
STATUS_NO_SILHOUETTE = "no_silhouette"
STATUS_UNSTABLE_EDGES = "unstable_edges"
STATUS_WIDTH_MISMATCH = "width_mismatch"
STATUS_OFF_CAMERA = "off_camera"

DEFAULT_DEADBAND_MM = 1.5
DEFAULT_MAX_MM = 12.0
# How far the flange sits above the TCP: the jaw bodies span that height.
_FINGER_MM = 126.5
# Jaw pixels: near black, no tint. Table pixels: grey, light or mid.
_JAW_MAX_CHANNEL = 50.0
_JAW_MAX_CHROMA = 15.0
_TABLE_MEAN = (60.0, 200.0)
_TABLE_MAX_CHROMA = 25.0
# A jaw body is a black run at least this long; shorter black runs are print.
_JAW_RUN_PX = 12
# The projected faces anchor the search this far around themselves; then a face is
# followed where its drift predicts it, this far around, and further afield by
# this much per row it was missed in, up to the cap: a face's inner end flickers
# by several pixels from one row to the next. A jaw missing for more rows than
# the gap has reached its tip -- both tips are at one height, so what continues
# above is the object, not a jaw.
_FACE_WINDOW_PX = 60
_FACE_TRACK_PX = 6
_FACE_REACQUIRE_PX = 2
_FACE_REACQUIRE_MAX_PX = 14
# A face drifts at most this many pixels per row near the tips; the row after a
# sighting is searched around where its drift predicts. Once a face is missed the
# search stays on where it was last seen and only widens -- a bridge of shadow
# across a run reads as a face racing inward, and chasing that prediction would
# carry the search off the real face faster than the window grows.
_FACE_MAX_SLOPE_PX = 1.0
# ... and once a face is missed it is also looked for this near where it was at
# the TCP's row: perspective converges the faces a few pixels towards the tips.
_FACE_ANCHOR_PX = 25
_JAW_GAP_ROWS = 8
# The walk starts this far above the TCP's projected row; the faces are then
# fitted over this many rows above the tips, which averages the flicker out.
_START_ROWS_ABOVE_TCP = 3
_FACE_FIT_ROWS = 40
_MAX_TIP_WALK_PX = 250
# The object is read in the rows just beyond the tips, where the jaws are not.
_BAND_NEAR_PX = 4
_BAND_FAR_PX = 18
# The table beyond the object is a run at least this long; the object's own
# light print breaks into shorter ones.
_TABLE_RUN_PX = 12
_TABLE_SEARCH_PX = 120
_EDGE_ROWS_MIN = 0.6
_EDGE_MAD_MAX_PX = 3.0
_WIDTH_RANGE = (0.5, 1.6)
_SCALE_RANGE = (1.5, 10.0)
# The object's depth is read off the band's pixels; this many readings at least,
# beside its edges or on it. The object stands beyond the tips, so a range this
# close to the tips' is not the object's.
_DEPTH_PIXELS_MIN = 60
_DEPTH_BESIDE_PX = 8
_OBJECT_BEYOND_TIPS = 1.05
_EDGE_INSIDE_PX = 3
# A response the caller measured (pixels per millimetre of its shift) is taken for
# the object's scale only when it agrees with the depth's this closely: over a
# shift of a few millimetres the image's jitter is a large part of the answer
# (2.76 px/mm against 2.10 on the Piper cell, 2026-12-01).
_RESPONSE_AGREEMENT = 0.3
# The jaws keep at least this much clearance to the object after the shift.
_SHIFT_CLEARANCE_MM = 1.5
# A point closer than this to the camera is not looked at.
_MIN_RANGE_MM = 20.0


@dataclass(frozen=True)
class Centering:
    """One centring reading: the shift to apply along the jaws and what it rested on.

    ``offset_mm`` is what to add to the TCP along the jaw axis (towards the jaw
    the mount projects on the right): 0 within ``deadband_mm``, clamped to the
    jaws' clearance, and 0 whenever ``status`` is not a reading (``detail`` says
    why). ``tcp_offset_mm`` is where the mount projects the TCP against the jaws'
    midpoint, for the record. ``offset_px`` is the reading before any scale:
    the object's image midpoint against the jaws', for a caller that measures
    the response to its shift and derives the scale from it.
    """

    offset_mm: float
    raw_mm: float
    offset_px: float
    width_mm: float | None
    scale_px_per_mm: float | None
    depth_mm: float | None
    tcp_offset_mm: float | None
    lean_deg: float | None
    tips_row: int | None
    rows: int
    status: str
    detail: str

    @property
    def measured(self) -> bool:
        return self.status in (STATUS_MEASURED, STATUS_CENTERED, STATUS_CLAMPED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "offset_mm": round(self.offset_mm, 2), "raw_mm": round(self.raw_mm, 2),
            "offset_px": round(self.offset_px, 1),
            "width_mm": None if self.width_mm is None else round(self.width_mm, 1),
            "scale_px_per_mm": None if self.scale_px_per_mm is None else round(self.scale_px_per_mm, 3),
            "depth_mm": None if self.depth_mm is None else round(self.depth_mm, 0),
            "tcp_offset_mm": None if self.tcp_offset_mm is None else round(self.tcp_offset_mm, 2),
            "lean_deg": None if self.lean_deg is None else round(self.lean_deg, 1),
            "tips_row": self.tips_row, "rows": self.rows, "detail": self.detail,
        }


def _failure(status: str, detail: str, *, tips_row: int | None = None, rows: int = 0) -> Centering:
    return Centering(0.0, 0.0, 0.0, None, None, None, None, None, tips_row, rows, status, detail)


def centering_limits(spec: Mapping[str, float]) -> tuple[float, float]:
    """The deadband and the most a centring may shift, from the workcell's
    ``gripper_spec`` (``center_deadband_mm``, ``center_max_mm``) or the defaults."""
    deadband = float(spec.get("center_deadband_mm", DEFAULT_DEADBAND_MM))
    most = float(spec.get("center_max_mm", DEFAULT_MAX_MM))
    if not 0 < deadband < most:
        raise ValueError(f"centring needs 0 < deadband < max, got {deadband:g} and {most:g}")
    return deadband, most


def shift_limit(open_mm: float, width_mm: float | None, max_mm: float) -> float:
    """How far the TCP may shift along the jaws and keep both jaws clear of the
    object; 0 when there is no room, so nothing may move."""
    if width_mm is None:
        return 0.0
    return min(max_mm, open_mm / 2.0 - width_mm / 2.0 - _SHIFT_CLEARANCE_MM)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end columns (inclusive) of the ``True`` runs in one row."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def measure_centering(
    frame: RgbdFrame,
    camera_to_base: Transform | None,
    tcp: Pose,
    *,
    open_mm: float,
    expected_width_mm: float | None = None,
    deadband_mm: float = DEFAULT_DEADBAND_MM,
    max_mm: float = DEFAULT_MAX_MM,
    scale_px_per_mm: float | None = None,
    object_z_mm: float | None = None,
    object_height_mm: float | None = None,
) -> Centering:
    """The object's lateral offset from the jaws' midpoint, seen from *camera_to_base* at *tcp*.

    The jaws' inner faces stand ``open_mm / 2`` either side of the TCP; the
    mount's projection of them is only the anchor for finding the real black
    bodies, which are followed to their tips. The rows just beyond the tips show
    the object's silhouette against the table; its midpoint against the jaws'
    is the offset, in pixels. The jaws' scale turns their own pixels into
    millimetres; the object's is the camera's focal length over the range of
    its top -- the depth read off the band (the table beside the object, less
    *object_height_mm*; or the object itself), else the mount's geometry from
    *object_z_mm*, the height its base sits at. *scale_px_per_mm*, a response the
    caller measured, replaces that only when the two agree.
    """
    if camera_to_base is None:
        raise ValueError("centring needs the camera's mount in the arm base frame")
    if not open_mm > 0:
        raise ValueError("centring needs the opening the jaws are at")
    height, width = frame.height, frame.width
    bgr = np.frombuffer(frame.color, dtype=np.uint8).reshape(height, width, 3).astype(np.int16)
    top = bgr.max(axis=2)
    chroma = top - bgr.min(axis=2)
    jaw = (top < _JAW_MAX_CHANNEL) & (chroma < _JAW_MAX_CHROMA)
    mean = bgr.mean(axis=2)
    table = (mean >= _TABLE_MEAN[0]) & (mean <= _TABLE_MEAN[1]) & (chroma < _TABLE_MAX_CHROMA)

    to_camera = camera_to_base.inverse()
    intrinsics = frame.intrinsics

    def project(point: Vec3) -> tuple[float, float] | None:
        """The pixel of a base-frame point; ``None`` when it lies behind the camera."""
        in_camera = to_camera.apply(point)
        if in_camera[2] <= _MIN_RANGE_MM:
            return None
        return intrinsics.project(in_camera)

    rotation = tcp.rotation
    up = (-rotation[0][2], -rotation[1][2], -rotation[2][2])  # from the TCP towards the flange
    jaw_axis = (rotation[0][0], rotation[1][0], rotation[2][0])  # the jaws lie along tool X

    def along(dz: float, dx: float) -> Vec3:
        return tuple(tcp.position[i] + dz * up[i] + dx * jaw_axis[i] for i in range(3))  # type: ignore[return-value]

    start = project(tcp.position)
    left_tip_of_mount = project(along(0.0, -open_mm / 2.0))
    right_tip_of_mount = project(along(0.0, open_mm / 2.0))
    if start is None or left_tip_of_mount is None or right_tip_of_mount is None:
        return _failure(STATUS_OFF_CAMERA, "the TCP and its jaw faces are not in front of the camera")
    u_tcp, v_tcp = start
    if not 0 <= u_tcp < width or not 0 <= v_tcp < height:
        return _failure(STATUS_OFF_CAMERA, f"the TCP projects at ({u_tcp:.0f}, {v_tcp:.0f}), off the image")
    u_left, u_right = left_tip_of_mount[0], right_tip_of_mount[0]
    if not (u_left < u_tcp < u_right):
        return _failure(STATUS_OFF_CAMERA, "the mount does not project the jaw faces on either side of the TCP")

    def face(v: int, prior: float, window: int, side: int) -> float | None:
        """The inner face of the jaw body at row *v*: the black run of decent length
        whose inner end is nearest *prior* within *window* (``side`` -1: left jaw,
        whose inner end is its right end; +1: the right jaw)."""
        low, high = int(prior - window), int(prior + window)
        best: float | None = None
        for a, b in _runs(jaw[v]):
            if b - a + 1 < _JAW_RUN_PX:
                continue
            inner = b + 1 if side < 0 else a - 1
            if low <= inner <= high and (best is None or abs(inner - prior) < abs(best - prior)):
                best = float(inner)
        return best

    sides = (("left", -1), ("right", +1))
    v0 = int(round(v_tcp)) - _START_ROWS_ABOVE_TCP
    if v0 < 0:
        return _failure(STATUS_OFF_CAMERA, "the TCP projects too near the top of the image")
    faces: dict[str, float] = {}
    for name, prior, side in (("left", u_left, -1), ("right", u_right, +1)):
        found = face(v0, prior, _FACE_WINDOW_PX, side)
        if found is None:
            return _failure(STATUS_JAWS_NOT_FOUND,
                            f"no black jaw body ends near the projected {name} face at the TCP's row")
        faces[name] = found
    trail: list[tuple[int, float, float]] = [(v0, faces["left"], faces["right"])]
    found_rows: dict[str, list[tuple[int, float]]] = {name: [(v0, faces[name])] for name, _ in sides}
    last_seen = {name: v0 for name, _ in sides}
    velocity = {name: 0.0 for name, _ in sides}
    gap = {name: 0 for name, _ in sides}
    anchor = dict(faces)  # the faces at the TCP's row: the bodies are straight, so near the tips they are not far
    ended = ""
    for v in range(v0 - 1, -1, -1):
        for name, side in sides:
            steps = gap[name] + 1
            window = min(_FACE_TRACK_PX + _FACE_REACQUIRE_PX * gap[name], _FACE_REACQUIRE_MAX_PX)
            found = face(v, faces[name] + velocity[name], window, side)
            if found is None and gap[name]:
                # Past a bridge of shadow the face is where the body is, not where
                # the bridge read it; the drift it seemed to show is forgotten.
                found = face(v, anchor[name], _FACE_ANCHOR_PX, side)
                velocity[name] = 0.0
            if found is None:
                gap[name] = steps
                if gap[name] > _JAW_GAP_ROWS and not ended:
                    ended = name
                continue
            velocity[name] = max(-_FACE_MAX_SLOPE_PX,
                                 min(_FACE_MAX_SLOPE_PX, 0.7 * velocity[name] + 0.3 * (found - faces[name]) / steps))
            faces[name] = found
            found_rows[name].append((v, found))
            last_seen[name] = v
            gap[name] = 0
        if ended:
            break
        trail.append((v, faces["left"], faces["right"]))
        if v0 - v > _MAX_TIP_WALK_PX:
            break
    if not ended:
        return _failure(STATUS_JAWS_NOT_FOUND, "the jaw bodies run off the top of the image; no tips in view")
    # The jaw that ended names the tips' row; the other's face there is what it
    # was last seen at, carried down the trail.
    tips_row = last_seen[ended]
    at_tip = next((left, right) for v, left, right in trail if v == tips_row)

    def fitted(name: str, fallback: float) -> float:
        """The face at the tips, from the rows it was seen in near them: the fit averages
        the flicker of a single row. Its slope is not kept: near the tips it is the
        taper, and above the tips the jaws are not."""
        seen = [(v, u) for v, u in found_rows[name] if tips_row <= v <= tips_row + _FACE_FIT_ROWS]
        if len(seen) < 8:
            return fallback
        rows_seen, columns = np.array(seen, dtype=float).T
        slope, intercept = np.polyfit(rows_seen, columns, 1)
        return float(slope * tips_row + intercept)

    left_face = fitted("left", at_tip[0])
    right_face = fitted("right", at_tip[1])
    if not left_face < right_face:
        return _failure(STATUS_JAWS_NOT_FOUND, "the jaw faces cross; the bodies were not followed", tips_row=tips_row)

    # The jaws' midpoint at their tips: the line the close is symmetric about.
    midpoint = (left_face + right_face) / 2.0

    # Two scales: the jaws', from their faces over the opening, and the object's,
    # which is the jaws' scaled by how much farther the object is.
    jaw_scale = (right_face - left_face) / open_mm
    if not _SCALE_RANGE[0] <= jaw_scale <= _SCALE_RANGE[1]:
        return _failure(STATUS_OFF_CAMERA, f"the jaw faces give {jaw_scale:.2f} px/mm, not a usable scale",
                        tips_row=tips_row)
    tcp_range = to_camera.apply(tcp.position)[2]
    depth_units = np.frombuffer(frame.depth, dtype=np.uint16).reshape(height, width)

    def exterior(v: int, face_u: float, side: int) -> tuple[int, int] | None:
        """The object's edge on one side and the table run it came from: the end of
        the object next to the long table run nearest the face from inside -- the
        object sits anywhere between the faces, so that run may begin well inside
        them. A run beyond a jaw (negative gap) is never taken: what the jaw hides
        is not an edge."""
        u = int(round(face_u))
        gap = (lambda run: run[1] - u) if side < 0 else (lambda run: u - run[0])
        near = [run for run in _runs(table[v])
                if run[1] - run[0] + 1 >= _TABLE_RUN_PX and 0 <= gap(run) <= _TABLE_SEARCH_PX]
        if not near:
            return None
        run = min(near, key=gap)
        return (run[1] + 1, run) if side < 0 else (run[0] - 1, run)

    band = range(tips_row - _BAND_FAR_PX, tips_row - _BAND_NEAR_PX + 1)
    if band.start < 0:
        return _failure(STATUS_OFF_CAMERA, f"the tips at row {tips_row} leave no room beyond them", tips_row=tips_row)
    offsets: list[float] = []
    spans: list[float] = []
    beside: list[np.ndarray] = []
    inside: list[np.ndarray] = []

    def depth_in(v: int, columns: slice) -> np.ndarray:
        units = depth_units[v, columns]
        return units[(units > 0) & ~jaw[v, columns]]

    for v in band:
        left = exterior(v, left_face, -1)
        right = exterior(v, right_face, +1)
        if left is None or right is None or not left[0] < right[0]:
            continue
        offsets.append((left[0] + right[0]) / 2.0 - midpoint)
        spans.append(float(right[0] - left[0]))
        inside.append(depth_in(v, slice(left[0] + _EDGE_INSIDE_PX, right[0] - _EDGE_INSIDE_PX + 1)))
        # The table the edges came from, a few pixels out: the object's base and
        # the table beside it are one height, and the table returns depth.
        beside.append(depth_in(v, slice(left[1][1] - _DEPTH_BESIDE_PX + 1, left[1][1] + 1)))
        beside.append(depth_in(v, slice(right[1][0], right[1][0] + _DEPTH_BESIDE_PX)))
    rows = len(offsets)
    if rows < max(2, int(math.ceil(_EDGE_ROWS_MIN * len(band)))):
        return _failure(STATUS_NO_SILHOUETTE,
                        f"the object's edges were found in {rows} of {len(band)} rows beyond the tips",
                        tips_row=tips_row, rows=rows)
    values = np.array(offsets)
    raw_px = float(np.median(values))
    if float(np.median(np.abs(values - raw_px))) > _EDGE_MAD_MAX_PX:
        return _failure(STATUS_UNSTABLE_EDGES, "the object's edges scatter across the rows beyond the tips",
                        tips_row=tips_row, rows=rows)
    beyond = tcp_range * _OBJECT_BEYOND_TIPS

    def depth_of(samples: list[np.ndarray]) -> float | None:
        """The median range of the band's valid readings, in millimetres, when there
        are enough of them and they lie beyond the tips."""
        readings = np.concatenate(samples) if samples else np.empty(0, dtype=depth_units.dtype)
        if readings.size < _DEPTH_PIXELS_MIN:
            return None
        value = float(np.median(readings)) * frame.depth_scale_m * 1000.0
        return value if value > beyond else None

    depth_mm = depth_of(beside)
    depth_from = "the table beside it"
    if depth_mm is None and (depth_mm := depth_of(inside)) is not None:
        depth_from = "the object itself"
    if depth_mm is None and object_z_mm is not None:
        # The mount's own geometry: the object's base under the TCP.
        value = to_camera.apply((tcp.x, tcp.y, object_z_mm))[2]
        if value > beyond:
            depth_mm, depth_from = value, "the object's height"
    # The silhouette is the object's top, a height nearer than the table its edges
    # were read beside or the base the mount's geometry places: the object's scale
    # is the camera's own focal length over that range. (Scaling the jaws' by how
    # much farther the TCP is was wrong by a fifth: the faces are fitted at the
    # tips, well past the TCP.)
    top_mm = depth_mm
    if top_mm is not None and object_height_mm is not None and depth_from != "the object itself":
        top_mm -= object_height_mm
    depth_scale = None if not top_mm or top_mm <= 0 else intrinsics.fx / top_mm
    scale_note = ""
    if scale_px_per_mm and (depth_scale is None
                            or abs(scale_px_per_mm - depth_scale) <= _RESPONSE_AGREEMENT * depth_scale):
        scale, scale_from = scale_px_per_mm, "the response to the shift"
    elif depth_scale is not None:
        scale, scale_from = depth_scale, f"the focal length over its top at {top_mm:.0f} mm"
        if scale_px_per_mm:
            scale_note = f"; the shift's response {scale_px_per_mm:.2f} px/mm disagreed, not used"
    else:
        scale, scale_from = jaw_scale, "the jaws' own scale"
    if not _SCALE_RANGE[0] <= scale <= _SCALE_RANGE[1]:
        return _failure(STATUS_OFF_CAMERA, f"the object's depth gives {scale:.2f} px/mm, not a usable scale",
                        tips_row=tips_row, rows=rows)
    # The object and the jaws sit at different ranges, so each is measured from
    # the principal point in its own scale; the push is the difference.
    raw_mm = (midpoint + raw_px - intrinsics.ppx) / scale - (midpoint - intrinsics.ppx) / jaw_scale
    width_mm = float(np.median(spans)) / scale
    tcp_offset_mm = (u_tcp - midpoint) / jaw_scale
    lean = None
    if rows >= 3:
        # The band's length along the tool in millimetres, from the mount's own scale.
        above = project(along(10.0, 0.0))
        rows_per_mm = 0.0 if above is None else abs(above[1] - v_tcp) / 10.0 * jaw_scale / scale
        drift_mm = float(np.polyfit(np.arange(rows), values, 1)[0]) * len(band) / scale
        if rows_per_mm > 0:
            lean = math.degrees(math.atan2(drift_mm, len(band) / rows_per_mm))
    ranged = (f"{depth_mm:.0f} mm from the camera, by {depth_from}; {scale:.2f} px/mm by {scale_from}"
              if depth_mm else f"depth unread; {scale:.2f} px/mm at the jaws' range") + scale_note
    if expected_width_mm and not _WIDTH_RANGE[0] * expected_width_mm <= width_mm <= _WIDTH_RANGE[1] * expected_width_mm:
        return _failure(STATUS_WIDTH_MISMATCH,
                        f"the silhouette spans {width_mm:.1f} mm across the jaws at {scale:.2f} px/mm "
                        f"({ranged}), not the measured {expected_width_mm:.1f} mm", tips_row=tips_row, rows=rows)
    limit = shift_limit(open_mm, width_mm, max_mm)
    seen = (f"the object is {raw_mm:+.1f} mm off the jaws' midpoint ({width_mm:.1f} mm across them, {rows} rows, "
            + ranged + ")")
    if abs(raw_mm) <= deadband_mm:
        return Centering(0.0, raw_mm, raw_px, width_mm, scale, depth_mm, tcp_offset_mm, lean, tips_row, rows,
                         STATUS_CENTERED, seen)
    if limit <= 0:
        return Centering(0.0, raw_mm, raw_px, width_mm, scale, depth_mm, tcp_offset_mm, lean, tips_row, rows,
                         STATUS_CLAMPED, seen + ": no room to shift")
    offset = math.copysign(min(abs(raw_mm), limit), raw_mm)
    status = STATUS_CLAMPED if abs(offset) < abs(raw_mm) else STATUS_MEASURED
    return Centering(offset, raw_mm, raw_px, width_mm, scale, depth_mm, tcp_offset_mm, lean, tips_row, rows, status,
                     seen + f"; shift {offset:+.1f} mm")


__all__ = [
    "DEFAULT_DEADBAND_MM",
    "DEFAULT_MAX_MM",
    "STATUS_CENTERED",
    "STATUS_CLAMPED",
    "STATUS_JAWS_NOT_FOUND",
    "STATUS_MEASURED",
    "STATUS_NO_SILHOUETTE",
    "STATUS_OFF_CAMERA",
    "STATUS_UNSTABLE_EDGES",
    "STATUS_WIDTH_MISMATCH",
    "Centering",
    "centering_limits",
    "measure_centering",
    "shift_limit",
]
