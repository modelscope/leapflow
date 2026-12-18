# Copyright (c) Alibaba, Inc. and its affiliates.
"""Owned raw planes from an existing shared FrameHub, without another SDK pump."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable

from leapflow.domain.media_stream import MediaFormat, MediaPacket
from leapflow.hardware.transport import TransportError
from leapflow.hardware.vision.frames import Frameset, ImagePlane
from leapflow.hardware.vision.hub import FrameHub


class FrameHubSource:
    """A local task consumer; closing it never closes another consumer's camera.

    ``plane`` is supplied by the device owner and executes on the shared bounded
    view pool. The frameset retains borrowed SDK buffers until an explicit copy
    has completed. Source timestamps are not compared to host monotonic time.
    """

    def __init__(self, hub: FrameHub, plane: Callable[[Frameset], ImagePlane], *,
                 plane_name: str, timeout_s: float, source_epoch: str, max_bytes: int,
                 clock_domain: str = "", clock_uncertainty_s: float | None = None) -> None:
        if not hub.running or not plane_name or not source_epoch or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("An opened shared hub, declared plane, epoch and timeout are required")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("A positive capture byte budget is required")
        self.max_bytes = max_bytes
        self.hub, self.plane, self.plane_name = hub, plane, plane_name
        self.timeout_s, self.source_epoch = timeout_s, source_epoch
        self.clock_domain, self.clock_uncertainty_s = clock_domain, clock_uncertainty_s
        self._sequence = 0
        self._source_number: int | None = None
        self._epoch = 0
        self._closed = False

    def _copy(self, frameset: Frameset) -> MediaPacket:
        plane = self.plane(frameset)
        if not isinstance(plane, ImagePlane) or plane.name != self.plane_name:
            raise TransportError("The declared source plane is unavailable", failure_code="media_source_invalid")
        data = memoryview(plane.data).cast("B")
        expected = plane.step * plane.height
        if expected > self.max_bytes or len(data) < expected:
            raise TransportError("Source buffer is shorter than its declared image", failure_code="media_source_invalid")
        # Preserve stride in the codec description; no scaling, alignment or JPEG
        # work is imposed on continuous capture. Encoders consume sampled planes.
        format = MediaFormat("video", f"raw:{plane.encoding}:stride={plane.step}:bigendian={int(plane.is_bigendian)}",
                             plane.width, plane.height)
        known = plane.frame_number > 0
        identity = f"{self.source_epoch}:{plane.frame_number}" if known else f"arrival:{self.source_epoch}:{frameset.sequence}"
        # SDK domain labels do not establish a shared epoch across cameras or
        # acquisitions. Preserve the native label within this source's lifetime.
        domain = f"{self.source_epoch}:{plane.clock_domain}" if plane.clock_domain else self.clock_domain
        timestamp = plane.timestamp_ms if domain and math.isfinite(plane.timestamp_ms) else None
        return MediaPacket(bytes(data[:expected]), frameset.sequence, identity, format,
            frameset.monotonic_at, frameset.observed_at, source_pts=timestamp,
            source_timebase=.001 if timestamp is not None else None,
            clock_domain=domain, clock_uncertainty_s=self.clock_uncertainty_s if domain == self.clock_domain else None,
            identity_verified=known)

    async def read(self) -> MediaPacket:
        if self._closed:
            raise TransportError("Frame consumer closed", failure_code="media_source_closed")
        frameset = await self.hub.latest(min_sequence=self._sequence + 1, timeout_s=self.timeout_s)
        packet = await self.hub.view(frameset, ("raw-stream", self.plane_name, self.source_epoch), self._copy)
        if self._closed:
            raise TransportError("Frame consumer closed", failure_code="media_source_closed")
        self._sequence = frameset.sequence
        if packet.identity_verified:
            number = int(packet.source_identity.rsplit(":", 1)[1])
            restarted = self._source_number is not None and number < self._source_number
            if restarted:
                self._epoch += 1
            self._source_number = number
            packet = replace(packet, source_identity=f"{packet.source_identity}:{self._epoch}",
                             discontinuity="source_restart" if restarted else "")
        return packet

    async def aclose(self) -> None:
        self._closed = True
