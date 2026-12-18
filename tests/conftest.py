# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared fixtures, factories, and stubs for LeapFlow scenario tests."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator, List, Optional

import pytest
import pytest_asyncio

from leapflow.config import Settings
from leapflow.layout import build_layout
from leapflow.domain.events import SystemEvent
from leapflow.domain.trajectory import (
    Episode,
    SemanticAction,
)
from leapflow.llm.base import LLMChatResponse, LLMProvider
from leapflow.memory import (
    EpisodicMemoryProvider, SemanticMemoryProvider, WorkingMemoryProvider,
)
from leapflow.skills.registry import Skill, SkillMetadata, SkillRegistry
from leapflow.storage.trajectory_store import TrajectoryStore


# ════════════════════════════════════════════════════════════════
# Ambient proxy neutrality
# ════════════════════════════════════════════════════════════════


def _pin_loopback_out_of_proxies() -> None:
    """Keep loopback traffic out of any ambient proxy.

    On developer machines running a local proxy app, macOS System Configuration
    proxies are honoured by httpx even for ``127.0.0.1``: the unrelated proxy
    answers the cassette proxy's socket itself (502 Bad Gateway), and replay
    misses then look like product failures. CI has no system proxy; pinning
    loopback here keeps local runs equivalent without touching remote egress.
    """
    # urllib stops consulting macOS system proxies once any proxy env exists,
    # including NO_PROXY alone. Preserve the current remote route first.
    for scheme, proxy in urllib.request.getproxies().items():
        if scheme in {"http", "https", "all"} and not any(
            key in os.environ for key in (scheme.upper() + "_PROXY", scheme + "_proxy")
        ):
            os.environ[scheme.upper() + "_PROXY"] = proxy
    for key in ("NO_PROXY", "no_proxy"):
        entries = [part.strip() for part in os.environ.get(key, "").split(",") if part.strip()]
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in entries:
                entries.append(host)
        os.environ[key] = ",".join(entries)


_pin_loopback_out_of_proxies()


# ════════════════════════════════════════════════════════════════
# Ambient fleet neutrality
# ════════════════════════════════════════════════════════════════


@pytest.fixture(autouse=True)
def _isolate_configured_fleet(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's configured board never changes what the suite sees.

    ``LEAPFLOW_FLEET_NODES`` is read whenever a registry carries no typed
    ``fleet_nodes`` setting -- which is every test that builds
    ``HardwareSettings(enabled=True)``. On a machine with a node configured the
    same code then discovers the real board's devices, so a device count or a
    tool index measured here depends on the shell the suite was started from,
    and a unit test quietly talks to hardware. Tests that want nodes set the
    variable themselves.
    """
    monkeypatch.delenv("LEAPFLOW_FLEET_NODES", raising=False)


# ════════════════════════════════════════════════════════════════
# Headless prompt_toolkit output
# ════════════════════════════════════════════════════════════════


@pytest.fixture(autouse=(sys.platform == "win32"))
def _headless_prompt_toolkit_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Windows, tests never attach to a real console; render through a DummyOutput.

    prompt_toolkit's win32 default output probes the console screen buffer at
    construction and raises NoConsoleScreenBufferError anywhere a real conhost
    is absent (git-bash, CI, pytest capture). POSIX Vt100 output has no such
    probe, so the fixture only arms on Windows. The import below is the exact
    symbol Application resolves lazily, so replacing it covers every app the
    tests build.
    """
    from prompt_toolkit.output import DummyOutput
    from prompt_toolkit.output import defaults as _output_defaults

    monkeypatch.setattr(
        _output_defaults, "create_output", lambda *args, **kwargs: DummyOutput()
    )


# ════════════════════════════════════════════════════════════════
# Layer markers — applied by path so existing files need no edit
# ════════════════════════════════════════════════════════════════

_TESTS_ROOT = Path(__file__).resolve().parent
_EXPLICIT_LAYERS = frozenset({"unit", "component", "integration", "e2e", "live"})


def pytest_collection_modifyitems(
    config: pytest.Config, items: List[pytest.Item]
) -> None:
    """Assign a layer marker to every test based on its location.

    Labelling by path keeps the 1400-case mock suite untouched while still making
    the layers selectable: ``tests/journeys/`` is the real end-to-end layer,
    ``tests/regression/`` is the always-on incident ledger, ``tests/live/`` is the
    real LLM provider layer, and everything else defaults to ``unit`` unless the
    file opts into ``component`` itself.
    """
    for item in items:
        try:
            relative = Path(str(item.fspath)).resolve().relative_to(_TESTS_ROOT)
        except ValueError:
            continue
        top = relative.parts[0] if relative.parts else ""
        if top == "journeys":
            item.add_marker(pytest.mark.e2e)
            item.add_marker(pytest.mark.slow)
            continue
        if top == "live":
            item.add_marker(pytest.mark.live)
            item.add_marker(pytest.mark.e2e)
            item.add_marker(pytest.mark.slow)
            continue
        if top == "regression":
            item.add_marker(pytest.mark.invariant)
            continue
        if not _EXPLICIT_LAYERS.intersection(marker.name for marker in item.iter_markers()):
            item.add_marker(pytest.mark.unit)


# ═══════════════════════════════════════════════════════════════════
# Stub LLM — scripted responses for deterministic integration tests
# ═══════════════════════════════════════════════════════════════════


class StubLLM(LLMProvider):
    """Deterministic LLM stub that cycles through scripted responses."""

    FINAL_ANSWER = (
        '{"thought":"done","action":{"type":"answer","name":"final",'
        '"payload":{"text":"ok"}}}'
    )

    def __init__(self, replies: Optional[List[str]] = None) -> None:
        self._replies = list(replies or [])
        self._call_count = 0

    async def achat(
        self,
        messages: List[dict[str, Any]],
        *,
        stream: bool = True,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> LLMChatResponse:
        if self._call_count < len(self._replies):
            text = self._replies[self._call_count]
        else:
            text = self.FINAL_ANSWER
        self._call_count += 1
        return LLMChatResponse(content=text)

    async def achat_stream(
        self,
        messages: List[dict[str, Any]],
        *,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        if False:
            yield ""  # pragma: no cover

    @property
    def call_count(self) -> int:
        return self._call_count


# ═══════════════════════════════════════════════════════════════════
# Reusable pytest fixtures
# ═══════════════════════════════════════════════════════════════════


@pytest_asyncio.fixture
async def close_skill_runtimes(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Test-owned runtimes dispose their reusable processes before the loop closes."""
    from leapflow.hardware.skills.runtime import SkillRuntime

    instances = []
    original = SkillRuntime.__init__

    def initialize(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(SkillRuntime, "__init__", initialize)
    yield
    for runtime in reversed(instances):
        await runtime.close()


@pytest.fixture
def short_runtime_dir():
    """Real profile IPC needs a path shorter than the POSIX socket limit."""
    with tempfile.TemporaryDirectory(prefix="lfr-", dir=None if sys.platform == "win32" else "/tmp") as root:
        yield Path(root)


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    """Ephemeral DuckDB path for storage tests."""
    return tmp_path / "test.duckdb"


@pytest.fixture
def trajectory_store(tmp_db: Path) -> TrajectoryStore:
    s = TrajectoryStore(tmp_db)
    yield s
    s.close()


@pytest.fixture
def long_term_memory(tmp_db: Path) -> SemanticMemoryProvider:
    lt = SemanticMemoryProvider(source=tmp_db)
    lt._ensure_connection()
    yield lt
    lt.close()


@pytest.fixture
def working_memory() -> WorkingMemoryProvider:
    return WorkingMemoryProvider(max_tokens=2048)


@pytest.fixture
def immediate_memory() -> EpisodicMemoryProvider:
    return EpisodicMemoryProvider(ttl=300.0)


@pytest.fixture
def skill_registry() -> SkillRegistry:
    return SkillRegistry()


@pytest.fixture
def stub_llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
def skill_library(tmp_path: Path):
    from leapflow.storage.skill_library import SkillLibraryStore
    s = SkillLibraryStore(tmp_path / "skills.duckdb")
    yield s
    s.close()


@pytest.fixture
def imitation_pipeline(trajectory_store: TrajectoryStore):
    from leapflow.analysis.pipeline import ImitationPipeline
    return ImitationPipeline(store=trajectory_store)


# ═══════════════════════════════════════════════════════════════════
# Factory helpers
# ═══════════════════════════════════════════════════════════════════


def make_event(
    event_type: str,
    payload: Optional[dict] = None,
    ts: Optional[float] = None,
    source: str = "",
) -> SystemEvent:
    """Create a SystemEvent with sensible defaults."""
    return SystemEvent(
        event_type=event_type,
        source=source,
        payload=payload or {},
        timestamp=ts or time.time(),
    )


def make_action(
    name: str,
    *,
    params: Optional[dict] = None,
    description: str = "",
    raw_range: tuple[int, int] = (0, 1),
) -> SemanticAction:
    """Create a SemanticAction for synthesis/denoise tests."""
    return SemanticAction(
        action_name=name,
        description=description or name,
        parameters=params or {},
        raw_action_range=raw_range,
    )


def make_skill(
    name: str = "test_skill",
    *,
    description: str = "A test skill",
    version: int = 1,
    confidence: float = 0.7,
    triggers: Optional[List[str]] = None,
    run_fn: Optional[Any] = None,
) -> Skill:
    """Create a Skill with a default async run function."""
    async def _default_run(**kw: Any) -> str:
        return "ok"

    return Skill(
        name=name,
        description=description,
        run=run_fn or _default_run,
        triggers=triggers or [],
        metadata=SkillMetadata(
            version=version,
            confidence=confidence,
            source="test",
        ),
    )


def make_episode(
    traj_id: str = "traj_1",
    ep_id: str = "ep_1",
    *,
    app_seq: Optional[List[str]] = None,
    actions: Optional[List[SemanticAction]] = None,
) -> Episode:
    """Create an Episode for learning/feedback tests."""
    return Episode(
        trajectory_id=traj_id,
        episode_id=ep_id,
        start_idx=0,
        end_idx=3,
        app_sequence=app_seq or ["com.apple.finder"],
        semantic_actions=actions or [
            make_action("list", description="List dir", raw_range=(0, 1)),
            make_action("classify", description="Classify files", raw_range=(1, 2)),
            make_action("move", description="Move files", raw_range=(2, 3)),
        ],
    )


def make_candidate(
    title: str = "Organize downloads",
    *,
    steps: Optional[List[str]] = None,
    triggers: Optional[List[str]] = None,
    confidence: float = 0.7,
    traj_id: str = "traj_1",
    ep_id: str = "ep_1",
) -> Any:
    """Create a DistillationCandidate."""
    from leapflow.learning.distiller import DistillationCandidate
    return DistillationCandidate(
        title=title,
        trigger_phrases=triggers or ["organize files", "sort downloads"],
        steps=steps or ["List directory", "Classify by type", "Move files"],
        parameters=[{"name": "path", "description": "target dir"}],
        pre_conditions=["com.apple.finder available"],
        source_trajectory_id=traj_id,
        source_episode_id=ep_id,
        confidence=confidence,
    )


def make_settings(tmp_dir: str) -> Settings:
    """Create a Settings instance suitable for integration tests."""
    layout = build_layout(Path(tmp_dir))
    profile_layout = layout.ensure(profile_id="default")
    return Settings(
        llm_api_key="sk-test",
        llm_base_url="https://example.invalid/v1",
        llm_model="test-model",
        llm_max_retries=1,
        mock_host=True,
        duckdb_path=Path(tmp_dir) / "mem.duckdb",
        log_level="WARNING",
        data_dir=Path(tmp_dir),
        profile="default",
        layout=layout,
        profile_layout=profile_layout,
        profile_manifest=profile_layout.load_manifest(),
        runtime_dir=profile_layout.runtime_dir,
        prediction_enabled=False,
    )
