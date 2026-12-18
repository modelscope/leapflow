# Copyright (c) Alibaba, Inc. and its affiliates.
"""Explicit source-bundle build keeps both deployment endpoints reproducible."""
from __future__ import annotations

import hashlib
import io
import json
import runpy
import subprocess
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def bundle_builder():
    path = Path(__file__).resolve().parents[1] / "tools/prepare_realtime_source.py"
    return runpy.run_path(str(path))


@pytest.fixture
def source_tree(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "fixture"\n')
    (tmp_path / "src/leapflow").mkdir(parents=True)
    (tmp_path / "src/leapflow/managed.py").write_text("value = 1\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "pyproject.toml", "src"], check=True)
    (tmp_path / "src/leapflow/untracked.py").write_text("value = 2\n")
    (tmp_path / "temp/devices").mkdir(parents=True)
    (tmp_path / "temp/devices/device_info.md").write_text("private fixture inventory")
    return tmp_path


def test_source_bundle_includes_untracked_application_not_device_inventory(bundle_builder, source_tree):
    payloads, records = bundle_builder["sources"](source_tree, 10000)
    assert set(payloads) == {"pyproject.toml", "src/leapflow/managed.py", "src/leapflow/untracked.py"}
    manifest = {"schema_version": 1, "files": records}
    first = bundle_builder["pack"](payloads, records, manifest)
    assert first == bundle_builder["pack"](payloads, records, manifest)
    with tarfile.open(fileobj=io.BytesIO(first), mode="r:gz") as archive:
        assert set(archive.getnames()) == set(payloads) | {"SOURCE_BUNDLE.json"}
        for item in records:
            assert hashlib.sha256(archive.extractfile(item["path"]).read()).hexdigest() == item["sha256"]
        assert json.load(archive.extractfile("SOURCE_BUNDLE.json")) == manifest


def test_source_bundle_identity_changes_with_bytes_not_only_git_status(bundle_builder, source_tree):
    sources = bundle_builder["sources"]
    git = bundle_builder["git"]
    before = sources(source_tree, 10000)[1]
    status = git(source_tree, "status", "--porcelain")
    (source_tree / "src/leapflow/untracked.py").write_text("value = 3\n")
    assert git(source_tree, "status", "--porcelain") == status
    assert sources(source_tree, 10000)[1] != before


def test_source_bundle_refuses_size_budget_and_symlink(bundle_builder, source_tree):
    with pytest.raises(ValueError, match="byte budget"):
        bundle_builder["sources"](source_tree, 1)
    (source_tree / "src/leapflow/foreign.py").symlink_to(source_tree / "temp/devices/device_info.md")
    with pytest.raises(ValueError, match="Unsafe source"):
        bundle_builder["sources"](source_tree, 10000)
