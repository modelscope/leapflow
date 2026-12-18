#!/usr/bin/env python3
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Build the approved dual-end source bundle without changing either checkout.

Include tracked and required untracked application/test assets, never profiles,
credentials, device inventories, environments, model weights, or temp evidence.
This is an explicit deployment build command, not a runtime management service.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import stat
import subprocess
import tarfile
from pathlib import Path
from typing import Any


SOURCE_ROOTS = ("src", "tests", "tools", "scripts")
SOURCE_FILES = ("pyproject.toml", "README.md", "LICENSE", "Makefile", "AGENTS.md")


def git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          capture_output=True, timeout=30).stdout


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sources(root: Path, max_bytes: int) -> tuple[dict[str, bytes], list[dict[str, Any]]]:
    names = set(git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                    "--", *SOURCE_ROOTS, *SOURCE_FILES).decode().split("\0")) - {""}
    payloads: dict[str, bytes] = {}
    records: list[dict[str, Any]] = []
    total = 0
    for name in sorted(names):
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe source member: {name}")
        if not path.exists():
            continue  # A tracked deletion must remain absent from the release.
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Nonregular source member: {name}")
        total += info.st_size
        if total > max_bytes:
            raise ValueError("Source bundle exceeds its explicit byte budget")
        data = path.read_bytes()
        if len(data) != info.st_size:
            raise ValueError("Source changed during packaging; retry at an idle checkpoint")
        payloads[name] = data
        records.append({"path": name, "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "mode": 0o755 if info.st_mode & 0o111 else 0o644})
    if not records or "pyproject.toml" not in payloads:
        raise ValueError("No complete application source tree")
    return payloads, records


def pack(payloads: dict[str, bytes], records: list[dict[str, Any]], manifest: dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
            members = [(item["path"], payloads[item["path"]], item["mode"]) for item in records]
            members.append(("SOURCE_BUNDLE.json", canonical(manifest), 0o644))
            for name, data, mode in members:
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = len(data), mode, 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=128 * 1024 * 1024)
    args = parser.parse_args()
    if args.max_bytes <= 0:
        parser.error("--max-bytes must be positive")
    root = args.root.resolve()
    payloads, records = sources(root, args.max_bytes)
    identity = hashlib.sha256(canonical(records)).hexdigest()
    manifest = {"schema_version": 1, "source_sha256": identity, "files": records,
                "checkout_revision": git(root, "rev-parse", "HEAD").decode().strip(),
                "checkout_dirty": bool(git(root, "status", "--porcelain"))}
    data = pack(payloads, records, manifest)
    # Recheck exact bytes after packaging, not merely unchanged git status names.
    if sources(root, args.max_bytes)[1] != records:
        raise ValueError("Source changed during packaging; do not deploy this bundle")
    digest = hashlib.sha256(data).hexdigest()
    if args.output.is_symlink():
        raise ValueError("Refuse a symlink output directory")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / f"realtime-source-{digest}.tar.gz"
    if bundle.exists():
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != digest:
            raise ValueError("Existing bundle checksum differs; never overwrite it")
    else:
        with bundle.open("xb") as handle:
            handle.write(data)
    print(json.dumps({"bundle": str(bundle), "bundle_sha256": digest,
                      "source_sha256": identity, "files": len(records),
                      "source_bytes": sum(item["size"] for item in records),
                      "bundle_bytes": len(data), "checkout_revision": manifest["checkout_revision"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
