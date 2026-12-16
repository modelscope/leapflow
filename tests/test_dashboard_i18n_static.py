# Copyright (c) Alibaba, Inc. and its affiliates.
"""Static regression guards for LeapBoard frontend i18n coverage.

There is no JS test runner in this repository yet, so these tests protect the
high-value failure mode directly in the source: dynamic LeapBoard strings must
use t()/tx()/fmt() instead of hardcoded English in render paths.
"""
from __future__ import annotations

import json
import re

from pathlib import Path

_APP_JS = Path(__file__).parents[1] / "src" / "leapflow" / "dashboard" / "static" / "app.js"


def _source() -> str:
    return _APP_JS.read_text(encoding="utf-8")


def test_provenance_ages_and_stale_build_use_i18n_helpers() -> None:
    src = _source()

    for unit in ("seconds", "minutes", "hours"):
        assert f'fmt("{unit} ago"' in src
    assert 'badge.textContent = "\\u26a0 " + t("stale build")' in src
    assert 'badge.textContent = "\\u26a0 stale build"' not in src
    assert '+ "s ago"' not in src


def test_tables_and_chart_labels_route_through_translation() -> None:
    src = _source()

    assert 'esc(tx(row.label))' in src
    assert 'esc(tx(v))' in src


def test_connection_status_updates_data_i18n_and_text_together() -> None:
    src = _source()

    assert "function setConnectionStatus(key)" in src
    assert "statusEl.dataset.i18n = key" in src
    assert "statusEl.textContent = t(key)" in src
    opened = src[src.index("ws.onopen = () => {"):src.index("ws.onclose = () => {")]
    closed = src[src.index("ws.onclose = () => {"):src.index("ws.onmessage = (ev) => {")]
    assert 'setConnectionStatus("live");' in opened
    assert 'setConnectionStatus("reconnecting…");' in closed
    assert "if (_viewSocket !== ws) return;" in opened
    assert "if (_viewSocket !== ws || _pageLeaving) return;" in closed
    assert 'statusEl.textContent = t("live")' not in src
    assert 'statusEl.textContent = t("reconnecting…")' not in src


def test_i18n_patch_covers_supported_locales_and_retained_hardware_keys() -> None:
    src = _source()

    for lang in ("en", "zh", "fr", "es", "ar", "ru"):
        assert f"    {lang}: {{" in src
    for key in (
        "stale_build_title",
        "Physical bench",
        "Envelope conformance",
        "Sampling health",
        "Learned command outcomes",
        "connected",
        "正在连接",
        "已连接",
        "正在重连",
    ):
        assert key in src


def test_removed_page_translations_are_not_shipped() -> None:
    src = _source()
    for key in ("signal.family.", "Signal flow", "Sub-Agent Monitor", "Delegation overview", "Watch portfolio", "Trigger coverage"):
        assert key not in src


# ════════════════════════════════════════════════════════════════
# Every template literal must be translatable in every locale
# ════════════════════════════════════════════════════════════════


def _translation_tables() -> dict[str, set[str]]:
    """Union the keys of every translation table the page merges, per locale.

    Discovered from the source rather than named. Naming them is how this check went
    stale before: the two original tables were asserted while a third carried most of
    the strings, so a green test coexisted with five untranslated boards.
    """
    source = _source()
    tables: dict[str, set[str]] = {}
    for name in re.findall(r"const (I18N\w*) = \{", source):
        block = re.search(rf"const {name} = \{{\n(.*?)\n  \}};", source, re.S)
        if block is None:
            continue
        for locale, body in re.findall(
            r"^    (\w+):\s*\{(.*?)\}(?:,)?$", block.group(1), re.M | re.S
        ):
            tables.setdefault(locale, set()).update(
                re.findall(r'"((?:[^"\\]|\\.)*)"\s*:', body)
            )
    return tables


def _template_literals(node: object, found: set[str]) -> None:
    """Collect every literal a renderer will display, skipping bound expressions.

    ``text`` is included because the Markdown renderer translates it like any other
    text prop. It was omitted here for as long as the renderer did not translate it,
    so seven Markdown notices stayed English in every locale while this check passed.
    An interpolated string is skipped for the same reason as elsewhere: it can never
    match a dictionary key, which is why a template must keep counts in ``Stat`` and
    the prose in ``text`` literal.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("title", "subtitle", "label", "caption", "text"):
                if isinstance(value, str) and "{{" not in value:
                    found.add(value)
            if key == "columns" and isinstance(value, list):
                for column in value:
                    if isinstance(column, dict) and isinstance(column.get("label"), str):
                        found.add(column["label"])
            _template_literals(value, found)
    elif isinstance(node, list):
        for value in node:
            _template_literals(value, found)


def test_every_board_template_literal_is_translated_in_every_locale() -> None:
    """Check each remaining template and locale, including dynamically discovered lenses."""
    import yaml

    tables = _translation_tables()
    locales = sorted(locale for locale in tables if locale != "en")
    assert locales, "no non-English locales found, so this check would pass vacuously"

    template_dir = _APP_JS.parent.parent / "templates"
    templates = sorted(template_dir.glob("*.yaml"))
    assert templates, "no templates found, so this check would pass vacuously"

    problems: list[str] = []
    for path in templates:
        found: set[str] = set()
        _template_literals(yaml.safe_load(path.read_text(encoding="utf-8")), found)
        for locale in locales:
            missing = sorted(found - tables[locale])
            if missing:
                problems.append(
                    f"{path.stem}/{locale}: {len(missing)} untranslated, e.g. {missing[:3]}"
                )
    assert not problems, "board literals with no translation:\n  " + "\n  ".join(problems)


def test_runtime_translation_rows_cover_all_locales_and_preserve_parameters() -> None:
    source = _source()
    # Semicolons are valid prose inside translations; terminate at the array end.
    raw = re.split(r"\n\s*];", source.split("const RUNTIME_TRANSLATIONS = ", 1)[1], maxsplit=1)[0] + "\n]"
    rows = json.loads(re.sub(r",\s*]", "]", raw))
    assert len(rows) >= 90
    assert len({row[0] for row in rows}) == len(rows)
    for key, *translations in rows:
        assert len(translations) == 5, key
        parameters = sorted(re.findall(r"\{(\w+)\}", key))
        for translated in translations:
            assert translated.strip(), key
            assert sorted(re.findall(r"\{(\w+)\}", translated)) == parameters, key
    keys = {row[0] for row in rows}
    runtime = (_APP_JS.parent / "runtime.js").read_text(encoding="utf-8")
    for key in re.findall(r'\b(?:t|fmt)\("([^"\n]+)"', runtime):
        assert key in keys, f"Runtime label has no complete translation row: {key}"
    assert "t: runtimeText" in source
    assert 'if (current.template !== "runtime") fetchView();' in source
    assert "window.LeapRuntime.localize()" in source
    assert "title.dataset.i18n = t0" in source
    navigation = source[source.index("function renderNav(meta)"):source.index("async function postAction(action)")]
    assert "a.dataset.i18n = label" in navigation
    assert "a.textContent = t(label)" in navigation
    assert "a.textContent = name" not in navigation
