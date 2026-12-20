# Copyright (c) Alibaba, Inc. and its affiliates.
"""Speech prefix planning stays semantically complete and duration bounded."""
from __future__ import annotations

import pytest

from leapflow.llm.services.speech_plan import (
    SpeechPrefixPlanner,
    clean_spoken_text,
    split_speech_units,
)


def test_clean_spoken_text_preserves_plain_sentences_and_strips_markdown():
    plain = "Both admitted views and the spoken instruction were received."
    assert clean_spoken_text(plain) == plain
    assert clean_spoken_text("## Title\n\n- **First** item.\n> `code`") == "Title First item. code"


def test_units_split_on_sentence_boundaries_and_keep_closing_quotes():
    text = "第一句完整。第二句有“引号。”第三句！\n最后一行？"
    assert split_speech_units(text, max_chars=100) == [
        "第一句完整。", "第二句有“引号。”", "第三句！", "最后一行？"]
    assert split_speech_units("First sentence. Second sentence! Third?",
                              max_chars=100) == [
        "First sentence.", "Second sentence!", "Third?"]


def test_oversized_sentence_splits_on_clause_boundaries_before_hard_limit():
    text = "第一段很长，第二段也不短；第三段结束。"
    units = split_speech_units(text, max_chars=10)
    assert units == ["第一段很长，", "第二段也不短；", "第三段结束。"]
    assert all(len(unit) <= 10 for unit in units)
    forced = split_speech_units("没有标点" * 10, max_chars=12)
    assert all(len(unit) <= 12 for unit in forced)
    assert "".join(forced) == "没有标点" * 10


def test_first_chunk_is_the_leading_sentence_then_groups_remaining_units():
    planner = SpeechPrefixPlanner("第一句。第二句。第三句。", budget_s=10.0, max_chars=100)
    assert planner.next_chunk() == "第一句。"
    assert planner.accept(1.0) and planner.spoken_s == pytest.approx(1.0)
    assert planner.next_chunk() == "第二句。第三句。"
    assert planner.accept(2.0)
    assert planner.done and not planner.truncated


def test_measured_duration_stops_before_budget_is_exceeded():
    planner = SpeechPrefixPlanner("第一句。第二句。第三句。第四句。", budget_s=2.5, max_chars=100)
    assert planner.next_chunk() == "第一句。"
    assert planner.accept(1.0)
    assert planner.next_chunk() == "第二句。"
    assert planner.accept(1.0)
    assert planner.next_chunk() is None
    assert planner.done and planner.truncated


def test_rejected_chunk_is_not_spoken_and_marks_reply_truncated():
    planner = SpeechPrefixPlanner("第一句。第二句。", budget_s=2.0, max_chars=100)
    assert planner.next_chunk() == "第一句。"
    assert planner.accept(1.0)
    assert planner.next_chunk() == "第二句。"
    assert not planner.accept(1.2)
    assert planner.done and planner.truncated and planner.spoken_s == pytest.approx(1.0)


def test_first_complete_sentence_is_retained_even_if_slower_than_budget():
    planner = SpeechPrefixPlanner("唯有一句很长的话。", budget_s=0.5, max_chars=100)
    assert planner.next_chunk() == "唯有一句很长的话。"
    assert planner.accept(1.0)
    assert planner.done and not planner.truncated


@pytest.mark.parametrize("budget,max_chars", [(0, 100), (-1, 100), (float("nan"), 100),
                                             (10, 0), (10, 1.5), (10, True)])
def test_planner_rejects_invalid_budget_or_character_limit(budget, max_chars):
    with pytest.raises(ValueError):
        SpeechPrefixPlanner("text.", budget_s=budget, max_chars=max_chars)
