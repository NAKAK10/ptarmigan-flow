from __future__ import annotations

from ptarmigan_flow.text_processing.normalizer import normalize_transcript_text


def test_removes_spaces_between_japanese_characters() -> None:
    assert normalize_transcript_text("  音声 入力\u3000です  ") == "音声入力です"


def test_keeps_line_breaks_between_japanese_characters() -> None:
    text = "会議について\n\n資料を送ります"
    assert normalize_transcript_text(text) == text
    assert normalize_transcript_text("会議について \n 資料") == "会議について\n資料"


def test_keeps_spaces_between_latin_words() -> None:
    assert normalize_transcript_text("hello  world\nnext") == "hello  world\nnext"
