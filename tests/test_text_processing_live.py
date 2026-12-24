import itertools
import re

import pytest

from ptarmigan_flow._timing import TimedPostProcessor
from ptarmigan_flow.domain.transcription_session import append_only_delta
from ptarmigan_flow.text_processing.corrections import merge_rulesets
from ptarmigan_flow.text_processing.default_corrections import build_default_ruleset
from ptarmigan_flow.text_processing.interfaces import NoopTextPostProcessor
from ptarmigan_flow.text_processing.live import stable_live_text
from ptarmigan_flow.text_processing.partial_match import partial_match_start
from ptarmigan_flow.text_processing.repository import TomlCorrectionRepository


def _rules():
    user = TomlCorrectionRepository().build_ruleset_from_tables(
        {"issue": ["一周", "ディッシュ"]},
        {},
        source_label="test",
    )
    return TimedPostProcessor(merge_rulesets(build_default_ruleset(), user))


def _type_live(processor, partials, final):
    typed = ""
    for partial in partials:
        typed += append_only_delta(typed, stable_live_text(processor, partial))
    return typed, typed + append_only_delta(typed, processor.apply(final))


def test_split_dictionary_word_is_held_back_until_corrected():
    partials = ["この", "この一", "この一周", "この一周を作成", "この一周を作成して"]
    live, final = _type_live(_rules(), partials, "この一周を作成して")
    assert live == "このissueを作成して"
    assert final == "このissueを作成して"


def test_split_regex_rule_with_whitespace_is_held_back():
    partials = ["次はチャット", "次はチャット G", "次はチャット GPT", "次はチャット GPTで"]
    processor = _rules()
    assert stable_live_text(processor, "次はチャット") == "次は"
    live, final = _type_live(processor, partials, "次はチャット GPTで")
    assert final == "次はChatGPTで"
    assert "チャット" not in live


def test_unmatched_tail_is_emitted_immediately():
    processor = _rules()
    assert stable_live_text(processor, "今日は晴れ") == "今日は晴れ"


def test_final_text_completes_held_back_tail():
    live, final = _type_live(_rules(), ["確認して一"], "確認して一周")
    assert live == "確認して"
    assert final == "確認してissue"


def test_processor_without_rule_hint_applies_directly():
    assert stable_live_text(NoopTextPostProcessor(), "一") == "一"


def _regex_rules(pattern):
    return TomlCorrectionRepository().build_ruleset_from_tables(
        {}, {"IntelliJ": [pattern]}, source_label="test"
    )


def test_regex_with_alternatives_does_not_hold_back_unrelated_text():
    processor = _regex_rules("インテリ(ジェイ|ジェー|J)")
    assert stable_live_text(processor, "今日は晴れです") == "今日は晴れです"
    assert stable_live_text(processor, "次はインテリ") == "次は"
    partials = ["次はイン", "次はインテリジ", "次はインテリジェー", "次はインテリジェーで開く"]
    live, final = _type_live(processor, partials, "次はインテリジェーで開く")
    assert live == final == "次はIntelliJで開く"


@pytest.mark.parametrize(
    ("pattern", "text", "expected"),
    [
        ("[Aa]B?C", "xA", 1),
        ("[Aa]B?C", "xAC", 1),
        ("[Aa]B?C", "xACy", 4),
        ("A{2,3}B", "xAA", 1),
        ("A.B", "xAy", 1),
        # An open-ended rule may only hold back its own length.
        ("A.*B", "xA12", 1),
        ("A.*B", "A123456789", 10),
        # Syntax that is not modelled keeps the whole window.
        (r"\bAB", "xyz1234", 3),
        ("(?i)ab", "xyz1234", 1),
    ],
)
def test_partial_match_start(pattern, text, expected):
    assert partial_match_start(pattern, text) == expected


@pytest.mark.parametrize(
    "pattern",
    ["a(b|ca)", "ab?c", "[ab]c", "[^a]b", "a{2}b", "(ab)+c", "a|bc", "a.c", "(a|ab)(c|bc)", "a+?b"],
)
def test_partial_match_agrees_with_every_possible_continuation(pattern):
    compiled = re.compile(pattern)
    tails = ["".join(t) for n in range(5) for t in itertools.product("abc", repeat=n)]
    texts = ["".join(t) for n in range(1, 5) for t in itertools.product("abc", repeat=n)]
    for text in texts:
        window = max(0, len(text) - len(pattern))
        expected = next(
            (
                start
                for start in range(window, len(text))
                if any(
                    compiled.fullmatch(text + tail, start, end)
                    for tail in tails
                    for end in range(len(text), len(text + tail) + 1)
                )
            ),
            len(text),
        )
        assert partial_match_start(pattern, text) == expected, text
