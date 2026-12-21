from ptarmigan_flow._timing import TimedPostProcessor
from ptarmigan_flow.domain.transcription_session import append_only_delta
from ptarmigan_flow.text_processing.corrections import merge_rulesets
from ptarmigan_flow.text_processing.default_corrections import build_default_ruleset
from ptarmigan_flow.text_processing.interfaces import NoopTextPostProcessor
from ptarmigan_flow.text_processing.live import stable_live_text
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
