"""Apply transcript post-processing to still-growing live dictation text."""

from __future__ import annotations

from ptarmigan_flow.text_processing.interfaces import TextPostProcessor


def stable_live_text(processor: TextPostProcessor, text: str) -> str:
    """Return the corrected part of ``text`` that later audio cannot rewrite.

    Live output is typed append-only, so a correction that only becomes
    visible once more words arrive (e.g. "一" -> "一周" -> "issue") would leave
    the raw prefix on screen. The tail that might still complete a correction
    rule is held back until it either completes or the utterance is finalized.
    """
    corrected = processor.apply(text) if text else ""
    pending_match_start = getattr(processor, "pending_match_start", None)
    if not corrected or not callable(pending_match_start):
        return corrected
    cut = pending_match_start(text)
    if cut >= len(text):
        return corrected
    head = processor.apply(text[:cut]) if cut > 0 else ""
    common = 0
    limit = min(len(head), len(corrected))
    while common < limit and head[common] == corrected[common]:
        common += 1
    return corrected[:common]
