"""Reasoning parser for Muse-Glimmer's recipient/message format.

Generated raw format (after prompt ``<|start|>assistant``)::

     to=self<|message|>...reasoning...<|eom|><|start|>assistant
         to=user<|message|>...answer...<|eot|>

With ``skip_special_tokens=True`` the control tokens disappear and the text
looks like ``" to=self...assistant to=user..."``.  The non-streaming path is
fed raw detokenized text (special tokens preserved) via
``prepare_first_output_text``; the stripped fallback keeps clients usable
when token ids are unavailable.
"""

import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.reasoning import ReasoningParser

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

_HEADER_RE = re.compile(
    r"<\|start\|>assistant\s+to=([A-Za-z0-9_:.\-]+)<\|message\|>"
)
_STRIPPED_RE = re.compile(
    r"(?:^|\s)(?:assistant\s+)?to=(self|user|commentary)\b"
)
_NON_SELF_HEADER_RE = re.compile(
    r"<\|start\|>assistant\s+to=(?!self\b)[A-Za-z0-9_:.\-]+<\|message\|>"
)
_HEADER_PREFIXES = (
    "to=self<|message|>",
    "to=user<|message|>",
    "to=commentary<|message|>",
)


def _is_header_fragment(text: str) -> bool:
    """True while streamed raw text is only the start of a recipient header."""
    cand = text.strip()
    if cand.startswith("<|start|>"):
        cand = cand[len("<|start|>") :].lstrip()
    if cand.startswith("assistant"):
        cand = cand[len("assistant") :].lstrip()
    if not cand:
        return True
    return any(header.startswith(cand) for header in _HEADER_PREFIXES)


def _combine(messages: list[tuple[str, str]]) -> tuple[str | None, str | None]:
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    for recipient, body in messages:
        if recipient == "self":
            reasoning_parts.append(body)
        else:
            content_parts.append(body)
    reasoning = "\n".join(p for p in reasoning_parts if p).strip() or None
    content = "\n".join(p for p in content_parts if p).strip() or None
    return reasoning, content


def _parse_raw(text: str) -> tuple[str | None, str | None]:
    if not text:
        return None, None
    if "<|message|>" in text:
        normalized = text
        if not normalized.startswith("<|start|>"):
            stripped = normalized.lstrip()
            if stripped.startswith("to="):
                normalized = "<|start|>assistant " + stripped
            elif stripped.startswith(" to="):
                normalized = "<|start|>assistant" + stripped
        matches = list(_HEADER_RE.finditer(normalized))
        if matches:
            messages: list[tuple[str, str]] = []
            for i, match in enumerate(matches):
                body_start = match.end()
                body_end = (
                    matches[i + 1].start()
                    if i + 1 < len(matches)
                    else len(normalized)
                )
                body = normalized[body_start:body_end]
                cut = len(body)
                for term in ("<|eot|>", "<|eom|>"):
                    pos = body.find(term)
                    if 0 <= pos < cut:
                        cut = pos
                messages.append((match.group(1), body[:cut]))
            return _combine(messages)
    return _parse_stripped(text)


def _parse_stripped(text: str) -> tuple[str | None, str | None]:
    matches = list(_STRIPPED_RE.finditer(text))
    if not matches:
        if _is_header_fragment(text):
            return None, None
        return None, text.strip() or None
    messages: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        body_start = match.end()
        if text.startswith("<|message|>", body_start):
            body_start += len("<|message|>")
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        messages.append((match.group(1), text[body_start:body_end]))
    return _combine(messages)


class MuseReasoningParser(ReasoningParser):
    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)

    def _decode(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        try:
            return self.model_tokenizer.decode(
                list(token_ids), skip_special_tokens=False
            )
        except Exception:
            return ""

    def prepare_first_output_text(
        self, text: str, token_ids: Sequence[int]
    ) -> str:
        raw = self._decode(token_ids)
        return raw if raw else text

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        raw = self._decode(input_ids)
        if not raw:
            return False
        last = raw.rfind("<|start|>assistant")
        tail = raw[last:] if last >= 0 else raw
        if "<|eot|>" in tail:
            return True
        if _NON_SELF_HEADER_RE.search(tail):
            return True
        # Stripped-special fallback (no control tokens in decoded text).
        if "<|message|>" not in tail:
            if re.search(r"(?:assistant\s+)?to=(?:user|commentary)\b", tail):
                return True
        return False

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        _, content = _parse_raw(self._decode(input_ids))
        if not content:
            return []
        try:
            return list(
                self.model_tokenizer.encode(content, add_special_tokens=False)
            )
        except Exception:
            return []

    def extract_reasoning(
        self,
        model_output: str,
        request: "ChatCompletionRequest | ResponsesRequest",
    ) -> tuple[str | None, str | None]:
        return _parse_raw(model_output)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        raw_cur = self._decode(current_token_ids) or current_text
        raw_prev = self._decode(previous_token_ids) or previous_text
        r_cur, c_cur = _parse_raw(raw_cur)
        r_prev, c_prev = _parse_raw(raw_prev)

        def _delta(cur: str | None, prev: str | None) -> str | None:
            if not cur:
                return None
            if prev and cur.startswith(prev):
                tail = cur[len(prev) :]
                return tail or None
            return cur

        reasoning = _delta(r_cur, r_prev)
        content = _delta(c_cur, c_prev)
        if reasoning is None and content is None:
            return None
        return DeltaMessage(reasoning=reasoning, content=content)

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        # Count generated tokens up to the first end-of-message/turn marker
        # while still inside a self-reasoning message.
        raw_ids = list(token_ids)
        if not raw_ids:
            return 0
        vocab = self.vocab
        eom = vocab.get("<|eom|>")
        eot = vocab.get("<|eot|>")
        for idx, tid in enumerate(raw_ids):
            if tid in (eom, eot):
                return idx + 1
        return len(raw_ids)
