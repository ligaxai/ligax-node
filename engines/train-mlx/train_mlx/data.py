"""Chat JSON lines → token ids with a loss mask. The same rules as train-torch's `data.py`, kept word for word so a
Mac and an NVIDIA machine learn from exactly the same tokens (AT-15).

The mask works with any base's chat template: each assistant turn is found by rendering the conversation up to it
twice (before, and with, the turn) and marking the tokens whose characters fall between. The loss counts marked
tokens only (`assistant_masks`).

Some templates rewrite earlier turns once a later one exists (Qwen3 drops the empty reasoning block from every
assistant turn but the last), so one rendering of the whole chat cannot be cut at each answer. Such a chat is
split into one example per assistant turn, each ending at that turn and learning only it: the same text the
model sees when it answers at that point.

No text from the data is ever logged or put in an error: messages say which line, never what it said.
"""

from __future__ import annotations

import json
from typing import Any

from train_mlx.protocol import PackError

ROLES = ("system", "user", "assistant")
MAX_LINE_CHARS = 4 << 20


def read_chats(path: str, name: str) -> list[list[dict[str, str]]]:
    chats: list[list[dict[str, str]]] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if len(line) > MAX_LINE_CHARS:
                raise PackError("bad_request", f"{name} line {n} is too long")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise PackError("bad_request", f"{name} line {n} is not JSON") from None
            msgs = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(msgs, list) or not msgs:
                raise PackError("bad_request", f"{name} line {n} has no messages")
            chat = []
            for m in msgs:
                if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
                    raise PackError("bad_request", f"{name} line {n} has a message that is not role and content")
                chat.append({"role": m["role"], "content": m["content"]})
            if not any(m["role"] == "assistant" for m in chat):
                raise PackError("bad_request", f"{name} line {n} has no assistant message")
            chats.append(chat)
    if not chats:
        raise PackError("bad_request", f"{name} is empty")
    return chats


def _render(tok: Any, msgs: list[dict[str, str]], prompt: bool, templated: bool) -> str:
    if templated:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=prompt)
    # A base with no chat template (train_on_responses_only off): plain turns.
    text = "".join(f"{m['role']}: {m['content']}\n" for m in msgs)
    return text + ("assistant: " if prompt else "")


def _spans(
    tok: Any, chat: list[dict[str, str]], templated: bool, only_last: bool = False
) -> tuple[str, list[tuple[int, int]]] | None:
    """The chat's text and the character spans of its answers, or None when the template rewrites history."""
    full = _render(tok, chat, False, templated)
    spans: list[tuple[int, int]] = []
    for i, m in enumerate(chat):
        if m["role"] != "assistant" or (only_last and i != len(chat) - 1):
            continue
        before = _render(tok, chat[:i], True, templated) if i else ""
        upto = _render(tok, chat[: i + 1], False, templated)
        if not full.startswith(upto) or not upto.startswith(before):
            return None
        spans.append((len(before), len(upto)))
    return full, spans


def _example(tok: Any, text: str, spans: list[tuple[int, int]] | None, max_len: int) -> list[dict[str, Any]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_len)
    ids = enc["input_ids"]
    if spans is None:
        mask = [1] * len(ids)
    else:
        mask = [int(any(s <= a < e for s, e in spans)) for a, _ in enc["offset_mapping"]]
    if not any(mask):
        return []  # the answer was cut off by max_seq_length: nothing to learn from it
    return [{"input_ids": ids, "assistant_masks": mask}]


def tokenize(tok: Any, chats: list[list[dict[str, str]]], max_len: int, responses_only: bool) -> list[dict[str, Any]]:
    templated = bool(getattr(tok, "chat_template", None))
    if responses_only and not templated:
        raise PackError("bad_request", "the base has no chat template; train_on_responses_only needs one")
    if not getattr(tok, "is_fast", False):
        raise PackError("bad_request", "the base's tokenizer has no fast version")
    rows = []
    for n, chat in enumerate(chats, start=1):
        if not responses_only:
            rows += _example(tok, _render(tok, chat, False, templated), None, max_len)
            continue
        whole = _spans(tok, chat, templated)
        if whole is not None:
            rows += _example(tok, whole[0], whole[1], max_len)
            continue
        for i, m in enumerate(chat):
            if m["role"] != "assistant":
                continue
            last = _spans(tok, chat[: i + 1], templated, only_last=True)
            if last is None:
                # Not even the last turn is a clean extension of its prompt: refuse, never guess.
                raise PackError("bad_request", f"the chat template cannot mark line {n}'s answers")
            rows += _example(tok, last[0], last[1], max_len)
    if not rows:
        raise PackError("bad_request", "no line has an answer within max_seq_length")
    return rows
