"""Chat JSON lines → token ids with a loss mask.

The mask is built here, not by TRL, so it works with any base's chat template: each assistant turn is found by
rendering the conversation up to it twice (before, and with, the turn) and marking the tokens whose characters
fall between. TRL then sets the label of every unmarked token to -100 (`assistant_masks`).

No text from the data is ever logged or put in an error: messages say which line, never what it said.
"""

from __future__ import annotations

import json
from typing import Any

from train_torch.protocol import PackError

ROLES = ("system", "user", "assistant")
MAX_LINE_BYTES = 4 << 20


def read_chats(path: str, name: str) -> list[list[dict[str, str]]]:
    chats: list[list[dict[str, str]]] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if len(line) > MAX_LINE_BYTES:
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


def tokenize(tok: Any, chats: list[list[dict[str, str]]], max_len: int, responses_only: bool) -> list[dict[str, Any]]:
    templated = bool(getattr(tok, "chat_template", None))
    if responses_only and not templated:
        raise PackError("bad_request", "the base has no chat template; train_on_responses_only needs one")
    if not getattr(tok, "is_fast", False):
        raise PackError("bad_request", "the base's tokenizer has no fast version")
    rows = []
    for n, chat in enumerate(chats, start=1):
        full = _render(tok, chat, False, templated)
        spans: list[tuple[int, int]] = []
        if responses_only:
            for i, m in enumerate(chat):
                if m["role"] != "assistant":
                    continue
                before = _render(tok, chat[:i], True, templated) if i else ""
                upto = _render(tok, chat[: i + 1], False, templated)
                # Templates that rewrite earlier turns (some drop old reasoning) break this; refuse, never guess.
                if not full.startswith(upto) or not upto.startswith(before):
                    raise PackError("bad_request", f"the chat template cannot mark line {n}'s answers")
                spans.append((len(before), len(upto)))
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_len)
        ids = enc["input_ids"]
        if responses_only:
            mask = [int(any(s <= a < e for s, e in spans)) for a, _ in enc["offset_mapping"]]
        else:
            mask = [1] * len(ids)
        if not any(mask):
            continue  # the answer was cut off by max_seq_length: nothing to learn from this line
        rows.append({"input_ids": ids, "assistant_masks": mask})
    if not rows:
        raise PackError("bad_request", "no line has an answer within max_seq_length")
    return rows
