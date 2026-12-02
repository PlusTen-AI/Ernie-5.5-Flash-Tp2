"""Rendered spans → token ids with the `tokenizers` library alone. In template spans every added token's text is that
token (as Hugging Face matches added tokens); client spans are never matched. The text between two such tokens — template
and client pieces joined — is one run, BPE-encoded by tokenizer.json with its added tokens removed: the same split
Hugging Face makes, so a prompt without special-looking client text gets exactly the plain tokenizer's ids."""
from __future__ import annotations

import json
import os
import re

from tokenizers import Tokenizer


class SpanTokenizer:
    def __init__(self, model_dir: str):
        with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
            config = json.load(f)
        added = config.get("added_tokens", [])
        if any(t.get(k) for t in added for k in ("single_word", "lstrip", "rstrip", "normalized")):
            raise ValueError("span encoding needs literal added tokens (no lstrip / rstrip / single_word / normalized)")
        self.added = {t["content"]: t["id"] for t in added}
        self.special = frozenset(t["id"] for t in added if t.get("special"))
        self.reserved = frozenset(self.added.values())
        self.pattern = re.compile("|".join(re.escape(s) for s in sorted(self.added, key=len, reverse=True)))
        config["added_tokens"], config["padding"], config["truncation"] = [], None, None
        self.ordinary = Tokenizer.from_str(json.dumps(config))
        self.full = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))  # raw prompts, decoding

    def encode_spans(self, spans) -> list[int]:
        runs: list = []  # str = one BPE run, int = an added token
        buf: list[str] = []

        def flush():
            if buf:
                runs.append("".join(buf))
                buf.clear()

        for client, text in spans:
            if not client:
                at = 0
                for m in self.pattern.finditer(text):
                    if m.start() > at:
                        buf.append(text[at:m.start()])
                    flush()
                    runs.append(self.added[m.group()])
                    at = m.end()
                text = text[at:]
            if text:
                buf.append(text)
        flush()
        texts = [r for r in runs if isinstance(r, str)]
        enc = iter(self.ordinary.encode_batch(texts, add_special_tokens=False) if texts else ())
        ids: list[int] = []
        for r in runs:
            if isinstance(r, int):
                ids.append(r)
                continue
            run = next(enc).ids
            if not self.reserved.isdisjoint(run):
                raise ValueError("an ordinary BPE run produced an added-token id")
            ids.extend(run)
        return ids

    def encode_text(self, text: str) -> list[int]:
        """Plain text, never an added token."""
        return self.ordinary.encode(text, add_special_tokens=False).ids
