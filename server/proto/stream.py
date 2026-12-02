"""The reply side's common pieces (server/chat.py and a model's own parser in server/chat_model.py use them): the
incremental detokeniser and the tool-call events a parser emits. Stdlib only, no model imports."""
import json
import uuid

try:
    import qlog  # tools/qlog.py (the server puts tools/ on the path)
except ImportError:  # pragma: no cover — used on its own
    qlog = None


class Detok:
    """Incremental detokeniser (vLLM's prefix/read offsets): each step decodes only a short window, so a long answer
    costs O(n); an unfinished UTF-8 sequence (replacement character at the end) is held back until it completes.
    skip: drop special tokens (vLLM's skip_special_tokens: markers the tokenizer does not mark special stay)."""

    def __init__(self, chat, skip=True):
        self.chat, self.skip, self.ids, self.pre, self.read = chat, skip, [], 0, 0

    def _d(self, ids):
        return self.chat.decode(ids, self.skip)

    def add(self, ids):
        self.ids += ids
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        if len(txt) <= len(head) or txt.endswith("�"):
            return ""
        self.pre, self.read = self.read, len(self.ids)
        return txt[len(head):]

    def flush(self):
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        self.ids, self.pre, self.read = [], 0, 0
        return txt[len(head):]


def add_call(ev, index, name, args):
    """A parsed tool call → its two events: ("tool_delta", the streamed chunk), ("tool", the call); arguments dumped as
    JSON (ensure_ascii False), the id vLLM's form."""
    call = {"id": f"chatcmpl-tool-{uuid.uuid4().hex}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
    ev.append(("tool_delta", {"index": index, "id": call["id"], "type": "function", "function": dict(call["function"])}))
    ev.append(("tool", call))
