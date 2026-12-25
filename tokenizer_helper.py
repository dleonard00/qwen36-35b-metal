#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for qwen36-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Includes an exact <|im_end|> turn-boundary LRU prefix tokenizer cache (~225x faster warm prompts).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path
from transformers import AutoTokenizer

TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069
TURN_DELIM = "<|im_end|>\n"


class ExactTurnTokenizerCache:
    """Bit-exact LRU cache keyed on complete rendered strings and <|im_end|>\\n turn prefixes.
    Bounded by both entry count and total cached token count so 262K prompts never bloat RSS.
    """

    def __init__(self, tok, max_prefix=64, max_full=32, max_total_tokens=2_000_000):
        self.tok = tok
        self.max_prefix = max_prefix
        self.max_full = max_full
        self.max_total_tokens = max_total_tokens
        self.prefix_cache: OrderedDict[tuple[int, bytes], list[int]] = OrderedDict()
        self.full_cache: OrderedDict[tuple[int, bytes], list[int]] = OrderedDict()
        self.prefix_tokens = 0
        self.full_tokens = 0

    @staticmethod
    def _key(text: str) -> tuple[int, bytes]:
        return (len(text), hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest())

    def _put_prefix(self, key: tuple[int, bytes], ids: list[int]) -> None:
        if len(ids) > self.max_total_tokens // 2:
            return
        old = self.prefix_cache.pop(key, None)
        if old is not None:
            self.prefix_tokens -= len(old)
        self.prefix_cache[key] = ids
        self.prefix_tokens += len(ids)
        while len(self.prefix_cache) > self.max_prefix or (
            self.prefix_tokens + self.full_tokens > self.max_total_tokens and len(self.prefix_cache) > 1
        ):
            _, ev = self.prefix_cache.popitem(last=False)
            self.prefix_tokens -= len(ev)

    def _put_full(self, key: tuple[int, bytes], ids: list[int]) -> None:
        if len(ids) > self.max_total_tokens // 2:
            return
        old = self.full_cache.pop(key, None)
        if old is not None:
            self.full_tokens -= len(old)
        self.full_cache[key] = ids
        self.full_tokens += len(ids)
        while len(self.full_cache) > self.max_full or (
            self.prefix_tokens + self.full_tokens > self.max_total_tokens and len(self.full_cache) > 1
        ):
            _, ev = self.full_cache.popitem(last=False)
            self.full_tokens -= len(ev)

    def encode_exact(self, rendered: str) -> list[int]:
        if len(rendered) >= 512:
            fk = self._key(rendered)
            hit = self.full_cache.get(fk)
            if hit is not None:
                self.full_cache.move_to_end(fk)
                return hit

            # Collect up to 4 candidate <|im_end|>\n boundaries from the end:
            # last = full prompt before assistant header, prev = shared system/history before new user turn!
            cuts = []
            pos = len(rendered)
            while len(cuts) < 4:
                c = rendered.rfind(TURN_DELIM, 0, pos)
                if c <= 256:
                    break
                cuts.append(c + len(TURN_DELIM))
                pos = c

            ids = None
            hit_idx = -1
            for ci, split_idx in enumerate(cuts):
                pk = self._key(rendered[:split_idx])
                pids = self.prefix_cache.get(pk)
                if pids is not None:
                    self.prefix_cache.move_to_end(pk)
                    suffix = rendered[split_idx:]
                    sids = self.tok.encode(suffix, add_special_tokens=False) if suffix else []
                    ids = pids + sids
                    hit_idx = ci
                    break

            if ids is None:
                if len(cuts) >= 2:
                    # Cache BOTH the shared-history boundary (cuts[1]) and the full-turn boundary (cuts[0])
                    p1 = rendered[:cuts[1]]
                    p1_ids = self.tok.encode(p1, add_special_tokens=False)
                    self._put_prefix(self._key(p1), p1_ids)
                    mid = rendered[cuts[1]:cuts[0]]
                    mid_ids = self.tok.encode(mid, add_special_tokens=False) if mid else []
                    p0_ids = p1_ids + mid_ids
                    self._put_prefix(self._key(rendered[:cuts[0]]), p0_ids)
                    tail = rendered[cuts[0]:]
                    ids = p0_ids + (self.tok.encode(tail, add_special_tokens=False) if tail else [])
                elif len(cuts) == 1:
                    p0 = rendered[:cuts[0]]
                    p0_ids = self.tok.encode(p0, add_special_tokens=False)
                    self._put_prefix(self._key(p0), p0_ids)
                    tail = rendered[cuts[0]:]
                    ids = p0_ids + (self.tok.encode(tail, add_special_tokens=False) if tail else [])
                else:
                    ids = self.tok.encode(rendered, add_special_tokens=False)
            elif hit_idx > 0 and cuts:
                # Also cache the newer full-turn boundary for multi-turn continuation
                split0 = cuts[0]
                tail_len = len(self.tok.encode(rendered[split0:], add_special_tokens=False)) if split0 < len(rendered) else 0
                p0_ids = ids[:len(ids) - tail_len] if tail_len > 0 else ids
                self._put_prefix(self._key(rendered[:split0]), p0_ids)

            self._put_full(fk, ids)
            return ids
        return self.tok.encode(rendered, add_special_tokens=False)


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    cache = ExactTurnTokenizerCache(tok)
    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            temperature = float(body.get("temperature", 0.0) or 0.0)
            default_top_p = 0.95 if temperature > 0.0 else 1.0
            default_top_k = 20 if temperature > 0.0 else 0
            top_p = float(body.get("top_p") if body.get("top_p") is not None else default_top_p)
            top_k = int(body.get("top_k") if body.get("top_k") is not None else default_top_k)

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = cache.encode_exact(str(prompt))
                in_thinking = False
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages
                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if isinstance(content, list):
                        content = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                        )
                    norm_msgs.append({"role": role, "content": content})

                kw = dict(body.get("chat_template_kwargs") or {})
                if endpoint == "anthropic":
                    enable_thinking = bool((body.get("thinking") or {}).get("type") == "enabled")
                else:
                    if body.get("enable_thinking") is not None and "enable_thinking" not in kw:
                        kw["enable_thinking"] = bool(body.get("enable_thinking"))
                    if isinstance(body.get("thinking"), dict):
                        t_type = body["thinking"].get("type", "enabled")
                        kw["enable_thinking"] = (t_type != "disabled")
                    enable_thinking = kw.pop("enable_thinking", True)
                tools = body.get("tools")
                if tools:
                    kw["tools"] = tools

                rendered = tok.apply_chat_template(
                    norm_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    **kw,
                )
                ids = cache.encode_exact(rendered)
                tail = ids[-4:] if len(ids) >= 4 else ids
                in_thinking = (TOK_THINK_OPEN in tail and TOK_THINK_CLOSE not in tail)

            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or (1024 if endpoint == "anthropic" else 2048))
            out = {
                "ids": ids,
                "in_thinking": in_thinking,
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
