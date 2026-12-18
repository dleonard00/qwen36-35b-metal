#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for qwen36-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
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
                ids = tok.encode(str(prompt), add_special_tokens=False)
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
                ids = tok.encode(rendered, add_special_tokens=False)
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
