#!/usr/bin/env python3
"""Production Bare-Metal Metal 4.1 + NAX HTTP Server for Qwen3.6-35B-A3B-MLX-Serve-4bit.

Features:
- Native MLX affine 4-bit (g64) + 8-bit router + Metal 4.1 MPP NAX prefill & verify
- Lossless DFlash2 Block-8 speculative decode (Q8_0 NAX + adaptive confidence tau + 151680+320 vocab prune)
- Lossless Single-CB Batched Built-in MTP K=1 for concurrent c2..c4 decode (and fallback c1 MTP if no DFlash2)
- Zero-copy GDN rollback + 3-way exact prefix caching (exact prompt, system turn boundary, 2048-chunk boundary)
- OpenAI /v1/chat/completions (streaming & non-streaming, thinking mode / reasoning_content, tools)
- Anthropic /v1/messages (streaming & non-streaming, system prompt, thinking blocks)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import json
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

STOP_IDS = {248044, 248046}
TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069


class Qwen36MetalLib:
    def __init__(self, dylib_path: str, model_dir: str, shader_path: str,
                 dflash_dir: str = "", max_ctx: int = 32768):
        self.lib = ctypes.CDLL(dylib_path)

        self.lib.qwen36_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        self.lib.qwen36_create.restype = ctypes.c_void_p

        self.lib.qwen36_destroy.argtypes = [ctypes.c_void_p]
        self.lib.qwen36_destroy.restype = None

        self.lib.qwen36_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.qwen36_slot_prefill.restype = ctypes.c_int32

        self.lib.qwen36_slot_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.qwen36_slot_save_prefix.restype = None

        self.lib.qwen36_slot_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.qwen36_slot_release.restype = None

        self.lib.qwen36_step_c1.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.qwen36_step_c1.restype = ctypes.c_int32

        self.lib.qwen36_step_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.qwen36_step_batch.restype = ctypes.c_int32

        self.lib.qwen36_get_spec_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.qwen36_get_spec_stats.restype = None

        self.handle = self.lib.qwen36_create(
            model_dir.encode("utf-8"),
            shader_path.encode("utf-8"),
            dflash_dir.encode("utf-8"),
            ctypes.c_uint32(max_ctx),
        )
        if not self.handle:
            raise RuntimeError("qwen36_create failed!")

    def stats(self) -> Dict[str, Any]:
        c, p, a, e = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        if self.handle:
            self.lib.qwen36_get_spec_stats(
                self.handle, ctypes.byref(c), ctypes.byref(p), ctypes.byref(a), ctypes.byref(e)
            )
        return {
            "cycles": c.value,
            "proposed": p.value,
            "accepted": a.value,
            "emitted": e.value,
            "mean_emit": round(e.value / c.value, 3) if c.value else 0.0,
            "accept_pct": round(100.0 * a.value / p.value, 2) if p.value else 0.0,
        }

    def close(self):
        if self.handle:
            self.lib.qwen36_destroy(self.handle)
            self.handle = None


@dataclass
class ActiveReq:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    starts_in_think: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    slot: int = -1
    cached_tokens: int = 0
    gen_count: int = 0
    finished: bool = False
    finish_reason: str = "length"


class Scheduler:
    MAX_SLOTS = 4

    def __init__(self, engine: Qwen36MetalLib, model_name: str):
        self.engine = engine
        self.model_name = model_name
        self.pending: queue.Queue[ActiveReq] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run_loop, daemon=True)
        self.worker.start()

    def submit(self, req: ActiveReq):
        self.pending.put(req)

    def stop(self):
        self.stop_event.set()
        self.worker.join(timeout=10.0)

    def _emit_token(self, req: ActiveReq, tok_id: int) -> bool:
        if tok_id in STOP_IDS:
            req.finished = True
            req.finish_reason = "stop"
            return True
        req.gen_count += 1
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("tok", tok_id))
        if req.gen_count >= req.max_tokens:
            req.finished = True
            req.finish_reason = "length"
            return True
        return False

    def _finish_req(self, req: ActiveReq, active_map: Dict[int, ActiveReq]):
        if req.slot >= 0:
            self.engine.lib.qwen36_slot_release(self.engine.handle, req.slot)
            active_map.pop(req.slot, None)
            req.slot = -1
        usage = {
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": req.gen_count,
            "total_tokens": len(req.prompt_ids) + req.gen_count,
            "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
        }
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", (req.finish_reason, usage)))

    def _admit_pending(self, active: Dict[int, ActiveReq]):
        while len(active) < self.MAX_SLOTS:
            try:
                req = self.pending.get_nowait()
            except queue.Empty:
                break
            free_slot = next(s for s in range(self.MAX_SLOTS) if s not in active)
            req.slot = free_slot
            arr = (ctypes.c_int32 * len(req.prompt_ids))(*req.prompt_ids)
            cached = ctypes.c_uint32(0)
            pf_ms = ctypes.c_double(0.0)
            first_tok = ctypes.c_int32(0)
            rc = self.engine.lib.qwen36_slot_prefill(
                self.engine.handle, free_slot, arr, len(req.prompt_ids),
                ctypes.c_float(req.temperature), ctypes.c_int32(req.top_k),
                ctypes.c_float(req.top_p), ctypes.c_uint64(req.seed),
                ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(first_tok),
            )
            if rc != 0:
                req.finished = True
                req.slot = -1
                req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("err", f"prefill error rc={rc}"))
                continue
            req.cached_tokens = cached.value
            active[free_slot] = req
            done_now = self._emit_token(req, first_tok.value)
            if len(req.prompt_ids) >= 128:
                self.engine.lib.qwen36_slot_save_prefix(self.engine.handle, free_slot)
            if done_now:
                self._finish_req(req, active)

    def _run_loop(self):
        active: Dict[int, ActiveReq] = {}
        out_c1 = (ctypes.c_int32 * 8)()
        cnt_c1 = ctypes.c_int32(0)
        slot_arr = (ctypes.c_int32 * self.MAX_SLOTS)()
        out_batch = (ctypes.c_int32 * (self.MAX_SLOTS * 8))()
        cnt_batch = (ctypes.c_int32 * self.MAX_SLOTS)()

        while not self.stop_event.is_set():
            if not active:
                try:
                    first = self.pending.get(timeout=0.02)
                except queue.Empty:
                    continue
                self.pending.put(first)
                time.sleep(0.001)

            self._admit_pending(active)
            if not active:
                continue

            if len(active) == 1:
                slot, req = next(iter(active.items()))
                rem = req.max_tokens - req.gen_count
                rc = self.engine.lib.qwen36_step_c1(
                    self.engine.handle, slot, rem, out_c1, ctypes.byref(cnt_c1)
                )
                if rc != 0:
                    req.finished = True
                    self._finish_req(req, active)
                    continue
                for i in range(cnt_c1.value):
                    if self._emit_token(req, out_c1[i]):
                        self._finish_req(req, active)
                        break
            else:
                slots = sorted(active.keys())
                B = len(slots)
                for i, s in enumerate(slots):
                    slot_arr[i] = s
                rc = self.engine.lib.qwen36_step_batch(
                    self.engine.handle, slot_arr, B, out_batch, cnt_batch
                )
                if rc != 0:
                    for s in list(slots):
                        req = active[s]
                        req.finished = True
                        self._finish_req(req, active)
                    continue
                for i, s in enumerate(slots):
                    req = active[s]
                    cnt = cnt_batch[i]
                    for k in range(cnt):
                        if self._emit_token(req, out_batch[i * 8 + k]):
                            self._finish_req(req, active)
                            break


class IncrementalThinkDecoder:
    def __init__(self, tok: Any, starts_in_think: bool):
        self.tok = tok
        self.in_think = starts_in_think
        self._think_buf: List[int] = []
        self._content_buf: List[int] = []
        self._think_parts: List[str] = []
        self._content_parts: List[str] = []

    @property
    def think_text(self) -> str:
        return "".join(self._think_parts)

    @property
    def content_text(self) -> str:
        return "".join(self._content_parts)

    def _step_buf(self, buf: List[int], parts: List[str], tok_id: int) -> str:
        buf.append(tok_id)
        s = self.tok.decode(buf, skip_special_tokens=True)
        if "\ufffd" in s and len(buf) < 6:
            return ""
        buf.clear()
        if s:
            parts.append(s)
        return s

    def push(self, tok_id: int) -> tuple[str, str]:
        if tok_id == TOK_THINK_OPEN:
            self.in_think = True
            return "", ""
        if tok_id == TOK_THINK_CLOSE:
            self.in_think = False
            return "", ""
        if self.in_think:
            return self._step_buf(self._think_buf, self._think_parts, tok_id), ""
        return "", self._step_buf(self._content_buf, self._content_parts, tok_id)


def create_app(model_dir: str, dylib_path: str, shader_path: str,
               dflash_dir: str, max_ctx: int, model_name: str) -> FastAPI:
    state: Dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        eng = Qwen36MetalLib(dylib_path, model_dir, shader_path, dflash_dir=dflash_dir, max_ctx=max_ctx)
        sched = Scheduler(eng, model_name)
        state["tok"] = tok
        state["eng"] = eng
        state["sched"] = sched
        state["model_name"] = model_name
        state["model_dir"] = model_dir
        yield
        sched.stop()
        eng.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "engine": "qwen36-35b-metal", "spec": state["eng"].stats()}

    @app.get("/stats")
    async def stats():
        return {"engine": "qwen36-35b-metal", "spec": state["eng"].stats()}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {"id": state["model_name"], "object": "model", "owned_by": "qwen36-35b-metal"},
                {"id": "ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit", "object": "model", "owned_by": "qwen36-35b-metal"},
            ],
        }

    def format_messages(messages: List[Dict[str, Any]], chat_template_kwargs: Optional[Dict[str, Any]],
                        tools: Optional[List[Any]], top_enable_thinking: Optional[bool] = None) -> tuple[List[int], bool]:
        tok = state["tok"]
        norm_msgs = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
            norm_msgs.append({"role": role, "content": content})
        kw = dict(chat_template_kwargs or {})
        if top_enable_thinking is not None and "enable_thinking" not in kw:
            kw["enable_thinking"] = bool(top_enable_thinking)
        enable_thinking = kw.pop("enable_thinking", True)
        if tools:
            kw["tools"] = tools
        prompt_str = tok.apply_chat_template(
            norm_msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking, **kw
        )
        ids = tok.encode(prompt_str, add_special_tokens=False)
        tail = ids[-4:] if len(ids) >= 4 else ids
        starts_in_think = (TOK_THINK_OPEN in tail and TOK_THINK_CLOSE not in tail)
        return ids, starts_in_think

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(status_code=400, detail="messages required")
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 2048)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95 if temperature > 0 else 1.0))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 0))
        seed = int(body.get("seed") or (time.time_ns() & 0xFFFFFFFFFFFF))
        stream = bool(body.get("stream", False))
        model_id = body.get("model") or state["model_name"]

        prompt_ids, starts_in_think = format_messages(
            messages, body.get("chat_template_kwargs"), body.get("tools"), body.get("enable_thinking")
        )
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        req = ActiveReq(
            req_id=req_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p, seed=seed,
            starts_in_think=starts_in_think, loop=loop, out_q=q,
        )
        state["sched"].submit(req)

        if not stream:
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            finish_reason = "length"
            usage = {}
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dec.push(payload)
                elif kind == "done":
                    finish_reason, usage = payload
                    break
                elif kind == "err":
                    raise HTTPException(status_code=500, detail=str(payload))
            msg: Dict[str, Any] = {"role": "assistant", "content": dec.content_text}
            if dec.think_text:
                msg["reasoning_content"] = dec.think_text
            return JSONResponse({
                "id": req_id, "object": "chat.completion", "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
            })

        async def sse_gen():
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            created = int(time.time())
            first = True
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dr, dc = dec.push(payload)
                    delta: Dict[str, Any] = {}
                    if first:
                        delta["role"] = "assistant"
                        first = False
                    if dr:
                        delta["reasoning_content"] = dr
                    if dc:
                        delta["content"] = dc
                    if delta:
                        chunk = {
                            "id": req_id, "object": "chat.completion.chunk",
                            "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                elif kind == "done":
                    finish_reason, usage = payload
                    chunk = {
                        "id": req_id, "object": "chat.completion.chunk",
                        "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break
                elif kind == "err":
                    yield f"data: {json.dumps({'error': str(payload)})}\n\n"
                    break

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body = await request.json()
        msgs = []
        sys_txt = body.get("system")
        if isinstance(sys_txt, str) and sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        elif isinstance(sys_txt, list):
            msgs.append({"role": "system", "content": "".join(p.get("text", "") for p in sys_txt if isinstance(p, dict))})
        for m in body.get("messages") or []:
            msgs.append(m)
        max_tokens = int(body.get("max_tokens", 1024))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95 if temperature > 0 else 1.0))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 0))
        model_id = body.get("model") or state["model_name"]
        stream = bool(body.get("stream", False))
        enable_thinking = bool((body.get("thinking") or {}).get("type") == "enabled")

        prompt_ids, starts_in_think = format_messages(msgs, {"enable_thinking": enable_thinking}, None)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req_id = f"msg_{uuid.uuid4().hex[:20]}"
        req = ActiveReq(
            req_id=req_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            seed=(time.time_ns() & 0xFFFFFFFFFFFF),
            starts_in_think=starts_in_think, loop=loop, out_q=q,
        )
        state["sched"].submit(req)

        if not stream:
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            finish_reason = "length"
            usage = {}
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dec.push(payload)
                elif kind == "done":
                    finish_reason, usage = payload
                    break
                elif kind == "err":
                    raise HTTPException(status_code=500, detail=str(payload))
            blocks = []
            if dec.think_text:
                blocks.append({"type": "thinking", "thinking": dec.think_text})
            blocks.append({"type": "text", "text": dec.content_text})
            return JSONResponse({
                "id": req_id, "type": "message", "role": "assistant", "model": model_id,
                "content": blocks,
                "stop_reason": "end_turn" if finish_reason == "stop" else "max_tokens",
                "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
            })

        async def anth_sse():
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            msg_start = {
                "type": "message_start",
                "message": {
                    "id": req_id, "type": "message", "role": "assistant", "model": model_id,
                    "content": [], "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            }
            yield f"event: message_start\ndata: {json.dumps(msg_start)}\n\n"
            block_idx = -1
            cur_type: Optional[str] = None
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dr, dc = dec.push(payload)
                    if dr:
                        if cur_type != "thinking":
                            if cur_type is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                            block_idx += 1
                            cur_type = "thinking"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_idx, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_idx, 'delta': {'type': 'thinking_delta', 'thinking': dr}})}\n\n"
                    if dc:
                        if cur_type != "text":
                            if cur_type is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                            block_idx += 1
                            cur_type = "text"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_idx, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_idx, 'delta': {'type': 'text_delta', 'text': dc}})}\n\n"
                elif kind == "done":
                    finish_reason, usage = payload
                    if cur_type is not None:
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                    stop_r = "end_turn" if finish_reason == "stop" else "max_tokens"
                    yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_r}, 'usage': {'output_tokens': usage.get('completion_tokens', 0)}})}\n\n"
                    yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                    break
                elif kind == "err":
                    yield f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'message': str(payload)}})}\n\n"
                    break

        return StreamingResponse(anth_sse(), media_type="text/event-stream")

    return app


def main():
    default_model = os.environ.get("MODEL_DIR") or os.environ.get("QWEN36_MODEL_DIR") or str(
        Path.home() / "models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit"
    )
    default_draft = os.environ.get("DRAFT_DIR") or os.environ.get("QWEN36_DFLASH_DIR") or ""
    p = argparse.ArgumentParser(
        description="Bare-metal Metal 4.1 + NAX OpenAI/Anthropic HTTP server for Qwen3.6-35B-A3B-4bit."
    )
    p.add_argument("--host", default=os.environ.get("HOST") or os.environ.get("QWEN36_HOST") or "0.0.0.0", help="Bind host")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT") or os.environ.get("QWEN36_PORT") or 8115), help="Bind port")
    p.add_argument("--model-dir", default=default_model, help="Path to target model weights directory")
    p.add_argument("--dflash-dir", "--draft-dir", dest="dflash_dir", default=default_draft, help="Path to DFlash2 drafter weights directory (optional)")
    p.add_argument("--max-ctx", type=int, default=int(os.environ.get("MAX_CTX") or os.environ.get("QWEN36_MAX_CTX") or 32768), help="Maximum context length")
    p.add_argument("--model-name", default=os.environ.get("MODEL_NAME") or os.environ.get("QWEN36_MODEL_NAME") or "qwen3.6-35b-a3b", help="Served model ID")
    p.add_argument("--dflash-tau", type=float, default=None, help="Override QWEN36_DFLASH_TAU confidence threshold")
    p.add_argument("--df-prune-v", type=int, default=None, help="Override QWEN36_DF_PRUNE_V draft vocab prune size")
    p.add_argument("--bayes-prune", type=int, default=None, help="Override QWEN36_BAYES_PRUNE mode (0=off, 1=c1, 2=c1+Ultra)")
    p.add_argument("--c4-bayes", type=int, default=None, help="Override QWEN36_C4_BAYES (0/1)")
    p.add_argument("--c4-verify-b", type=int, default=None, help="Override QWEN36_C4_VERIFY_B")
    p.add_argument("--disable-dflash", action="store_true", help="Disable DFlash2 and fall back to built-in MTP")
    args = p.parse_args()

    if args.dflash_tau is not None:
        os.environ["QWEN36_DFLASH_TAU"] = str(args.dflash_tau)
    if args.df_prune_v is not None:
        os.environ["QWEN36_DF_PRUNE_V"] = str(args.df_prune_v)
    if args.bayes_prune is not None:
        os.environ["QWEN36_BAYES_PRUNE"] = str(args.bayes_prune)
    if args.c4_bayes is not None:
        os.environ["QWEN36_C4_BAYES"] = str(args.c4_bayes)
    if args.c4_verify_b is not None:
        os.environ["QWEN36_C4_VERIFY_B"] = str(args.c4_verify_b)
    if args.disable_dflash:
        os.environ["QWEN36_DISABLE_DFLASH"] = "1"

    here = Path(__file__).resolve().parent
    shader_path = str(here / "build" / "qwen36.metallib") if (here / "build" / "qwen36.metallib").exists() else str(here / "metal" / "kernels_qwen36.metal")
    app = create_app(
        model_dir=args.model_dir,
        dylib_path=str(here / "build" / "libqwen36_metal.dylib"),
        shader_path=shader_path,
        dflash_dir=args.dflash_dir,
        max_ctx=args.max_ctx,
        model_name=args.model_name,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
