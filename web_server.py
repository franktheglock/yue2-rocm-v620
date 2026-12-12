#!/usr/bin/env python3
"""Suno-style Web UI & FastAPI server for YuE2-3B on AMD Radeon PRO V620 (gfx1030).

Features:
- Live SSE event stream (/api/events) so MCP / REST / UI generations pop up live in all browsers.
- Parallel AI album cover generation via LAN LLM (192.168.1.142:18081) + Qwen-Image 2.1 Turbo (192.168.1.142:8080).
"""
from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import gc
import hashlib
import html as html_lib
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from yue2_engine_proc import EngineProcess, EngineWorkerError  # engine runs in a child process (no torch/HIP here)

BASE_DIR = Path(__file__).resolve().parent
LIB_DIR = BASE_DIR / "library"
AUDIO_DIR = LIB_DIR / "audio"
COVERS_DIR = LIB_DIR / "covers"
UPLOADS_DIR = LIB_DIR / "uploads"
DOWNLOADS_DIR = LIB_DIR / "downloads"
DOWNLOAD_ARTIST = (os.environ.get("YUE2_DOWNLOAD_ARTIST") or "YuE2").strip() or "YuE2"
META_FILE = LIB_DIR / "songs.json"
SETTINGS_FILE = LIB_DIR / "settings.json"
USERS_FILE = LIB_DIR / "users.json"
WORKSPACES_FILE = LIB_DIR / "workspaces.json"
FOLDERS_FILE = LIB_DIR / "folders.json"
WEB_DIR = BASE_DIR / "web_ui"
REPORT_DIR = BASE_DIR / "report"

_DEFAULT_SETTINGS = {
    "llm_provider": os.environ.get("YUE2_COVER_LLM_PROVIDER", "openai").lower(),  # openai | openrouter | anthropic | ollama | opencode-go
    "llm_url": os.environ.get("YUE2_COVER_LLM_URL", "").rstrip("/"),
    "llm_model": os.environ.get("YUE2_COVER_LLM_MODEL", "maple-cpu"),
    "llm_api_key": os.environ.get("YUE2_COVER_LLM_API_KEY", "") or os.environ.get("OPENCODE_API_KEY", ""),
    "llm_max_tokens": int(os.environ.get("YUE2_COVER_LLM_MAX_TOKENS", "4096")),
    "img_provider": os.environ.get("YUE2_COVER_IMG_PROVIDER", "sdapi").lower(),   # sdapi | openai | openrouter | fal
    "img_url": os.environ.get("YUE2_COVER_IMG_URL", "").rstrip("/"),
    "img_model": os.environ.get("YUE2_COVER_IMG_MODEL", "qwen-image-2.1-turbo"),
    "img_api_key": os.environ.get("YUE2_COVER_IMG_API_KEY", ""),
    "img_steps": int(os.environ.get("YUE2_COVER_IMG_STEPS", "6")),
    "img_cfg": float(os.environ.get("YUE2_COVER_IMG_CFG", "1.0")),
    "img_size": int(os.environ.get("YUE2_COVER_IMG_SIZE", "768")),
    # Model-router coordination (llama.cpp router / Hermes Console): free shared GPU VRAM before each generation
    "unload_enabled": os.environ.get("YUE2_UNLOAD_ENABLED", "1") not in ("0", "false", "False", ""),
    "unload_url": os.environ.get("YUE2_UNLOAD_URL", "http://127.0.0.1:8084").rstrip("/"),
    # Reverse direction: release YuE2's own VRAM while the router has a model loading/loaded
    "yield_enabled": os.environ.get("YUE2_YIELD_ENABLED", "1") not in ("0", "false", "False", ""),
}

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
COVERS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
WEB_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="YuE2 Studio — ROCm")
if REPORT_DIR.is_dir():
    app.mount("/report", StaticFiles(directory=str(REPORT_DIR), html=True), name="report")
app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")
app.mount("/covers", StaticFiles(directory=str(COVERS_DIR)), name="covers")

_engine: Optional[EngineProcess] = None
_engine_booted = False
_gpu_lock = threading.Lock()
_cover_lock = threading.Lock()
_meta_lock = threading.Lock()
_settings_lock = threading.Lock()
_export_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_analyses: dict[str, dict] = {}
_songs: list[dict] = []


def _load_settings() -> dict:
    cfg = dict(_DEFAULT_SETTINGS)
    if SETTINGS_FILE.is_file():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k in cfg:
                    if k in saved and saved[k] is not None:
                        cfg[k] = saved[k]
        except Exception as exc:
            print(f"[settings] failed to read {SETTINGS_FILE}: {exc}", flush=True)
    return cfg


_settings: dict = _load_settings()


def _get_settings() -> dict:
    with _settings_lock:
        return dict(_settings)


def _save_settings(cfg: dict):
    with _settings_lock:
        _settings.clear()
        _settings.update(cfg)
        SETTINGS_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


DEFAULT_USER_ID = "default"
DEFAULT_WORKSPACE_ID = "default"


def _load_json_list(path: Path) -> list[dict]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
    except Exception as exc:
        print(f"[library] failed to read {path}: {exc}", flush=True)
    return []


def _save_json_list(path: Path, items: list[dict]):
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


_users: list[dict] = []
_workspaces: list[dict] = []
_folders: list[dict] = []


def _ensure_default_user():
    global _users
    if not any(u.get("id") == DEFAULT_USER_ID for u in _users):
        _users.insert(0, {
            "id": DEFAULT_USER_ID,
            "name": "Guest",
            "created_at": time.time(),
        })
        _save_json_list(USERS_FILE, _users)


def _load_users() -> list[dict]:
    global _users
    _users = _load_json_list(USERS_FILE)
    if not _users:
        _users = []
    _ensure_default_user()
    return _users


def _valid_user_id(uid: Optional[str]) -> str:
    if uid and any(u.get("id") == uid for u in _users):
        return uid
    return DEFAULT_USER_ID


def _ensure_default_workspace():
    global _workspaces
    if not any(w.get("id") == DEFAULT_WORKSPACE_ID for w in _workspaces):
        _workspaces.insert(0, {
            "id": DEFAULT_WORKSPACE_ID,
            "name": "My Workspace",
            "user_id": DEFAULT_USER_ID,
            "created_at": time.time(),
        })
        _save_json_list(WORKSPACES_FILE, _workspaces)


def _load_workspaces() -> list[dict]:
    global _workspaces
    _workspaces = _load_json_list(WORKSPACES_FILE)
    if not _workspaces:
        _workspaces = []
    migrated = False
    for w in _workspaces:
        if "user_id" not in w or not w.get("user_id"):
            w["user_id"] = DEFAULT_USER_ID
            migrated = True
    _ensure_default_workspace()
    if migrated:
        try:
            _save_json_list(WORKSPACES_FILE, _workspaces)
        except Exception:
            pass
    return _workspaces


def _load_folders() -> list[dict]:
    global _folders
    _folders = _load_json_list(FOLDERS_FILE)
    return _folders


def _valid_workspace_id(wid: Optional[str], user_id: Optional[str] = None) -> str:
    if wid:
        for w in _workspaces:
            if w.get("id") == wid and (user_id is None or (w.get("user_id") or DEFAULT_USER_ID) == user_id):
                return wid
    # fall back to first workspace of this user, else global default
    if user_id:
        for w in _workspaces:
            if (w.get("user_id") or DEFAULT_USER_ID) == user_id:
                return w["id"]
    if any(w.get("id") == DEFAULT_WORKSPACE_ID for w in _workspaces):
        return DEFAULT_WORKSPACE_ID
    return _workspaces[0]["id"] if _workspaces else DEFAULT_WORKSPACE_ID


def _valid_folder_id(fid: Optional[str], workspace_id: str) -> Optional[str]:
    if not fid:
        return None
    for f in _folders:
        if f.get("id") == fid and f.get("workspace_id") == workspace_id:
            return fid
    return None


def _resolve_scope(
    user_id: Optional[str],
    workspace_id: Optional[str],
    folder_id: Optional[str] = None,
) -> tuple[str, str, Optional[str]]:
    """Resolve (user_id, workspace_id, folder_id), inferring user_id from workspace_id when omitted."""
    if workspace_id:
        ws = next((w for w in _workspaces if w.get("id") == workspace_id), None)
        if ws is not None:
            ws_owner = _valid_user_id(ws.get("user_id"))
            if not user_id:
                wid = ws["id"]
                return ws_owner, wid, _valid_folder_id(folder_id, wid)
            uid = _valid_user_id(user_id)
            if ws_owner == uid:
                wid = ws["id"]
                return uid, wid, _valid_folder_id(folder_id, wid)
            wid = _valid_workspace_id(None, uid)
            return uid, wid, _valid_folder_id(folder_id, wid)
    uid = _valid_user_id(user_id)
    wid = _valid_workspace_id(workspace_id, uid)
    return uid, wid, _valid_folder_id(folder_id, wid)


def _get_opencode_session() -> str:
    """Stable x-opencode-session id for OpenCode Go routing/prompt-caching.

    OpenCode Go requires an `x-opencode-session` header with one stable ID per
    conversation (see https://opencode.ai/docs/go). We keep one persistent ID
    per studio install for background calls (auto-titling), and callers may pass
    their own (job_id / compose session) for per-song conversations.
    """
    cfg = _get_settings()
    sid = (cfg.get("opencode_session") or "").strip()
    if not sid:
        sid = f"yue2-{uuid.uuid4().hex[:12]}"
        cfg["opencode_session"] = sid
        try:
            _save_settings(cfg)
        except Exception:
            pass
    return sid

_event_loop: Optional[asyncio.AbstractEventLoop] = None
_subscribers: set[asyncio.Queue] = set()
_shutdown_event: Optional[asyncio.Event] = None
_shutting_down = False
_stop_watcher = threading.Event()


def _signal_shutdown():
    """Wake and drain all SSE subscribers and background loops on server shutdown."""
    global _shutting_down
    if _shutting_down:
        return
    _shutting_down = True
    _stop_watcher.set()
    loop = _event_loop
    if loop is not None and not loop.is_closed():
        def _drain():
            if _shutdown_event is not None:
                _shutdown_event.set()
            for q in list(_subscribers):
                try:
                    q.put_nowait(None)
                except asyncio.QueueFull:
                    try:
                        q.get_nowait()
                        q.put_nowait(None)
                    except Exception:
                        pass
            _subscribers.clear()

        try:
            loop.call_soon_threadsafe(_drain)
        except RuntimeError:
            pass

GRADIENTS = [
    ["#ff5e62", "#ff9966"],
    ["#8b5cf6", "#ec4899"],
    ["#06b6d4", "#3b82f6"],
    ["#f59e0b", "#ef4444"],
    ["#10b981", "#06b6d4"],
    ["#6366f1", "#a855f7"],
    ["#f43f5e", "#fb923c"],
    ["#14b8a6", "#6366f1"],
]


def _broadcast(event_type: str, data: dict):
    """Push an SSE event to all connected browsers (thread-safe)."""
    if _shutting_down or _event_loop is None or _event_loop.is_closed() or not _subscribers:
        return
    msg = f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def _put():
        dead = []
        for q in list(_subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            _subscribers.discard(q)

    try:
        _event_loop.call_soon_threadsafe(_put)
    except RuntimeError:
        pass


def _load_songs() -> list[dict]:
    if META_FILE.exists():
        try:
            songs = json.loads(META_FILE.read_text(encoding="utf-8"))
        except Exception:
            songs = []
        # Backfill multi-user + multi-workspace fields on old libraries.
        migrated = False
        for s in songs:
            if "user_id" not in s or not s.get("user_id"):
                # Derive from workspace owner when possible.
                wid = s.get("workspace_id")
                owner = next((w.get("user_id") for w in _workspaces if w.get("id") == wid and w.get("user_id")), None)
                s["user_id"] = owner or DEFAULT_USER_ID
                migrated = True
            if "workspace_id" not in s or not s.get("workspace_id"):
                s["workspace_id"] = DEFAULT_WORKSPACE_ID
                migrated = True
            if "folder_id" not in s:
                s["folder_id"] = None
                migrated = True
        if migrated:
            try:
                META_FILE.write_text(json.dumps(songs, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        return songs
    seeded = []
    seed_specs = [
        ("Electric in the Rain (Full ABC CoT)", "v620_w4_cot_full_5mid.flac", "full", 5, "midpoint", 32.19, 120.0),
        ("Electric in the Rain (Sub-30s Fast)", "v620_fp16_8mid.flac", "off", 8, "midpoint", 25.41, 120.0),
        ("Electric in the Rain (Studio 32-step)", "v620_fp16_32mid.flac", "off", 32, "midpoint", 55.44, 120.0),
    ]
    for idx, (title, fname, cot, steps, method, e2e, dur) in enumerate(seed_specs):
        src = REPORT_DIR / "audio" / fname
        if src.exists():
            dst = AUDIO_DIR / fname
            if not dst.exists():
                shutil.copy2(src, dst)
            seeded.append({
                "id": f"seed-{idx+1}",
                "title": title,
                "style": "Upbeat synth-pop, energetic female vocal, shimmering analog synths, punchy drum machine, driving bassline, 120 BPM",
                "lyrics": "[Verse 1]\nNeon lights flicker on the midnight street\nStatic in the air and a steady heartbeat\n...\n[Chorus]\nWe are electric in the pouring rain\nDancing through the fire, breaking every chain",
                "cot": cot,
                "seed": 831001,
                "ode_steps": steps,
                "ode_method": method,
                "audio_seconds": dur,
                "e2e_seconds": e2e,
                "audio_url": f"/audio/{fname}",
                "cover_url": None,
                "cover_prompt": None,
                "abc": None,
                "workspace_id": DEFAULT_WORKSPACE_ID,
                "folder_id": None,
                "gradient": GRADIENTS[idx % len(GRADIENTS)],
                "created_at": time.time() - (len(seed_specs) - idx) * 60,
            })
    _save_songs(seeded)
    return seeded


def _save_songs(songs: list[dict]):
    with _meta_lock:
        META_FILE.write_text(json.dumps(songs, indent=2, ensure_ascii=False), encoding="utf-8")


def _unload_external_models() -> list[str]:
    """Unload every model currently loaded on the user's model-router API (e.g. :8084) to free shared VRAM.

    Works with llama.cpp router mode (/v1/models with status.value, POST /models/unload) and Hermes Console
    (/api/status, POST /api/models/<id>/unload). Never raises; returns the list of unloaded model ids.
    """
    cfg = _get_settings()
    base = (cfg.get("unload_url") or "").rstrip("/")
    if not cfg.get("unload_enabled") or not base:
        return []
    unloaded: list[str] = []
    try:
        with httpx.Client(timeout=15.0) as c:
            loaded: list[str] = []
            try:
                r = c.get(f"{base}/v1/models")
                if r.status_code == 200:
                    for m in r.json().get("data", []):
                        st = (m.get("status") or {}).get("value", "")
                        if st in ("loaded", "loading"):
                            loaded.append(m["id"])
            except Exception:
                pass
            if not loaded:
                try:
                    r = c.get(f"{base}/api/status")
                    if r.status_code == 200:
                        for m in r.json().get("loaded_models", []):
                            loaded.append(m["id"] if isinstance(m, dict) else str(m))
                except Exception:
                    pass
            for mid in loaded:
                ok = False
                try:
                    r = c.post(f"{base}/models/unload", json={"model": mid})
                    ok = r.status_code < 300
                except Exception:
                    pass
                if not ok:
                    try:
                        r = c.post(f"{base}/api/models/{mid}/unload")
                        ok = r.status_code < 300
                    except Exception:
                        pass
                if ok:
                    unloaded.append(mid)
            if unloaded:
                time.sleep(1.5)  # give the driver a moment to release VRAM
        if unloaded:
            print(f"[unload] freed external models on {base}: {unloaded}", flush=True)
    except Exception as exc:
        print(f"[unload] failed ({exc})", flush=True)
    return unloaded


def _call_llm(sys_msg: str, user_msg: str, max_tokens: Optional[int] = None, session_id: Optional[str] = None) -> Optional[str]:
    """Call the configured LLM provider (openai-compat / openrouter / anthropic / ollama / opencode-go)."""
    cfg = _get_settings()
    prov = (cfg["llm_provider"] or "openai").lower().replace("_", "-")
    api_key = cfg["llm_api_key"] or ""
    model = cfg["llm_model"] or ""
    toks = int(max_tokens if max_tokens is not None else cfg.get("llm_max_tokens", 4096))
    effective_url = (cfg["llm_url"] or "").rstrip("/")
    if prov in ("opencode-go", "opencode", "opencode-go-zen", "zen"):
        # OpenCode Go managed-inference API (subscription, no per-token billing).
        # Base URL: https://opencode.ai/zen/go/v1  (OpenAI-compatible chat completions)
        # Requires: Authorization: Bearer <OPENCODE_API_KEY> + x-opencode-session header
        #   + a real User-Agent (not a generic SDK name). See https://opencode.ai/docs/go
        if not effective_url:
            effective_url = "https://opencode.ai/zen/go/v1"
    if not effective_url and prov == "openrouter" and api_key:
        effective_url = "https://openrouter.ai/api/v1"
    elif not effective_url and prov == "anthropic" and api_key:
        effective_url = "https://api.anthropic.com"
    elif not effective_url and prov == "openai" and api_key:
        effective_url = "https://api.openai.com/v1"
    if not effective_url:
        return None
    try:
        with httpx.Client(timeout=60.0) as c:
            if prov == "anthropic":
                headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
                endpoint = effective_url if effective_url.endswith("/messages") else f"{effective_url}/v1/messages"
                r = c.post(
                    endpoint,
                    headers=headers,
                    json={
                        "model": model,
                        "max_tokens": toks,
                        "system": sys_msg,
                        "messages": [{"role": "user", "content": user_msg}],
                    },
                )
                r.raise_for_status()
                txt = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip()
            elif prov == "ollama":
                endpoint = effective_url if effective_url.endswith("/chat") else f"{effective_url}/api/chat"
                r = c.post(
                    endpoint,
                    json={
                        "model": model,
                        "stream": False,
                        "options": {"num_predict": toks},
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_msg},
                        ],
                    },
                )
                r.raise_for_status()
                txt = (r.json().get("message") or {}).get("content", "").strip()
            else:
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                if prov == "openrouter":
                    headers.update({"HTTP-Referer": "https://github.com/franktheglock/yue2-rocm-v620", "X-Title": "YuE2 Studio"})
                if prov in ("opencode-go", "opencode", "opencode-go-zen", "zen"):
                    # Required by OpenCode Go: stable per-conversation session id
                    # for routing/prompt-caching, plus a non-generic User-Agent.
                    headers["x-opencode-session"] = session_id or _get_opencode_session()
                    headers["User-Agent"] = "YuE2-Studio/1.0"
                    headers["Content-Type"] = "application/json"
                # Accept all known Go base URLs:
                #   https://opencode.ai/zen/go/v1  ->  .../v1/chat/completions
                #   https://opencode.ai/zen/go     ->  .../go/v1/chat/completions
                #   https://opencode.ai/inference/go -> .../go/v1/chat/completions
                if effective_url.endswith("/chat/completions"):
                    endpoint = effective_url
                elif effective_url.rstrip("/").endswith("/v1"):
                    endpoint = f"{effective_url}/chat/completions"
                elif "/inference/go" in effective_url:
                    endpoint = f"{effective_url.rstrip('/')}/v1/chat/completions"
                elif "/zen/go" in effective_url:
                    endpoint = f"{effective_url.rstrip('/')}/v1/chat/completions" if effective_url.rstrip("/").endswith("/go") else f"{effective_url}/v1/chat/completions"
                else:
                    endpoint = f"{effective_url}/chat/completions" if effective_url.endswith("/v1") else f"{effective_url}/v1/chat/completions"
                body = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.8,
                }
                # No max_tokens and thinking left on: local models (lfm3-vl-2b on resolute) reason before answering.
                if prov != "openai" or "openai.com" in effective_url or "openrouter.ai" in effective_url:
                    body["max_tokens"] = toks
                r = c.post(endpoint, headers=headers, json=body)
                r.raise_for_status()
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if "</think>" in txt:
                txt = txt.split("</think>", 1)[1].strip()
            return txt or None
    except Exception as exc:
        print(f"[llm:{prov}] failed ({exc})", flush=True)
        return None


def _craft_song_title(style: str, lyrics: str, session_id: Optional[str] = None, instrumental: bool = False) -> str:
    """Ask the configured LLM for a short, evocative song title from style & lyrics."""
    snippet = (lyrics or "").strip()[:500]
    body = f"Style: {style}\nType: Instrumental track (no vocals)" if (instrumental or not snippet) else f"Style: {style}\nLyrics:\n{snippet}"
    txt = _call_llm(
        sys_msg=(
            "You are a music producer naming a song. Given the musical style and lyrics (or instrumental feel), "
            "output a single short, memorable song title (2 to 5 words). "
            "No quotes, no punctuation at the end, no explanation — output ONLY the title."
        ),
        user_msg=body,
        session_id=session_id,
    )
    if txt:
        cleaned = txt.splitlines()[0].strip().strip("\"'`*_.,:;!?").strip()
        if cleaned:
            return cleaned[:80]
    return "Untitled Track"


def _craft_cover_prompt(title: str, style: str, lyrics: str, session_id: Optional[str] = None, instrumental: bool = False) -> str:
    """Ask the configured LLM provider (openai-compat / openrouter / anthropic / ollama / opencode-go) for an album cover prompt."""
    snippet = (lyrics or "").strip()[:500]
    fallback = f"Artistic vinyl album cover art inspired by {style}, mood of '{title}', atmospheric lighting, rich texture, no text, no letters, no watermark"
    body = f"Title: {title}\nStyle: {style}\nType: Instrumental track (no vocals)" if (instrumental or not snippet) else f"Title: {title}\nStyle: {style}\nLyrics:\n{snippet}"
    txt = _call_llm(
        sys_msg=(
            "You are an album cover art director. Given a song's title, musical style, and lyrics (or instrumental mood), "
            "write a single concise visual image-generation prompt (2-3 sentences max) for a striking "
            "square album cover. Focus on composition, color palette, lighting, and artistic medium. "
            "Never include text, words, logos, or typography in the image. Output ONLY the prompt."
        ),
        user_msg=body,
        session_id=session_id,
    )
    return txt or fallback


def _extract_b64_image(data: dict) -> Optional[str]:
    raw = None
    if isinstance(data.get("images"), list) and data["images"]:
        raw = data["images"][0]
    elif data.get("image"):
        raw = data["image"]
    elif isinstance(data.get("data"), list) and data["data"]:
        raw = data["data"][0].get("b64_json") or data["data"][0].get("image")
    if not raw or not isinstance(raw, str):
        return None
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    return raw


def _decode_or_fetch_image(c: httpx.Client, val: str) -> Optional[bytes]:
    if not val or not isinstance(val, str):
        return None
    if val.startswith("data:") and "," in val:
        return base64.b64decode(val.split(",", 1)[1])
    if val.startswith("http://") or val.startswith("https://"):
        r = c.get(val)
        r.raise_for_status()
        return r.content
    return base64.b64decode(val)


def _generate_cover_image(song_id: str, prompt: str) -> Optional[str]:
    """Call configured image provider (sdapi | openai | openrouter | fal) and save PNG."""
    cfg = _get_settings()
    prov = (cfg["img_provider"] or "sdapi").lower()
    api_key = cfg["img_api_key"] or ""
    model = cfg["img_model"] or ""
    size = int(cfg.get("img_size", 768))
    steps = int(cfg.get("img_steps", 6))
    cfg_scale = float(cfg.get("img_cfg", 1.0))
    effective_url = (cfg["img_url"] or "").rstrip("/")
    if not effective_url and prov == "openrouter" and api_key:
        effective_url = "https://openrouter.ai/api/v1"
    elif not effective_url and prov == "fal" and api_key:
        effective_url = "https://fal.run"
    elif not effective_url and prov == "openai" and api_key:
        effective_url = "https://api.openai.com/v1"
    if not effective_url:
        return None
    try:
        with _cover_lock:
            with httpx.Client(timeout=180.0, follow_redirects=True) as c:
                img_bytes: Optional[bytes] = None

                if prov == "openrouter":
                    headers = {
                        "Authorization": f"Bearer {api_key}",
                        "HTTP-Referer": "https://github.com/franktheglock/yue2-rocm-v620",
                        "X-Title": "YuE2 Studio",
                    }
                    endpoint = effective_url if effective_url.endswith("/chat/completions") else (
                        f"{effective_url}/chat/completions" if effective_url.endswith("/v1") else f"{effective_url}/v1/chat/completions"
                    )
                    r = c.post(
                        endpoint,
                        headers=headers,
                        json={
                            "model": model,
                            "modalities": ["image", "text"],
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    r.raise_for_status()
                    msg = (r.json().get("choices") or [{}])[0].get("message") or {}
                    imgs = msg.get("images") or []
                    if imgs:
                        first = imgs[0]
                        src = first.get("image_url", {}).get("url") if isinstance(first, dict) else first
                        img_bytes = _decode_or_fetch_image(c, src)
                    elif isinstance(msg.get("content"), list):
                        for part in msg["content"]:
                            if isinstance(part, dict) and part.get("type") == "image_url":
                                img_bytes = _decode_or_fetch_image(c, part.get("image_url", {}).get("url"))
                                if img_bytes:
                                    break

                elif prov == "fal":
                    headers = {"Authorization": f"Key {api_key}"}
                    model_slug = model.lstrip("/")
                    endpoint = effective_url if model_slug in effective_url else f"{effective_url}/{model_slug}"
                    r = c.post(
                        endpoint,
                        headers=headers,
                        json={
                            "prompt": prompt,
                            "image_size": {"width": size, "height": size},
                            "num_images": 1,
                        },
                    )
                    r.raise_for_status()
                    payload = r.json()
                    imgs = payload.get("images") or []
                    if imgs:
                        first = imgs[0]
                        src = first.get("url") if isinstance(first, dict) else first
                        img_bytes = _decode_or_fetch_image(c, src)
                    elif isinstance(payload.get("image"), dict) and payload["image"].get("url"):
                        img_bytes = _decode_or_fetch_image(c, payload["image"]["url"])

                elif prov == "openai":
                    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                    endpoint = effective_url if effective_url.endswith("/images/generations") else (
                        f"{effective_url}/images/generations" if effective_url.endswith("/v1") else f"{effective_url}/v1/images/generations"
                    )
                    r = c.post(
                        endpoint,
                        headers=headers,
                        json={
                            "model": model,
                            "prompt": prompt,
                            "n": 1,
                            "size": f"{size}x{size}",
                            "response_format": "b64_json",
                        },
                    )
                    r.raise_for_status()
                    payload = r.json()
                    b64 = _extract_b64_image(payload)
                    if b64:
                        img_bytes = base64.b64decode(b64)
                    else:
                        img_url = (payload.get("data") or [{}])[0].get("url")
                        img_bytes = _decode_or_fetch_image(c, img_url)

                else:
                    # Automatic1111 / Forge / sd.cpp / Qwen-Image SDAPI (/sdapi/v1/txt2img)
                    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                    endpoint = effective_url if effective_url.endswith("/txt2img") else f"{effective_url}/sdapi/v1/txt2img"
                    r = c.post(
                        endpoint,
                        headers=headers,
                        json={
                            "model": model,
                            "prompt": prompt,
                            "width": size,
                            "height": size,
                            "steps": steps,
                            "cfg_scale": cfg_scale,
                            "seed": -1,
                            "vae_tiling_params": {
                                "enabled": True,
                                "tile_size_w": 512,
                                "tile_size_h": 512,
                                "target_overlap": 0.5,
                            },
                        },
                    )
                    r.raise_for_status()
                    b64 = _extract_b64_image(r.json())
                    if b64:
                        img_bytes = base64.b64decode(b64)

                if not img_bytes:
                    print(f"[cover-img:{prov}] empty image payload", flush=True)
                    return None
                out = COVERS_DIR / f"{song_id}.png"
                out.write_bytes(img_bytes)
                return f"/covers/{song_id}.png"
    except Exception as exc:
        print(f"[cover-img:{prov}] failed: {exc}", flush=True)
        return None


def _run_cover_pipeline(song_id: str, title: str, style: str, lyrics: str, custom_prompt: Optional[str], shared_result: Optional[dict] = None, session_id: Optional[str] = None, instrumental: bool = False):
    prompt = custom_prompt.strip() if custom_prompt and custom_prompt.strip() else _craft_cover_prompt(title, style, lyrics, session_id=session_id or song_id, instrumental=instrumental)
    cover_url = _generate_cover_image(song_id, prompt)
    if shared_result is not None:
        shared_result["cover_prompt"] = prompt
        shared_result["cover_url"] = cover_url
    if cover_url:
        # Pop the cover art into the live generating track card immediately!
        job = _jobs.get(song_id)
        if job and job["status"] in ("queued", "running"):
            job["cover_url"] = cover_url
            job["cover_prompt"] = prompt
            job["elapsed_seconds"] = round(time.time() - job["started_at"], 1)
            _broadcast("job_update", {"job": dict(job)})
        # Update song in library if it has already been added!
        updated_song = None
        for s in _songs:
            if s["id"] == song_id:
                s["cover_url"] = cover_url
                s["cover_prompt"] = prompt
                updated_song = s
                break
        if updated_song is not None:
            _save_songs(_songs)
            _broadcast("song_updated", {"song": updated_song})


def _router_busy() -> bool:
    """True if the model router (:8084) has any model loading or loaded."""
    cfg = _get_settings()
    base = (cfg.get("unload_url") or "").rstrip("/")
    if not base:
        return False
    try:
        with httpx.Client(timeout=3.0) as c:
            r = c.get(f"{base}/v1/models")
            if r.status_code == 200:
                for m in r.json().get("data", []):
                    if (m.get("status") or {}).get("value", "") in ("loaded", "loading"):
                        return True
                return False
            r = c.get(f"{base}/api/status")
            if r.status_code == 200:
                return bool(r.json().get("loaded_models"))
    except Exception:
        pass
    return False


_GPU_ERROR_MARKERS = (
    "hiperror",
    "hip error",
    "illegal memory access",
    "illegal address",
    "cuda error",
    "device-side assert",
    "out of memory",
    "acceleratorerror",
    "cudacachingallocator",
    "rocm",
)


def _is_gpu_error(exc: BaseException) -> bool:
    """Return True if exc (or its cause/context) looks like a HIP/CUDA/GPU fault."""
    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = f"{type(cur).__name__}: {cur}".lower()
        if any(m in text for m in _GPU_ERROR_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _release_engine() -> bool:
    """Free all of YuE2's VRAM by stopping the engine worker process. Caller must hold _gpu_lock.

    The engine lives in a child process (yue2_engine_proc.py); when it exits the kernel tears down
    its whole HIP context, so nothing stays reserved (unlike an in-process del + empty_cache)."""
    global _engine
    eng = _engine
    if eng is None:
        return False
    _engine = None
    held_gb = eng.vram_bytes() / 1e9
    rc = eng.close()
    print(f"[yield] released YuE2 engine (worker pid {eng.pid} exited rc={rc}, freed {held_gb:.2f} GB VRAM)", flush=True)
    _broadcast("engine_state", {"loaded": False})
    return True


def _recover_gpu_engine(reason: str) -> tuple[bool, str]:
    """Drop a poisoned engine after a GPU error. Caller must hold _gpu_lock. Returns (recovered, status_message).

    Stopping the worker process discards its HIP context entirely, so the next job always starts on a
    fresh one; the web server itself never touches the GPU and cannot be poisoned."""
    global _engine
    print(f"[gpu-recovery] resetting engine after GPU error: {reason}", flush=True)
    eng = _engine
    _engine = None
    if eng is not None:
        eng.close(timeout=10)
    _broadcast("engine_state", {"loaded": False, "gpu_reset": True, "recovered": True})
    return True, "GPU reset, retry"


def _drop_dead_engine() -> bool:
    """Forget an engine worker that exited on its own (crash, OOM kill). Caller must hold _gpu_lock."""
    global _engine
    eng = _engine
    if eng is None or eng.alive():
        return False
    _engine = None
    rc = eng.close(timeout=1)
    print(f"[yield] engine worker pid {eng.pid} is gone (rc={rc}); marked unloaded", flush=True)
    _broadcast("engine_state", {"loaded": False})
    return True


def _ensure_engine(model: str = "yue2"):
    """Lazily (re)start the engine worker for the requested model. Caller must hold _gpu_lock."""
    global _engine, _engine_booted, _engine_needs_reload
    want = "ace-flash" if model == "ace-flash" else "yue2"
    if _engine_needs_reload:
        _engine_needs_reload = False
        _release_engine()  # pick up a model (e.g. the instrumental LoRA) downloaded mid-job
    _drop_dead_engine()
    if _engine is not None and getattr(_engine, "engine_name", "yue2") != want:
        print(f"[engine] switching model {_engine.engine_name} -> {want}...", flush=True)
        _release_engine()
    if _engine is None:
        _engine = EngineProcess(ar_quant="w4", engine_name=want)
        _engine_booted = True
        print(
            f"[yield] {want} engine reloaded in {_engine.load_seconds:.2f}s "
            f"(worker pid {_engine.pid}, model load {_engine.engine_load_seconds:.2f}s)",
            flush=True,
        )
        _broadcast("engine_state", {"loaded": True, "model": want})
    return _engine


def _yield_watcher():
    """When a request hits the router (model loading/loaded) and we're idle, hand the GPU over."""
    while not _stop_watcher.wait(1.0):
        try:
            cfg = _get_settings()
            if not cfg.get("yield_enabled") or _engine is None:
                continue
            if (
                _gpu_lock.locked()
                or any(j["status"] in ("queued", "running") for j in _jobs.values())
                or any(a["status"] in ("queued", "running") for a in _analyses.values())
            ):
                continue
            if not _router_busy():
                continue
            if _gpu_lock.acquire(blocking=False):
                try:
                    if (
                        any(j["status"] in ("queued", "running") for j in _jobs.values())
                        or any(a["status"] in ("queued", "running") for a in _analyses.values())
                    ):
                        continue
                    _release_engine()
                finally:
                    _gpu_lock.release()
        except Exception as exc:
            print(f"[yield] watcher error: {exc}", flush=True)


@asynccontextmanager
async def _lifespan(app_instance: FastAPI):
    global _engine, _engine_booted, _songs, _event_loop, _shutdown_event, _shutting_down
    _shutting_down = False
    _stop_watcher.clear()
    _event_loop = asyncio.get_running_loop()
    _shutdown_event = asyncio.Event()
    _load_users()
    _load_workspaces()
    _load_folders()
    _songs = _load_songs()
    if os.environ.get("YUE2_SKIP_ENGINE_LOAD", "1") != "0":
        _engine_booted = True
        print("YuE2 engine set to lazy-load on first generation (0 VRAM on startup).", flush=True)
    else:
        print("Loading YuE2-3B + YuE2-Vae on V620 (ar_quant=w4)...", flush=True)
        _engine = await asyncio.to_thread(EngineProcess, ar_quant="w4")
        _engine_booted = True
        print(f"Engine ready in {_engine.load_seconds:.2f}s!", flush=True)
    threading.Thread(target=_yield_watcher, daemon=True).start()
    try:
        yield
    finally:
        _signal_shutdown()
        eng = _engine
        if eng is not None:
            _engine = None
            await asyncio.to_thread(eng.close, 5)


app.router.lifespan_context = _lifespan


class GenerateRequest(BaseModel):
    model: str = Field(default="yue2")
    title: str = Field(default="")
    style: str = Field(..., min_length=1)
    lyrics: str = Field(default="")
    cot: str = Field(default="full")
    ode_steps: int = Field(default=8, ge=1, le=64)
    ode_method: str = Field(default="midpoint")
    duration_seconds: Optional[int] = Field(default=None, ge=15, le=600)
    seed: Optional[int] = None
    abc: Optional[str] = None
    cover_prompt: Optional[str] = None
    generate_cover: bool = Field(default=True)
    instrumental: bool = Field(default=False)
    source: str = Field(default="ui")
    user_id: Optional[str] = Field(default=None)
    workspace_id: Optional[str] = Field(default=None)
    folder_id: Optional[str] = Field(default=None)

    @field_validator("style")
    @classmethod
    def _require_non_blank_style_gen(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Style cannot be empty")
        return v

    @model_validator(mode="after")
    def _require_lyrics_unless_instrumental(self):
        if self.model != "ace-flash" and not self.instrumental and (not self.lyrics or not self.lyrics.strip()):
            raise ValueError("Lyrics cannot be empty unless instrumental=True")
        return self


class RemixRequest(BaseModel):
    model: str = Field(default="yue2")
    style: str = Field(..., min_length=1)
    lyrics: Optional[str] = None
    title: Optional[str] = None
    cot: str = Field(default="full")
    ode_steps: int = Field(default=8, ge=1, le=64)
    ode_method: str = Field(default="midpoint")
    duration_seconds: Optional[int] = Field(default=None, ge=15, le=600)
    seed: Optional[int] = None
    reuse_abc: bool = Field(default=True)
    strip_chords: bool = Field(default=False)
    cover_prompt: Optional[str] = None
    generate_cover: bool = Field(default=True)
    instrumental: bool = Field(default=False)
    user_id: Optional[str] = Field(default=None)
    workspace_id: Optional[str] = Field(default=None)
    folder_id: Optional[str] = Field(default=None)

    @field_validator("style")
    @classmethod
    def _require_non_blank_style(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Style cannot be empty")
        return v


def _strip_abc_chords(abc: str) -> str:
    """Drop chord symbols (quoted strings) from ABC music lines without touching header metadata."""
    out_lines = []
    for line in abc.splitlines():
        s = line.lstrip()
        if not s or s.startswith("%") or re.match(r"^[A-Za-z]:", s):
            out_lines.append(line)
        else:
            out_lines.append(re.sub(r'"[^"]*"', "", line))
    return "\n".join(out_lines)


_INST_SECTION_RE = re.compile(
    r"^\[(intro|verse|pre-chorus|chorus|bridge|outro)(?:\s+(\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}))?\]$",
    re.I,
)
_INST_NUMBERED_RE = re.compile(
    r"^\[(intro|verse|pre-chorus|chorus|bridge|outro)\s*\d+\]$",
    re.I,
)


def _prepare_instrumental_inputs(style: str, lyrics: str) -> tuple[str, str]:
    """Ensure style declares instrumental and normalize section tags for ar_lora_inst_v3abc."""
    eff_style = style.strip()
    if "instrumental" not in eff_style.lower():
        eff_style = f"{eff_style}, instrumental, no vocals"
    elif "no vocals" not in eff_style.lower():
        eff_style = f"{eff_style}, no vocals"

    tags: list[str] = []
    for raw_line in (lyrics or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _INST_SECTION_RE.match(line)
        if m:
            tag_name = m.group(1).lower()
            timing = m.group(2)
            tags.append(f"[{tag_name} {timing.replace(' ', '')}]" if timing else f"[{tag_name}]")
            continue
        m_num = _INST_NUMBERED_RE.match(line)
        if m_num:
            tags.append(f"[{m_num.group(1).lower()}]")
    eff_lyrics = "\n".join(tags) if tags else "[instrumental]"
    return eff_style, eff_lyrics


def _enqueue_generation(
    *,
    model: str = "yue2",
    style: str,
    lyrics: str,
    cot: str,
    seed: int,
    abc: Optional[str],
    ode_steps: int,
    ode_method: str,
    duration_seconds: Optional[int],
    title: str,
    cover_prompt: Optional[str],
    generate_cover: bool,
    source: str,
    user_id: Optional[str],
    workspace_id: Optional[str],
    folder_id: Optional[str],
    remixed_from: Optional[str] = None,
    instrumental: bool = False,
) -> str:
    job_id = uuid.uuid4().hex[:10]
    eff_style, eff_lyrics = (
        _prepare_instrumental_inputs(style, lyrics)
        if instrumental
        else (style.strip(), lyrics.strip())
    )
    raw_title = (title or "").strip()
    needs_title = not raw_title or raw_title.lower() in {"untitled", "untitled track"}
    final_title = raw_title if not needs_title else "Untitled Track"
    uid, wid, fid = _resolve_scope(user_id, workspace_id, folder_id)
    eff_model = "ace-flash" if model == "ace-flash" else "yue2"
    job = {
        "job_id": job_id,
        "model": eff_model,
        "title": final_title,
        "style": eff_style,
        "cot": cot,
        "instrumental": bool(instrumental),
        "source": source,
        "remixed_from": remixed_from,
        "user_id": uid,
        "workspace_id": wid,
        "folder_id": fid,
        "status": "queued",
        "stage": "queued",
        "progress": 2,
        "detail": "Waiting for GPU...",
        "started_at": time.time(),
        "elapsed_seconds": 0.0,
        "cover_url": None,
        "cover_prompt": cover_prompt,
        "stream_chunks": [],
        "song": None,
        "error": None,
    }
    _jobs[job_id] = job
    _broadcast("job_update", {"job": dict(job)})
    cover_shared: dict = {"title": final_title, "cover_url": None, "cover_prompt": cover_prompt}

    def _sidecar_title_and_cover():
        chosen_title = final_title
        if needs_title:
            chosen_title = _craft_song_title(eff_style, eff_lyrics, session_id=job_id, instrumental=instrumental)
            cover_shared["title"] = chosen_title
            job["title"] = chosen_title
            _broadcast("job_update", {"job": dict(job)})
            for s in _songs:
                if s["id"] == job_id:
                    s["title"] = chosen_title
                    _save_songs(_songs)
                    _broadcast("song_updated", {"song": s})
                    break
        if generate_cover:
            _run_cover_pipeline(job_id, chosen_title, eff_style, eff_lyrics, cover_prompt, cover_shared, session_id=job_id, instrumental=instrumental)

    if needs_title or generate_cover:
        threading.Thread(target=_sidecar_title_and_cover, daemon=True).start()

    def _worker():
        with _gpu_lock:
            try:
                job["status"] = "running"
                job["started_at"] = time.time()
                job["detail"] = "Freeing GPU memory..."
                _broadcast("job_update", {"job": dict(job)})
                _unload_external_models()
                if _engine is None or not _engine.alive() or getattr(_engine, "engine_name", "yue2") != eff_model:
                    job["detail"] = f"Loading {'ACE-Music V1 Flash' if eff_model == 'ace-flash' else 'YuE2-3B'} into VRAM..."
                    _broadcast("job_update", {"job": dict(job)})
                    _ensure_engine(eff_model)
                job["started_at"] = time.time()

                def on_stage(stage: str, pct: int, detail: str):
                    job["stage"] = stage
                    job["progress"] = pct
                    job["detail"] = detail
                    job["elapsed_seconds"] = round(time.time() - job["started_at"], 1)
                    _broadcast("job_update", {"job": dict(job)})

                def on_audio_chunk(msg: dict):
                    chunk = {
                        "idx": int(msg.get("idx", 0)),
                        "url": f"/audio/{msg['filename']}",
                        "duration": float(msg.get("duration", 0.0)),
                        "committed_seconds": float(msg.get("committed_seconds", 0.0)),
                        "final": bool(msg.get("final", False)),
                    }
                    job["stream_chunks"].append(chunk)
                    _broadcast("audio_chunk", {"job_id": job_id, "chunk": chunk})

                fname = f"{'ace_flash' if eff_model == 'ace-flash' else 'yue2'}_{job_id}.flac"
                out_path = AUDIO_DIR / fname
                abc_in = abc.strip() if abc and abc.strip() else None
                if cot == "off":
                    abc_in = None
                max_sem = int(duration_seconds * 25) if duration_seconds is not None else 9000
                extra_kw = (
                    {"on_audio_chunk": on_audio_chunk, "stream_dir": str(AUDIO_DIR), "stream_prefix": f"stream_{job_id}"}
                    if eff_model == "ace-flash"
                    else {}
                )
                res = _ensure_engine(eff_model).generate_song(
                    style=eff_style,
                    lyrics=eff_lyrics,
                    cot=cot,
                    seed=seed,
                    abc=abc_in,
                    max_semantic_tokens=max_sem,
                    ode_steps=ode_steps,
                    ode_method=ode_method,
                    output_path=out_path,
                    on_stage=on_stage,
                    instrumental=instrumental,
                    **extra_kw,
                )
                if job["stream_chunks"]:
                    def _cleanup_streams(jid=job_id):
                        time.sleep(90)
                        for p in AUDIO_DIR.glob(f"stream_{jid}_*.wav"):
                            try:
                                p.unlink()
                            except OSError:
                                pass
                    threading.Thread(target=_cleanup_streams, daemon=True).start()
                t = res["timing"]
                song = {
                    "id": job_id,
                    "model": eff_model,
                    "title": cover_shared.get("title") or final_title,
                    "user_id": uid,
                    "workspace_id": wid,
                    "folder_id": fid,
                    "style": eff_style,
                    "lyrics": eff_lyrics,
                    "cot": cot,
                    "instrumental": bool(instrumental),
                    "inst_lora_used": bool(res.get("inst_lora_used")),
                    "seed": seed,
                    "ode_steps": ode_steps,
                    "ode_method": ode_method,
                    "audio_seconds": round(res["audio_seconds"], 2),
                    "e2e_seconds": round(t["e2e_seconds"], 2),
                    "timing": {
                        "abc_s": round(t["abc"]["seconds"], 2),
                        "sem_s": round(t["semantic"]["seconds"], 2),
                        "sem_tps": round(t["semantic"]["decode_tps"], 1),
                        "nar_s": round(t["nar"]["seconds"], 2),
                        "vae_s": round(t["vae"]["seconds"], 2),
                    },
                    "audio_url": f"/audio/{fname}",
                    "cover_url": cover_shared.get("cover_url"),
                    "cover_prompt": cover_shared.get("cover_prompt"),
                    "abc": res["abc"],
                    "source": source,
                    "remixed_from": remixed_from,
                    "gradient": random.choice(GRADIENTS),
                    "created_at": time.time(),
                }
                _songs.insert(0, song)
                _save_songs(_songs)
                job["song"] = song
                job["status"] = "done"
                job["progress"] = 100
                job["elapsed_seconds"] = round(t["e2e_seconds"], 2)
                _broadcast("job_update", {"job": dict(job)})
                _broadcast("song_added", {"song": song})
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"[job:{job_id}] generation failed at stage={job.get('stage')}:\n{tb}", flush=True)
                job["elapsed_seconds"] = round(time.time() - job["started_at"], 1)
                _drop_dead_engine()  # worker died mid-job: report unloaded, restart on next job
                if _is_gpu_error(exc) or getattr(exc, "gpu_error", False):
                    print(
                        "[gpu-error] For synchronous kernel attribution, repro with: "
                        "AMD_SERIALIZE_KERNEL=3 TORCH_USE_HIP_DSA=1 python web_server.py",
                        flush=True,
                    )
                    recovered, reset_msg = _recover_gpu_engine(str(exc))
                    short_err = str(exc).splitlines()[0][:180]
                    job["gpu_reset"] = True
                    job["gpu_recovered"] = recovered
                    job["detail"] = reset_msg
                    job["error"] = f"{reset_msg} ({short_err})"
                else:
                    job["error"] = str(exc)
                job["status"] = "error"
                _broadcast("job_update", {"job": dict(job)})

    threading.Thread(target=_worker, daemon=True).start()
    return job_id


class CoverRequest(BaseModel):
    cover_prompt: Optional[str] = None


class ImportLinkRequest(BaseModel):
    url: str = Field(..., min_length=4)


class SettingsUpdate(BaseModel):
    llm_provider: str = Field(default="openai")
    llm_url: str = Field(default="")
    llm_model: str = Field(default="")
    llm_api_key: Optional[str] = Field(default=None)
    clear_llm_key: bool = Field(default=False)
    llm_max_tokens: int = Field(default=4096, ge=64, le=32768)
    img_provider: str = Field(default="sdapi")
    img_url: str = Field(default="")
    img_model: str = Field(default="")
    img_api_key: Optional[str] = Field(default=None)
    clear_img_key: bool = Field(default=False)
    img_size: int = Field(default=768, ge=256, le=2048)
    img_steps: int = Field(default=6, ge=1, le=100)
    img_cfg: float = Field(default=1.0, ge=0.0, le=30.0)
    unload_enabled: bool = Field(default=True)
    unload_url: str = Field(default="http://127.0.0.1:8084")
    yield_enabled: bool = Field(default=True)


def _public_settings(cfg: dict) -> dict:
    return {
        "llm_provider": cfg["llm_provider"],
        "llm_url": cfg["llm_url"],
        "llm_model": cfg["llm_model"],
        "llm_api_key_set": bool(cfg.get("llm_api_key")),
        "llm_max_tokens": cfg["llm_max_tokens"],
        "img_provider": cfg["img_provider"],
        "img_url": cfg["img_url"],
        "img_model": cfg["img_model"],
        "img_api_key_set": bool(cfg.get("img_api_key")),
        "img_size": cfg["img_size"],
        "img_steps": cfg["img_steps"],
        "img_cfg": cfg["img_cfg"],
        "unload_enabled": bool(cfg.get("unload_enabled")),
        "unload_url": cfg.get("unload_url", ""),
        "yield_enabled": bool(cfg.get("yield_enabled")),
    }


@app.get("/api/settings")
def get_settings():
    return _public_settings(_get_settings())


@app.post("/api/settings")
def update_settings(req: SettingsUpdate):
    cfg = _get_settings()
    cfg["llm_provider"] = req.llm_provider.strip().lower().replace("_", "-") or "openai"
    cfg["llm_url"] = req.llm_url.strip().rstrip("/")
    cfg["llm_model"] = req.llm_model.strip()
    if req.clear_llm_key:
        cfg["llm_api_key"] = ""
    elif req.llm_api_key is not None and req.llm_api_key.strip():
        cfg["llm_api_key"] = req.llm_api_key.strip()
    cfg["llm_max_tokens"] = req.llm_max_tokens

    cfg["img_provider"] = req.img_provider.strip().lower() or "sdapi"
    cfg["img_url"] = req.img_url.strip().rstrip("/")
    cfg["img_model"] = req.img_model.strip()
    if req.clear_img_key:
        cfg["img_api_key"] = ""
    elif req.img_api_key is not None and req.img_api_key.strip():
        cfg["img_api_key"] = req.img_api_key.strip()
    cfg["img_size"] = req.img_size
    cfg["img_steps"] = req.img_steps
    cfg["img_cfg"] = req.img_cfg
    cfg["unload_enabled"] = req.unload_enabled
    cfg["unload_url"] = req.unload_url.strip().rstrip("/")
    cfg["yield_enabled"] = req.yield_enabled

    _save_settings(cfg)
    return _public_settings(cfg)


# ── Users, workspaces + folders (users own workspaces; workspaces hold folders; songs live in a workspace) ──
class UserCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)


class UserUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=40)


class WorkspaceCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    user_id: Optional[str] = Field(default=None)


class WorkspaceUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    user_id: Optional[str] = Field(default=None)


class FolderCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    workspace_id: Optional[str] = Field(default=None)


class FolderUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    workspace_id: Optional[str] = Field(default=None)


class SongUpdate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    user_id: Optional[str] = Field(default=None)
    workspace_id: Optional[str] = Field(default=None)
    folder_id: Optional[str] = Field(default=None)


class ComposeRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=64)
    instrumental: bool = Field(default=False)


@app.get("/api/users")
def list_users():
    return {"users": _users}


@app.post("/api/users")
def create_user(req: UserCreate):
    global _users, _workspaces
    uid = f"u-{uuid.uuid4().hex[:8]}"
    user = {"id": uid, "name": req.name.strip(), "created_at": time.time()}
    _users.append(user)
    _save_json_list(USERS_FILE, _users)
    # Every user starts with their own workspace so the library is never empty.
    wid = f"ws-{uuid.uuid4().hex[:8]}"
    ws = {"id": wid, "user_id": uid, "name": f"{user['name']}'s Workspace", "created_at": time.time()}
    _workspaces.append(ws)
    _save_json_list(WORKSPACES_FILE, _workspaces)
    _broadcast("library_moved", {"user_id": uid})
    return {"user": user, "workspace": ws}


@app.patch("/api/users/{user_id}")
def rename_user(user_id: str, req: UserUpdate):
    global _users
    for u in _users:
        if u.get("id") == user_id:
            if req.name and req.name.strip():
                u["name"] = req.name.strip()
            _save_json_list(USERS_FILE, _users)
            return {"user": u}
    raise HTTPException(404, "User not found")


@app.delete("/api/users/{user_id}")
def delete_user(user_id: str):
    global _users, _workspaces, _folders, _songs
    if user_id == DEFAULT_USER_ID:
        raise HTTPException(400, "Cannot delete the default user")
    if not any(u.get("id") == user_id for u in _users):
        raise HTTPException(404, "User not found")
    _users = [u for u in _users if u.get("id") != user_id]
    _save_json_list(USERS_FILE, _users)
    doomed_ws = {w["id"] for w in _workspaces if (w.get("user_id") or DEFAULT_USER_ID) == user_id}
    _workspaces = [w for w in _workspaces if (w.get("user_id") or DEFAULT_USER_ID) != user_id]
    if not _workspaces:
        _ensure_default_workspace()
    _save_json_list(WORKSPACES_FILE, _workspaces)
    _folders = [f for f in _folders if f.get("workspace_id") not in doomed_ws]
    _save_json_list(FOLDERS_FILE, _folders)
    for s in _songs:
        if (s.get("user_id") or DEFAULT_USER_ID) == user_id or s.get("workspace_id") in doomed_ws:
            s["user_id"] = DEFAULT_USER_ID
            s["workspace_id"] = DEFAULT_WORKSPACE_ID
            s["folder_id"] = None
    _save_songs(_songs)
    _broadcast("library_moved", {"user_id": user_id})
    return {"ok": True}


@app.get("/api/workspaces")
def list_workspaces(user_id: Optional[str] = None):
    if user_id:
        return {"workspaces": [w for w in _workspaces if (w.get("user_id") or DEFAULT_USER_ID) == user_id]}
    return {"workspaces": _workspaces}


@app.post("/api/workspaces")
def create_workspace(req: WorkspaceCreate):
    global _workspaces
    uid = _valid_user_id(req.user_id)
    wid = f"ws-{uuid.uuid4().hex[:8]}"
    ws = {"id": wid, "user_id": uid, "name": req.name.strip(), "created_at": time.time()}
    _workspaces.append(ws)
    _save_json_list(WORKSPACES_FILE, _workspaces)
    return {"workspace": ws}


@app.patch("/api/workspaces/{ws_id}")
def rename_workspace(ws_id: str, req: WorkspaceUpdate):
    global _workspaces
    for w in _workspaces:
        if w.get("id") == ws_id:
            if req.name and req.name.strip():
                w["name"] = req.name.strip()
            if req.user_id and any(u.get("id") == req.user_id for u in _users):
                w["user_id"] = req.user_id
            _save_json_list(WORKSPACES_FILE, _workspaces)
            return {"workspace": w}
    raise HTTPException(404, "Workspace not found")


@app.delete("/api/workspaces/{ws_id}")
def delete_workspace(ws_id: str):
    global _workspaces, _folders, _songs
    if ws_id == DEFAULT_WORKSPACE_ID:
        raise HTTPException(400, "Cannot delete the default workspace")
    if not any(w.get("id") == ws_id for w in _workspaces):
        raise HTTPException(404, "Workspace not found")
    _workspaces = [w for w in _workspaces if w.get("id") != ws_id]
    _save_json_list(WORKSPACES_FILE, _workspaces)
    _folders = [f for f in _folders if f.get("workspace_id") != ws_id]
    _save_json_list(FOLDERS_FILE, _folders)
    # Move its songs back to the default workspace (don't lose audio).
    for s in _songs:
        if s.get("workspace_id") == ws_id:
            s["workspace_id"] = DEFAULT_WORKSPACE_ID
            s["folder_id"] = None
    _save_songs(_songs)
    _broadcast("library_moved", {"workspace_id": ws_id})
    return {"ok": True}


@app.get("/api/folders")
def list_folders(workspace_id: Optional[str] = None):
    if workspace_id:
        return {"folders": [f for f in _folders if f.get("workspace_id") == workspace_id]}
    return {"folders": _folders}


@app.post("/api/folders")
def create_folder(req: FolderCreate):
    global _folders
    wid = _valid_workspace_id(req.workspace_id)
    fid = f"f-{uuid.uuid4().hex[:8]}"
    folder = {"id": fid, "workspace_id": wid, "name": req.name.strip(), "created_at": time.time()}
    _folders.append(folder)
    _save_json_list(FOLDERS_FILE, _folders)
    return {"folder": folder}


@app.patch("/api/folders/{folder_id}")
def rename_folder(folder_id: str, req: FolderUpdate):
    global _folders
    for f in _folders:
        if f.get("id") == folder_id:
            if req.name and req.name.strip():
                f["name"] = req.name.strip()
            if req.workspace_id and any(w.get("id") == req.workspace_id for w in _workspaces):
                f["workspace_id"] = req.workspace_id
            _save_json_list(FOLDERS_FILE, _folders)
            return {"folder": f}
    raise HTTPException(404, "Folder not found")


@app.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: str):
    global _folders, _songs
    if not any(f.get("id") == folder_id for f in _folders):
        raise HTTPException(404, "Folder not found")
    _folders = [f for f in _folders if f.get("id") != folder_id]
    _save_json_list(FOLDERS_FILE, _folders)
    for s in _songs:
        if s.get("folder_id") == folder_id:
            s["folder_id"] = None
    _save_songs(_songs)
    _broadcast("library_moved", {"folder_id": folder_id})
    return {"ok": True}


@app.patch("/api/songs/{song_id}")
def update_song(song_id: str, req: SongUpdate):
    for s in _songs:
        if s["id"] == song_id:
            if req.title is not None and req.title.strip():
                s["title"] = req.title.strip()[:200]
            if req.user_id is not None:
                uid = _valid_user_id(req.user_id)
                s["user_id"] = uid
                # Keep workspace consistent with the new owner.
                wid_now = s.get("workspace_id")
                owner_now = next((w.get("user_id") for w in _workspaces if w.get("id") == wid_now), None)
                if owner_now and owner_now != uid:
                    s["workspace_id"] = _valid_workspace_id(None, uid)
                    s["folder_id"] = None
            if req.workspace_id is not None:
                uid = s.get("user_id") if req.user_id is not None else None
                wid = _valid_workspace_id(req.workspace_id, uid)
                s["workspace_id"] = wid
                # Adopt the workspace owner's user automatically.
                owner = next((w.get("user_id") for w in _workspaces if w.get("id") == wid), None)
                if owner:
                    s["user_id"] = owner
                # Clear folder if it doesn't belong to the new workspace.
                if s.get("folder_id") and not _valid_folder_id(s.get("folder_id"), wid):
                    s["folder_id"] = None
            if req.folder_id is not None:
                # Allow "" / "none" to unfile.
                if req.folder_id in ("", "none", "null"):
                    s["folder_id"] = None
                else:
                    wid = s.get("workspace_id") or DEFAULT_WORKSPACE_ID
                    s["folder_id"] = _valid_folder_id(req.folder_id, wid)
            _save_songs(_songs)
            _broadcast("song_updated", {"song": s})
            return {"song": s}
    raise HTTPException(404, "Song not found")


def _extract_compose_json(txt: str) -> Optional[dict]:
    """Pull {title, style, lyrics} out of LLM output (tolerates code fences)."""
    if not txt:
        return None
    cleaned = txt.strip()
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.I)
        if m:
            cleaned = m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start:end + 1]
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


@app.post("/api/compose")
def compose_song(req: ComposeRequest):
    """Simple workflow: one short prompt -> full title/style/lyrics via the configured LLM.

    Uses the OpenCode Go subscription when llm_provider=opencode-go (sends the
    required `x-opencode-session` header). `session_id` lets the UI keep one
    stable session per compose conversation for Go routing/prompt-caching.
    """
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(400, "Prompt is empty")
    sid = (req.session_id or "").strip() or f"compose-{uuid.uuid4().hex[:10]}"
    if req.instrumental:
        sys_msg = (
            "You write YuE2 instrumental music inputs as strict JSON. Output ONLY a JSON object with "
            "exactly these keys: title (2-5 words), style (one line: genre, 'instrumental, no vocals', "
            "key instruments, atmosphere, tempo like '120 BPM'), lyrics (ONLY structural section tags "
            "from [intro], [verse], [pre-chorus], [chorus], [bridge], [outro] separated by newlines, "
            "5 to 8 tags total, NO sung words or prose). No markdown, no commentary."
        )
        user_msg = f"Instrumental track idea: {prompt}"
    else:
        sys_msg = (
            "You write YuE2 song inputs as strict JSON. Output ONLY a JSON object with "
            "exactly these keys: title (2-5 words), style (one line: genre, vocal character, "
            "key instruments, tempo like '120 BPM'), lyrics (full song with [Verse 1], [Chorus], "
            "[Verse 2], [Chorus], [Bridge], [Outro] section tags, vivid singable lines). "
            "Keep lyrics 150-300 words so a ~2 minute song results. No markdown, no commentary."
        )
        user_msg = f"Song idea: {prompt}"
    txt = _call_llm(
        sys_msg=sys_msg,
        user_msg=user_msg,
        session_id=sid,
    )
    data = _extract_compose_json(txt or "")
    if not data or not data.get("style") or (not req.instrumental and not data.get("lyrics")):
        raise HTTPException(502, "LLM did not return usable song JSON (check provider, model, API key).")
    title = str(data.get("title") or "Untitled Track").splitlines()[0].strip()[:80] or "Untitled Track"
    style = str(data.get("style") or "").strip()[:500]
    lyrics = str(data.get("lyrics") or "").strip()[:4000]
    if req.instrumental:
        style, lyrics = _prepare_instrumental_inputs(style, lyrics)
    cover_prompt = str(data.get("cover_prompt") or "").strip()[:500] or None
    return {
        "title": title,
        "style": style,
        "lyrics": lyrics,
        "instrumental": bool(req.instrumental),
        "cover_prompt": cover_prompt,
        "session_id": sid,
    }


@app.post("/api/settings/unload-now")
def unload_now():
    freed = _unload_external_models()
    return {"ok": True, "unloaded": freed}


@app.post("/api/settings/test-llm")
def test_llm():
    reply = _call_llm(
        sys_msg="You are a concise assistant. Reply with a short 2-4 word creative song title.",
        user_msg="Style: synth-pop, neon rain",
    )
    if reply:
        return {"ok": True, "reply": reply[:120]}
    return {"ok": False, "error": "No response from LLM (check provider, URL, model, and API key)."}


def _resolve_llm_base(prov: str, url: str, api_key: str) -> str:
    effective_url = (url or "").strip().rstrip("/")
    if prov in ("opencode-go", "opencode", "opencode-go-zen", "zen") and not effective_url:
        effective_url = "https://opencode.ai/zen/go/v1"
    if not effective_url and prov == "openrouter" and api_key:
        effective_url = "https://openrouter.ai/api/v1"
    elif not effective_url and prov == "anthropic" and api_key:
        effective_url = "https://api.anthropic.com"
    elif not effective_url and prov == "openai" and api_key:
        effective_url = "https://api.openai.com/v1"
    return effective_url


@app.get("/api/llm-models")
def list_llm_models(provider: Optional[str] = None, url: Optional[str] = None, api_key: Optional[str] = None):
    """List available LLM models from the configured (or preview) provider via its /models endpoint.

    Query params override saved settings for preview: provider, url. Pass api_key only
    when typing a *new* key; when omitted/empty the saved key is used so dropdowns work
    without re-entering secrets. OpenCode Go sends its required `x-opencode-session` header.
    """
    cfg = _get_settings()
    prov = (provider or cfg["llm_provider"] or "openai").lower().replace("_", "-")
    key = api_key if api_key not in (None, "") else (cfg["llm_api_key"] or "")
    base = _resolve_llm_base(prov, url if url is not None else (cfg["llm_url"] or ""), key)
    if not base:
        raise HTTPException(400, "Set a Base URL first (or pick OpenCode Go / OpenRouter to use the default).")
    try:
        with httpx.Client(timeout=20.0) as c:
            models: list[str] = []
            if prov == "ollama":
                root = base.split("/api/")[0].rstrip("/") or base
                r = c.get(f"{root}/api/tags")
                r.raise_for_status()
                for m in (r.json().get("models") or []):
                    name = m.get("name") or m.get("model")
                    if name:
                        models.append(name)
            elif prov == "anthropic":
                root = base.split("/v1/")[0].rstrip("/") if "/v1/" in base else base.rstrip("/")
                endpoint = f"{root}/v1/models"
                r = c.get(endpoint, headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
                r.raise_for_status()
                for m in (r.json().get("data") or []):
                    if m.get("id"):
                        models.append(m["id"])
            else:
                headers = {"Authorization": f"Bearer {key}"} if key else {}
                if prov in ("opencode-go", "opencode", "opencode-go-zen", "zen"):
                    headers["x-opencode-session"] = _get_opencode_session()
                    headers["User-Agent"] = "YuE2-Studio/1.0"
                # Candidate /models endpoints in order. Bare OpenAI-compatible hosts
                # (e.g. llama.cpp at http://host:port) serve /v1/models, not /models,
                # so try versioned first then fall back.
                candidates: list[str] = []
                b = base.rstrip("/")
                if b.endswith("/chat/completions"):
                    candidates.append(b[: -len("/chat/completions")] + "/models")
                elif b.endswith("/models"):
                    candidates.append(b)
                elif b.endswith("/v1"):
                    candidates.append(f"{b}/models")
                elif b.endswith("/go"):
                    candidates.append(f"{b}/v1/models")
                elif "/inference/go" in b:
                    candidates.append(f"{b}/v1/models")
                    candidates.append(f"{b}/models")
                else:
                    candidates.append(f"{b}/v1/models")
                    candidates.append(f"{b}/models")
                r = None
                endpoint = candidates[0]
                last_err = None
                for endpoint in candidates:
                    try:
                        r = c.get(endpoint, headers=headers)
                        r.raise_for_status()
                        last_err = None
                        break
                    except httpx.HTTPStatusError as he:
                        # Fall through to the next candidate on 404; fail fast otherwise.
                        if he.response.status_code == 404 and endpoint != candidates[-1]:
                            last_err = he
                            continue
                        raise
                assert r is not None
                payload = r.json()
                items = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(items, list):
                    for m in items:
                        mid = (m.get("id") if isinstance(m, dict) else None) or (m if isinstance(m, str) else None)
                        if mid:
                            models.append(mid)
            # De-dupe, keep order.
            seen: set[str] = set()
            uniq = [m for m in models if not (m in seen or seen.add(m))]
            return {"ok": True, "provider": prov, "endpoint": endpoint, "models": uniq}
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        detail = f"{exc.response.status_code} from {prov} /models — check provider, URL, and API key."
        try:
            body = exc.response.text[:300]
            if body:
                detail += f" ({body[:200]})"
        except Exception:
            pass
        raise HTTPException(exc.response.status_code if exc.response.status_code < 500 else 502, detail)
    except Exception as exc:
        raise HTTPException(502, f"Could not reach {prov} /models at {base}: {exc}")


_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def _extract_meta(page_html: str, key: str) -> Optional[str]:
    m = re.search(rf'<meta[^>]+(?:property|name)="{re.escape(key)}"[^>]+content="([^"]*)"', page_html, re.I)
    if not m:
        m = re.search(rf'<meta[^>]+content="([^"]*)"[^>]+(?:property|name)="{re.escape(key)}"', page_html, re.I)
    return html_lib.unescape(m.group(1)) if m else None


def _import_suno(url: str) -> dict:
    clean = url.strip().strip("\"'<>()[]")
    if not clean.startswith("http"):
        clean = "https://" + clean
    parsed = urlparse(clean)
    path = parsed.path.rstrip("/")

    uuid_val = None
    m_song = re.match(r"^/song/([0-9a-fA-F-]{36})", path)
    m_short = re.match(r"^/s/([A-Za-z0-9_-]+)", path)
    m_hook = re.match(r"^/hook/([^/]+)", path)

    with httpx.Client(headers={"User-Agent": _UA}, timeout=20.0, follow_redirects=True) as c:
        if m_song:
            uuid_val = m_song.group(1).lower()
        elif m_short:
            r = c.get(f"https://suno.com/s/{m_short.group(1)}", headers={"Accept": "text/html,*/*"})
            m = _UUID_RE.search(str(r.url)) or _UUID_RE.search(r.text)
            if m:
                uuid_val = m.group(0).lower()
        elif m_hook:
            if _UUID_RE.fullmatch(m_hook.group(1)):
                uuid_val = m_hook.group(1).lower()
            else:
                r = c.get(clean, headers={"Accept": "text/html,*/*"})
                m = _UUID_RE.search(str(r.url) + " " + r.text)
                if m:
                    uuid_val = m.group(0).lower()
        else:
            m = _UUID_RE.search(clean)
            if m:
                uuid_val = m.group(0).lower()

        if not uuid_val:
            raise ValueError("Could not resolve a Suno song UUID from that link.")

        res = c.get(f"https://studio-api.prod.suno.com/api/clip/{uuid_val}", headers={"Accept": "application/json"})
        if res.status_code == 404:
            raise ValueError("Suno song not found (private or deleted).")
        res.raise_for_status()
        clip = res.json()

    meta = clip.get("metadata") or {}
    return {
        "source": "suno",
        "id": uuid_val,
        "url": f"https://suno.com/song/{uuid_val}",
        "title": (clip.get("title") or "Untitled").strip(),
        "artist": clip.get("display_name") or clip.get("handle") or "suno",
        "style": (meta.get("tags") or clip.get("display_tags") or "").strip(),
        "lyrics": (meta.get("prompt") or "").strip(),
        "duration": meta.get("duration"),
        "image_url": clip.get("image_large_url") or clip.get("image_url"),
    }


def _import_ace(url: str) -> dict:
    m = re.search(r"acemusic\.ai/song/([A-Za-z0-9_-]+)", url, re.I)
    if not m:
        raise ValueError("Not a valid acemusic.ai/song/ link.")
    song_id = m.group(1)
    canonical = f"https://acemusic.ai/song/{song_id}"
    with httpx.Client(headers={"User-Agent": _UA, "Accept": "text/html"}, timeout=20.0, follow_redirects=True) as c:
        res = c.get(canonical)
        if res.status_code == 404:
            raise ValueError("ACE Music song not found (private or deleted).")
        res.raise_for_status()
        page_html = res.text

    raw_title = _extract_meta(page_html, "og:title") or "Untitled"
    raw_desc = _extract_meta(page_html, "og:description") or ""
    image_url = _extract_meta(page_html, "og:image")

    title = re.sub(r"\s*\|\s*ACE Music\s*$", "", raw_title, flags=re.I).strip() or "Untitled"
    artist = "acemusic"
    by_m = re.match(r"^(.*)\s+by\s+(.+)$", title, re.I)
    if by_m:
        title, artist = by_m.group(1).strip(), by_m.group(2).strip()
    style = re.sub(r"^A song made with ACE Music\s*[—–-]\s*", "", raw_desc, flags=re.I).strip()

    lyrics = ""
    sec = re.search(r'<section class="sp-lyrics"[^>]*>([\s\S]*?)</section>', page_html, re.I)
    if sec:
        t = sec.group(1)
        t = re.sub(r"<h3[^>]*>", "\n\n[", t, flags=re.I)
        t = re.sub(r"</h3>", "]\n", t, flags=re.I)
        t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
        t = re.sub(r"</(?:p|div)>", "\n", t, flags=re.I)
        t = re.sub(r"<[^>]+>", "", t)
        t = html_lib.unescape(t)
        t = re.sub(r"[ \t]+\n", "\n", t)
        lyrics = re.sub(r"\n{3,}", "\n\n", t).strip()

    return {
        "source": "ace",
        "id": song_id,
        "url": canonical,
        "title": title,
        "artist": artist,
        "style": style,
        "lyrics": lyrics,
        "duration": None,
        "image_url": image_url,
    }


@app.post("/api/import-link")
def import_link(req: ImportLinkRequest):
    u = req.url.strip()
    try:
        if "acemusic.ai" in u.lower():
            return _import_ace(u)
        if "suno.com" in u.lower():
            return _import_suno(u)
        raise ValueError("Unsupported URL. Paste a suno.com or acemusic.ai song link.")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Import failed: {exc}")


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/events")
async def events(request: Request):
    q: asyncio.Queue = asyncio.Queue(maxsize=64)
    _subscribers.add(q)

    async def stream():
        try:
            if _shutting_down:
                return
            # Send active jobs on connect so late-joining tabs see in-progress MCP/UI renders immediately
            active = [
                {**j, "elapsed_seconds": round(time.time() - j["started_at"], 1)}
                for j in _jobs.values()
                if j["status"] in ("queued", "running")
            ]
            active_analyses = [
                {**a, "elapsed_seconds": round(time.time() - a["started_at"], 1)}
                for a in _analyses.values()
                if a["status"] in ("queued", "running")
            ]
            yield f"event: hello\ndata: {json.dumps({'active_jobs': active, 'active_analyses': active_analyses})}\n\n"
            while not _shutting_down:
                if await request.is_disconnected():
                    break
                get_task = asyncio.create_task(q.get())
                wait_tasks = {get_task}
                stop_task = None
                if _shutdown_event is not None:
                    if _shutdown_event.is_set():
                        get_task.cancel()
                        break
                    stop_task = asyncio.create_task(_shutdown_event.wait())
                    wait_tasks.add(stop_task)
                done, pending = await asyncio.wait(
                    wait_tasks,
                    timeout=15.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                if stop_task is not None and stop_task in done:
                    break
                if get_task in done:
                    msg = get_task.result()
                    if msg is None:
                        break
                    yield msg
                else:
                    if _shutting_down or await request.is_disconnected():
                        break
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            _subscribers.discard(q)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------------------------
# Optional models: registry, presence checks and in-app downloads from Hugging Face.
# Each model lives in BASE_DIR/<dir> (a symlink is fine). New downloads go to YUE2_MODELS_DIR
# when set (symlinked into BASE_DIR), else straight into BASE_DIR.
# --------------------------------------------------------------------------------------------
FLAMINGO_PY = BASE_DIR / ".venv-flamingo" / "bin" / "python"
_DL_MARKER = ".yue2-downloading"

MODEL_SPECS: dict[str, dict] = {
    "inst_lora": {
        "label": "Instrumental LoRA",
        "feature": "Instrumental mode",
        "license": "CC BY-NC 4.0",
        "needs_flamingo_venv": False,
        "parts": [{
            "repo": "Mothersuperior/YuE2-instrumental-cot-full-loras",
            "dir": "YuE2-Inst-LoRA",
            "check": "ar_lora_inst_v3abc.bf16.safetensors",
            "allow": ["ar_lora_inst_v3abc.bf16.safetensors", "README.md"],
        }],
    },
    "music_flamingo": {
        "label": "Music Flamingo 2601",
        "feature": "Derive Style Prompt",
        "license": "NVIDIA OneWay Noncommercial",
        "needs_flamingo_venv": True,
        "parts": [{"repo": "nvidia/music-flamingo-2601-hf", "dir": "music-flamingo-2601-hf", "check": "model.safetensors"}],
    },
    "sheetsage2": {
        "label": "SheetSage2 + MERT-v2",
        "feature": "Cover in New Style (score)",
        "license": "CC BY-NC 4.0",
        "needs_flamingo_venv": False,
        "parts": [
            {"repo": "m-a-p/SheetSage2", "dir": "SheetSage2", "check": "model.safetensors"},
            {"repo": "m-a-p/MERT-v2-FullSong", "dir": "MERT-v2-FullSong", "check": "model.safetensors"},
        ],
    },
    "ace_flash": {
        "label": "ACE-Music V1 Flash",
        "feature": "ACE-Music V1 Flash generation (Looped Qwen3.5 + 2B DiT + EAR-VAE2)",
        "license": "ACE Music Community License",
        "needs_flamingo_venv": False,
        "parts": [{
            "repo": "ACE-Music/ACE-Music-V1-Flash",
            "dir": "ACE-Music-V1-Flash",
            "check": "lm/model.safetensors",
            "allow": ["config.json", "lm/*", "lm/loop/*", "dit/*", "dit/tokenizer/*", "decoder/*"],
        }],
    },
    "parakeet": {
        "label": "Parakeet TDT 0.6B v3",
        "feature": "Lyrics extraction",
        "license": "CC BY 4.0",
        "needs_flamingo_venv": True,
        "parts": [{
            "repo": "nvidia/parakeet-tdt-0.6b-v3",
            "dir": "parakeet-tdt-0.6b-v3",
            "check": "model.safetensors",
            "ignore": ["*.nemo", "*.gguf"],
        }],
    },
}

_downloads: dict[str, dict] = {}
_downloads_lock = threading.Lock()
_engine_needs_reload = False


def _part_present(part: dict) -> bool:
    d = BASE_DIR / part["dir"]
    return (d / part["check"]).is_file() and not (d / _DL_MARKER).exists()


def _model_files_present(key: str) -> bool:
    if (_downloads.get(key) or {}).get("status") == "running":
        return False
    return all(_part_present(p) for p in MODEL_SPECS[key]["parts"])


def _model_ready(key: str) -> bool:
    """Files present and (when needed) the isolated .venv-flamingo interpreter exists."""
    spec = MODEL_SPECS[key]
    return _model_files_present(key) and (not spec["needs_flamingo_venv"] or FLAMINGO_PY.is_file())


def _part_target_dir(part: dict) -> Path:
    """Where a part's files should land; creates the BASE_DIR symlink when using YUE2_MODELS_DIR."""
    link = BASE_DIR / part["dir"]
    if link.is_symlink():
        target = Path(os.path.realpath(link))  # follows even a dangling link
        target.mkdir(parents=True, exist_ok=True)
        return target
    if link.exists():
        return link
    models_root = os.environ.get("YUE2_MODELS_DIR")
    if models_root:
        target = Path(models_root).expanduser() / part["dir"]
        target.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target, target_is_directory=True)
        return target
    link.mkdir(parents=True, exist_ok=True)
    return link


def _dir_bytes(path: Path) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _download_worker(key: str):
    global _engine_needs_reload
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    state = _downloads[key]
    spec = MODEL_SPECS[key]
    try:
        api = HfApi()
        plan = []
        for part in spec["parts"]:
            info = api.model_info(part["repo"], files_metadata=True)
            files = list(filter_repo_objects(
                info.siblings, allow_patterns=part.get("allow"), ignore_patterns=part.get("ignore"),
                key=lambda s: s.rfilename,
            ))
            plan.append((part, sum(s.size or 0 for s in files)))
        state["total_bytes"] = sum(sz for _, sz in plan)
        done_bytes = 0
        for part, part_total in plan:
            if _part_present(part):
                done_bytes += part_total
                state["done_bytes"] = done_bytes
                continue
            target = _part_target_dir(part)
            state["current"] = {"dir": str(target), "base": done_bytes, "start_bytes": _dir_bytes(target), "total": part_total}
            (target / _DL_MARKER).write_text(part["repo"])
            print(f"[models] downloading {part['repo']} -> {target}", flush=True)
            snapshot_download(
                part["repo"],
                local_dir=str(target),
                allow_patterns=part.get("allow"),
                ignore_patterns=part.get("ignore"),
            )
            if not (target / part["check"]).is_file():
                raise RuntimeError(f"{part['repo']} finished but {part['check']} is missing")
            (target / _DL_MARKER).unlink(missing_ok=True)
            done_bytes += part_total
            state["done_bytes"] = done_bytes
            state["current"] = None
        state["status"] = "done"
        print(f"[models] {key} ready", flush=True)
        if key == "inst_lora" and _engine is not None and not getattr(_engine, "has_inst_lora", False):
            # The LoRA is attached at engine load; reload now if idle, else before the next job.
            if _gpu_lock.acquire(blocking=False):
                try:
                    _release_engine()
                finally:
                    _gpu_lock.release()
            else:
                _engine_needs_reload = True
    except Exception as exc:
        traceback.print_exc()
        state["status"] = "error"
        state["error"] = f"{type(exc).__name__}: {exc}"[:400]
    finally:
        state["current"] = None
        state["finished_at"] = time.time()
        _broadcast("models_changed", {"key": key, "status": state["status"]})


def _models_status() -> dict:
    out = {}
    venv_ok = FLAMINGO_PY.is_file()
    for key, spec in MODEL_SPECS.items():
        dl = _downloads.get(key) or {}
        done = int(dl.get("done_bytes") or 0)
        cur = dl.get("current")
        if dl.get("status") == "running" and cur:
            grown = max(0, _dir_bytes(Path(cur["dir"])) - cur["start_bytes"])
            done = cur["base"] + min(grown, cur["total"])
        total = int(dl.get("total_bytes") or 0)
        out[key] = {
            "label": spec["label"],
            "feature": spec["feature"],
            "license": spec["license"],
            "repos": [p["repo"] for p in spec["parts"]],
            "present": _model_files_present(key),
            "ready": _model_ready(key),
            "needs_flamingo_venv": spec["needs_flamingo_venv"],
            "venv_ok": venv_ok or not spec["needs_flamingo_venv"],
            "partial": any((BASE_DIR / p["dir"] / _DL_MARKER).exists() for p in spec["parts"]),
            "download": {
                "status": dl.get("status") or "idle",
                "done_bytes": min(done, total) if total else done,
                "total_bytes": total,
                "error": dl.get("error"),
            },
        }
    return out


@app.get("/api/models")
def list_models():
    return {"models": _models_status(), "models_dir": os.environ.get("YUE2_MODELS_DIR") or str(BASE_DIR)}


@app.post("/api/models/{key}/download")
def download_model(key: str):
    if key not in MODEL_SPECS:
        raise HTTPException(404, f"Unknown model '{key}'")
    with _downloads_lock:
        cur = _downloads.get(key)
        if cur and cur.get("status") == "running":
            return {"started": False, "status": "running"}
        if _model_files_present(key):
            return {"started": False, "status": "present"}
        _downloads[key] = {"status": "running", "done_bytes": 0, "total_bytes": 0, "error": None,
                           "current": None, "started_at": time.time()}
        threading.Thread(target=_download_worker, args=(key,), daemon=True, name=f"dl-{key}").start()
    _broadcast("models_changed", {"key": key, "status": "running"})
    return {"started": True, "status": "running"}


@app.get("/api/health")
def health():
    eng = _engine
    loaded = eng is not None and eng.alive()
    vram_gb = round(eng.vram_bytes() / 1e9, 2) if loaded else 0
    return {
        "ready": True,
        "engine_loaded": loaded,
        "loaded_model": getattr(eng, "engine_name", None) if loaded else None,
        "gpu": "AMD Radeon PRO V620 (gfx1030, 32GB)",
        "vram_gb": vram_gb,
        "busy": _gpu_lock.locked(),
        "ace_flash_available": _model_ready("ace_flash"),
        "yue2_available": (BASE_DIR / "YuE2-3B" / "config.json").is_file(),
        "inst_lora_available": _model_ready("inst_lora"),
        "music_flamingo_available": _model_ready("music_flamingo"),
        "sheetsage2_available": _model_ready("sheetsage2"),
        "parakeet_available": _model_ready("parakeet"),
    }


@app.post("/api/engine/unload")
def unload_engine():
    """Stop the YuE2 engine worker now (frees all of its VRAM). 409 while a job holds the GPU."""
    if not _gpu_lock.acquire(blocking=False):
        raise HTTPException(409, "GPU is busy with a generation or analysis job")
    try:
        freed = _release_engine()
    finally:
        _gpu_lock.release()
    return {"ok": True, "unloaded": freed}


@app.get("/api/songs")
def list_songs():
    return {"songs": _songs}


def _resolve_cover_path(song: dict) -> Optional[Path]:
    cover_url = song.get("cover_url")
    if not cover_url:
        return None
    cname = Path(urlparse(str(cover_url)).path).name
    if not cname:
        return None
    cpath = COVERS_DIR / cname
    return cpath if cpath.is_file() else None


def _run_ffmpeg_export(
    fpath: Path,
    tmp_path: Path,
    ext: str,
    title: str,
    artist: str,
    cover_path: Optional[Path],
) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(fpath)]
    if cover_path is not None:
        cmd += ["-i", str(cover_path)]
    cmd += ["-map", "0:a:0"]
    if cover_path is not None:
        cmd += ["-map", "1:v:0"]
    if ext == "flac":
        cmd += ["-c:a", "copy"]
    else:
        cmd += ["-c:a", "libmp3lame", "-b:a", "320k", "-id3v2_version", "3", "-write_id3v1", "1"]
    if cover_path is not None:
        cmd += [
            "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "2",
            "-metadata:s:v", "title=Album cover",
            "-metadata:s:v", "comment=Cover (front)",
            "-disposition:v", "attached_pic",
        ]
    cmd += [
        "-metadata", f"title={title}",
        "-metadata", f"artist={artist}",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _build_tagged_download(song: dict, fpath: Path, fmt: str) -> Path:
    ext = "flac" if fmt == "flac" else "mp3"
    title = re.sub(r"[\r\n\x00]+", " ", (song.get("title") or "Untitled")).strip() or "Untitled"
    artist = DOWNLOAD_ARTIST
    cover_path = _resolve_cover_path(song)

    ast = fpath.stat()
    cst = cover_path.stat() if cover_path is not None else None
    key_payload = json.dumps(
        [
            "v1",
            ext,
            fpath.name,
            ast.st_mtime_ns,
            ast.st_size,
            cover_path.name if cover_path else "",
            cst.st_mtime_ns if cst else 0,
            cst.st_size if cst else 0,
            title,
            artist,
        ],
        ensure_ascii=False,
    ).encode("utf-8")
    digest = hashlib.sha256(key_payload).hexdigest()[:16]
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", str(song.get("id") or "song"))
    out_path = DOWNLOADS_DIR / f"{safe_id}_{digest}.{ext}"
    if out_path.is_file():
        return out_path

    with _export_lock:
        if out_path.is_file():
            return out_path
        tmp_path = DOWNLOADS_DIR / f".{out_path.stem}.{uuid.uuid4().hex[:6]}.{ext}"
        try:
            try:
                _run_ffmpeg_export(fpath, tmp_path, ext, title, artist, cover_path)
            except subprocess.CalledProcessError as exc:
                if cover_path is not None:
                    print(
                        f"[download] cover embed failed for {song.get('id')} ({exc.stderr.strip() or exc}); retrying without cover",
                        flush=True,
                    )
                    tmp_path.unlink(missing_ok=True)
                    _run_ffmpeg_export(fpath, tmp_path, ext, title, artist, None)
                else:
                    raise
            os.replace(tmp_path, out_path)
            for stale in DOWNLOADS_DIR.glob(f"{safe_id}_*.{ext}"):
                if stale != out_path:
                    stale.unlink(missing_ok=True)
        finally:
            tmp_path.unlink(missing_ok=True)
    return out_path


@app.get("/api/songs/{song_id}/download")
def download_song(song_id: str, format: str = "mp3"):
    found = next((s for s in _songs if s["id"] == song_id), None)
    if not found or not found.get("audio_url"):
        raise HTTPException(404, "Song not found")
    fpath = AUDIO_DIR / Path(found["audio_url"]).name
    if not fpath.is_file():
        raise HTTPException(404, "Audio file missing")
    safe_title = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (found.get("title") or "song")).strip(" .") or "song"
    fmt = "flac" if (format or "mp3").lower() == "flac" else "mp3"
    media_type = "audio/flac" if fmt == "flac" else "audio/mpeg"
    try:
        out_path = _build_tagged_download(found, fpath, fmt)
    except FileNotFoundError:
        if fmt == "flac":
            return FileResponse(fpath, filename=f"{safe_title}.flac", media_type=media_type)
        raise HTTPException(500, "ffmpeg not found for MP3 transcoding")
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or "").strip() or str(exc)
        raise HTTPException(500, f"{fmt.upper()} export failed: {err}")
    return FileResponse(out_path, filename=f"{safe_title}.{fmt}", media_type=media_type)


@app.delete("/api/songs/{song_id}")
def delete_song(song_id: str):
    global _songs
    found = [s for s in _songs if s["id"] == song_id]
    if not found:
        raise HTTPException(404, "Song not found")
    _songs = [s for s in _songs if s["id"] != song_id]
    _save_songs(_songs)
    _broadcast("song_deleted", {"song_id": song_id})
    return {"ok": True}


@app.post("/api/songs/{song_id}/cover")
def regenerate_cover(song_id: str, req: CoverRequest = CoverRequest()):
    found = next((s for s in _songs if s["id"] == song_id), None)
    if not found:
        raise HTTPException(404, "Song not found")
    threading.Thread(
        target=_run_cover_pipeline,
        args=(song_id, found["title"], found["style"], found["lyrics"], req.cover_prompt, None, None, bool(found.get("instrumental"))),
        daemon=True,
    ).start()
    return {"ok": True, "song_id": song_id}


@app.get("/api/status/{job_id}")
def job_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    out = dict(job)
    if out["status"] == "running":
        out["elapsed_seconds"] = round(time.time() - out["started_at"], 1)
    return out


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if _engine is None and not _engine_booted:
        raise HTTPException(503, "Engine is still loading")
    seed = req.seed if req.seed is not None else random.randint(1, 2_000_000)
    job_id = _enqueue_generation(
        model=req.model,
        style=req.style.strip(),
        lyrics=req.lyrics.strip(),
        cot=req.cot,
        seed=seed,
        abc=req.abc.strip() if req.abc and req.abc.strip() else None,
        ode_steps=req.ode_steps,
        ode_method=req.ode_method,
        duration_seconds=req.duration_seconds,
        title=req.title or "",
        cover_prompt=req.cover_prompt,
        generate_cover=req.generate_cover,
        source=req.source,
        user_id=req.user_id,
        workspace_id=req.workspace_id,
        folder_id=req.folder_id,
        instrumental=req.instrumental,
    )
    return {"job_id": job_id}


@app.post("/api/songs/{song_id}/remix")
def remix_song(song_id: str, req: RemixRequest):
    """Remix a library song in a new style, reusing its ABC score (melody/chords)."""
    if _engine is None and not _engine_booted:
        raise HTTPException(503, "Engine is still loading")
    src = next((s for s in _songs if s["id"] == song_id), None)
    if not src:
        raise HTTPException(404, "Song not found")
    if req.cot not in ("full", "melody", "off"):
        raise HTTPException(400, "cot must be full, melody or off")
    abc_src = (src.get("abc") or "").strip()
    abc_reuse: Optional[str] = None
    if req.reuse_abc:
        if not abc_src:
            raise HTTPException(400, "Source song has no ABC score to remix (try Generate instead)")
        abc_reuse = _strip_abc_chords(abc_src) if req.strip_chords or req.cot == "melody" else abc_src
    lyrics = req.lyrics.strip() if req.lyrics and req.lyrics.strip() else (src.get("lyrics") or "").strip()
    if not lyrics and not req.instrumental:
        raise HTTPException(400, "Remix needs lyrics (pass lyrics, pick a source with lyrics, or enable Instrumental)")
    title = (req.title or "").strip() or f"{src.get('title') or 'Untitled'} (Remix)"
    seed = req.seed if req.seed is not None else random.randint(1, 2_000_000)
    job_id = _enqueue_generation(
        model=req.model,
        style=req.style.strip(),
        lyrics=lyrics,
        cot=req.cot,
        seed=seed,
        abc=abc_reuse,
        ode_steps=req.ode_steps,
        ode_method=req.ode_method,
        duration_seconds=req.duration_seconds,
        title=title,
        cover_prompt=req.cover_prompt,
        generate_cover=req.generate_cover,
        source="remix",
        user_id=req.user_id if req.user_id is not None else (None if req.workspace_id is not None else src.get("user_id")),
        workspace_id=req.workspace_id if req.workspace_id is not None else (None if req.user_id is not None else src.get("workspace_id")),
        folder_id=req.folder_id if req.folder_id is not None else src.get("folder_id"),
        remixed_from=song_id,
        instrumental=req.instrumental,
    )
    return {"job_id": job_id, "remixed_from": song_id}


_ALLOWED_AUDIO_EXTS = {
    ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm", ".mp4", ".wma", ".aiff", ".aif",
}
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _run_analysis_worker(cmd: list[str], on_stage, timeout_s: int = 420) -> dict:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    timed_out = threading.Event()
    timer = threading.Timer(timeout_s, lambda: (timed_out.set(), proc.kill()))
    timer.start()
    out_buf: list[str] = []
    err_lines: list[str] = []

    def _read_out():
        assert proc.stdout is not None
        out_buf.append(proc.stdout.read())

    out_t = threading.Thread(target=_read_out, daemon=True)
    out_t.start()
    try:
        assert proc.stderr is not None
        for line in proc.stderr:
            s = line.strip()
            if not s:
                continue
            err_lines.append(s)
            if s.startswith("STAGE:"):
                on_stage(s[6:].strip())
        rc = proc.wait()
        out_t.join(timeout=5.0)
    finally:
        timer.cancel()

    if timed_out.is_set():
        raise RuntimeError(f"Audio analysis timed out after {timeout_s}s")
    if rc != 0:
        tail = "\n".join(err_lines[-8:]) or f"exit code {rc}"
        raise RuntimeError(f"Audio analysis failed: {tail}")

    raw_out = "".join(out_buf).strip()
    for line in reversed(raw_out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    raise RuntimeError("Audio worker returned invalid JSON output")


@app.post("/api/analyze-audio")
async def analyze_audio_upload(
    file: UploadFile = File(...),
    mode: str = Form("style"),
    skip_lyrics: bool = Form(False),
    max_seconds: int = Form(240),
):
    mode = (mode or "style").strip().lower()
    if mode not in ("style", "cover", "full"):
        raise HTTPException(400, "mode must be style, cover, or full")
    max_seconds = max(15, min(360, int(max_seconds)))

    flamingo_py = FLAMINGO_PY
    if mode in ("style", "full") and not _model_ready("music_flamingo"):
        raise HTTPException(503, "Music Flamingo model or .venv-flamingo is not available on this host")
    if mode in ("cover", "full"):
        if not _model_ready("sheetsage2"):
            raise HTTPException(503, "SheetSage2 or MERT-v2-FullSong is not available on this host")
        if not skip_lyrics and not _model_ready("parakeet"):
            raise HTTPException(503, "Parakeet V3 0.6B or .venv-flamingo is not available on this host")

    orig_name = Path(file.filename or "upload.mp3").name
    ext = Path(orig_name).suffix.lower()
    ctype = (file.content_type or "").lower()
    if ext not in _ALLOWED_AUDIO_EXTS:
        if ctype.startswith("audio/") or ctype in ("video/mp4", "video/webm", "application/ogg"):
            ext = ext if ext else ".audio"
        else:
            raise HTTPException(400, f"Unsupported audio file type: {ext or ctype or 'unknown'}")

    analysis_id = uuid.uuid4().hex[:10]
    tmp_path = UPLOADS_DIR / f"{analysis_id}{ext}"
    total_bytes = 0
    try:
        with tmp_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > _MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Audio file exceeds 50 MB limit")
                out_f.write(chunk)
        if total_bytes < 1024:
            raise HTTPException(400, "Uploaded audio file is empty")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    job = {
        "analysis_id": analysis_id,
        "filename": orig_name,
        "mode": mode,
        "status": "queued",
        "stage": "queued",
        "progress": 3,
        "detail": "Waiting for GPU...",
        "started_at": time.time(),
        "elapsed_seconds": 0.0,
        "result": None,
        "error": None,
    }
    _analyses[analysis_id] = job
    _broadcast("analysis_update", {"analysis": dict(job)})

    def _worker():
        import sys
        try:
            with _gpu_lock:
                job["status"] = "running"
                job["started_at"] = time.time()
                job["progress"] = 6
                job["detail"] = "Freeing GPU VRAM for audio analysis..."
                _broadcast("analysis_update", {"analysis": dict(job)})
                _unload_external_models()
                _release_engine()

                transcribe_res: dict = {}
                parakeet_res: dict = {}
                flamingo_res: dict = {}

                def _emit(stage: str, pct: int, detail: str):
                    job["stage"] = stage
                    job["progress"] = pct
                    job["detail"] = detail
                    job["elapsed_seconds"] = round(time.time() - job["started_at"], 1)
                    _broadcast("analysis_update", {"analysis": dict(job)})

                if mode in ("cover", "full"):
                    stage_map = {
                        "sheetsage_load": (15, "Loading SheetSage2 score transcriber..."),
                        "sheetsage_run": (35 if mode == "cover" else 28, "Transcribing melody, chords & structure..."),
                        "done": (56 if not skip_lyrics else (96 if mode == "cover" else 62), "Score & structure ready"),
                    }
                    cmd = [
                        sys.executable,
                        str(BASE_DIR / "transcribe_worker.py"),
                        str(tmp_path),
                        "--max-seconds",
                        str(max_seconds),
                    ]
                    transcribe_res = _run_analysis_worker(
                        cmd,
                        on_stage=lambda st: _emit(st, *stage_map.get(st, (job["progress"], f"Running {st}..."))),
                    )

                    if not skip_lyrics:
                        p_stage_map = {
                            "parakeet_load": (64 if mode == "cover" else 44, "Loading Parakeet V3 0.6B..."),
                            "parakeet_run": (80 if mode == "cover" else 54, "Transcribing lyrics (Parakeet V3 0.6B)..."),
                            "done": (96 if mode == "cover" else 62, "Lyrics aligned to sections"),
                        }
                        p_cmd = [
                            str(flamingo_py),
                            str(BASE_DIR / "parakeet_worker.py"),
                            str(tmp_path),
                            "--max-seconds",
                            str(max_seconds),
                            "--sections-json",
                            json.dumps(transcribe_res.get("sections") or []),
                        ]
                        if not transcribe_res.get("has_vocal_melody", True):
                            p_cmd.append("--no-vocal-melody")
                        parakeet_res = _run_analysis_worker(
                            p_cmd,
                            on_stage=lambda st: _emit(st, *p_stage_map.get(st, (job["progress"], f"Running {st}..."))),
                        )

                if mode in ("style", "full"):
                    stage_map = {
                        "decoding": (15 if mode == "style" else 68, "Decoding audio stream..."),
                        "loading": (40 if mode == "style" else 76, "Loading Music Flamingo 2601 (7B)..."),
                        "analyzing": (72 if mode == "style" else 88, "Listening & writing style prompt..."),
                        "done": (98, "Style analysis complete"),
                    }
                    cmd = [
                        str(flamingo_py),
                        str(BASE_DIR / "flamingo_worker.py"),
                        str(tmp_path),
                        "--max-seconds",
                        str(min(max_seconds, 180)),
                    ]
                    flamingo_res = _run_analysis_worker(
                        cmd,
                        on_stage=lambda st: _emit(st, *stage_map.get(st, (job["progress"], f"Running {st}..."))),
                    )

                warnings = list(transcribe_res.get("warnings") or [])
                bpm = transcribe_res.get("bpm") or flamingo_res.get("bpm")
                key = transcribe_res.get("key") or flamingo_res.get("key")
                duration_s = transcribe_res.get("duration_seconds") or parakeet_res.get("duration_seconds") or flamingo_res.get("duration_seconds")

                inst_flamingo = flamingo_res.get("instrumental")
                inst_transcribe = parakeet_res.get("detected_instrumental")
                if skip_lyrics:
                    instrumental = True
                elif mode == "style":
                    instrumental = bool(inst_flamingo)
                elif mode == "cover":
                    instrumental = bool(inst_transcribe)
                else:
                    instrumental = bool(inst_flamingo or inst_transcribe)

                merged = {
                    "filename": orig_name,
                    "mode": mode,
                    "style": flamingo_res.get("style") or "",
                    "description": flamingo_res.get("description") or "",
                    "title": flamingo_res.get("title_idea") or Path(orig_name).stem,
                    "instrumental": instrumental,
                    "bpm": bpm,
                    "key": key,
                    "duration_seconds": duration_s,
                    "abc": transcribe_res.get("abc"),
                    "abc_melody": transcribe_res.get("abc_melody"),
                    "lyrics": parakeet_res.get("lyrics") or "",
                    "instrumental_structure": transcribe_res.get("instrumental_structure") or "[instrumental]",
                    "has_vocal_melody": transcribe_res.get("has_vocal_melody", True),
                    "sections": transcribe_res.get("sections") or [],
                    "warnings": warnings,
                }
                job["result"] = merged
                job["status"] = "done"
                job["stage"] = "done"
                job["progress"] = 100
                job["detail"] = "Ready"
                job["elapsed_seconds"] = round(time.time() - job["started_at"], 1)
                _broadcast("analysis_update", {"analysis": dict(job)})
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[analyze:{analysis_id}] failed:\n{tb}", flush=True)
            job["status"] = "error"
            job["stage"] = "error"
            job["error"] = str(exc)
            job["detail"] = str(exc)
            job["elapsed_seconds"] = round(time.time() - job["started_at"], 1)
            _broadcast("analysis_update", {"analysis": dict(job)})
        finally:
            tmp_path.unlink(missing_ok=True)

    threading.Thread(target=_worker, daemon=True).start()
    return {"analysis_id": analysis_id}


@app.get("/api/analyze-audio/{analysis_id}")
def get_analysis_status(analysis_id: str):
    job = _analyses.get(analysis_id)
    if not job:
        raise HTTPException(404, "Analysis job not found")
    out = dict(job)
    if out["status"] == "running":
        out["elapsed_seconds"] = round(time.time() - out["started_at"], 1)
    return out


class _GracefulServer(uvicorn.Server):
    """Uvicorn server that closes active SSE streams immediately on SIGINT/SIGTERM."""

    def handle_exit(self, sig: int, frame) -> None:
        _signal_shutdown()
        super().handle_exit(sig, frame)


if __name__ == "__main__":
    config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=8789,
        log_level="info",
        timeout_graceful_shutdown=5,
    )
    _GracefulServer(config).run()
