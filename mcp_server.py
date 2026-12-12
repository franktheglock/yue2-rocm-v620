#!/usr/bin/env python3
"""Lightweight MCP server for YuE2 Studio (AMD Radeon PRO V620).

Proxies to the local YuE2 Studio FastAPI server (default: http://127.0.0.1:8789)
so it uses 0 VRAM and starts instantaneously over stdio (or streamable-http).

Usage:
  Stdio (Claude Code / Cursor / Antigravity):
    python mcp_server.py

  HTTP (optional):
    python mcp_server.py --http --port 8790
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

API_BASE = os.environ.get("YUE2_API_URL", "http://127.0.0.1:8789").rstrip("/")
DEFAULT_USER = (os.environ.get("YUE2_DEFAULT_USER") or "").strip() or None
DEFAULT_WORKSPACE = (os.environ.get("YUE2_DEFAULT_WORKSPACE") or "").strip() or None
AUDIO_DIR = Path(__file__).resolve().parent / "library" / "audio"

mcp = MCPServer("yue2-studio")


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE, timeout=30.0)


def _resolve_scope(
    c: httpx.Client,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    *,
    apply_defaults: bool = True,
) -> tuple[Optional[str], Optional[str]]:
    """Resolve user/workspace IDs or names (case-insensitive) via the Studio API."""
    u_ref = (user_id or "").strip() or (DEFAULT_USER if apply_defaults and not workspace_id else None)
    w_ref = (workspace_id or "").strip() or (DEFAULT_WORKSPACE if apply_defaults and not user_id else None)
    if not u_ref and not w_ref:
        return None, None

    resolved_uid: Optional[str] = None
    resolved_wid: Optional[str] = None

    if u_ref:
        users = c.get("/api/users").json().get("users", [])
        low = u_ref.lower()
        for u in users:
            if u.get("id") == u_ref or (u.get("name") or "").strip().lower() == low:
                resolved_uid = u["id"]
                break
        if resolved_uid is None:
            resolved_uid = u_ref

    if w_ref:
        workspaces = c.get("/api/workspaces").json().get("workspaces", [])
        low = w_ref.lower()
        for w in workspaces:
            if w.get("id") == w_ref or (w.get("name") or "").strip().lower() == low:
                resolved_wid = w["id"]
                if not resolved_uid and w.get("user_id"):
                    resolved_uid = w["user_id"]
                break
        if resolved_wid is None:
            resolved_wid = w_ref

    return resolved_uid, resolved_wid


@mcp.tool()
def yue2_health() -> dict:
    """Check YuE2 Studio server status, V620 VRAM usage, and whether the GPU is busy."""
    with _client() as c:
        r = c.get("/api/health")
        r.raise_for_status()
        return r.json()


@mcp.tool()
def yue2_list_songs(
    limit: int = 20,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    folder_id: Optional[str] = None,
) -> list[dict]:
    """List songs in the YuE2 Studio library (newest first) without full lyrics/ABC text.

    user_id and workspace_id accept either an ID or a name (e.g. "Clay" or "ws-a1829b43").
    """
    with _client() as c:
        uid, wid = _resolve_scope(c, user_id, workspace_id, apply_defaults=False)
        r = c.get("/api/songs")
        r.raise_for_status()
        songs = r.json().get("songs", [])
        if uid and not wid:
            songs = [s for s in songs if (s.get("user_id") or "default") == uid]
        if wid:
            songs = [s for s in songs if (s.get("workspace_id") or "default") == wid]
        if folder_id:
            songs = [s for s in songs if (s.get("folder_id") or None) == folder_id]
        songs = songs[: max(1, limit)]
    return [
        {
            "id": s.get("id"),
            "title": s.get("title"),
            "style": s.get("style"),
            "cot": s.get("cot"),
            "user_id": s.get("user_id", "default"),
            "workspace_id": s.get("workspace_id", "default"),
            "folder_id": s.get("folder_id"),
            "audio_seconds": s.get("audio_seconds"),
            "e2e_seconds": s.get("e2e_seconds"),
            "has_abc": bool(s.get("abc")),
            "audio_url": f"{API_BASE}{s.get('audio_url', '')}",
            "local_path": str(AUDIO_DIR / Path(s.get("audio_url", "")).name) if s.get("audio_url") else None,
        }
        for s in songs
    ]


@mcp.tool()
def yue2_list_workspaces() -> dict:
    """List users, workspaces, and folders in YuE2 Studio.

    Call this before generating songs so you can pass the right user_id / workspace_id
    and have songs appear live in that user's Web UI workspace (instead of Guest).
    """
    with _client() as c:
        us = c.get("/api/users")
        us.raise_for_status()
        ws = c.get("/api/workspaces")
        ws.raise_for_status()
        fo = c.get("/api/folders")
        fo.raise_for_status()
        return {
            "users": us.json().get("users", []),
            "workspaces": ws.json().get("workspaces", []),
            "folders": fo.json().get("folders", []),
            "default_user": DEFAULT_USER,
            "default_workspace": DEFAULT_WORKSPACE,
        }


@mcp.tool()
def yue2_compose(prompt: str, instrumental: bool = False) -> dict:
    """Simple workflow: describe the song in one sentence — the configured LLM
    (OpenCode Go subscription supported) writes title, style prompt, and lyrics."""
    with _client() as c:
        r = c.post("/api/compose", json={"prompt": prompt, "instrumental": instrumental})
        r.raise_for_status()
        return r.json()


@mcp.tool()
def yue2_get_song(song_id: str) -> dict:
    """Get full details for a song by ID, including lyrics, ABC notation score, and timing."""
    with _client() as c:
        r = c.get("/api/songs")
        r.raise_for_status()
        for s in r.json().get("songs", []):
            if s.get("id") == song_id:
                out = dict(s)
                if out.get("audio_url"):
                    out["full_audio_url"] = f"{API_BASE}{out['audio_url']}"
                    out["local_path"] = str(AUDIO_DIR / Path(out["audio_url"]).name)
                return out
    return {"error": f"Song '{song_id}' not found"}


@mcp.tool()
def yue2_job_status(job_id: str) -> dict:
    """Check progress of an async song generation job."""
    with _client() as c:
        r = c.get(f"/api/status/{job_id}")
        r.raise_for_status()
        return r.json()


@mcp.tool()
def yue2_generate_song(
    style: str,
    lyrics: str = "",
    title: str = "",
    model: str = "ace-flash",
    cot: str = "full",
    ode_steps: Optional[int] = None,
    ode_method: Optional[str] = None,
    duration_seconds: Optional[int] = None,
    seed: Optional[int] = None,
    abc: Optional[str] = None,
    cover_prompt: Optional[str] = None,
    generate_cover: bool = True,
    instrumental: bool = False,
    wait: bool = True,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    folder_id: Optional[str] = None,
) -> dict:
    """Generate a 48 kHz stereo song on the V620 using ACE-Music-V1-Flash or YuE2-3B (streams live into the Web UI!).

    Args:
        style: Genre, vocal character, instrumentation, tempo (e.g. "Upbeat synth-pop, female vocal, 120 BPM").
        lyrics: Song lyrics with section tags like [Verse 1], [Chorus], [Bridge], [Outro]. Optional when instrumental=True.
        title: Track title for the library.
        model: Music generation model: "ace-flash" (ACE-Music-V1-Flash, default) or "yue2" (YuE2-3B).
        cot: Symbolic planning mode: "full" (chords+melody ABC), "melody" (YuE2 melody-only ABC), or "off" (direct, fastest).
        ode_steps: Flow-matching steps (defaults to 15 for ace-flash, 8 for yue2).
        ode_method: ODE solver: "ab3" (default for ace-flash), "midpoint" (default for yue2), or "euler".
        duration_seconds: Optional max duration cap in seconds (15-600), or None to let the model decide naturally.
        seed: Optional integer seed for reproducibility.
        abc: Optional ABC notation score to guide melody/chords (for covers or score-edited remixes).
        cover_prompt: Optional image prompt for album cover art (if omitted, auto-written by LAN LLM).
        generate_cover: Whether to generate AI album cover art in parallel (default True).
        instrumental: If True, generate an instrumental track without vocals (native on ace-flash; uses Instrumental LoRA on yue2).
        wait: If True (default), waits until generation completes and returns the finished song metadata & paths.
        user_id: Optional user ID or name (from yue2_list_workspaces) to file the song under.
        workspace_id: Optional workspace ID or name (from yue2_list_workspaces) to file the song under.
        folder_id: Optional folder ID within the workspace to file the song under.
    """
    eff_model = "ace-flash" if model == "ace-flash" else "yue2"
    eff_steps = ode_steps if ode_steps is not None else (15 if eff_model == "ace-flash" else 8)
    eff_method = ode_method if ode_method is not None else ("ab3" if eff_model == "ace-flash" else "midpoint")
    with _client() as c:
        uid, wid = _resolve_scope(c, user_id, workspace_id, apply_defaults=True)
        payload = {
            "model": eff_model,
            "title": title,
            "style": style,
            "lyrics": lyrics,
            "cot": cot,
            "ode_steps": eff_steps,
            "ode_method": eff_method,
            "duration_seconds": duration_seconds,
            "seed": seed,
            "abc": abc,
            "cover_prompt": cover_prompt,
            "generate_cover": generate_cover,
            "instrumental": instrumental,
            "source": "mcp",
            "user_id": uid,
            "workspace_id": wid,
            "folder_id": folder_id,
        }
        r = c.post("/api/generate", json=payload)
        r.raise_for_status()
        job_id = r.json()["job_id"]
        if not wait:
            return {"job_id": job_id, "status": "queued", "user_id": uid, "workspace_id": wid}

        while True:
            st = c.get(f"/api/status/{job_id}")
            st.raise_for_status()
            data = st.json()
            if data.get("status") == "done":
                song = dict(data["song"])
                song["full_audio_url"] = f"{API_BASE}{song['audio_url']}"
                song["local_path"] = str(AUDIO_DIR / Path(song["audio_url"]).name)
                return song
            if data.get("status") == "error":
                return {"job_id": job_id, "status": "error", "error": data.get("error")}
            time.sleep(0.75)


@mcp.tool()
def yue2_import_link(url: str) -> dict:
    """Pull title, style prompt, and lyrics from a public Suno (suno.com) or ACE Music (acemusic.ai) song link."""
    with _client() as c:
        r = c.post("/api/import-link", json={"url": url})
        r.raise_for_status()
        return r.json()


@mcp.tool()
def yue2_remix_song(
    song_id: str,
    style: str,
    lyrics: Optional[str] = None,
    title: Optional[str] = None,
    model: str = "ace-flash",
    cot: str = "full",
    ode_steps: Optional[int] = None,
    ode_method: Optional[str] = None,
    duration_seconds: Optional[int] = None,
    seed: Optional[int] = None,
    reuse_abc: bool = True,
    strip_chords: bool = False,
    cover_prompt: Optional[str] = None,
    generate_cover: bool = True,
    instrumental: bool = False,
    wait: bool = True,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    folder_id: Optional[str] = None,
) -> dict:
    """Remix a library song in a new style using ACE-Music-V1-Flash or YuE2-3B, reusing its ABC score (melody/chords).

    Args:
        song_id: Source song ID from yue2_list_songs (must have an ABC score unless reuse_abc=False).
        style: New style prompt (e.g. "Cyber metal, distorted guitars, 145 BPM"). No vocal tags needed if instrumental.
        lyrics: Optional new lyrics (section tags like [Verse], [Chorus]). Defaults to the source song's lyrics.
        title: Optional new title (defaults to "<source> (Remix)").
        model: Music generation model: "ace-flash" (default) or "yue2".
        cot: Planning mode for the remix: "full" (keep chords+melody) or "melody" (keep melody, free arrangement).
        ode_steps: Flow-matching steps (defaults to 15 for ace-flash, 8 for yue2).
        ode_method: ODE solver: "ab3" (default for ace-flash), "midpoint" (default for yue2), or "euler".
        duration_seconds: Optional max duration cap (15-600).
        seed: Optional integer seed.
        reuse_abc: Reuse the source ABC score (default True). Set False for a fresh cover with same lyrics.
        strip_chords: Strip chord symbols from reused ABC (for melody-only remixes).
        cover_prompt: Optional image prompt for album cover art.
        generate_cover: Whether to generate AI album cover art in parallel (default True).
        instrumental: If True, make the remix an instrumental without vocals.
        wait: If True (default), waits until generation completes and returns the finished song.
        user_id: Optional user ID or name override (defaults to the source song's user).
        workspace_id: Optional workspace ID or name override (defaults to the source song's workspace).
        folder_id: Optional folder ID override (defaults to the source song's folder).
    """
    eff_model = "ace-flash" if model == "ace-flash" else "yue2"
    eff_steps = ode_steps if ode_steps is not None else (15 if eff_model == "ace-flash" else 8)
    eff_method = ode_method if ode_method is not None else ("ab3" if eff_model == "ace-flash" else "midpoint")
    with _client() as c:
        uid, wid = _resolve_scope(c, user_id, workspace_id, apply_defaults=False)
        payload = {
            "model": eff_model,
            "style": style,
            "lyrics": lyrics,
            "title": title,
            "cot": cot,
            "ode_steps": eff_steps,
            "ode_method": eff_method,
            "duration_seconds": duration_seconds,
            "seed": seed,
            "reuse_abc": reuse_abc,
            "strip_chords": strip_chords,
            "cover_prompt": cover_prompt,
            "generate_cover": generate_cover,
            "instrumental": instrumental,
            "user_id": uid,
            "workspace_id": wid,
            "folder_id": folder_id,
        }
        r = c.post(f"/api/songs/{song_id}/remix", json=payload)
        r.raise_for_status()
        job_id = r.json()["job_id"]
        if not wait:
            return {"job_id": job_id, "status": "queued", "remixed_from": song_id}
        while True:
            st = c.get(f"/api/status/{job_id}")
            st.raise_for_status()
            data = st.json()
            if data.get("status") == "done":
                song = dict(data["song"])
                song["full_audio_url"] = f"{API_BASE}{song['audio_url']}"
                song["local_path"] = str(AUDIO_DIR / Path(song["audio_url"]).name)
                return song
            if data.get("status") == "error":
                return {"job_id": job_id, "status": "error", "error": data.get("error")}
            time.sleep(0.75)


@mcp.tool()
def yue2_move_song(
    song_id: str,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    folder_id: Optional[str] = None,
) -> dict:
    """Move a song to a different user, workspace, or folder (accepts IDs or names; pass folder_id="" to unfile)."""
    with _client() as c:
        uid, wid = _resolve_scope(c, user_id, workspace_id, apply_defaults=False)
        payload: dict = {}
        if uid is not None:
            payload["user_id"] = uid
        if wid is not None:
            payload["workspace_id"] = wid
        if folder_id is not None:
            payload["folder_id"] = folder_id
        r = c.patch(f"/api/songs/{song_id}", json=payload)
        r.raise_for_status()
        return r.json()


@mcp.tool()
def yue2_delete_song(song_id: str) -> dict:
    """Delete a song from the YuE2 Studio library."""
    with _client() as c:
        r = c.delete(f"/api/songs/{song_id}")
        r.raise_for_status()
        return r.json()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="YuE2 Studio MCP Server")
    p.add_argument("--http", action="store_true", help="Serve over Streamable HTTP instead of stdio")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8790)
    args = p.parse_args()

    if args.http:
        import uvicorn
        app = mcp.streamable_http_app(
            host=args.host,
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        mcp.run(transport="stdio")
