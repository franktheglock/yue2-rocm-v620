"""Run YuE2V620Engine in a child process so unloading frees *all* of its GPU memory.

The web server imports only the client half of this module (no torch, no HIP). The child
(`python yue2_engine_proc.py`) imports torch + yue2_v620, loads the engine and serves
requests. Unloading means the child exits; the OS then tears down its whole HIP context,
including memory an in-process release cannot reach (native HIP graph executables created by
libv620_kernels.so, the torch caching allocator's leftovers, the HIP context itself).

Protocol: one JSON object per line.
  parent -> child (stdin):  {"cmd": "generate", "kwargs": {...}} | {"cmd": "shutdown"}
  child -> parent (pipe fd in $YUE2_ENGINE_PROTO_FD):    {"type": "ready", "load_seconds": f, "has_inst_lora": b}
                             {"type": "stage", "stage": s, "pct": i, "detail": s}
                             {"type": "result", "result": {...}}
                             {"type": "error", "error": s, "exc_type": s, "gpu_error": b, "fatal": b}
The child's stdout and stderr both go to the parent's stderr (the journal), so library prints
never corrupt the protocol channel.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

_HERE = Path(__file__).resolve().parent


class EngineWorkerError(RuntimeError):
    """An error raised inside the engine worker (or the worker dying), re-raised in the parent."""

    def __init__(self, message: str, *, gpu_error: bool = False, fatal: bool = False):
        super().__init__(message)
        self.gpu_error = gpu_error
        self.fatal = fatal  # worker is gone or must not be reused


class EngineProcess:
    """Parent-side handle. Same surface web_server.py used on YuE2V620Engine:
    `load_seconds`, `has_inst_lora`, `generate_song(**kw, on_stage=cb)`, plus `close()`."""

    def __init__(self, ar_quant: str = "w4", engine_name: str = "yue2", load_timeout_s: float = 900.0):
        t0 = time.perf_counter()
        self.engine_name = engine_name
        r_fd, w_fd = os.pipe()
        env = dict(os.environ)
        env["YUE2_ENGINE_PROTO_FD"] = str(w_fd)
        env.setdefault("PYTHONUNBUFFERED", "1")
        try:
            self._proc = subprocess.Popen(
                [sys.executable, str(_HERE / "yue2_engine_proc.py"), "--ar-quant", ar_quant, "--engine", engine_name],
                stdin=subprocess.PIPE,
                stdout=sys.stderr.fileno(),  # library prints -> journal, never the protocol pipe
                stderr=sys.stderr.fileno(),
                pass_fds=(w_fd,),
                cwd=str(_HERE),
                env=env,
            )
        except BaseException:
            os.close(r_fd)
            raise
        finally:
            os.close(w_fd)
        self._out = os.fdopen(r_fd, "r", encoding="utf-8", errors="replace")
        self._io_lock = threading.Lock()
        self._closed = False
        self.pid = self._proc.pid
        self.has_inst_lora = False
        self.load_seconds = 0.0
        # Wait for the engine to load (or the child to fail).
        timer = threading.Timer(load_timeout_s, self._kill)
        timer.daemon = True
        timer.start()
        try:
            msg = self._read_until({"ready", "error"}, on_stage=None)
        except BaseException:
            self.close(timeout=5)
            raise
        finally:
            timer.cancel()
        if msg.get("type") == "error":
            self.close(timeout=5)
            raise EngineWorkerError(msg.get("error") or "engine load failed",
                                    gpu_error=bool(msg.get("gpu_error")), fatal=True)
        self.has_inst_lora = bool(msg.get("has_inst_lora"))
        self.engine_load_seconds = float(msg.get("load_seconds") or 0.0)
        self.load_seconds = time.perf_counter() - t0  # includes process start + torch import

    # ------------------------------------------------------------------ internals
    def alive(self) -> bool:
        return not self._closed and self._proc.poll() is None

    def _kill(self):
        try:
            self._proc.kill()
        except Exception:
            pass

    def _died_error(self, what: str) -> EngineWorkerError:
        try:
            rc = self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._kill()
            rc = self._proc.wait()
        self._closed = True
        if rc is not None and rc < 0:
            try:
                sig = signal.Signals(-rc).name
            except ValueError:
                sig = f"signal {-rc}"
            desc = f"killed by {sig}"
        else:
            desc = f"exit code {rc}"
        return EngineWorkerError(f"YuE2 engine worker died {what} ({desc})", gpu_error=True, fatal=True)

    def _read_until(self, kinds: set[str], on_stage: Optional[Callable], on_audio_chunk: Optional[Callable] = None) -> dict:
        while True:
            line = self._out.readline()
            if not line:
                raise self._died_error("while busy")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print(f"[engine-proc] bad protocol line: {line[:200]}", file=sys.stderr, flush=True)
                continue
            kind = msg.get("type")
            if kind == "stage":
                if on_stage is not None:
                    try:
                        on_stage(msg.get("stage", ""), int(msg.get("pct", 0)), msg.get("detail", ""))
                    except Exception as exc:  # never let a UI callback kill the job
                        print(f"[engine-proc] on_stage callback failed: {exc}", file=sys.stderr, flush=True)
                continue
            if kind == "audio_chunk":
                if on_audio_chunk is not None:
                    try:
                        on_audio_chunk(msg)
                    except Exception as exc:
                        print(f"[engine-proc] on_audio_chunk callback failed: {exc}", file=sys.stderr, flush=True)
                continue
            if kind in kinds:
                return msg

    def _send(self, obj: dict):
        try:
            self._proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise self._died_error("before the request was sent")

    # ------------------------------------------------------------------ public API
    def generate_song(self, *, on_stage=None, on_audio_chunk=None, output_path=None, **kwargs) -> dict:
        with self._io_lock:
            if not self.alive():
                raise EngineWorkerError("YuE2 engine worker is not running", fatal=True)
            if output_path is not None:
                kwargs["output_path"] = str(output_path)
            self._send({"cmd": "generate", "kwargs": kwargs})
            msg = self._read_until({"result", "error"}, on_stage, on_audio_chunk=on_audio_chunk)
        if msg["type"] == "error":
            err = EngineWorkerError(msg.get("error") or "generation failed",
                                    gpu_error=bool(msg.get("gpu_error")), fatal=bool(msg.get("fatal")))
            if err.fatal:
                self.close(timeout=10)
            raise err
        return msg["result"]

    def vram_bytes(self) -> int:
        """VRAM held by the worker, from the amdgpu DRM fdinfo (no HIP calls)."""
        return proc_vram_bytes(self.pid) if self.alive() else 0

    def close(self, timeout: float = 20.0) -> Optional[int]:
        """Stop the worker. Its exit frees the whole HIP context. Safe to call twice."""
        if self._proc.poll() is None:
            try:
                if self._io_lock.acquire(timeout=0.1):
                    try:
                        self._proc.stdin.write(b'{"cmd": "shutdown"}\n')
                        self._proc.stdin.flush()
                    finally:
                        self._io_lock.release()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
        self._closed = True
        for f in (self._proc.stdin, self._out):
            try:
                f.close()
            except Exception:
                pass
        return self._proc.returncode


def proc_vram_bytes(pid: int) -> int:
    """Sum the amdgpu VRAM a process holds (dedup by drm-client-id)."""
    seen: dict[str, int] = {}
    fd_dir = Path(f"/proc/{pid}/fdinfo")
    try:
        entries = list(fd_dir.iterdir())
    except OSError:
        return 0
    for ent in entries:
        try:
            text = ent.read_text()
        except OSError:
            continue
        if "drm-driver:\tamdgpu" not in text:
            continue
        cid, vram = None, None
        for ln in text.splitlines():
            if ln.startswith("drm-client-id:"):
                cid = ln.split(":", 1)[1].strip()
            elif ln.startswith(("drm-memory-vram:", "drm-total-vram:")) and vram is None:
                parts = ln.split(":", 1)[1].split()
                try:
                    n = int(parts[0])
                except (ValueError, IndexError):
                    continue
                unit = parts[1] if len(parts) > 1 else ""
                vram = n * {"KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}.get(unit, 1)
        if cid is not None and vram is not None:
            seen[cid] = vram
    return sum(seen.values())


# ============================================================================ child side

_GPU_ERROR_MARKERS = (
    "hiperror", "hip error", "illegal memory access", "illegal address", "cuda error",
    "device-side assert", "out of memory", "acceleratorerror", "cudacachingallocator", "rocm",
)


def _looks_gpu(exc: BaseException) -> bool:
    cur, seen = exc, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if any(m in f"{type(cur).__name__}: {cur}".lower() for m in _GPU_ERROR_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _child_main(argv: list[str]) -> None:
    import argparse
    import traceback

    ap = argparse.ArgumentParser()
    ap.add_argument("--ar-quant", default="w4")
    ap.add_argument("--engine", default="yue2", choices=["yue2", "ace-flash"])
    args = ap.parse_args(argv)

    # Die with the server: if the parent goes away, never keep holding the GPU. (Not PR_SET_PDEATHSIG:
    # that fires when the parent *thread* that spawned us exits, i.e. at the end of the first job.)
    parent = os.getppid()

    def _watch_parent():
        while True:
            time.sleep(2.0)
            if os.getppid() != parent:
                print(f"[engine-proc] parent {parent} is gone; exiting to release the GPU", flush=True)
                os._exit(1)

    threading.Thread(target=_watch_parent, name="parent-watch", daemon=True).start()

    proto = os.fdopen(int(os.environ["YUE2_ENGINE_PROTO_FD"]), "w", encoding="utf-8", buffering=1)

    def send(obj: dict):
        proto.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        proto.flush()

    def fail(exc: BaseException, fatal: bool):
        traceback.print_exc()
        gpu = _looks_gpu(exc)
        send({"type": "error", "error": f"{type(exc).__name__}: {exc}", "exc_type": type(exc).__name__,
              "gpu_error": gpu, "fatal": fatal or gpu})
        return fatal or gpu

    try:
        sys.path.insert(0, str(_HERE))
        if args.engine == "ace-flash":
            from ace_flash_v620 import AceFlashV620Engine
            engine = AceFlashV620Engine()
        else:
            from yue2_v620 import YuE2V620Engine
            engine = YuE2V620Engine(ar_quant=args.ar_quant)
    except BaseException as exc:
        fail(exc, fatal=True)
        os._exit(1)
    print(f"[engine-proc] pid {os.getpid()} loaded {args.engine} engine in {engine.load_seconds:.2f}s", flush=True)
    send({"type": "ready", "load_seconds": engine.load_seconds, "has_inst_lora": bool(engine.has_inst_lora)})

    stdin = sys.stdin.buffer
    while True:
        line = stdin.readline()
        if not line:
            break  # parent closed the pipe
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        cmd = req.get("cmd")
        if cmd == "shutdown":
            break
        if cmd != "generate":
            send({"type": "error", "error": f"unknown command {cmd!r}", "fatal": False})
            continue
        try:
            kw = dict(req.get("kwargs", {}))
            stream_dir = kw.pop("stream_dir", None)
            stream_prefix = kw.pop("stream_prefix", None)
            chunk_cb = None
            if args.engine == "ace-flash" and stream_dir and stream_prefix:
                import numpy as np
                import soundfile as sf
                s_dir = Path(stream_dir)
                s_dir.mkdir(parents=True, exist_ok=True)

                def _emit_chunk(idx: int, pcm_arr, committed_s: float, final: bool):
                    fname = f"{stream_prefix}_{idx}.wav"
                    p = s_dir / fname
                    tmp = s_dir / f".{fname}.tmp"
                    clean = np.ascontiguousarray(np.clip(np.nan_to_num(pcm_arr, nan=0.0), -1.0, 1.0), dtype=np.float32)
                    sf.write(str(tmp), clean, 48_000, subtype="PCM_16", format="WAV")
                    tmp.replace(p)
                    send({
                        "type": "audio_chunk",
                        "idx": idx,
                        "filename": fname,
                        "duration": round(len(clean) / 48_000.0, 3),
                        "committed_seconds": round(float(committed_s), 3),
                        "final": bool(final),
                    })

                chunk_cb = _emit_chunk
            if chunk_cb is not None:
                kw["on_audio_chunk"] = chunk_cb
            res = engine.generate_song(
                **kw,
                on_stage=lambda st, pct, detail="": send({"type": "stage", "stage": st, "pct": pct, "detail": detail}),
            )
            res.pop("audio", None)  # written to output_path; don't ship the waveform over the pipe
            send({"type": "result", "result": res})
        except BaseException as exc:
            if fail(exc, fatal=False):
                break  # poisoned HIP context: exit so the next job gets a fresh one

    print(f"[engine-proc] pid {os.getpid()} exiting, releasing GPU", flush=True)
    try:
        proto.close()
    except Exception:
        pass
    # Skip interpreter/HIP teardown (can be slow or hang on ROCm); the kernel frees everything.
    os._exit(0)


if __name__ == "__main__":
    _child_main(sys.argv[1:])
