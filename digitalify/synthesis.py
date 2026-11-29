"""
Synthesis through the ``vivado_api`` service (``vivado_api/`` in this repository).

>>> from digitalify.synthesis import VivadoService
>>> vivado = VivadoService.local()                   # starts the service on this machine
>>> report = vivado.synthesize(files, top="net_top", device="nexys_video", clock_period_ns=5)
>>> report["utilization"]["luts"], report["timing"]["fmax_mhz"]
>>> vivado.close()

``VivadoService(url, api_key)`` talks to a service running elsewhere, for
example a server with device support for families not installed locally.
The board is chosen from the service's catalogue (``GET /boards``) by the
part of the :class:`~digitalify.Device`.
"""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

from digitalify.device import Device, get_device

#: ``vivado_api`` next to the package, in a source checkout.
VIVADO_API_DIR = Path(__file__).resolve().parents[1] / "vivado_api"


class SynthesisError(RuntimeError):
    """Vivado failed, or the service could not run the job."""


class VivadoService:
    """Client of a running ``vivado_api`` service."""

    def __init__(self, url: str, api_key: str, timeout: float = 30.0):
        import httpx
        self.url = url.rstrip("/")
        self._client = httpx.Client(base_url=self.url, timeout=timeout,
                                    headers={"Authorization": f"Bearer {api_key}"})
        self._process = None
        self._boards = None

    # ---- local service --------------------------------------------------------------

    @classmethod
    def local(cls, vivado_path: str | None = None, workspace: str | None = None,
              api_dir=None, port: int | None = None, startup_s: float = 60.0) -> VivadoService:
        """Start ``vivado_api`` in a subprocess on this machine (stopped by
        :meth:`close`, or when the object is used as a context manager).

        ``vivado_path`` defaults to ``VIVADO_API_VIVADO_PATH`` or the service's
        own default; ``workspace`` to a new temporary directory."""
        import tempfile

        api_dir = Path(api_dir or VIVADO_API_DIR)
        if not (api_dir / "main.py").exists():
            raise FileNotFoundError(f"vivado_api not found in {api_dir} (pass api_dir=...).")
        port = port or _free_port()
        key = secrets.token_hex(16)
        workspace = Path(workspace or tempfile.mkdtemp(prefix="vivado_api_ws_"))
        workspace.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, VIVADO_API_API_KEY=key, VIVADO_API_WORKSPACE_DIR=str(workspace))
        if vivado_path:
            env["VIVADO_API_VIVADO_PATH"] = str(vivado_path)
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port),
             "--log-level", "warning"],
            cwd=api_dir, env=env, stdout=subprocess.DEVNULL,
            stderr=open(workspace / "service.log", "wb"))          # noqa: SIM115 (lives with the process)
        service = cls(f"http://127.0.0.1:{port}", key)
        service._process = proc
        deadline = time.time() + startup_s
        while True:
            if proc.poll() is not None:
                raise SynthesisError("vivado_api did not start:\n"
                                     + (workspace / "service.log").read_text(errors="replace")[-2000:])
            try:
                health = service.health()
                break
            except Exception:
                if time.time() > deadline:
                    service.close()
                    raise SynthesisError("vivado_api did not answer within "
                                         f"{startup_s:.0f} s on port {port}.") from None
                time.sleep(0.5)
        if not health.get("vivado_available"):
            service.close()
            raise SynthesisError(f"Vivado not found at {health.get('vivado_path')} "
                                 "(pass vivado_path=... or set VIVADO_API_VIVADO_PATH).")
        return service

    def close(self) -> None:
        self._client.close()
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(10)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- API --------------------------------------------------------------------------

    def health(self) -> dict:
        return self._get("/health")

    def boards(self) -> dict[str, dict]:
        """``{board_id: {"part": ..., "family": ..., ...}}`` of the service."""
        if self._boards is None:
            self._boards = {b["board_id"]: b for b in self._get("/boards")["boards"]}
        return self._boards

    def board_for(self, device) -> str:
        """Board id of the service whose part is *device* (a board id is
        accepted as is)."""
        boards = self.boards()
        if isinstance(device, str) and device in boards:
            return device
        dev: Device = get_device(device)
        for bid, info in boards.items():
            if info["part"].lower().startswith(dev.name):
                return bid
        raise SynthesisError(f"The service has no board with a {dev.name} part "
                             f"(boards: {', '.join(f'{b} ({i['part']})' for b, i in boards.items())}).")

    def synthesize(self, files: dict[str, str], top: str, device="xc7a200t",
                   clock_period_ns: float | None = None, out_of_context: bool = True,
                   poll_s: float = 5.0, timeout_s: float = 4 * 3600) -> dict:
        """Synthesise *files* (``{name: VHDL}``) with *top* as top entity.

        Returns ``{"utilization", "timing", "power", "hierarchy", "elapsed_sec",
        "board", "job_id"}`` (``hierarchy``: utilisation of the top and of each
        instance in it, one dict per row); raises :class:`SynthesisError` when
        Vivado fails."""
        board = self.board_for(device)
        up = self._client.post("/upload", files=[("files", (n, s.encode(), "text/plain"))
                                                  for n, s in files.items()])
        _raise_for(up)
        ids = [f["file_id"] for f in up.json()["files"]]
        job = self._post("/jobs", {"board_id": board, "top_entity": top, "file_ids": ids})
        jid = job["job_id"]
        self._post(f"/jobs/{jid}/synthesize", {"clock_period_ns": clock_period_ns,
                                                "out_of_context": out_of_context})
        t0 = time.time()
        while (state := self._get(f"/jobs/{jid}")["status"]) not in ("synthesized", "failed"):
            if time.time() - t0 > timeout_s:
                raise SynthesisError(f"Synthesis of '{top}' still running after {timeout_s:.0f} s (job {jid}).")
            time.sleep(poll_s)
        res = self._get(f"/jobs/{jid}/synthesis")
        if state == "failed":
            raise SynthesisError(f"Synthesis of '{top}' failed: {res.get('error')}\n"
                                 + (res.get("log_tail") or "")[-3000:])
        return {"utilization": res.get("utilization"), "timing": res.get("timing"),
                "power": res.get("power"), "hierarchy": res.get("hierarchy"),
                "elapsed_sec": res.get("elapsed_sec"),
                "board": board, "job_id": jid}

    def log(self, job_id: str, kind: str = "synthesis") -> str:
        r = self._client.get(f"/jobs/{job_id}/log", params={"type": kind})
        _raise_for(r)
        return r.text

    # ---- helpers ------------------------------------------------------------------------

    def _get(self, path: str) -> dict:
        r = self._client.get(path)
        _raise_for(r)
        return r.json()

    def _post(self, path: str, body: dict) -> dict:
        r = self._client.post(path, json=body)
        _raise_for(r)
        return r.json()


def _raise_for(response) -> None:
    if response.status_code >= 400:
        raise SynthesisError(f"vivado_api {response.request.method} {response.request.url.path}: "
                             f"HTTP {response.status_code} {response.text[:500]}")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
