"""Runs FAISS in its own process: one short run to build, one long-running worker to search."""

import json
import subprocess
import sys
import tempfile
import threading
import weakref
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np

from app.rag.embeddings import Vectors

COMMAND = [sys.executable, "-I", str(Path(__file__).with_name("faiss_worker.py"))]
START_SECONDS = 60.0  # building an index, or loading one into a new worker
SEARCH_SECONDS = 10.0


class FaissWorkerError(RuntimeError):
    """A build or search failed. Messages never include query or document text."""


class _Interrupted(Exception):
    """The worker stopped because of another request, so this one is safe to repeat."""


def build_index(vectors: Vectors) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "vectors.npy", Path(folder) / "index.faiss"
        np.save(source, vectors, allow_pickle=False)
        try:
            completed = subprocess.run(
                [*COMMAND, "build", str(source), str(target)],
                capture_output=True,
                timeout=START_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise FaissWorkerError(f"FAISS build exceeded its {START_SECONDS:g}s deadline") from exc
        if completed.returncode != 0:
            raise FaissWorkerError(f"FAISS build failed with exit code {completed.returncode}")
        return target.read_bytes()


class _Session:
    """One worker process. A thread reads its replies and hands each to its caller by ID."""

    def __init__(self, index: bytes) -> None:
        self._process = subprocess.Popen(
            [*COMMAND, "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # native diagnostics can contain content
        )
        assert self._process.stdin is not None
        self._stdin = self._process.stdin
        # Separate locks: a sender can block on a full pipe, and the worker only drains
        # that pipe while its replies are still being read.
        self._sending = threading.Lock()
        self._lock = threading.Lock()  # guards _pending and stopped
        self._pending: dict[int, Future[dict[str, Any]]] = {0: Future()}
        self._next_id = 1
        self.stopped = False
        ready = self._pending[0]
        threading.Thread(target=self._read_replies, name="faiss-replies", daemon=True).start()
        # Also covers a worker that hangs while the index is still being written to it.
        watchdog = threading.Timer(START_SECONDS, self._process.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            self._stdin.write(json.dumps({"index_bytes": len(index)}).encode() + b"\n" + index)
            self._stdin.flush()
            self.details = ready.result()
        except (OSError, FaissWorkerError) as exc:
            self._process.kill()
            raise FaissWorkerError("FAISS worker could not load the index") from exc
        finally:
            watchdog.cancel()

    def request(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        future: Future[dict[str, Any]] = Future()
        with self._sending:
            request_id, self._next_id = self._next_id, self._next_id + 1
            with self._lock:
                if self.stopped:
                    raise _Interrupted
                self._pending[request_id] = future
            try:
                self._stdin.write(json.dumps({"id": request_id, **payload}).encode() + b"\n")
                self._stdin.flush()
            except OSError:
                pass  # the worker stopped: _read_replies fails this request with the others
        try:
            return future.result(timeout)
        except TimeoutError as exc:
            self._process.kill()
            raise FaissWorkerError(f"FAISS search exceeded its {timeout:g}s deadline") from exc

    def _read_replies(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            try:
                reply = json.loads(line)
            except ValueError:
                break  # cut off mid-line
            with self._lock:
                future = self._pending.pop(reply.pop("id"))
            if "error" in reply:
                future.set_exception(FaissWorkerError(f"FAISS search failed: {reply['error']}"))
            else:
                future.set_result(reply)
        self._process.kill()
        code = self._process.wait()
        with self._lock:
            self.stopped = True
            waiting = [self._pending[key] for key in sorted(self._pending)]
            self._pending.clear()
        # Requests run in order, so the oldest one was running when the worker stopped.
        for position, future in enumerate(waiting):
            future.set_exception(
                _Interrupted()
                if position
                else FaissWorkerError(f"FAISS worker stopped with exit code {code}")
            )

    def close(self) -> None:
        """Called when nothing can use the worker any more, or at interpreter exit."""
        if self._pending:
            self._process.kill()
        try:
            self._stdin.close()  # the worker exits when its input ends
        except OSError:
            pass


class FaissWorker:
    """Searches one index in a process that keeps it loaded.

    The process starts on first use and is replaced after a crash or a timeout. The
    request that was running then fails; the ones waiting behind it are repeated once.
    The process closes when the last reference to this object goes, so a replaced
    index stays available until the tasks still using it are finished.
    """

    def __init__(self, index: bytes) -> None:
        self._index = index
        self._lock = threading.Lock()
        self._session: _Session | None = None
        self._cleanup: Any = None

    def _live_session(self) -> _Session:
        with self._lock:
            if self._session is None or self._session.stopped:
                if self._cleanup is not None:
                    self._cleanup()
                self._session = _Session(self._index)
                self._cleanup = weakref.finalize(self, self._session.close)
            return self._session

    @property
    def details(self) -> dict[str, Any]:
        """The loaded index's dimension and count, and whether its vectors are normalized."""
        return self._live_session().details

    def search(
        self, query: Vectors, top_k: int, score_rows: list[int] | None = None
    ) -> dict[str, Any]:
        payload = {"query": query.tolist(), "top_k": top_k, "score_rows": score_rows or []}
        for _ in range(2):
            try:
                return self._live_session().request(payload, SEARCH_SECONDS)
            except _Interrupted:
                continue
        raise FaissWorkerError("FAISS worker stopped twice during this search")
