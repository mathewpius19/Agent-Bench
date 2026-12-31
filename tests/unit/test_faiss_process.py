"""The long-running FAISS worker, tested with real processes: callers, failures, clean-up."""

import gc
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.api import dependencies
from app.api.dependencies import _load_retriever
from app.rag import faiss_process
from app.rag.embeddings import EmbeddingSpec
from app.rag.faiss_process import FaissWorker, FaissWorkerError, build_index
from app.rag.retriever import Retriever

ROOT = Path(__file__).parents[2]
SIZE = 1200


@pytest.fixture(scope="module")
def index() -> bytes:
    """Row i points at angle i/SIZE of a quarter turn, so each query has one right answer."""
    return build_index(directions(range(SIZE)))


def directions(rows: Any) -> Any:
    angles = np.array(list(rows)) / SIZE * np.pi / 2
    return np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


def nearest(worker: FaissWorker, row: int, top_k: int = 1) -> int:
    return int(worker.search(directions([row]), top_k)["rows"][0])


def pid(worker: FaissWorker) -> int:
    return worker._live_session()._process.pid


def running(process_id: int) -> bool:
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(condition: Callable[[], bool], seconds: float = 10) -> bool:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    return condition()


def test_one_process_serves_every_search(index: bytes) -> None:
    worker = FaissWorker(index)
    first = pid(worker)
    assert [nearest(worker, row) for row in (3, 700, 41)] == [3, 700, 41]
    assert pid(worker) == first
    assert worker.details["count"] == SIZE


def test_simultaneous_callers_each_get_their_own_answer(index: bytes) -> None:
    worker = FaissWorker(index)
    rows = [(i * 37) % SIZE for i in range(400)]
    many = list(range(SIZE))  # large requests and replies, so the pipes both ways fill up
    with ThreadPoolExecutor(32) as pool:
        replies = list(pool.map(lambda r: worker.search(directions([r]), 1000, many), rows))
    assert [reply["rows"][0] for reply in replies] == rows


def test_crash_fails_the_running_search_repeats_the_rest_and_restarts(index: bytes) -> None:
    worker = FaissWorker(index)
    session, crashed = worker._live_session(), pid(worker)
    os.kill(crashed, signal.SIGSTOP)  # hold the worker so that searches queue up
    with ThreadPoolExecutor(4) as pool:
        futures = []
        for count, row in enumerate((10, 20, 30, 40), 1):
            futures.append(pool.submit(nearest, worker, row))
            assert wait_until(lambda count=count: len(session._pending) == count)  # type: ignore[misc]
        os.kill(crashed, signal.SIGKILL)
        with pytest.raises(FaissWorkerError, match="stopped with exit code -9"):
            futures[0].result()
        assert [f.result() for f in futures[1:]] == [20, 30, 40]
    assert pid(worker) != crashed


def test_a_worker_that_dies_while_idle_is_replaced_unnoticed(index: bytes) -> None:
    worker = FaissWorker(index)
    session = worker._live_session()
    os.kill(pid(worker), signal.SIGKILL)
    assert wait_until(lambda: session.stopped)
    assert nearest(worker, 5) == 5


def test_hung_search_times_out_and_the_next_one_works(
    index: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = FaissWorker(index)
    hung = pid(worker)
    monkeypatch.setattr(faiss_process, "SEARCH_SECONDS", 0.3)
    os.kill(hung, signal.SIGSTOP)
    with pytest.raises(FaissWorkerError, match="deadline"):
        nearest(worker, 1)
    monkeypatch.setattr(faiss_process, "SEARCH_SECONDS", 10)
    assert nearest(worker, 2) == 2
    assert wait_until(lambda: not running(hung))


def test_a_bad_request_fails_alone(index: bytes) -> None:
    worker = FaissWorker(index)
    process = pid(worker)
    with pytest.raises(FaissWorkerError, match="search failed: AssertionError"):
        worker.search(np.ones((1, 3), dtype=np.float32), 1)
    assert nearest(worker, 9) == 9
    assert pid(worker) == process


def test_an_unreadable_index_is_an_error() -> None:
    with pytest.raises(FaissWorkerError, match="could not load the index"):
        _ = FaissWorker(b"not an index").details


# --- loading, replacing and closing --------------------------------------------


class Embedder:
    spec = EmbeddingSpec("fixture", "revision-1", 2, 256)

    def encode(self, texts: list[str]) -> Any:
        return directions(range(len(texts)))


def ingest(folder: Path, name: str) -> str:
    """Publish a one-passage index and return its generation."""
    chunk: dict[str, str | int] = {
        "chunk_id": name,
        "document_id": name,
        "source": f"/{name}.md",
        "content_sha256": "r",
        "chunk_index": 0,
        "text": name,
    }
    Retriever.build([chunk], Embedder()).store.save(folder)
    return (folder / "CURRENT").read_text()


@pytest.fixture(autouse=True)
def no_loaded_indexes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dependencies, "_loaded", {})


def test_reingest_lets_a_running_task_finish_then_closes_the_old_worker(tmp_path: Path) -> None:
    embedder = Embedder()
    running_task: Any = _load_retriever(str(tmp_path), ingest(tmp_path, "old"), embedder)
    old = pid(running_task.store._worker)

    later: Any = _load_retriever(str(tmp_path), ingest(tmp_path, "new"), embedder)
    assert later.search("x", 1)[0]["chunk_id"] == "new"
    assert running_task.search("x", 1)[0]["chunk_id"] == "old"
    assert running(old)

    del running_task
    gc.collect()
    assert wait_until(lambda: not running(old))
    assert later.search("x", 1)[0]["chunk_id"] == "new"


def test_only_the_latest_used_indexes_stay_loaded(tmp_path: Path) -> None:
    embedder, processes = Embedder(), []
    for i in range(dependencies.MAX_LOADED_INDEXES + 1):
        folder = tmp_path / str(i)
        retriever: Any = _load_retriever(str(folder), ingest(folder, "a"), embedder)
        processes.append(pid(retriever.store._worker))
    del retriever
    gc.collect()
    assert wait_until(lambda: not running(processes[0]))
    assert all(running(p) for p in processes[1:])


@pytest.mark.parametrize("ending", ["exit", "kill"])
def test_no_worker_outlives_its_parent(ending: str, tmp_path: Path) -> None:
    script = (
        "import sys, os, signal, numpy as np\n"
        "from app.rag.faiss_process import FaissWorker, build_index\n"
        "w = FaissWorker(build_index(np.eye(2, dtype=np.float32)))\n"
        "print(w._live_session()._process.pid, flush=True)\n"
        "if sys.argv[1] == 'kill': os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, ending], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == (0 if ending == "exit" else -signal.SIGKILL), done.stderr
    assert wait_until(lambda: not running(int(done.stdout)))
