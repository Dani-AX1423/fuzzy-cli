#!/usr/bin/env python3
"""Fast SQLite filesystem indexer using deterministic character n-gram vectors."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from tokenizer import DEFAULT_DIM, char_ngram_vector, normalize_text

def _default_storage_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return Path(base) / "fuzzy-cli"
    return Path(os.path.expanduser("~/.local/share/fuzzy-cli"))


STORAGE_DIR = _default_storage_dir()
DB_PATH = STORAGE_DIR / "index.db"
WEIGHTS_PATH = STORAGE_DIR / "weights.npz"

DEFAULT_ROOTS = (
    Path.home() / "Projects",
    Path.home() / "Documents",
    Path.home() / "Downloads",
    Path.home() / "Desktop",
    Path.home() / "vault",
)

IGNORE_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".cache",
        ".local",
        "target",
        "build",
        "dist",
        ".aws-sam",
        ".next",
        ".nuxt",
        ".tox",
        ".pytest_cache",
        "site-packages",
        "AppData",
        "$RECYCLE.BIN",
        "System Volume Information",
        "ProgramData",
        "Windows",
    }
)

IGNORE_DIR_SUFFIXES = (".dist-info", ".egg-info")


def _should_ignore_dir(name: str) -> bool:
    """Return True if a directory name should be skipped during indexing."""
    return name in IGNORE_DIRS or name.endswith(IGNORE_DIR_SUFFIXES)

BATCH_SIZE = 1000

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    name TEXT,
    normalized_name TEXT,
    full_path TEXT UNIQUE,
    is_dir INTEGER,
    vec BLOB,
    sim_vec BLOB
);
CREATE TABLE IF NOT EXISTS dir_mtimes (
    path TEXT PRIMARY KEY,
    mtime REAL
);
"""

UPSERT_SQL = """
INSERT OR REPLACE INTO entries (name, normalized_name, full_path, is_dir, vec, sim_vec)
VALUES (?, ?, ?, ?, ?, ?);
"""


def _load_siamese_params(weights_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load (Ws, bs) from ``weights_path`` if it exists."""
    if not weights_path.exists():
        return None
    with np.load(weights_path) as data:
        if "Ws" not in data or "bs" not in data:
            return None
        return data["Ws"].astype(np.float32), data["bs"].astype(np.float32)


def _project_siamese(vecs: np.ndarray, ws: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """Project (N, 512) vectors into L2-normalized (N, 64) Siamese embeddings."""
    h = np.tanh(vecs @ ws + bs)
    norm = np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
    return (h / norm).astype(np.float32)


def init_db(db_path: Path) -> sqlite3.Connection:
    """Ensure parent directory exists and open/initialize the SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.executescript(SCHEMA_SQL)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(entries);").fetchall()}
    if "sim_vec" not in cols:
        conn.execute("ALTER TABLE entries ADD COLUMN sim_vec BLOB;")
    conn.commit()
    return conn


def iter_entries(
    root: Path,
    dim: int = DEFAULT_DIM,
    siam_params: tuple[np.ndarray, np.ndarray] | None = None,
) -> Iterator[tuple[str, str, str, int, bytes, bytes | None]]:
    """Recursively scan ``root`` with ``os.scandir``, skipping ignored dirs."""
    stack: list[str] = [str(root)]

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    name = entry.name
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue

                    if is_dir and _should_ignore_dir(name):
                        continue

                    full_path = entry.path
                    normalized = normalize_text(name)
                    vec = char_ngram_vector(name, dim=dim)
                    vec_bytes = vec.tobytes()
                    sim_bytes: bytes | None = None
                    if siam_params is not None:
                        ws, bs = siam_params
                        sim_bytes = _project_siamese(vec[None, :], ws, bs)[0].tobytes()
                    yield (name, normalized, full_path, 1 if is_dir else 0, vec_bytes, sim_bytes)

                    if is_dir:
                        stack.append(full_path)
        except OSError:
            continue


def _prune_missing_rows(conn: sqlite3.Connection) -> tuple[int, int]:
    """Delete SQLite entries and dir_mtimes rows whose paths no longer exist on disk."""
    stale_entries = [
        (row_id,)
        for (row_id, full_path) in conn.execute("SELECT id, full_path FROM entries;").fetchall()
        if not full_path or not os.path.exists(full_path)
    ]
    stale_dirs = [
        (dir_path,)
        for (dir_path,) in conn.execute("SELECT path FROM dir_mtimes;").fetchall()
        if not dir_path or not os.path.isdir(dir_path)
    ]
    if stale_entries:
        conn.executemany("DELETE FROM entries WHERE id = ?;", stale_entries)
    if stale_dirs:
        conn.executemany("DELETE FROM dir_mtimes WHERE path = ?;", stale_dirs)
    return len(stale_entries), len(stale_dirs)


def index_roots(
    roots: list[Path],
    db_path: Path = DB_PATH,
    dim: int = DEFAULT_DIM,
    weights_path: Path = WEIGHTS_PATH,
) -> float:
    """Index all files and directories under ``roots`` into SQLite.

    Returns the total indexing duration in seconds.
    """
    start = time.perf_counter()
    siam_params = _load_siamese_params(weights_path)
    conn = init_db(db_path)
    try:
        batch: list[tuple[str, str, str, int, bytes, bytes | None]] = []
        mtime_batch: list[tuple[str, float]] = []
        with conn:
            for root in roots:
                if not root.exists():
                    continue
                stack = [str(root)]
                while stack:
                    current = stack.pop()
                    try:
                        cur_mtime = os.stat(current).st_mtime
                        mtime_batch.append((current, cur_mtime))
                        with os.scandir(current) as it:
                            for entry in it:
                                name = entry.name
                                try:
                                    is_dir = entry.is_dir(follow_symlinks=False)
                                except OSError:
                                    continue

                                if is_dir and _should_ignore_dir(name):
                                    continue

                                full_path = entry.path
                                normalized = normalize_text(name)
                                vec = char_ngram_vector(name, dim=dim)
                                vec_bytes = vec.tobytes()
                                sim_bytes: bytes | None = None
                                if siam_params is not None:
                                    ws, bs = siam_params
                                    sim_bytes = _project_siamese(vec[None, :], ws, bs)[0].tobytes()
                                batch.append((name, normalized, full_path, 1 if is_dir else 0, vec_bytes, sim_bytes))

                                if len(batch) >= BATCH_SIZE:
                                    conn.executemany(UPSERT_SQL, batch)
                                    batch.clear()

                                if is_dir:
                                    stack.append(full_path)
                    except OSError:
                        continue
            if batch:
                conn.executemany(UPSERT_SQL, batch)
            if mtime_batch:
                conn.executemany(
                    "INSERT OR REPLACE INTO dir_mtimes (path, mtime) VALUES (?, ?);",
                    mtime_batch,
                )
            _prune_missing_rows(conn)
    finally:
        conn.close()

    return time.perf_counter() - start


def index_roots_incremental(
    roots: list[Path],
    db_path: Path = DB_PATH,
    dim: int = DEFAULT_DIM,
    weights_path: Path = WEIGHTS_PATH,
) -> tuple[int, int, float]:
    """Incrementally re-index only directories whose ``mtime`` changed.

    Returns ``(modified_dirs, upserted_entries, duration_seconds)``.
    """
    start = time.perf_counter()
    siam_params = _load_siamese_params(weights_path)
    conn = init_db(db_path)
    modified_dirs = 0
    upserted = 0

    try:
        cached = dict(conn.execute("SELECT path, mtime FROM dir_mtimes;").fetchall())
        batch: list[tuple[str, str, str, int, bytes, bytes | None]] = []
        mtime_updates: list[tuple[str, float]] = []

        for root in roots:
            if not root.exists():
                continue
            stack = [str(root)]
            while stack:
                current = stack.pop()
                try:
                    cur_mtime = os.stat(current).st_mtime
                except OSError:
                    continue

                prev_mtime = cached.get(current)
                dir_changed = (prev_mtime is None) or (cur_mtime != prev_mtime)

                try:
                    with os.scandir(current) as it:
                        if dir_changed:
                            modified_dirs += 1
                            mtime_updates.append((current, cur_mtime))
                        for entry in it:
                            name = entry.name
                            try:
                                is_dir = entry.is_dir(follow_symlinks=False)
                            except OSError:
                                continue

                            if is_dir and _should_ignore_dir(name):
                                continue

                            full_path = entry.path
                            if dir_changed:
                                normalized = normalize_text(name)
                                vec = char_ngram_vector(name, dim=dim)
                                vec_bytes = vec.tobytes()
                                sim_bytes: bytes | None = None
                                if siam_params is not None:
                                    ws, bs = siam_params
                                    sim_bytes = _project_siamese(vec[None, :], ws, bs)[0].tobytes()
                                batch.append((name, normalized, full_path, 1 if is_dir else 0, vec_bytes, sim_bytes))
                                upserted += 1

                            if is_dir:
                                stack.append(full_path)
                except OSError:
                    continue

        with conn:
            if batch:
                conn.executemany(UPSERT_SQL, batch)
            if mtime_updates:
                conn.executemany(
                    "INSERT OR REPLACE INTO dir_mtimes (path, mtime) VALUES (?, ?);",
                    mtime_updates,
                )
            _prune_missing_rows(conn)
    finally:
        conn.close()

    return modified_dirs, upserted, time.perf_counter() - start


def recompute_siamese_vectors(
    db_path: Path = DB_PATH,
    weights_path: Path = WEIGHTS_PATH,
    dim: int = DEFAULT_DIM,
) -> tuple[int, float]:
    """Recompute ``sim_vec`` for all existing DB entries without re-crawling disk.

    Returns ``(updated_count, duration_seconds)``.
    """
    start = time.perf_counter()
    siam_params = _load_siamese_params(weights_path)
    if siam_params is None:
        raise FileNotFoundError(f"Siamese weights not found at {weights_path}")
    ws, bs = siam_params

    conn = init_db(db_path)
    try:
        rows = conn.execute("SELECT id, vec FROM entries;").fetchall()
        if not rows:
            return 0, time.perf_counter() - start

        ids = [r[0] for r in rows]
        vecs = np.vstack([np.frombuffer(r[1], dtype=np.float32, count=dim) for r in rows])
        sim_vecs = _project_siamese(vecs, ws, bs)
        updates = [(sim_vecs[i].tobytes(), ids[i]) for i in range(len(ids))]

        with conn:
            conn.executemany("UPDATE entries SET sim_vec = ? WHERE id = ?;", updates)
    finally:
        conn.close()

    return len(ids), time.perf_counter() - start


def get_stats(db_path: Path = DB_PATH) -> tuple[int, int, int]:
    """Return ``(num_dirs, num_files, db_size_bytes)`` for ``db_path``."""
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT "
            "COALESCE(SUM(CASE WHEN is_dir = 1 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(CASE WHEN is_dir = 0 THEN 1 ELSE 0 END), 0) "
            "FROM entries;"
        ).fetchone()
    finally:
        conn.close()

    num_dirs, num_files = int(row[0]), int(row[1])
    size_bytes = db_path.stat().st_size if db_path.exists() else 0
    return num_dirs, num_files, size_bytes


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a compact human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def resolve_roots(raw_roots: list[str]) -> list[Path]:
    """Resolve CLI root paths or fall back to existing default directories."""
    if raw_roots:
        return [Path(p).expanduser().resolve() for p in raw_roots]
    roots: list[Path] = []
    for candidate in DEFAULT_ROOTS:
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)
    return roots


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index filesystem paths into SQLite with deterministic char n-gram vectors."
    )
    parser.add_argument(
        "roots",
        nargs="*",
        help="Target root directories to index (defaults to ~/Projects, ~/Documents, ~/Downloads).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DB_PATH,
        help=f"Path to SQLite index database (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS_PATH,
        help=f"Path to trained HybridNavNet weights (default: {WEIGHTS_PATH}).",
    )
    parser.add_argument(
        "--recompute-vectors",
        action="store_true",
        help="Recompute 64-dim Siamese sim_vec BLOBs for all indexed entries without re-crawling disk.",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Only re-index directories whose mtime has changed since the last scan.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print total indexed folders, files, DB size, and indexing duration.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db_path = args.db.expanduser()
    weights_path = args.weights.expanduser()

    if args.recompute_vectors:
        try:
            count, duration = recompute_siamese_vectors(db_path=db_path, weights_path=weights_path)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if args.stats:
            num_dirs, num_files, size_bytes = get_stats(db_path)
            print(f"Recomputed sim  : {count} entries")
            print(f"Indexed folders : {num_dirs}")
            print(f"Indexed files   : {num_files}")
            print(f"DB path         : {db_path}")
            print(f"DB size         : {format_bytes(size_bytes)} ({size_bytes} bytes)")
            print(f"Duration        : {duration * 1000:.2f} ms ({duration:.4f} s)")
        return 0

    roots = resolve_roots(args.roots)
    if not roots:
        print("No valid target directories found to index.", file=sys.stderr)
        return 1

    if args.incremental:
        mod_dirs, upserted, duration = index_roots_incremental(
            roots, db_path=db_path, weights_path=weights_path
        )
        if args.stats:
            num_dirs, num_files, size_bytes = get_stats(db_path)
            print(f"Modified dirs   : {mod_dirs}")
            print(f"Upserted rows   : {upserted}")
            print(f"Indexed folders : {num_dirs}")
            print(f"Indexed files   : {num_files}")
            print(f"DB path         : {db_path}")
            print(f"DB size         : {format_bytes(size_bytes)} ({size_bytes} bytes)")
            print(f"Duration        : {duration * 1000:.2f} ms ({duration:.4f} s)")
        return 0

    duration = index_roots(roots, db_path=db_path, weights_path=weights_path)

    if args.stats:
        num_dirs, num_files, size_bytes = get_stats(db_path)
        print(f"Indexed folders : {num_dirs}")
        print(f"Indexed files   : {num_files}")
        print(f"DB path         : {db_path}")
        print(f"DB size         : {format_bytes(size_bytes)} ({size_bytes} bytes)")
        print(f"Duration        : {duration * 1000:.2f} ms ({duration:.4f} s)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
