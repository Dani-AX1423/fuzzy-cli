#!/usr/bin/env python3
"""End-to-end verification and latency benchmark suite for fuzzy_cli.py."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
INDEXER = PROJ_DIR / "indexer.py"
CLI = PROJ_DIR / "fuzzy_cli.py"
WEIGHTS = Path(os.path.expanduser("~/.local/share/fuzzy-cli/weights.npz"))


def run_cli(prompt: str, db_path: Path, *extra: str) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(CLI), prompt, "--db", str(db_path), "--weights", str(WEIGHTS), *extra],
        capture_output=True,
        text=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc, elapsed_ms


def main() -> int:
    assert WEIGHTS.exists(), f"Missing trained weights at {WEIGHTS}. Run train.py first."

    tmp = Path(tempfile.mkdtemp(prefix="fuzzy_cli_s3_"))
    tree = tmp / "root"
    db_path = tmp / "index.db"

    try:
        # Build realistic test filesystem tree
        parkin = tree / "ParkinToday-v2"
        doodle = tree / "DoodleLobby"
        cool = tree / "My-Cool_Project"
        backend = tree / "backend-api"
        backend2 = tree / "backend-api-v2"
        for d in (parkin / "src", doodle, cool, backend, backend2):
            d.mkdir(parents=True)

        app_root = tree / "app.py"
        app_parkin = parkin / "src" / "app.py"
        app_cool = cool / "app.py"
        config_file = backend / "config.json"
        for f in (app_root, app_parkin, app_cool, config_file):
            f.write_text("# test\n")

        # 1. Index test tree with precomputed Siamese vectors
        res = subprocess.run(
            [sys.executable, str(INDEXER), str(tree), "--db", str(db_path), "--weights", str(WEIGHTS), "--stats"],
            check=True,
            capture_output=True,
            text=True,
        )
        print("=== Indexer ===")
        print(res.stdout.rstrip())

        conn = sqlite3.connect(db_path)
        null_sims = conn.execute("SELECT COUNT(*) FROM entries WHERE sim_vec IS NULL;").fetchone()[0]
        sim_sizes = {r[0] for r in conn.execute("SELECT length(sim_vec) FROM entries;").fetchall()}
        conn.close()
        assert null_sims == 0, f"Expected 0 NULL sim_vec rows, got {null_sims}"
        assert sim_sizes == {256}, f"Expected 256-byte (64xfloat32) sim_vec BLOBs, got {sim_sizes}"

        # 2. Verify --recompute-vectors updates embeddings cleanly
        recomp = subprocess.run(
            [sys.executable, str(INDEXER), "--recompute-vectors", "--db", str(db_path), "--weights", str(WEIGHTS), "--stats"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Recomputed sim" in recomp.stdout
        print("\n=== Recompute Vectors ===")
        print(recomp.stdout.rstrip())

        # 3. Typo & scrambled word order NAVIGATE test
        print("\n=== Test 1: Typo + Scrambled Word Order NAVIGATE ===")
        proc, ms = run_cli("parkn tday folder to move", db_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms) stdout={proc.stdout.strip()!r}")
        print(proc.stderr.rstrip())
        assert proc.returncode == 0, f"Expected rc=0, got {proc.returncode}"
        assert proc.stdout.strip() == f"CD:{parkin}", f"Expected CD:{parkin}, got {proc.stdout.strip()!r}"

        # 4. Multiple duplicate files FIND_FILE test
        print("\n=== Test 2: Duplicate Files FIND_FILE ===")
        proc, ms = run_cli("does app.py exists", db_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms)")
        print(proc.stdout.rstrip())
        print(proc.stderr.rstrip())
        assert proc.returncode == 0
        for expected_path in (app_root, app_parkin, app_cool):
            assert str(expected_path) in proc.stdout, f"Missing {expected_path} in output"

        # 5. Folder existence check FIND_FOLDER test
        print("\n=== Test 3: Folder Existence FIND_FOLDER ===")
        proc, ms = run_cli("check if folder doodle lobby is there", db_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms)")
        print(proc.stdout.rstrip())
        print(proc.stderr.rstrip())
        assert proc.returncode == 0
        assert str(doodle) in proc.stdout, f"Missing {doodle} in output"

        # 6. Ambiguous NAVIGATE test (close scores between backend-api and backend-api-v2)
        print("\n=== Test 4: Ambiguous NAVIGATE ===")
        proc, ms = run_cli("open backend api", db_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms) stdout={proc.stdout.strip()!r}")
        print(proc.stderr.rstrip())
        assert proc.returncode in (0, 2), f"Unexpected rc={proc.returncode}"

        # 7. --json output test
        print("\n=== Test 5: JSON Output ===")
        proc, ms = run_cli("move to parkin today project", db_path, "--json")
        payload = json.loads(proc.stdout)
        print(json.dumps(payload, indent=2))
        assert proc.returncode == 0
        assert payload["intent"] == "NAVIGATE"
        assert payload["path"] == str(parkin)

        # 8. End-to-end latency benchmark (Python startup + SQLite + NumPy inference)
        print("\n=== Test 6: End-to-End Latency Benchmark ===")
        timings: list[float] = []
        for _ in range(5):
            proc, ms = run_cli("move to parkin today", db_path)
            assert proc.returncode == 0
            timings.append(ms)
        avg_ms = sum(timings) / len(timings)
        min_ms = min(timings)
        max_ms = max(timings)
        print(f"Times (ms): {[round(t, 1) for t in timings]} | min={min_ms:.1f}ms avg={avg_ms:.1f}ms max={max_ms:.1f}ms")
        assert min_ms < 80.0, f"Expected end-to-end latency < 80ms, got min={min_ms:.1f}ms"

        print("\nALL STAGE 3 TESTS PASSED")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
