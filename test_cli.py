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


def run_cli(
    prompt: str,
    db_path: Path,
    weights_path: Path,
    *extra: str,
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI),
            prompt,
            "--db",
            str(db_path),
            "--weights",
            str(weights_path),
            *extra,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc, elapsed_ms


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="fuzzy_cli_test_"))
    tree = tmp / "root"
    db_path = tmp / "index.db"
    weights_path = tmp / "weights.npz"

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
            f.write_text("# test\n", encoding="utf-8")

        # 0. Zero-config first-run auto-bootstrap on completely empty isolated storage
        print("=== Test 0: First-Run Auto-Bootstrap ===")
        boot_env = os.environ.copy()
        boot_env["FUZZY_CLI_ROOTS"] = str(tree)
        boot_proc, boot_ms = run_cli(
            "move to parkin today project",
            db_path,
            weights_path,
            "--json",
            env=boot_env,
        )
        print(f"rc={boot_proc.returncode} ({boot_ms:.0f}ms)")
        assert boot_proc.returncode == 0, (
            f"Auto-bootstrap failed rc={boot_proc.returncode}\n"
            f"stdout={boot_proc.stdout}\nstderr={boot_proc.stderr}"
        )
        assert "First run detected" in boot_proc.stderr, (
            f"Expected first-run banner on stderr, got: {boot_proc.stderr!r}"
        )
        assert db_path.exists(), "Expected auto-bootstrap to create index.db"
        assert weights_path.exists(), "Expected auto-bootstrap to create weights.npz"
        boot_payload = json.loads(boot_proc.stdout)
        assert boot_payload["intent"] == "NAVIGATE"
        assert boot_payload["path"] == str(parkin)

        # 1. Verify precomputed Siamese vectors in SQLite
        conn = sqlite3.connect(db_path)
        null_sims = conn.execute("SELECT COUNT(*) FROM entries WHERE sim_vec IS NULL;").fetchone()[0]
        sim_sizes = {r[0] for r in conn.execute("SELECT length(sim_vec) FROM entries;").fetchall()}
        conn.close()
        assert null_sims == 0, f"Expected 0 NULL sim_vec rows, got {null_sims}"
        assert sim_sizes == {256}, f"Expected 256-byte (64xfloat32) sim_vec BLOBs, got {sim_sizes}"

        # 2. Verify --recompute-vectors updates embeddings cleanly
        recomp = subprocess.run(
            [
                sys.executable,
                str(INDEXER),
                "--recompute-vectors",
                "--db",
                str(db_path),
                "--weights",
                str(weights_path),
                "--stats",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Recomputed sim" in recomp.stdout
        print("\n=== Recompute Vectors ===")
        print(recomp.stdout.rstrip())

        # 3. Typo & scrambled word order NAVIGATE test
        print("\n=== Test 1: Typo + Scrambled Word Order NAVIGATE ===")
        proc, ms = run_cli("parkn tday folder to move", db_path, weights_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms) stdout={proc.stdout.strip()!r}")
        print(proc.stderr.rstrip())
        assert proc.returncode == 0, f"Expected rc=0, got {proc.returncode}"
        assert proc.stdout.strip() == f"CD:{parkin}", f"Expected CD:{parkin}, got {proc.stdout.strip()!r}"

        # 4. Multiple duplicate files FIND_FILE test
        print("\n=== Test 2: Duplicate Files FIND_FILE ===")
        proc, ms = run_cli("does app.py exists", db_path, weights_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms)")
        print(proc.stdout.rstrip())
        print(proc.stderr.rstrip())
        assert proc.returncode == 0
        for expected_path in (app_root, app_parkin, app_cool):
            assert str(expected_path) in proc.stdout, f"Missing {expected_path} in output"

        # 5. Folder existence check FIND_FOLDER test
        print("\n=== Test 3: Folder Existence FIND_FOLDER ===")
        proc, ms = run_cli("check if folder doodle lobby is there", db_path, weights_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms)")
        print(proc.stdout.rstrip())
        print(proc.stderr.rstrip())
        assert proc.returncode == 0
        assert str(doodle) in proc.stdout, f"Missing {doodle} in output"

        # 6. Ambiguous NAVIGATE test (close scores between backend-api and backend-api-v2)
        print("\n=== Test 4: Ambiguous NAVIGATE ===")
        proc, ms = run_cli("open backend api", db_path, weights_path, "--debug")
        print(f"rc={proc.returncode} ({ms:.1f}ms) stdout={proc.stdout.strip()!r}")
        print(proc.stderr.rstrip())
        assert proc.returncode in (0, 2), f"Unexpected rc={proc.returncode}"

        # 7. --json output test
        print("\n=== Test 5: JSON Output ===")
        proc, ms = run_cli("move to parkin today project", db_path, weights_path, "--json")
        payload = json.loads(proc.stdout)
        print(json.dumps(payload, indent=2))
        assert proc.returncode == 0
        assert payload["intent"] == "NAVIGATE"
        assert payload["path"] == str(parkin)

        # 8. --print-shell-hook test
        print("\n=== Test 6: Shell Hook Snippets ===")
        for shell in ("zsh", "bash", "powershell", "cmd"):
            hook = subprocess.run(
                [sys.executable, str(CLI), "--print-shell-hook", shell],
                capture_output=True,
                text=True,
                check=True,
            )
            assert hook.stdout.strip(), f"Empty shell hook for {shell}"
            print(f"  {shell}: {len(hook.stdout)} bytes OK")

        # 9. End-to-end latency benchmark (Python startup + SQLite + NumPy inference)
        print("\n=== Test 7: End-to-End Latency Benchmark ===")
        timings: list[float] = []
        for _ in range(5):
            proc, ms = run_cli("move to parkin today", db_path, weights_path)
            assert proc.returncode == 0
            timings.append(ms)
        avg_ms = sum(timings) / len(timings)
        min_ms = min(timings)
        max_ms = max(timings)
        print(
            f"Times (ms): {[round(t, 1) for t in timings]} | "
            f"min={min_ms:.1f}ms avg={avg_ms:.1f}ms max={max_ms:.1f}ms"
        )
        assert min_ms < 150.0, f"Expected end-to-end latency < 150ms, got min={min_ms:.1f}ms"

        print("\nALL V1.2.0 TESTS PASSED")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
