#!/usr/bin/env python3
"""Synthetic training data generator for fuzzy-cli's HybridNavNet."""

from __future__ import annotations

import os
import random
import sqlite3
from pathlib import Path

import numpy as np

from tokenizer import DEFAULT_DIM, char_ngram_vector, normalize_text

def _default_storage_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return Path(base) / "fuzzy-cli"
    return Path(os.path.expanduser("~/.local/share/fuzzy-cli"))


STORAGE_DIR = _default_storage_dir()
DB_PATH = STORAGE_DIR / "index.db"
DATA_PATH = STORAGE_DIR / "train_data.npz"

DEFAULT_FOLDERS = [
    "ParkinToday-v2",
    "My-Cool_Project",
    "DoodleLobby",
    "backend-api",
    "frontend-web",
    "fuzzy-cli",
    "neural-search",
    "auth-service",
    "data-pipeline",
    "mobile-app",
    "rust-engine",
    "docker-configs",
    "dotfiles",
    "infra-terraform",
    "design-system",
    "analytics-dashboard",
    "chat-server",
    "payment-gateway",
    "notes-vault",
    "ml-experiments",
    "media-player",
    "blog-platform",
    "game-engine",
    "cli-tools",
    "weather-app",
    "task-manager",
    "cloud-sync",
    "video-editor",
    "smart-home",
    "graph-db",
    "search-indexer",
    "docs-site",
    "billing-worker",
    "event-bus",
    "cache-proxy",
    "scheduler-core",
    "image-tools",
    "audio-mixer",
    "crypto-wallet",
    "study-notes",
]

DEFAULT_FILES = [
    "app.py",
    "main.rs",
    "config.json",
    "Dockerfile",
    "docker-compose.yml",
    "README.md",
    "pyproject.toml",
    "Cargo.toml",
    "package.json",
    "tsconfig.json",
    "Makefile",
    "index.ts",
    "server.go",
    "schema.sql",
    "database.py",
    "router.ts",
    "auth_handler.py",
    "model_weights.npz",
    "tokenizer.py",
    "indexer.py",
    "train_loop.py",
    "pipeline.yaml",
    "settings.ini",
    "secrets.env",
    "notes.txt",
    "deploy.sh",
    "install.sh",
    "styles.css",
    "layout.html",
    "utils.js",
    "client.py",
    "worker.go",
    "parser.rs",
    "validator.ts",
    "metrics.json",
    "logging.conf",
    "report.pdf",
    "backup.tar.gz",
    "migrations.sql",
    "requirements.txt",
]

NAVIGATE_TEMPLATES = [
    "go to {t}",
    "move me into the {t} folder",
    "move me to {t}",
    "cd project {t}",
    "cd {t}",
    "cd into {t}",
    "take me to {t}",
    "take me to the {t} directory",
    "jump to {t}",
    "jump into {t}",
    "switch to {t}",
    "navigate to {t}",
    "navigate to {t} folder",
    "head into {t}",
    "bring me to {t}",
    "enter {t} directory",
    "go to the {t} folder inside {p}",
    "take me to {t} in the {p} project",
    "cd into {t} under {p}",
    "switch to the {t} directory inside the {p} project",
    "{t} folder to move",
    "into {t} go",
]

FIND_FILE_TEMPLATES = [
    "does {t} exist",
    "where is {t} located",
    "where is {t}",
    "find {t}",
    "find file {t}",
    "check if file {t} is there",
    "check if {t} exists",
    "locate file {t}",
    "locate {t}",
    "search for {t}",
    "search for file {t}",
    "is there a file named {t}",
    "is there a file called {t}",
    "do i have {t}",
    "do i have file {t}",
    "show me file {t}",
    "look for {t}",
    "where is the file {t} inside {p}",
    "find {t} in the {p} folder inside {p2}",
    "check if {t} exists under {p} in {p2}",
    "{t} file where",
    "{t} file locate",
]

FIND_FOLDER_TEMPLATES = [
    "does folder {t} exist",
    "is there a directory named {t}",
    "is there a folder called {t}",
    "check if folder {t} exists",
    "check if directory {t} exists",
    "find {t}",
    "find folder {t}",
    "find directory {t}",
    "where is {t}",
    "where is {t} project",
    "where is {t} folder",
    "where is folder {t}",
    "where is the {t} directory",
    "locate {t}",
    "locate folder {t}",
    "locate directory {t}",
    "search for folder {t}",
    "search for dir {t}",
    "do i have a folder named {t}",
    "is folder {t} present",
    "check dir {t}",
    "does directory {t} exist",
    "where is the {t} folder inside the {p} project",
    "find directory {t} under {p} in {p2}",
    "{t} folder exist",
    "{t} directory check",
]

OPEN_TARGET_TEMPLATES = [
    "open {t}",
    "open project {t}",
    "open folder {t}",
    "open file {t}",
    "open {t} dir",
    "open {t} in vscode",
    "open {t} in code",
    "open {t} with nano",
    "open {t} using vscode",
    "open {t} using nano",
    "open {t} inside {p}",
    "open {t} in {p}",
    "open {t} of {p}",
    "open {t} under {p}",
    "open the {t} in {p} folder inside the {p2} project",
    "please open the {t} file inside the {p} folder of {p2}",
    "open {t} in {p} inside {p2} with nano",
    "open {t} in {p} inside {p2} in vscode",
    "edit {t}",
    "edit {t} of {p}",
    "edit {t} in {p}",
    "edit the {t} file inside the {p} directory of {p2}",
    "edit {t} with nano",
    "launch {t}",
    "launch {t} in code",
    "launch {t} in vscode",
    "launch the {t} project inside {p} in vscode",
    "open {t} for editing",
    "open it",
    "open it in vscode",
    "open it with nano",
    "open 2",
    "open 1",
    "edit it",
]

PEEK_TARGET_TEMPLATES = [
    "peek {t}",
    "peek at {t}",
    "peek {t} of {p}",
    "peek {t} in {p}",
    "peek {t} inside {p}",
    "peek the {t} file in {p} inside the {p2} project",
    "inspect {t}",
    "inspect the {t} folder",
    "inspect {t} inside {p}",
    "inspect the {t} in {p} directory of {p2}",
    "show contents of {t}",
    "show the contents of {t} inside {p}",
    "show me what is inside {t}",
    "read {t}",
    "read {t} of {p}",
    "read the {t} file in {p} inside the {p2} project",
    "cat {t}",
    "cat {t} in {p}",
    "cat {t} of {p}",
    "cat the {t} inside {p} under {p2}",
    "ls {t}",
    "ls {t} inside {p}",
    "list files in {t}",
    "list contents of {t} folder in {p}",
    "preview {t}",
    "preview {t} in {p} inside {p2}",
    "view {t} of {p}",
    "what is in {t}",
    "peek it",
    "peek 2",
    "peek 1",
    "inspect it",
]

FILLERS = [
    "yo",
    "hey",
    "pls",
    "please",
    "quickly",
    "fast",
    "the",
    "uh",
    "like",
    "with name",
    "right now",
    "bro",
    "real quick",
    "for me",
]

VOWELS = set("aeiouAEIOU")


def _is_camelcase(name: str) -> bool:
    return any(c.islower() for c in name) and any(c.isupper() for c in name)


def load_entries_from_db(db_path: Path = DB_PATH) -> tuple[list[str], list[str]]:
    """Read real folder and file names from SQLite, falling back to defaults.

    Oversamples shallow project folders (depth <= 3 relative to ``~``) or
    folders with hyphens, underscores, or CamelCase by 5x.
    """
    folders: list[str] = []
    files: list[str] = []
    home = os.path.expanduser("~")

    if db_path.exists():
        try:
            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute("SELECT name, full_path, is_dir FROM entries;").fetchall()
            finally:
                conn.close()
            for name, full_path, is_dir in rows:
                if not name or not normalize_text(name):
                    continue
                if is_dir:
                    try:
                        rel = os.path.relpath(full_path, home)
                        depth = len(Path(rel).parts)
                    except (ValueError, TypeError):
                        depth = 99
                    is_project_like = (
                        depth <= 3
                        or "-" in name
                        or "_" in name
                        or _is_camelcase(name)
                    )
                    repeat = 5 if is_project_like else 1
                    folders.extend([name] * repeat)
                else:
                    files.append(name)
        except sqlite3.Error:
            pass

    if len(folders) < 10:
        seen = set(folders)
        folders.extend(f for f in DEFAULT_FOLDERS if f not in seen)
    if len(files) < 10:
        seen = set(files)
        files.extend(f for f in DEFAULT_FILES if f not in seen)

    return folders, files


def corrupt_name(name: str, rng: random.Random) -> str:
    """Apply realistic human typing noise to a file or folder name."""
    s = name

    # Maybe split CamelCase / strip separators to mimic casual typing
    if rng.random() < 0.7:
        s = normalize_text(s)
    elif rng.random() < 0.5:
        s = s.replace("-", " ").replace("_", " ")

    # Occasionally drop a trailing version token (e.g., "parkin today v2" -> "parkin today")
    if " " in s and rng.random() < 0.25:
        parts = s.split(" ")
        if len(parts) > 1 and (parts[-1].startswith("v") and parts[-1][1:].isdigit() or len(parts[-1]) <= 2):
            s = " ".join(parts[:-1])

    # Drop a separator or space occasionally
    if " " in s and rng.random() < 0.2:
        parts = s.split(" ")
        if len(parts) > 1:
            idx = rng.randrange(len(parts) - 1)
            parts[idx : idx + 2] = [parts[idx] + parts[idx + 1]]
            s = " ".join(parts)

    chars = list(s)

    # Drop 1-2 vowels inside longer tokens
    if rng.random() < 0.55 and len(chars) >= 4:
        vowel_idxs = [i for i, ch in enumerate(chars) if ch in VOWELS and i > 0 and chars[i - 1] != " "]
        if vowel_idxs:
            num_drop = 1 if len(vowel_idxs) < 3 or rng.random() < 0.6 else 2
            for idx in sorted(rng.sample(vowel_idxs, min(num_drop, len(vowel_idxs))), reverse=True):
                del chars[idx]

    # Swap two adjacent characters
    if rng.random() < 0.45 and len(chars) >= 3:
        swap_candidates = [
            i for i in range(len(chars) - 1) if chars[i] != " " and chars[i + 1] != " "
        ]
        if swap_candidates:
            i = rng.choice(swap_candidates)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]

    # Drop a random non-space character
    if rng.random() < 0.25 and len(chars) >= 5:
        non_space = [i for i, ch in enumerate(chars) if ch != " "]
        if non_space:
            del chars[rng.choice(non_space)]

    s = "".join(chars).strip()
    if not s:
        s = normalize_text(name)

    # Case mismatch
    r = rng.random()
    if r < 0.15:
        s = s.upper()
    elif r < 0.30:
        s = s.title()

    return s


def build_prompt_and_labels(
    template: str,
    target_text: str,
    noisy: bool,
    rng: random.Random,
    parent_text: str = "",
    parent2_text: str = "",
) -> tuple[str, list[tuple[str, float]]]:
    """Expand a template into (prompt_text, [(token, label), ...])."""
    target_tokens = [tok for tok in target_text.split() if tok]
    if not target_tokens:
        target_tokens = [target_text]

    labeled: list[tuple[str, float]] = []
    if "{t}" not in template:
        for w in template.split():
            labeled.append((w, 0.0))
    else:
        for part in template.split():
            if part == "{t}":
                for w in target_tokens:
                    labeled.append((w, 1.0))
            elif part == "{p}":
                p_toks = [tok for tok in (parent_text or "main").split() if tok]
                for w in p_toks:
                    labeled.append((w, 1.0))
            elif part == "{p2}":
                p2_toks = [tok for tok in (parent2_text or "projects").split() if tok]
                for w in p2_toks:
                    labeled.append((w, 1.0))
            else:
                labeled.append((part, 0.0))

    if noisy:
        # Inject 1-2 filler phrases at random positions
        n_fillers = rng.choice((1, 1, 2))
        for _ in range(n_fillers):
            filler_words = rng.choice(FILLERS).split()
            pos = rng.choice((0, len(labeled), rng.randint(0, len(labeled))))
            for offset, fw in enumerate(filler_words):
                labeled.insert(pos + offset, (fw, 0.0))

        # Occasionally shuffle word order only for short prompts without nested connectors
        has_nested = any(p in template for p in ("{p}", "{p2}"))
        if not has_nested and rng.random() < 0.25:
            rng.shuffle(labeled)

        # Random case jitter on a few tokens
        if rng.random() < 0.35:
            labeled = [
                (w.upper() if rng.random() < 0.2 else w.lower(), lbl)
                for w, lbl in labeled
            ]

    prompt_text = " ".join(w for w, _ in labeled)
    return prompt_text, labeled


def generate_dataset(
    num_prompts: int = 5000,
    dim: int = DEFAULT_DIM,
    seed: int = 42,
    db_path: Path = DB_PATH,
    out_path: Path = DATA_PATH,
) -> dict[str, int]:
    """Generate synthetic training data and save to compressed ``.npz``."""
    rng = random.Random(seed)
    folders, files = load_entries_from_db(db_path)

    # Deduplicate normalized candidate pool for Siamese retrieval
    cand_map: dict[str, str] = {}
    for raw in folders + files:
        norm = normalize_text(raw)
        if norm and norm not in cand_map:
            cand_map[norm] = raw
    candidate_norms = sorted(cand_map.keys())
    candidate_raws = [cand_map[n] for n in candidate_norms]
    candidate_vecs = np.vstack([char_ngram_vector(n, dim=dim) for n in candidate_norms]).astype(
        np.float32
    )
    norm_to_cand_idx = {n: i for i, n in enumerate(candidate_norms)}

    intent_specs = [
        (0, NAVIGATE_TEMPLATES, folders),
        (1, FIND_FILE_TEMPLATES, files),
        (2, FIND_FOLDER_TEMPLATES, folders),
        (3, OPEN_TARGET_TEMPLATES, folders + files),
        (4, PEEK_TARGET_TEMPLATES, folders + files),
    ]

    prompt_vecs = np.zeros((num_prompts, dim), dtype=np.float32)
    intent_labels = np.zeros(num_prompts, dtype=np.int64)

    # Deduplicate token vectors to keep disk and RAM footprint tiny
    token_vec_cache: dict[str, int] = {}
    token_vecs_list: list[np.ndarray] = []
    token_vec_ids: list[int] = []
    token_prompt_ids: list[int] = []
    token_labels_list: list[float] = []

    def get_token_id(tok: str) -> int:
        key = normalize_text(tok)
        idx = token_vec_cache.get(key)
        if idx is None:
            idx = len(token_vecs_list)
            token_vec_cache[key] = idx
            token_vecs_list.append(char_ngram_vector(tok, dim=dim))
        return idx

    siam_anchor_vecs = np.zeros((num_prompts, dim), dtype=np.float32)
    siam_pos_idx = np.zeros(num_prompts, dtype=np.int32)
    siam_neg_idx = np.zeros(num_prompts, dtype=np.int32)

    num_cands = len(candidate_norms)

    files_with_ext = [f for f in files if "." in f and not f.startswith(".") and f.rsplit(".", 1)[1].isalnum()]
    if not files_with_ext:
        files_with_ext = files

    for i in range(num_prompts):
        intent_id, templates, pool = intent_specs[i % len(intent_specs)]
        template = rng.choice(templates)
        if intent_id == 1 and "file" not in template:
            raw_target = rng.choice(files_with_ext)
        elif intent_id in (3, 4) and rng.random() < 0.5:
            raw_target = rng.choice(files_with_ext)
        else:
            raw_target = rng.choice(pool)
        norm_target = normalize_text(raw_target)
        if not norm_target:
            raw_target = DEFAULT_FOLDERS[0]
            norm_target = normalize_text(raw_target)

        noisy = rng.random() < 0.55
        display_target = corrupt_name(raw_target, rng) if noisy else (
            norm_target if rng.random() < 0.5 else raw_target
        )

        parent_text = ""
        parent2_text = ""
        if "{p}" in template:
            raw_p = rng.choice(folders)
            parent_text = normalize_text(raw_p) or raw_p
        if "{p2}" in template:
            raw_p2 = rng.choice(folders)
            parent2_text = normalize_text(raw_p2) or raw_p2

        prompt_text, labeled_tokens = build_prompt_and_labels(
            template,
            display_target,
            noisy=noisy,
            rng=rng,
            parent_text=parent_text,
            parent2_text=parent2_text,
        )

        prompt_vecs[i] = char_ngram_vector(prompt_text, dim=dim)
        intent_labels[i] = intent_id

        for tok, lbl in labeled_tokens:
            token_vec_ids.append(get_token_id(tok))
            token_prompt_ids.append(i)
            token_labels_list.append(lbl)

        # Siamese triplet: corrupted query -> exact normalized target vs random other entry
        siam_query = corrupt_name(raw_target, rng) if rng.random() < 0.85 else norm_target
        siam_anchor_vecs[i] = char_ngram_vector(siam_query, dim=dim)
        pos_i = norm_to_cand_idx[norm_target]
        neg_i = rng.randrange(num_cands - 1)
        if neg_i >= pos_i:
            neg_i += 1
        siam_pos_idx[i] = pos_i
        siam_neg_idx[i] = neg_i

    token_vecs = np.vstack(token_vecs_list).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        prompt_vecs=prompt_vecs,
        intent_labels=intent_labels,
        token_vecs=token_vecs,
        token_vec_ids=np.array(token_vec_ids, dtype=np.int32),
        token_prompt_ids=np.array(token_prompt_ids, dtype=np.int32),
        token_labels=np.array(token_labels_list, dtype=np.float32),
        candidate_vecs=candidate_vecs,
        candidate_norms=np.array(candidate_norms, dtype=object),
        candidate_raws=np.array(candidate_raws, dtype=object),
        siam_anchor_vecs=siam_anchor_vecs,
        siam_pos_idx=siam_pos_idx,
        siam_neg_idx=siam_neg_idx,
    )

    return {
        "prompts": num_prompts,
        "tokens": len(token_labels_list),
        "unique_tokens": len(token_vecs_list),
        "candidates": num_cands,
        "folders": len(folders),
        "files": len(files),
        "size_bytes": out_path.stat().st_size,
    }


def main() -> int:
    stats = generate_dataset()
    print(f"Saved dataset   : {DATA_PATH}")
    print(f"Prompts         : {stats['prompts']} (folders pool={stats['folders']}, files pool={stats['files']})")
    print(f"Tokens          : {stats['tokens']} ({stats['unique_tokens']} unique)")
    print(f"Siamese cands   : {stats['candidates']}")
    print(f"File size       : {stats['size_bytes'] / 1024:.2f} KB ({stats['size_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
