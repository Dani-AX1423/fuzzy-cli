#!/usr/bin/env python3
"""Sub-20ms inference CLI for fuzzy-cli using HybridNavNet + precomputed SQLite vectors."""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

import gen_data
import indexer
import train
from model import INTENT_NAMES, HybridNavNet
from tokenizer import DEFAULT_DIM, char_ngram_vector, normalize_text

VERSION = "2.0.1"


def _default_storage_dir() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return os.path.join(base, "fuzzy-cli")
    return os.path.expanduser("~/.local/share/fuzzy-cli")


STORAGE_DIR = _default_storage_dir()
DB_PATH = os.path.join(STORAGE_DIR, "index.db")
WEIGHTS_PATH = os.path.join(STORAGE_DIR, "weights.npz")
LAST_RESULTS_PATH = os.path.join(STORAGE_DIR, "last_results.json")

TOKEN_THRESHOLD = 0.45
NAV_THRESHOLD = 0.65
NAV_MARGIN = 0.08
FIND_THRESHOLD = 0.60
DEFAULT_MAX_RESULTS = 8

GREETINGS = frozenset({"hi", "hello", "hey", "yo", "sup", "help"})
PRONOUNS = frozenset({"it", "there", "that", "this"})
SHALLOW_DEPTH_BONUS = 0.08
SHALLOW_MAX_DEPTH = 3
BURIED_PATH_PENALTY = 0.08
BURIED_PATH_SEGMENTS = ("/bin/", "/build/", "/src/", "/legacy/", "/node_modules/")
PARENT_MATCH_BOOST = 0.25
EXACT_CHILD_LEAF_BONUS = 0.10
PARENT_MISMATCH_PENALTY = 0.35

FILLER_WORDS = frozenset(
    {
        "project",
        "folder",
        "dir",
        "directory",
        "repo",
        "repository",
        "app",
        "file",
        "the",
        "a",
        "an",
        "my",
        "this",
        "that",
    }
)

ORDINAL_MAP: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "7th": 7,
    "eighth": 8,
    "8th": 8,
    "ninth": 9,
    "9th": 9,
    "tenth": 10,
    "10th": 10,
}

RELATIONAL_SPLIT_RE = re.compile(r"\s+(?:of|in|inside|under)\s+", re.IGNORECASE)
SLASH_PATH_RE = re.compile(r"([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+)")
EDITOR_CLAUSE_RE = re.compile(
    r"\s+(?:in|with|using)\s+(?P<editor>vscode|vs\s+code|code|nano)(?:\s+mode)?\s*$",
    re.IGNORECASE,
)
OPTION_PREFIX_RE = re.compile(
    r"^(?:option|result|number|num|item|#)\s*", re.IGNORECASE
)

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "into",
        "in",
        "for",
        "of",
        "is",
        "are",
        "there",
        "me",
        "my",
        "i",
        "go",
        "move",
        "cd",
        "open",
        "edit",
        "launch",
        "peek",
        "inspect",
        "read",
        "cat",
        "ls",
        "list",
        "preview",
        "view",
        "show",
        "contents",
        "what",
        "at",
        "take",
        "jump",
        "switch",
        "navigate",
        "head",
        "bring",
        "enter",
        "find",
        "locate",
        "search",
        "check",
        "if",
        "does",
        "do",
        "have",
        "where",
        "located",
        "exist",
        "exists",
        "present",
        "file",
        "folder",
        "dir",
        "directory",
        "project",
        "named",
        "called",
        "with",
        "using",
        "name",
        "inside",
        "under",
        "editing",
        "yo",
        "hey",
        "pls",
        "please",
        "quickly",
        "fast",
        "bro",
        "uh",
        "like",
    }
)


def _extract_editor_preference(prompt: str) -> tuple[str | None, str]:
    """Detect trailing editor clause ('in vscode', 'with nano', etc.) and strip it."""
    m = EDITOR_CLAUSE_RE.search(prompt)
    if not m:
        return None, prompt
    raw_ed = m.group("editor").lower().replace(" ", "")
    editor = "code" if raw_ed in ("vscode", "code") else "nano"
    cleaned = prompt[: m.start()].strip()
    return editor, cleaned


def _resolve_editor(explicit_editor: str | None, is_dir: bool) -> str:
    """Select editor according to explicit preference, target type, and PATH."""
    if os.name == "nt":
        if explicit_editor == "nano":
            return "nano" if shutil.which("nano") else "notepad"
        if explicit_editor == "code":
            if shutil.which("code"):
                return "code"
            return "explorer" if is_dir else "notepad"
        if shutil.which("code"):
            return "code"
        return "explorer" if is_dir else "notepad"

    if explicit_editor == "nano":
        return "nano"
    if explicit_editor == "code":
        if shutil.which("code"):
            return "code"
        return os.environ.get("EDITOR") or "nano"
    if is_dir:
        if shutil.which("code"):
            return "code"
        return os.environ.get("EDITOR") or "nano"
    return "nano"


def _strip_filler(phrase: str) -> str:
    """Strip leading and trailing filler words from a relational phrase part."""
    tokens = [t for t in phrase.strip().split() if t]
    while tokens and normalize_text(tokens[0]) in FILLER_WORDS:
        tokens.pop(0)
    while tokens and normalize_text(tokens[-1]) in FILLER_WORDS:
        tokens.pop()
    return " ".join(tokens)


def _parse_relational_query(prompt: str) -> tuple[str, list[str]] | None:
    """Parse multi-hop relational paths into ``(leaf, [nearest_parent, ..., outer])``.

    Examples:
    - ``"app.py in main folder inside the confman project"``
      -> ``("app.py", ["main", "confman"])``
    - ``"confman/main/app.py"``
      -> ``("app.py", ["main", "confman"])``
    """
    tokens = [t for t in prompt.strip().split() if t]
    while tokens and normalize_text(tokens[0]) in STOPWORDS:
        tokens.pop(0)
    cleaned = " ".join(tokens).strip()
    if not cleaned:
        return None

    parts = RELATIONAL_SPLIT_RE.split(cleaned)
    if len(parts) >= 2:
        cleaned_parts = [_strip_filler(p) for p in parts]
        cleaned_parts = [p for p in cleaned_parts if p]
        if len(cleaned_parts) >= 2:
            return cleaned_parts[0], cleaned_parts[1:]

    m_slash = SLASH_PATH_RE.search(cleaned)
    if m_slash:
        seg_parts = [_strip_filler(p) for p in m_slash.group(1).split("/")]
        seg_parts = [p for p in seg_parts if p]
        if len(seg_parts) >= 2:
            return seg_parts[-1], list(reversed(seg_parts[:-1]))

    return None


def _count_ordered_ancestors(norm_path: str, norm_ancestors: list[str]) -> int:
    """Count how many ancestors match in order (outermost -> innermost) inside ``norm_path``."""
    if not norm_ancestors:
        return 0
    compact_path = norm_path.replace(" ", "")
    matched = 0
    pos = 0
    compact_pos = 0

    for anc in reversed(norm_ancestors):
        if not anc:
            continue
        idx = norm_path.find(anc, pos)
        if idx != -1:
            matched += 1
            pos = idx + len(anc)
            continue
        compact_anc = anc.replace(" ", "")
        if len(compact_anc) >= 3:
            c_idx = compact_path.find(compact_anc, compact_pos)
            if c_idx != -1:
                matched += 1
                compact_pos = c_idx + len(compact_anc)
    return matched


def _relational_path_adjustments(
    paths: list[str],
    norm_child: str,
    norm_ancestors: list[str],
    raw_sims: np.ndarray,
    min_leaf_sim: float = 0.45,
) -> tuple[np.ndarray, list[bool], list[int]]:
    """Boost paths matching ancestor chain in order when raw leaf similarity >= min_leaf_sim."""
    adj = np.zeros(len(paths), dtype=np.float32)
    all_matched: list[bool] = []
    match_counts: list[int] = []
    compact_child = norm_child.replace(" ", "")
    total_anc = len(norm_ancestors)

    for i, path in enumerate(paths):
        norm_path = normalize_text(path)
        count = _count_ordered_ancestors(norm_path, norm_ancestors)
        match_counts.append(count)
        all_matched.append(count == total_anc)
        if count > 0:
            if float(raw_sims[i]) >= min_leaf_sim:
                ratio = count / total_anc
                delta = PARENT_MATCH_BOOST * ratio
                leaf = normalize_text(os.path.basename(path.rstrip(os.sep)))
                if leaf == norm_child or (
                    len(compact_child) >= 3 and leaf.replace(" ", "") == compact_child
                ):
                    delta += EXACT_CHILD_LEAF_BONUS
                elif norm_child and (
                    leaf.startswith(norm_child + " ") or leaf == norm_child
                ):
                    delta += EXACT_CHILD_LEAF_BONUS * 0.8
            else:
                delta = 0.0
        else:
            delta = -PARENT_MISMATCH_PENALTY
        adj[i] = delta

    return adj, all_matched, match_counts


def _resolve_followup_index(norm_target: str, raw_target: str) -> int | None:
    """Return 1-based result index for pronouns or numbered references, else None."""
    if norm_target in PRONOUNS:
        return 1

    cleaned = OPTION_PREFIX_RE.sub("", raw_target.strip()).strip().lower()
    cleaned_norm = normalize_text(cleaned)
    if cleaned in ORDINAL_MAP:
        return ORDINAL_MAP[cleaned]
    if cleaned_norm in ORDINAL_MAP:
        return ORDINAL_MAP[cleaned_norm]
    if cleaned.isdigit():
        idx = int(cleaned)
        if idx >= 1:
            return idx
    return None


def _save_last_results(paths: list[str]) -> None:
    """Persist ordered full paths from the most recent FIND query."""
    try:
        os.makedirs(STORAGE_DIR, exist_ok=True)
        with open(LAST_RESULTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(paths, fh)
    except OSError:
        pass


def _load_last_result(index: int, prefer_dir: bool = True) -> tuple[str | None, int]:
    """Load 1-based index from last_results.json; return (resolved_path, total_count)."""
    try:
        with open(LAST_RESULTS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None, 0
    if not isinstance(data, list) or not data:
        return None, 0
    if index < 1 or index > len(data):
        return None, len(data)
    saved = str(data[index - 1]).strip()
    if not saved:
        return None, len(data)
    resolved = os.path.dirname(saved) if (prefer_dir and os.path.isfile(saved)) else saved
    if not os.path.exists(resolved):
        return None, len(data)
    return resolved, len(data)


def _format_size(num_bytes: int) -> str:
    """Format byte count into a compact human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{int(num_bytes)} B"


def _detect_git_branch(dir_path: str) -> str | None:
    """Read current git branch name from .git/HEAD without spawning git."""
    head_path = os.path.join(dir_path, ".git", "HEAD")
    try:
        with open(head_path, "r", encoding="utf-8") as fh:
            content = fh.read().strip()
    except OSError:
        return None
    if content.startswith("ref: refs/heads/"):
        return content[len("ref: refs/heads/") :]
    if len(content) >= 7:
        return content[:7]
    return None


def _render_peek_file(full_path: str, use_color: bool, max_lines: int = 35) -> tuple[bool, list[str], dict[str, object]]:
    """Build smart cat preview lines for a file, detecting binary files safely."""
    disp = _display_path(full_path)
    try:
        st = os.stat(full_path)
        size_str = _format_size(st.st_size)
        with open(full_path, "rb") as bf:
            sample = bf.read(1024)
    except OSError as exc:
        return False, [f"Cannot read {disp}: {exc}"], {"error": str(exc)}

    if b"\x00" in sample:
        mime_type = mimetypes.guess_type(full_path)[0] or "binary"
        header = f"{disp} · {size_str} · {mime_type}"
        lines = [f"\033[1m{header}\033[0m" if use_color else header, "  (binary file — preview skipped)"]
        return True, lines, {"kind": "file", "binary": True, "mime": mime_type, "size": size_str}

    try:
        with open(full_path, "r", encoding="utf-8", errors="replace") as tf:
            all_lines = tf.read().splitlines()
    except OSError as exc:
        return False, [f"Cannot read {disp}: {exc}"], {"error": str(exc)}

    total_lines = len(all_lines)
    header = f"{disp} · {total_lines} lines · {size_str}"
    out: list[str] = [f"\033[1m{header}\033[0m" if use_color else header]
    shown = all_lines[:max_lines]
    for idx, line in enumerate(shown, start=1):
        if use_color:
            out.append(f"\033[2m{idx:3d} │\033[0m {line}")
        else:
            out.append(f"{idx:3d} │ {line}")
    if total_lines > max_lines:
        rem = total_lines - max_lines
        out.append(f"\033[2m… ({rem} more lines)\033[0m" if use_color else f"… ({rem} more lines)")
    return True, out, {"kind": "file", "binary": False, "lines": total_lines, "size": size_str}


def _render_peek_dir(full_path: str, use_color: bool, max_items: int = 25) -> tuple[bool, list[str], dict[str, object]]:
    """Build directory overview lines (folders first in bold cyan, files second)."""
    disp = _display_path(full_path)
    try:
        with os.scandir(full_path) as it:
            entries = list(it)
    except OSError as exc:
        return False, [f"Cannot list {disp}: {exc}"], {"error": str(exc)}

    dirs: list[str] = []
    files: list[str] = []
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=False):
                dirs.append(entry.name)
            else:
                files.append(entry.name)
        except OSError:
            files.append(entry.name)

    dirs.sort(key=str.lower)
    files.sort(key=str.lower)

    branch = _detect_git_branch(full_path)
    f_word = "folder" if len(dirs) == 1 else "folders"
    fi_word = "file" if len(files) == 1 else "files"
    header = f"{disp} · {len(dirs)} {f_word}, {len(files)} {fi_word}"
    if branch:
        header += f" · git:{branch}"

    out: list[str] = [f"\033[1m{header}\033[0m" if use_color else header]
    items: list[tuple[str, bool]] = [(d, True) for d in dirs] + [(f, False) for f in files]
    shown = items[:max_items]
    for name, is_d in shown:
        if is_d:
            label = f"\033[1;36m{name}/\033[0m" if use_color else f"{name}/"
        else:
            label = name
        out.append(f"  {label}")
    if len(items) > max_items:
        rem = len(items) - max_items
        out.append(f"\033[2m… and {rem} more items\033[0m" if use_color else f"… and {rem} more items")
    return True, out, {"kind": "dir", "folders": len(dirs), "files": len(files), "branch": branch}


def _display_path(full_path: str) -> str:
    """Replace leading $HOME path with ~ for compact display."""
    home = os.path.expanduser("~").rstrip(os.sep)
    if full_path == home:
        return "~"
    if full_path.startswith(home + os.sep):
        return "~" + full_path[len(home) :]
    return full_path


def _highlight_path(display_path: str, is_file: bool, use_color: bool) -> str:
    """Color-code parent path dim and leaf name bold cyan (dir) or green (file)."""
    if not use_color:
        return display_path
    leaf_color = "\033[1;32m" if is_file else "\033[1;36m"
    slash = max(display_path.rfind("/"), display_path.rfind("\\"))
    if slash == -1:
        return f"{leaf_color}{display_path}\033[0m"
    parent = display_path[: slash + 1]
    leaf = display_path[slash + 1 :]
    return f"\033[2m{parent}\033[0m{leaf_color}{leaf}\033[0m"


def _format_relative_mtime(full_path: str) -> str:
    """Return human-readable relative modification time."""
    try:
        diff = max(0.0, time.time() - os.stat(full_path).st_mtime)
    except OSError:
        return "unknown"
    if diff < 60:
        return "just now"
    if diff < 3600:
        return f"{int(diff // 60)}m ago"
    if diff < 86400:
        return f"{int(diff // 3600)}h ago"
    if diff < 2592000:
        return f"{int(diff // 86400)}d ago"
    if diff < 31536000:
        return f"{int(diff // 2592000)}mo ago"
    return f"{int(diff // 31536000)}y ago"


def _match_pct(score: float) -> int:
    """Convert raw/adjusted score to a clamped integer percentage [0, 100]."""
    return max(0, min(100, int(round(score * 100))))


def _dir_depth_adjustments(paths: list[str]) -> np.ndarray:
    """Compute shallow-root bonus and buried-path penalty for directory paths."""
    home = os.path.expanduser("~")
    home_prefix = home.rstrip(os.sep) + os.sep
    adj = np.zeros(len(paths), dtype=np.float32)

    for i, path in enumerate(paths):
        delta = 0.0
        if path.startswith(home_prefix):
            rel = path[len(home_prefix) :]
            depth = len([seg for seg in rel.split(os.sep) if seg])
            if depth <= SHALLOW_MAX_DEPTH:
                delta += SHALLOW_DEPTH_BONUS

        norm_path = path.replace("\\", "/")
        padded = norm_path if norm_path.endswith("/") else norm_path + "/"
        if any(seg in padded for seg in BURIED_PATH_SEGMENTS):
            delta -= BURIED_PATH_PENALTY

        adj[i] = delta

    return adj


def _extract_target(
    prompt: str, prompt_vec: np.ndarray, net: HybridNavNet
) -> tuple[str, list[tuple[str, float]]]:
    """Score prompt tokens with the Token Scorer MLP and extract target phrase."""
    raw_tokens = prompt.split()
    if not raw_tokens:
        return "", []

    word_vecs = np.vstack([char_ngram_vector(tok) for tok in raw_tokens]).astype(np.float32)
    scores = net.score_tokens(word_vecs, prompt_vec)
    token_scores = [(tok, float(s)) for tok, s in zip(raw_tokens, scores)]

    selected = [tok for tok, s in token_scores if s > TOKEN_THRESHOLD]
    if not selected:
        selected = [tok for tok in raw_tokens if normalize_text(tok) not in STOPWORDS]
    if not selected:
        selected = raw_tokens

    return " ".join(selected), token_scores


def _has_file_extension(text: str) -> bool:
    """Return True if any token looks like it has a file extension (e.g. ``app.py``)."""
    for tok in text.split():
        dot = tok.rfind(".")
        if dot > 0 and dot < len(tok) - 1:
            ext = tok[dot + 1 :]
            if 1 <= len(ext) <= 10 and ext.isalnum():
                return True
    return False


def _prompt_mentions_file(prompt: str) -> bool:
    """Return True if the prompt explicitly contains the word ``file``."""
    return "file" in prompt.lower().replace(",", " ").replace("?", " ").split()


def _prompt_mentions_dir(prompt: str) -> bool:
    """Return True if the prompt explicitly contains a directory cue word."""
    tokens = prompt.lower().replace(",", " ").replace("?", " ").split()
    return any(t in ("folder", "dir", "directory", "project") for t in tokens)


def _infer_custom_sync_roots(db_path: str) -> list[str]:
    """Infer root directories recorded in a custom DB's ``dir_mtimes`` table."""
    try:
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute("SELECT path FROM dir_mtimes;").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    existing = [r[0] for r in rows if r[0] and os.path.isdir(r[0])]
    if not existing:
        return []
    # Keep only shallowest paths not nested inside another recorded path.
    existing.sort(key=lambda p: (p.count(os.sep), len(p)))
    roots: list[str] = []
    for path in existing:
        if not any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots):
            roots.append(path)
    return roots


def _auto_incremental_sync(db_path: str, weights_path: str, debug: bool) -> bool:
    """Run a fast incremental index update once on a zero-match miss."""
    from pathlib import Path
    import indexer

    db_p = Path(db_path)
    if db_p.resolve() == Path(DB_PATH).resolve():
        roots = indexer.resolve_roots([])
    else:
        roots = [Path(p) for p in _infer_custom_sync_roots(db_path)]
    if not roots:
        return False

    try:
        mod_dirs, upserted, dur = indexer.index_roots_incremental(
            roots, db_path=db_p, weights_path=Path(weights_path)
        )
    except Exception as exc:
        if debug:
            print(f"[debug] auto-sync failed: {exc}", file=sys.stderr)
        return False

    if debug:
        print(
            f"[debug] auto-sync: modified_dirs={mod_dirs} upserted={upserted} "
            f"elapsed={dur * 1000:.2f}ms",
            file=sys.stderr,
        )
    return True


def _load_candidates(
    db_path: str, is_dir: int | None, net: HybridNavNet
) -> tuple[list[str], list[str], np.ndarray]:
    """Load candidate paths, normalized names, and 64-dim Siamese matrix.

    When ``is_dir`` is ``None``, loads both directories and files.
    """
    conn = sqlite3.connect(db_path)
    try:
        if is_dir is None:
            rows = conn.execute(
                "SELECT full_path, normalized_name, sim_vec, vec FROM entries;"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT full_path, normalized_name, sim_vec, vec FROM entries WHERE is_dir = ?;",
                (is_dir,),
            ).fetchall()
    finally:
        conn.close()

    if not rows:
        return [], [], np.zeros((0, net.siam_dim), dtype=np.float32)

    paths: list[str] = []
    norms: list[str] = []
    sim_list: list[np.ndarray] = []
    missing_indices: list[int] = []
    missing_vecs: list[np.ndarray] = []

    for i, (full_path, norm_name, sim_blob, vec_blob) in enumerate(rows):
        paths.append(full_path)
        norms.append(norm_name or "")
        if sim_blob is not None:
            sim_list.append(np.frombuffer(sim_blob, dtype=np.float32, count=net.siam_dim))
        else:
            sim_list.append(None)  # type: ignore[arg-type]
            missing_indices.append(i)
            missing_vecs.append(np.frombuffer(vec_blob, dtype=np.float32, count=DEFAULT_DIM))

    if missing_indices:
        projected = net.encode(np.vstack(missing_vecs))
        for j, idx in enumerate(missing_indices):
            sim_list[idx] = projected[j]

    matrix = np.vstack(sim_list).astype(np.float32, copy=False)
    return paths, norms, matrix


HOME_ALIASES = frozenset({"~", "home", "home directory", "home folder", "home dir"})


def _resolve_direct_root(target_query: str, norm_target: str, prompt_no_editor: str) -> str | None:
    """Directly resolve '~', 'home', or top-level default roots (~/Projects, etc.)."""
    home = os.path.expanduser("~").rstrip(os.sep)
    raw_target = target_query.strip().rstrip(os.sep)
    raw_tokens = [t.strip().rstrip(os.sep) for t in prompt_no_editor.split() if t.strip()]

    # Exact home match (including shell-expanded /home/<user>)
    if (
        raw_target == "~"
        or raw_target == home
        or norm_target in HOME_ALIASES
        or target_query.strip().lower() in HOME_ALIASES
        or any(tok == "~" or tok == home for tok in raw_tokens)
    ):
        return home

    # Strip stopwords/fillers from prompt to catch e.g. "go to home directory" or "go to projects"
    cleaned_tokens = [
        normalize_text(t)
        for t in raw_tokens
        if normalize_text(t) and normalize_text(t) not in STOPWORDS
    ]
    cleaned_norm = " ".join(cleaned_tokens).strip()
    if cleaned_norm == "home":
        return home

    # Direct top-level indexed roots (~/Projects, ~/Documents, ~/Downloads, ~/Desktop, ~/vault)
    for root in indexer.DEFAULT_ROOTS:
        if not root.is_dir():
            continue
        root_str = str(root).rstrip(os.sep)
        root_norm = normalize_text(root.name)
        if (
            raw_target == root_str
            or norm_target == root_norm
            or cleaned_norm == root_norm
            or any(tok == root_str for tok in raw_tokens)
        ):
            return root_str

    return None


def _run_query(
    prompt: str,
    db_path: str,
    weights_path: str,
    as_json: bool,
    debug: bool,
) -> int:
    t0 = time.perf_counter()

    if not os.path.exists(weights_path):
        print(f"Weights not found at {weights_path}. Run 'python3 train.py' first.", file=sys.stderr)
        return 1
    if not os.path.exists(db_path):
        print(f"Index not found at {db_path}. Run 'python3 indexer.py' first.", file=sys.stderr)
        return 1

    net = HybridNavNet()
    net.load_weights(weights_path)

    # 1. Intent classification
    prompt_vec = char_ngram_vector(prompt)
    intent_probs = net.predict_intent(prompt_vec)
    intent_idx = int(np.argmax(intent_probs))
    intent = INTENT_NAMES[intent_idx]
    intent_conf = float(intent_probs[intent_idx])

    # Extract explicit editor preference (e.g. "in vscode", "with nano")
    explicit_editor, prompt_no_editor = _extract_editor_preference(prompt)

    # 2. Token extraction + relational / follow-up detection
    target_query, token_scores = _extract_target(prompt_no_editor, prompt_vec, net)
    norm_target = normalize_text(target_query)

    # Follow-up memory for NAVIGATE, OPEN_TARGET, PEEK_TARGET
    if intent in ("NAVIGATE", "OPEN_TARGET", "PEEK_TARGET"):
        followup_idx = _resolve_followup_index(norm_target, target_query)
        if followup_idx is not None:
            resolved, total_saved = _load_last_result(
                followup_idx, prefer_dir=(intent == "NAVIGATE")
            )
            if not resolved:
                if total_saved == 0:
                    msg = "No recent search results found."
                else:
                    msg = (
                        f"Result #{followup_idx} is out of range "
                        f"(last search had {total_saved} result{'s' if total_saved != 1 else ''})."
                    )
                if as_json:
                    print(
                        json.dumps(
                            {
                                "intent": intent,
                                "confidence": round(intent_conf, 4),
                                "target": target_query,
                                "status": "not_found",
                                "matches": [],
                            }
                        )
                    )
                else:
                    print(msg, file=sys.stderr)
                return 1
            if intent == "NAVIGATE":
                if as_json:
                    print(
                        json.dumps(
                            {
                                "intent": intent,
                                "confidence": round(intent_conf, 4),
                                "target": target_query,
                                "status": "ok",
                                "path": resolved,
                                "from_memory": True,
                                "memory_index": followup_idx,
                                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            }
                        )
                    )
                else:
                    print(f"CD:{resolved}")
                return 0
            if intent == "OPEN_TARGET":
                is_dir_target = os.path.isdir(resolved)
                editor = _resolve_editor(explicit_editor, is_dir=is_dir_target)
                disp = _display_path(resolved)
                cmd_str = f'{editor} "{resolved}"'
                if as_json:
                    print(
                        json.dumps(
                            {
                                "intent": intent,
                                "confidence": round(intent_conf, 4),
                                "target": target_query,
                                "status": "ok",
                                "path": resolved,
                                "editor": editor,
                                "command": cmd_str,
                                "from_memory": True,
                                "memory_index": followup_idx,
                                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            }
                        )
                    )
                else:
                    print(f"Target : {disp}", file=sys.stderr)
                    print(f"Action : {cmd_str}", file=sys.stderr)
                    print(f"OPEN:{editor}|{resolved}")
                return 0
            # PEEK_TARGET from memory
            use_color = sys.stdout.isatty() and not as_json
            if os.path.isdir(resolved):
                ok, lines, meta = _render_peek_dir(resolved, use_color=use_color)
            else:
                ok, lines, meta = _render_peek_file(resolved, use_color=use_color)
            if as_json:
                print(
                    json.dumps(
                        {
                            "intent": intent,
                            "confidence": round(intent_conf, 4),
                            "target": target_query,
                            "status": "ok" if ok else "error",
                            "path": resolved,
                            "from_memory": True,
                            "memory_index": followup_idx,
                            "meta": meta,
                            "lines": lines,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                    )
                )
            else:
                for line in lines:
                    print(line)
            return 0 if ok else 1

    home_dir = os.path.expanduser("~").rstrip("/\\")
    raw_prompt_tokens = [t.strip().rstrip("/\\") for t in prompt_no_editor.split() if t.strip()]
    raw_home_hit = any(tok == "~" or tok == home_dir for tok in raw_prompt_tokens)

    # Multi-hop relational path context ("X in Y inside Z", "X of Y", "Z/Y/X")
    relational = None if raw_home_hit else _parse_relational_query(prompt_no_editor)
    ancestors: list[str] = []
    norm_ancestors: list[str] = []
    if relational is not None:
        child_query, ancestors = relational
        target_query = child_query
        norm_target = normalize_text(child_query)
        norm_ancestors = [normalize_text(a) for a in ancestors if normalize_text(a)]
    elif intent in ("NAVIGATE", "FIND_FOLDER", "OPEN_TARGET", "PEEK_TARGET"):
        direct_root = _resolve_direct_root(target_query, norm_target, prompt_no_editor)
        if direct_root is not None:
            total_ms = (time.perf_counter() - t0) * 1000.0
            if debug:
                print(
                    f"[debug] direct-root intent={intent} ({intent_conf:.3f}) -> {direct_root!r} "
                    f"| total={total_ms:.2f}ms",
                    file=sys.stderr,
                )
            if intent == "NAVIGATE":
                if as_json:
                    print(
                        json.dumps(
                            {
                                "intent": intent,
                                "confidence": round(intent_conf, 4),
                                "target": target_query,
                                "status": "ok",
                                "path": direct_root,
                                "score": 1.0,
                                "direct_root": True,
                                "elapsed_ms": round(total_ms, 2),
                            }
                        )
                    )
                else:
                    print(f"CD:{direct_root}")
                return 0
            if intent == "FIND_FOLDER":
                _save_last_results([direct_root])
                match_obj = {
                    "path": direct_root,
                    "score": 1.0,
                    "match_pct": 100,
                    "modified": _format_relative_mtime(direct_root),
                    "exact_substring": True,
                }
                if as_json:
                    print(
                        json.dumps(
                            {
                                "intent": intent,
                                "confidence": round(intent_conf, 4),
                                "target": target_query,
                                "status": "ok",
                                "count": 1,
                                "matches": [match_obj],
                                "direct_root": True,
                                "elapsed_ms": round(total_ms, 2),
                            }
                        )
                    )
                else:
                    use_color = sys.stdout.isatty() and not as_json
                    disp = _display_path(direct_root)
                    styled = _highlight_path(disp, is_file=False, use_color=use_color)
                    meta = (
                        f"\033[2m(100%, {match_obj['modified']})\033[0m"
                        if use_color
                        else f"(100%, {match_obj['modified']})"
                    )
                    print(f"  1. {styled}  {meta}")
                return 0
            if intent == "OPEN_TARGET":
                _save_last_results([direct_root])
                editor = _resolve_editor(explicit_editor, is_dir=True)
                disp = _display_path(direct_root)
                cmd_str = f'{editor} "{direct_root}"'
                if as_json:
                    print(
                        json.dumps(
                            {
                                "intent": intent,
                                "confidence": round(intent_conf, 4),
                                "target": target_query,
                                "status": "ok",
                                "path": direct_root,
                                "editor": editor,
                                "command": cmd_str,
                                "is_dir": True,
                                "score": 1.0,
                                "direct_root": True,
                                "elapsed_ms": round(total_ms, 2),
                            }
                        )
                    )
                else:
                    print(f"Target : {disp}", file=sys.stderr)
                    print(f"Action : {cmd_str}", file=sys.stderr)
                    print(f"OPEN:{editor}|{direct_root}")
                return 0
            # PEEK_TARGET
            _save_last_results([direct_root])
            use_color = sys.stdout.isatty() and not as_json
            ok, lines, meta = _render_peek_dir(direct_root, use_color=use_color)
            if as_json:
                print(
                    json.dumps(
                        {
                            "intent": intent,
                            "confidence": round(intent_conf, 4),
                            "target": target_query,
                            "status": "ok" if ok else "error",
                            "path": direct_root,
                            "score": 1.0,
                            "direct_root": True,
                            "meta": meta,
                            "lines": lines,
                            "elapsed_ms": round(total_ms, 2),
                        }
                    )
                )
            else:
                for line in lines:
                    print(line)
            return 0 if ok else 1

    # 3. Siamese query projection
    query_emb = net.encode(char_ngram_vector(norm_target or prompt_no_editor))

    # 4. Vectorized SQLite candidate scoring
    if intent == "NAVIGATE":
        is_dir_filter: int | None = 1
    elif intent == "FIND_FOLDER":
        # Symmetric guard: extension-bearing target without a dir cue searches files
        if _has_file_extension(target_query) and not _prompt_mentions_dir(prompt_no_editor):
            is_dir_filter = 0
        else:
            is_dir_filter = 1
    elif intent == "FIND_FILE":
        # If no file extension and no explicit "file" keyword, search directories
        if _has_file_extension(target_query) or _prompt_mentions_file(prompt_no_editor):
            is_dir_filter = 0
        else:
            is_dir_filter = 1
    else:
        # OPEN_TARGET / PEEK_TARGET: pick pool from cues, else search both files & dirs
        if _has_file_extension(target_query) or _prompt_mentions_file(prompt_no_editor):
            is_dir_filter = 0
        elif _prompt_mentions_dir(prompt_no_editor) and not _has_file_extension(target_query):
            is_dir_filter = 1
        else:
            is_dir_filter = None

    matches: list[dict[str, object]] = []
    paths: list[str] = []
    norms: list[str] = []
    sims = np.zeros(0, dtype=np.float32)
    order = np.zeros(0, dtype=np.int64)
    rank_ms = 0.0
    total_ms = 0.0
    action_intent = intent in ("NAVIGATE", "OPEN_TARGET", "PEEK_TARGET")
    action_threshold = NAV_THRESHOLD if intent == "NAVIGATE" else FIND_THRESHOLD

    for attempt in range(2):
        paths, norms, cand_matrix = _load_candidates(db_path, is_dir=is_dir_filter, net=net)

        t_inf_start = time.perf_counter()
        parent_matched: list[bool] | None = None
        if cand_matrix.shape[0] > 0:
            sims = cand_matrix @ query_emb
            if norm_ancestors:
                rel_adj, parent_matched, _ = _relational_path_adjustments(
                    paths, norm_target, norm_ancestors, sims
                )
                sims = sims + rel_adj
            elif is_dir_filter == 1:
                sims = sims + _dir_depth_adjustments(paths)
            elif is_dir_filter is None:
                # Apply modest shallow-depth bonus only to directories when browsing both
                dir_flags = [os.path.isdir(p) for p in paths]
                depth_adj = _dir_depth_adjustments(paths)
                for i, is_d in enumerate(dir_flags):
                    if not is_d:
                        depth_adj[i] = 0.0
                sims = sims + depth_adj
            order = np.argsort(sims)[::-1]
        else:
            sims = np.zeros(0, dtype=np.float32)
            order = np.zeros(0, dtype=np.int64)
        rank_ms = (time.perf_counter() - t_inf_start) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        # Pre-flight existence check: if top match is a ghost (deleted/moved), sync once and re-run.
        top_missing = len(order) > 0 and not os.path.exists(paths[int(order[0])])
        if top_missing and attempt == 0:
            if _auto_incremental_sync(db_path, weights_path, debug):
                continue

        # Filter out any non-existent ghost candidates before returning results.
        existing_order = [int(idx_np) for idx_np in order if os.path.exists(paths[int(idx_np)])]
        order = np.array(existing_order, dtype=np.int64)

        if action_intent:
            if (len(order) == 0 or float(sims[order[0]]) < action_threshold) and attempt == 0:
                if _auto_incremental_sync(db_path, weights_path, debug):
                    continue
            break

        # FIND_FILE or FIND_FOLDER
        compact_target = norm_target.replace(" ", "")
        matches = []
        for idx_np in order:
            idx = int(idx_np)
            score = float(sims[idx])
            is_substr = bool(norm_target) and (norm_target in norms[idx])
            is_compact = (
                not is_substr
                and len(compact_target) >= 3
                and compact_target in norms[idx].replace(" ", "")
            )
            if parent_matched is not None:
                qualifies = parent_matched[idx] and (score >= FIND_THRESHOLD or is_substr or is_compact)
            else:
                qualifies = score >= FIND_THRESHOLD or is_substr or is_compact
            if qualifies:
                full_path = paths[idx]
                matches.append(
                    {
                        "path": full_path,
                        "score": round(score, 4),
                        "match_pct": _match_pct(score),
                        "modified": _format_relative_mtime(full_path),
                        "exact_substring": is_substr or is_compact,
                    }
                )
        if not matches and attempt == 0:
            if _auto_incremental_sync(db_path, weights_path, debug):
                continue
        break

    if debug:
        tok_str = ", ".join(f"{t}({s:.2f})" for t, s in token_scores)
        rel_info = f" | ancestors={ancestors!r}" if ancestors else ""
        ed_info = f" | editor={explicit_editor!r}" if explicit_editor else ""
        print(
            f"[debug] intent={intent} ({intent_conf:.3f}) | target={target_query!r}"
            f"{rel_info}{ed_info} | norm={norm_target!r} | candidates={len(paths)} "
            f"| rank={rank_ms:.2f}ms | total={total_ms:.2f}ms",
            file=sys.stderr,
        )
        print(f"[debug] tokens: {tok_str}", file=sys.stderr)

    # --- Output handling ---
    if intent == "NAVIGATE":
        if len(order) == 0 or float(sims[order[0]]) < NAV_THRESHOLD:
            msg = f"No directory matching {target_query!r} met threshold ({NAV_THRESHOLD:.2f})."
            if as_json:
                print(json.dumps({"intent": intent, "confidence": intent_conf, "target": target_query, "status": "not_found", "matches": []}))
            else:
                print(msg, file=sys.stderr)
            return 1

        top1 = float(sims[order[0]])
        top2 = float(sims[order[1]]) if len(order) > 1 else -1.0
        ambiguous = len(order) > 1 and top2 >= NAV_THRESHOLD and (top1 - top2) < NAV_MARGIN

        if ambiguous:
            top3 = [
                {"path": paths[int(i)], "score": round(float(sims[int(i)]), 4)}
                for i in order[:3]
            ]
            if as_json:
                print(json.dumps({"intent": intent, "confidence": intent_conf, "target": target_query, "status": "ambiguous", "matches": top3}))
            else:
                print(f"Ambiguous match for {target_query!r}. Did you mean:", file=sys.stderr)
                for rank, item in enumerate(top3, start=1):
                    print(f"  {rank}. {item['path']} ({item['score']:.3f})", file=sys.stderr)
            return 2

        best_path = paths[int(order[0])]
        if as_json:
            print(
                json.dumps(
                    {
                        "intent": intent,
                        "confidence": round(intent_conf, 4),
                        "target": target_query,
                        "status": "ok",
                        "path": best_path,
                        "score": round(top1, 4),
                        "elapsed_ms": round(total_ms, 2),
                    }
                )
            )
        else:
            print(f"CD:{best_path}")
        return 0

    if intent in ("OPEN_TARGET", "PEEK_TARGET"):
        if len(order) == 0 or float(sims[order[0]]) < action_threshold:
            msg = f"No target matching {target_query!r} met threshold ({action_threshold:.2f})."
            if as_json:
                print(
                    json.dumps(
                        {
                            "intent": intent,
                            "confidence": round(intent_conf, 4),
                            "target": target_query,
                            "status": "not_found",
                            "matches": [],
                        }
                    )
                )
            else:
                print(msg, file=sys.stderr)
            return 1

        best_path = paths[int(order[0])]
        best_score = float(sims[order[0]])
        _save_last_results([paths[int(i)] for i in order[:DEFAULT_MAX_RESULTS]])

        if intent == "OPEN_TARGET":
            is_dir_target = os.path.isdir(best_path)
            editor = _resolve_editor(explicit_editor, is_dir=is_dir_target)
            disp = _display_path(best_path)
            cmd_str = f'{editor} "{best_path}"'
            if as_json:
                print(
                    json.dumps(
                        {
                            "intent": intent,
                            "confidence": round(intent_conf, 4),
                            "target": target_query,
                            "status": "ok",
                            "path": best_path,
                            "editor": editor,
                            "command": cmd_str,
                            "is_dir": is_dir_target,
                            "score": round(best_score, 4),
                            "elapsed_ms": round(total_ms, 2),
                        }
                    )
                )
            else:
                print(f"Target : {disp}", file=sys.stderr)
                print(f"Action : {cmd_str}", file=sys.stderr)
                print(f"OPEN:{editor}|{best_path}")
            return 0

        # PEEK_TARGET
        use_color = sys.stdout.isatty() and not as_json
        if os.path.isdir(best_path):
            ok, lines, meta = _render_peek_dir(best_path, use_color=use_color)
        else:
            ok, lines, meta = _render_peek_file(best_path, use_color=use_color)
        if as_json:
            print(
                json.dumps(
                    {
                        "intent": intent,
                        "confidence": round(intent_conf, 4),
                        "target": target_query,
                        "status": "ok" if ok else "error",
                        "path": best_path,
                        "score": round(best_score, 4),
                        "meta": meta,
                        "lines": lines,
                        "elapsed_ms": round(total_ms, 2),
                    }
                )
            )
        else:
            for line in lines:
                print(line)
        return 0 if ok else 1

    if not matches:
        if is_dir_filter == 0:
            kind = "file"
        elif is_dir_filter == 1:
            kind = "folder"
        else:
            kind = "file or folder"
        if as_json:
            print(json.dumps({"intent": intent, "confidence": round(intent_conf, 4), "target": target_query, "status": "not_found", "matches": []}))
        else:
            print(f"No matching {kind} found for {target_query!r}.", file=sys.stderr)
        return 1

    _save_last_results([str(m["path"]) for m in matches])

    if as_json:
        print(
            json.dumps(
                {
                    "intent": intent,
                    "confidence": round(intent_conf, 4),
                    "target": target_query,
                    "status": "ok",
                    "count": len(matches),
                    "matches": matches,
                    "elapsed_ms": round(total_ms, 2),
                }
            )
        )
    else:
        use_color = sys.stdout.isatty() and not as_json
        is_file_result = is_dir_filter == 0
        shown = matches[:DEFAULT_MAX_RESULTS]
        for rank, m in enumerate(shown, start=1):
            disp = _display_path(str(m["path"]))
            styled = _highlight_path(disp, is_file=is_file_result, use_color=use_color)
            pct = m["match_pct"]
            mod = m["modified"]
            if use_color:
                meta = f"\033[2m({pct}%, {mod})\033[0m"
            else:
                meta = f"({pct}%, {mod})"
            print(f"  {rank}. {styled}  {meta}")
        remaining = len(matches) - len(shown)
        if remaining > 0:
            noun = "match" if remaining == 1 else "matches"
            print(f"… and {remaining} more {noun}")
    return 0


def _resolve_setup_roots() -> list[Path]:
    """Resolve roots for --setup / auto-bootstrap (honoring FUZZY_CLI_ROOTS if set)."""
    env_roots = os.environ.get("FUZZY_CLI_ROOTS", "").strip()
    if env_roots:
        raw = [p for p in env_roots.split(os.pathsep) if p.strip()]
        return indexer.resolve_roots(raw)
    return indexer.resolve_roots([])


def _run_setup(db_path: str, weights_path: str, quiet_stdout: bool = False) -> int:
    """Run full bootstrap: index -> generate data -> train weights -> recompute sim_vec."""
    db_p = Path(db_path)
    weights_p = Path(weights_path)
    data_p = weights_p.parent / "train_data.npz"
    out = sys.stderr if quiet_stdout else sys.stdout

    db_p.parent.mkdir(parents=True, exist_ok=True)
    weights_p.parent.mkdir(parents=True, exist_ok=True)

    roots = _resolve_setup_roots()
    if not roots:
        print("No valid default directories found to index.", file=sys.stderr)
        return 1

    print(f"[1/4] Indexing {len(roots)} root director{'y' if len(roots) == 1 else 'ies'}...", file=out)
    dur_idx = indexer.index_roots(roots, db_path=db_p, weights_path=weights_p)
    num_dirs, num_files, size_bytes = indexer.get_stats(db_p)
    print(
        f"      Indexed {num_dirs} folders, {num_files} files "
        f"({indexer.format_bytes(size_bytes)}) in {dur_idx * 1000:.0f} ms",
        file=out,
    )

    print("[2/4] Generating synthetic training data...", file=out)
    stats = gen_data.generate_dataset(db_path=db_p, out_path=data_p)
    print(
        f"      Saved {stats['prompts']} prompts ({stats['candidates']} candidates) -> {data_p}",
        file=out,
    )

    print("[3/4] Training local HybridNavNet (pure NumPy)...", file=out)
    if quiet_stdout:
        import contextlib

        with contextlib.redirect_stdout(sys.stderr):
            train.train(data_path=data_p, weights_path=weights_p)
    else:
        train.train(data_path=data_p, weights_path=weights_p)

    print("[4/4] Recomputing 64-dim Siamese vectors...", file=out)
    count, dur_rec = indexer.recompute_siamese_vectors(db_path=db_p, weights_path=weights_p)
    print(
        f"      Updated {count} vectors in {dur_rec * 1000:.0f} ms -> {db_p}",
        file=out,
    )
    return 0


def _shell_hook_snippet(shell_name: str) -> str | None:
    """Return a portable shell wrapper snippet for zsh, bash, powershell, or cmd."""
    key = shell_name.strip().lower()
    if key == "zsh":
        return r'''# fuzzy-cli Zsh shell integration (generated by --print-shell-hook zsh)
fuzzy() {
    if [[ $# -eq 0 ]]; then
        echo "Usage: fuzzy <natural language request>"
        return 1
    fi

    local err_file out exit_code err_content=""
    err_file=$(mktemp -t fuzzy_cli_err.XXXXXX) || return 1
    if command -v fuzzy-engine >/dev/null 2>&1; then
        out=$(fuzzy-engine "$@" 2>"$err_file")
    elif [[ -n "${FUZZY_CLI_DIR:-}" && -f "$FUZZY_CLI_DIR/fuzzy_cli.py" ]]; then
        out=$(python3 "$FUZZY_CLI_DIR/fuzzy_cli.py" "$@" 2>"$err_file")
    else
        rm -f "$err_file"
        echo "Error: fuzzy-engine not found in PATH." >&2
        return 1
    fi
    exit_code=$?
    [[ -f "$err_file" ]] && err_content=$(<"$err_file")
    rm -f "$err_file"

    if [[ $exit_code -eq 0 && "$out" == CD:* ]]; then
        [[ -n "$err_content" ]] && print -r -u2 -- "$err_content"
        builtin cd "${out#CD:}" && pwd
        return $?
    fi

    if [[ $exit_code -eq 0 && "$out" == OPEN:* ]]; then
        local payload="${out#OPEN:}"
        local editor="${payload%%|*}"
        local target="${payload#*|}"
        [[ -n "$err_content" ]] && print -r -u2 -- "$err_content"
        printf "Proceed? [y/N]: " >&2
        local confirm=""
        read -r confirm
        if [[ "$confirm" == [yY] || "$confirm" == [yY][eE][sS] ]]; then
            "$editor" "$target"
            return $?
        fi
        print -r -u2 -- "Cancelled."
        return 0
    fi

    if [[ $exit_code -eq 2 && -n "$err_content" ]]; then
        print -r -u2 -- "$err_content"
        local -a candidates
        local line
        for line in "${(@f)err_content}"; do
            if [[ "$line" =~ '^[[:space:]]*[1-3]\.[[:space:]]+(.+)[[:space:]]+\([0-9.]+\)$' ]]; then
                candidates+=("${match[1]}")
            fi
        done
        if [[ ${#candidates} -gt 0 && -t 0 ]]; then
            printf "Select [1-%d] (any other key to cancel): " "${#candidates}" >&2
            local choice=""
            read -k 1 choice
            echo "" >&2
            if [[ "$choice" == [1-3] && $choice -le ${#candidates} ]]; then
                builtin cd "${candidates[$choice]}" && pwd
                return $?
            fi
        fi
        return 2
    fi

    [[ -n "$out" ]] && print -r -- "$out"
    [[ -n "$err_content" ]] && print -r -u2 -- "$err_content"
    return $exit_code
}

fuzzy-sync() {
    if command -v fuzzy-engine >/dev/null 2>&1; then
        fuzzy-engine --incremental "$@"
    elif [[ -n "${FUZZY_CLI_DIR:-}" && -f "$FUZZY_CLI_DIR/fuzzy_cli.py" ]]; then
        python3 "$FUZZY_CLI_DIR/indexer.py" --incremental "$@"
    fi
}'''

    if key == "bash":
        return r'''# fuzzy-cli Bash shell integration (generated by --print-shell-hook bash)
fuzzy() {
    if [[ $# -eq 0 ]]; then
        echo "Usage: fuzzy <natural language request>"
        return 1
    fi

    local err_file out exit_code err_content=""
    err_file=$(mktemp -t fuzzy_cli_err.XXXXXX) || return 1
    if command -v fuzzy-engine >/dev/null 2>&1; then
        out=$(fuzzy-engine "$@" 2>"$err_file")
    elif [[ -n "${FUZZY_CLI_DIR:-}" && -f "$FUZZY_CLI_DIR/fuzzy_cli.py" ]]; then
        out=$(python3 "$FUZZY_CLI_DIR/fuzzy_cli.py" "$@" 2>"$err_file")
    else
        rm -f "$err_file"
        echo "Error: fuzzy-engine not found in PATH." >&2
        return 1
    fi
    exit_code=$?
    [[ -f "$err_file" ]] && err_content=$(<"$err_file")
    rm -f "$err_file"

    if [[ $exit_code -eq 0 && "$out" == CD:* ]]; then
        [[ -n "$err_content" ]] && printf '%s\n' "$err_content" >&2
        builtin cd "${out#CD:}" && pwd
        return $?
    fi

    if [[ $exit_code -eq 0 && "$out" == OPEN:* ]]; then
        local payload="${out#OPEN:}"
        local editor="${payload%%|*}"
        local target="${payload#*|}"
        [[ -n "$err_content" ]] && printf '%s\n' "$err_content" >&2
        printf "Proceed? [y/N]: " >&2
        local confirm=""
        read -r confirm
        if [[ "$confirm" == [yY] || "$confirm" == [yY][eE][sS] ]]; then
            "$editor" "$target"
            return $?
        fi
        printf '%s\n' "Cancelled." >&2
        return 0
    fi

    if [[ $exit_code -eq 2 && -n "$err_content" ]]; then
        printf '%s\n' "$err_content" >&2
        local -a candidates=()
        local line
        while IFS= read -r line; do
            if [[ "$line" =~ ^[[:space:]]*[1-3]\.[[:space:]]+(.+)[[:space:]]+\([0-9.]+\)$ ]]; then
                candidates+=("${BASH_REMATCH[1]}")
            fi
        done <<< "$err_content"
        if [[ ${#candidates[@]} -gt 0 && -t 0 ]]; then
            printf "Select [1-%d] (any other key to cancel): " "${#candidates[@]}" >&2
            local choice=""
            read -r -n 1 choice
            echo "" >&2
            if [[ "$choice" =~ ^[1-3]$ ]] && (( choice <= ${#candidates[@]} )); then
                builtin cd "${candidates[$((choice - 1))]}" && pwd
                return $?
            fi
        fi
        return 2
    fi

    [[ -n "$out" ]] && printf '%s\n' "$out"
    [[ -n "$err_content" ]] && printf '%s\n' "$err_content" >&2
    return $exit_code
}

fuzzy-sync() {
    if command -v fuzzy-engine >/dev/null 2>&1; then
        fuzzy-engine --incremental "$@"
    elif [[ -n "${FUZZY_CLI_DIR:-}" && -f "$FUZZY_CLI_DIR/fuzzy_cli.py" ]]; then
        python3 "$FUZZY_CLI_DIR/indexer.py" --incremental "$@"
    fi
}'''

    if key in ("powershell", "ps1", "pwsh"):
        return r'''# fuzzy-cli PowerShell integration (generated by --print-shell-hook powershell)
function fuzzy {
    if ($args.Count -eq 0) {
        Write-Host "Usage: fuzzy <natural language request>"
        return
    }
    $errFile = [System.IO.Path]::GetTempFileName()
    try {
        $engine = Get-Command fuzzy-engine.exe -ErrorAction SilentlyContinue
        if ($engine) {
            $out = (& $engine.Source @args 2> $errFile) -join "`n"
            $exitCode = $LASTEXITCODE
        } else {
            Write-Error "fuzzy-engine.exe not found in PATH."
            return
        }
        $errLines = @(Get-Content -Path $errFile -ErrorAction SilentlyContinue)
    } finally {
        Remove-Item -Path $errFile -ErrorAction SilentlyContinue
    }

    if ($exitCode -eq 0 -and $out -like "CD:*") {
        $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
        $target = $out.Substring(3).Trim()
        Set-Location -LiteralPath $target
        Get-Location | Select-Object -ExpandProperty Path
        return
    }

    if ($exitCode -eq 0 -and $out -like "OPEN:*") {
        $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
        $payload = $out.Substring(5).Trim()
        $sep = $payload.IndexOf("|")
        if ($sep -gt 0) {
            $editor = $payload.Substring(0, $sep)
            $target = $payload.Substring($sep + 1)
            $confirm = Read-Host "Proceed? [y/N]"
            if ($confirm -match "^(?i)y(es)?$") {
                & $editor $target
            } else {
                [Console]::Error.WriteLine("Cancelled.")
            }
        }
        return
    }

    if ($exitCode -eq 2 -and $errLines.Count -gt 0) {
        $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
        $candidates = @()
        foreach ($line in $errLines) {
            if ($line -match '^\s*[1-3]\.\s+(.+?)\s+\([0-9.]+\)\s*$') {
                $candidates += $Matches[1]
            }
        }
        if ($candidates.Count -gt 0) {
            $choice = Read-Host "Select [1-$($candidates.Count)] (Enter to cancel)"
            if ($choice -match '^[1-3]$') {
                $idx = [int]$choice - 1
                if ($idx -ge 0 -and $idx -lt $candidates.Count) {
                    Set-Location -LiteralPath $candidates[$idx]
                    Get-Location | Select-Object -ExpandProperty Path
                }
            }
        }
        return
    }

    if ($out) { Write-Output $out }
    $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
}

function fuzzy-sync {
    $engine = Get-Command fuzzy-engine.exe -ErrorAction SilentlyContinue
    if ($engine) {
        & $engine.Source --incremental @args
    }
}'''

    if key == "cmd":
        return r'''@echo off
REM fuzzy-cli Command Prompt wrapper (generated by --print-shell-hook cmd)
setlocal EnableDelayedExpansion
if "%~1"=="" (
    echo Usage: fuzzy ^<natural language request^>
    exit /b 1
)
set "TMP_OUT=%TEMP%\fuzzy_out_%RANDOM%.tmp"
set "TMP_ERR=%TEMP%\fuzzy_err_%RANDOM%.tmp"
where fuzzy-engine.exe >nul 2>&1
if %ERRORLEVEL%==0 (
    fuzzy-engine.exe %* >"%TMP_OUT%" 2>"%TMP_ERR%"
) else (
    echo Error: fuzzy-engine.exe not found in PATH. 1>&2
    del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
    exit /b 1
)
set "RC=%ERRORLEVEL%"
set "FIRST_LINE="
set /p FIRST_LINE=<"%TMP_OUT%"
if exist "%TMP_ERR%" type "%TMP_ERR%" 1>&2
if "%RC%"=="0" if "!FIRST_LINE:~0,3!"=="CD:" (
    set "TARGET=!FIRST_LINE:~3!"
    del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
    endlocal & cd /d "%TARGET%" & cd
    exit /b 0
)
if "%RC%"=="0" if "!FIRST_LINE:~0,5!"=="OPEN:" (
    set "PAYLOAD=!FIRST_LINE:~5!"
    for /f "tokens=1,* delims=|" %%A in ("!PAYLOAD!") do (
        set "ED=%%A"
        set "TARGET=%%B"
    )
    set /p CONFIRM="Proceed? [y/N]: "
    if /i "!CONFIRM!"=="y" (
        start "" "!ED!" "!TARGET!"
    ) else if /i "!CONFIRM!"=="yes" (
        start "" "!ED!" "!TARGET!"
    ) else (
        echo Cancelled. 1>&2
    )
    del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
    exit /b 0
)
if exist "%TMP_OUT%" type "%TMP_OUT%"
del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
exit /b %RC%'''

    return None


def _parse_argv(argv: list[str]) -> dict[str, object]:
    opts: dict[str, object] = {
        "prompt_parts": [],
        "setup": False,
        "reindex": False,
        "incremental": False,
        "print_shell_hook": None,
        "as_json": False,
        "debug": False,
        "db_path": DB_PATH,
        "weights_path": WEIGHTS_PATH,
    }
    prompt_parts: list[str] = opts["prompt_parts"]  # type: ignore[assignment]

    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg == "--setup":
            opts["setup"] = True
        elif arg == "--reindex":
            opts["reindex"] = True
        elif arg == "--incremental":
            opts["incremental"] = True
        elif arg == "--print-shell-hook" and i + 1 < n:
            i += 1
            opts["print_shell_hook"] = argv[i]
        elif arg == "--version":
            print(f"fuzzy-cli {VERSION}")
            raise SystemExit(0)
        elif arg == "--json":
            opts["as_json"] = True
        elif arg == "--debug":
            opts["debug"] = True
        elif arg == "--db" and i + 1 < n:
            i += 1
            opts["db_path"] = os.path.expanduser(argv[i])
        elif arg == "--weights" and i + 1 < n:
            i += 1
            opts["weights_path"] = os.path.expanduser(argv[i])
        elif arg in ("-h", "--help"):
            print(
                "usage: fuzzy_cli.py [--setup] [--reindex] [--incremental] "
                "[--print-shell-hook zsh|bash|powershell|cmd] [--json] [--debug] <prompt>"
            )
            raise SystemExit(0)
        else:
            prompt_parts.append(arg)
        i += 1

    return opts


def main(argv: list[str] | None = None) -> int:
    if os.name == "nt" and sys.stdout.isatty():
        os.system("")

    raw = sys.argv[1:] if argv is None else argv
    opts = _parse_argv(raw)
    db_path = str(opts["db_path"])
    weights_path = str(opts["weights_path"])
    as_json = bool(opts["as_json"])
    debug = bool(opts["debug"])

    hook_shell = opts["print_shell_hook"]
    if hook_shell is not None:
        snippet = _shell_hook_snippet(str(hook_shell))
        if snippet is None:
            print(
                f"Unsupported shell {hook_shell!r}. Expected one of: zsh, bash, powershell, cmd.",
                file=sys.stderr,
            )
            return 1
        print(snippet)
        return 0

    if opts["setup"]:
        return _run_setup(db_path=db_path, weights_path=weights_path, quiet_stdout=False)

    if opts["reindex"]:
        roots = _resolve_setup_roots()
        if not roots:
            print("No valid default directories found to index.", file=sys.stderr)
            return 1
        duration = indexer.index_roots(roots, db_path=Path(db_path), weights_path=Path(weights_path))
        recomputed = 0
        if Path(weights_path).exists():
            recomputed, _ = indexer.recompute_siamese_vectors(
                db_path=Path(db_path), weights_path=Path(weights_path)
            )
        num_dirs, num_files, size_bytes = indexer.get_stats(Path(db_path))
        print(
            f"Reindexed {num_dirs} folders, {num_files} files "
            f"({indexer.format_bytes(size_bytes)}, sim_vec={recomputed}) "
            f"in {duration * 1000:.2f} ms"
        )
        return 0

    if opts["incremental"]:
        roots = _resolve_setup_roots()
        if not roots:
            print("No valid default directories found to index.", file=sys.stderr)
            return 1
        mod_dirs, upserted, duration = indexer.index_roots_incremental(
            roots, db_path=Path(db_path), weights_path=Path(weights_path)
        )
        if debug:
            print(
                f"[debug] incremental: modified_dirs={mod_dirs} upserted={upserted} "
                f"elapsed={duration * 1000:.2f}ms",
                file=sys.stderr,
            )
        return 0

    prompt = " ".join(opts["prompt_parts"]).strip()  # type: ignore[arg-type]
    if not prompt:
        print("Provide a prompt string or pass --setup / --reindex / --incremental.", file=sys.stderr)
        return 1

    if normalize_text(prompt) in GREETINGS:
        print("Hey! Try: fuzzy go to <project> | fuzzy where is <file_or_folder>")
        return 0

    if not os.path.exists(db_path) or not os.path.exists(weights_path):
        print(
            "First run detected — indexing directories and training your local neural model (~30s)...",
            file=sys.stderr,
        )
        rc = _run_setup(db_path=db_path, weights_path=weights_path, quiet_stdout=True)
        if rc != 0:
            return rc

    return _run_query(
        prompt=prompt,
        db_path=db_path,
        weights_path=weights_path,
        as_json=as_json,
        debug=debug,
    )


if __name__ == "__main__":
    raise SystemExit(main())
