#!/usr/bin/env python3
"""Sub-20ms inference CLI for fuzzy-cli using HybridNavNet + precomputed SQLite vectors."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import time

import numpy as np

from model import INTENT_NAMES, HybridNavNet
from tokenizer import DEFAULT_DIM, char_ngram_vector, normalize_text

STORAGE_DIR = os.path.expanduser("~/.local/share/fuzzy-cli")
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

RELATIONAL_RE = re.compile(
    r"^\s*(?P<child>.+?)\s+(?:of|in|inside|under)\s+(?P<parent>.+?)\s*$",
    re.IGNORECASE,
)
SLASH_RE = re.compile(r"(?P<parent>[A-Za-z0-9._-]+)/(?P<child>[A-Za-z0-9._-]+)")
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
        "name",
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


def _strip_filler(phrase: str) -> str:
    """Strip leading and trailing filler words from a relational phrase part."""
    tokens = [t for t in phrase.strip().split() if t]
    while tokens and normalize_text(tokens[0]) in FILLER_WORDS:
        tokens.pop(0)
    while tokens and normalize_text(tokens[-1]) in FILLER_WORDS:
        tokens.pop()
    return " ".join(tokens)


def _parse_relational_query(prompt: str) -> tuple[str, str] | None:
    """Detect '<child> of/in/inside/under <parent>' or '<parent>/<child>' queries."""
    tokens = [t for t in prompt.strip().split() if t]
    while tokens and normalize_text(tokens[0]) in STOPWORDS:
        tokens.pop(0)
    cleaned = " ".join(tokens).strip()
    if not cleaned:
        return None

    m_rel = RELATIONAL_RE.match(cleaned)
    if m_rel:
        child = _strip_filler(m_rel.group("child"))
        parent = _strip_filler(m_rel.group("parent"))
        if child and parent:
            return child, parent

    m_slash = SLASH_RE.search(cleaned)
    if m_slash:
        parent = _strip_filler(m_slash.group("parent"))
        child = _strip_filler(m_slash.group("child"))
        if child and parent:
            return child, parent

    return None


def _path_matches_parent(norm_path: str, norm_parent: str) -> bool:
    """Return True if normalized parent context appears in the normalized full path."""
    if not norm_parent:
        return False
    if norm_parent in norm_path:
        return True
    compact_parent = norm_parent.replace(" ", "")
    return len(compact_parent) >= 3 and compact_parent in norm_path.replace(" ", "")


def _relational_path_adjustments(
    paths: list[str],
    norm_child: str,
    norm_parent: str,
    raw_sims: np.ndarray,
    min_leaf_sim: float = 0.45,
) -> tuple[np.ndarray, list[bool]]:
    """Boost paths containing parent context when raw leaf similarity >= min_leaf_sim."""
    adj = np.zeros(len(paths), dtype=np.float32)
    matched: list[bool] = []
    compact_child = norm_child.replace(" ", "")

    for i, path in enumerate(paths):
        norm_path = normalize_text(path)
        has_parent = _path_matches_parent(norm_path, norm_parent)
        matched.append(has_parent)
        if has_parent:
            if float(raw_sims[i]) >= min_leaf_sim:
                delta = PARENT_MATCH_BOOST
                leaf = normalize_text(os.path.basename(path.rstrip(os.sep)))
                if leaf == norm_child or (
                    len(compact_child) >= 3 and leaf.replace(" ", "") == compact_child
                ):
                    delta += EXACT_CHILD_LEAF_BONUS
            else:
                delta = 0.0
        else:
            delta = -PARENT_MISMATCH_PENALTY
        adj[i] = delta

    return adj, matched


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


def _load_last_result(index: int) -> tuple[str | None, int]:
    """Load 1-based index from last_results.json; return (resolved_dir, total_count)."""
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
    resolved = os.path.dirname(saved) if os.path.isfile(saved) else saved
    return resolved, len(data)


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
    slash = display_path.rfind("/")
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

        padded = path if path.endswith("/") else path + "/"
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

    # 2. Token extraction + relational / follow-up detection
    target_query, token_scores = _extract_target(prompt, prompt_vec, net)
    norm_target = normalize_text(target_query)

    # Follow-up memory for NAVIGATE prompts (e.g. "take me to it", "take me to 2")
    if intent == "NAVIGATE":
        followup_idx = _resolve_followup_index(norm_target, target_query)
        if followup_idx is not None:
            resolved, total_saved = _load_last_result(followup_idx)
            if not resolved:
                if total_saved == 0:
                    msg = "No recent search results found to navigate to."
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

    # Relational path context ("X of Y", "X in Y", "X inside Y", "X under Y", "Y/X")
    relational = _parse_relational_query(prompt)
    parent_context = ""
    norm_parent = ""
    if relational is not None:
        child_query, parent_context = relational
        target_query = child_query
        norm_target = normalize_text(child_query)
        norm_parent = normalize_text(parent_context)

    # 3. Siamese query projection
    query_emb = net.encode(char_ngram_vector(norm_target or prompt))

    # 4. Vectorized SQLite candidate scoring
    if intent == "NAVIGATE":
        is_dir_filter: int | None = 1
    elif intent == "FIND_FOLDER":
        # Symmetric guard: extension-bearing target without a dir cue searches files
        if _has_file_extension(target_query) and not _prompt_mentions_dir(prompt):
            is_dir_filter = 0
        else:
            is_dir_filter = 1
    else:
        # FIND_FILE: if no file extension and no explicit "file" keyword, search directories
        if _has_file_extension(target_query) or _prompt_mentions_file(prompt):
            is_dir_filter = 0
        else:
            is_dir_filter = 1
    matches: list[dict[str, object]] = []
    paths: list[str] = []
    norms: list[str] = []
    sims = np.zeros(0, dtype=np.float32)
    order = np.zeros(0, dtype=np.int64)
    rank_ms = 0.0
    total_ms = 0.0

    for attempt in range(2):
        paths, norms, cand_matrix = _load_candidates(db_path, is_dir=is_dir_filter, net=net)

        t_inf_start = time.perf_counter()
        parent_matched: list[bool] | None = None
        if cand_matrix.shape[0] > 0:
            sims = cand_matrix @ query_emb
            if norm_parent:
                rel_adj, parent_matched = _relational_path_adjustments(
                    paths, norm_target, norm_parent, sims
                )
                sims = sims + rel_adj
            elif is_dir_filter == 1:
                sims = sims + _dir_depth_adjustments(paths)
            order = np.argsort(sims)[::-1]
        else:
            sims = np.zeros(0, dtype=np.float32)
            order = np.zeros(0, dtype=np.int64)
        rank_ms = (time.perf_counter() - t_inf_start) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        if intent == "NAVIGATE":
            if (len(order) == 0 or float(sims[order[0]]) < NAV_THRESHOLD) and attempt == 0:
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
        rel_info = f" | parent={parent_context!r}" if parent_context else ""
        print(
            f"[debug] intent={intent} ({intent_conf:.3f}) | target={target_query!r}"
            f"{rel_info} | norm={norm_target!r} | candidates={len(paths)} "
            f"| rank={rank_ms:.2f}ms | total={total_ms:.2f}ms",
            file=sys.stderr,
        )
        print(f"[debug] tokens: {tok_str}", file=sys.stderr)

    # --- Output handling ---
    if intent == "NAVIGATE":
        if len(order) == 0 or float(sims[order[0]]) < NAV_THRESHOLD:
            msg = f"No directory matching {target_query!r} met threshold ({NAV_THRESHOLD:.2f})."
            if as_json:
                import json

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
                import json

                print(json.dumps({"intent": intent, "confidence": intent_conf, "target": target_query, "status": "ambiguous", "matches": top3}))
            else:
                print(f"Ambiguous match for {target_query!r}. Did you mean:", file=sys.stderr)
                for rank, item in enumerate(top3, start=1):
                    print(f"  {rank}. {item['path']} ({item['score']:.3f})", file=sys.stderr)
            return 2

        best_path = paths[int(order[0])]
        if as_json:
            import json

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


def _parse_argv(argv: list[str]) -> tuple[list[str], bool, bool, bool, str, str]:
    prompt_parts: list[str] = []
    reindex = False
    as_json = False
    debug = False
    db_path = DB_PATH
    weights_path = WEIGHTS_PATH

    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg == "--reindex":
            reindex = True
        elif arg == "--json":
            as_json = True
        elif arg == "--debug":
            debug = True
        elif arg == "--db" and i + 1 < n:
            i += 1
            db_path = os.path.expanduser(argv[i])
        elif arg == "--weights" and i + 1 < n:
            i += 1
            weights_path = os.path.expanduser(argv[i])
        elif arg in ("-h", "--help"):
            print("usage: fuzzy_cli.py [--reindex] [--json] [--debug] <prompt>")
            raise SystemExit(0)
        else:
            prompt_parts.append(arg)
        i += 1

    return prompt_parts, reindex, as_json, debug, db_path, weights_path


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    prompt_parts, reindex, as_json, debug, db_path, weights_path = _parse_argv(raw)

    if reindex:
        from pathlib import Path
        import indexer

        roots = indexer.resolve_roots([])
        if not roots:
            print("No valid default directories found to index.", file=sys.stderr)
            return 1
        duration = indexer.index_roots(roots, db_path=Path(db_path), weights_path=Path(weights_path))
        num_dirs, num_files, size_bytes = indexer.get_stats(Path(db_path))
        print(
            f"Reindexed {num_dirs} folders, {num_files} files "
            f"({indexer.format_bytes(size_bytes)}) in {duration * 1000:.2f} ms"
        )
        return 0

    prompt = " ".join(prompt_parts).strip()
    if not prompt:
        print("Provide a prompt string or pass --reindex.", file=sys.stderr)
        return 1

    if normalize_text(prompt) in GREETINGS:
        print("Hey! Try: fuzzy go to <project> | fuzzy where is <file_or_folder>")
        return 0

    return _run_query(
        prompt=prompt,
        db_path=db_path,
        weights_path=weights_path,
        as_json=as_json,
        debug=debug,
    )


if __name__ == "__main__":
    raise SystemExit(main())
