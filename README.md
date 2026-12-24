# fuzzy-cli

A lightweight, bare-metal CLI filesystem navigator and search tool for Arch Linux built **purely with Python's standard library and `numpy`**—no PyTorch, TensorFlow, scikit-learn, or background daemons.

All runtime data (SQLite index, training dataset, and trained weights) lives in `~/.local/share/fuzzy-cli/`.

## Quick Install (2 Steps)

```bash
git clone https://github.com/Dani-AX1423/fuzzy-cli.git && cd fuzzy-cli
./install.sh
```

Reload your shell (`source ~/.zshrc`) and start navigating:

```zsh
fuzzy go to parkin today
fuzzy move me into the doodle lobby folder
fuzzy where is src of CAD Project
fuzzy take me to it
fuzzy take me to 2
fuzzy does app.py exist
fuzzy check if folder backend-api exists
fuzzy hi
```

## Architecture

`fuzzy-cli` combines deterministic character n-gram hashing with a compact Pure-NumPy hybrid neural network (`HybridNavNet`, ~388 KB weights):

1. **Deterministic Tokenizer (`tokenizer.py`)**
   - Splits CamelCase boundaries (`ParkinToday` → `parkin today`), replaces `-`, `_`, and `.` with spaces, and collapses whitespace.
   - Generates `<word>`-padded character 3-gram and 4-gram features hashed deterministically with `zlib.crc32` into L2-normalized `float32[512]` vectors.

2. **Hybrid Neural Network (`model.py`)**
   - **Intent Classifier MLP**: `(512,) → 64 (ReLU) → 3 (Softmax)` classifying prompts into `NAVIGATE`, `FIND_FILE`, or `FIND_FOLDER`.
   - **Token Scorer MLP**: `(1024,) → 32 (ReLU) → 1 (Sigmoid)` taking `[word_vec, prompt_vec]` to isolate target name tokens from verbs and filler words.
   - **Siamese Projection Encoder**: `(512,) → 64 (Tanh) → L2-norm` trained with cosine Triplet Margin Loss and hard-negative mining so typos (`prkin tday`) align with exact names (`ParkinToday-v2`).

3. **SQLite Indexer (`indexer.py`)**
   - Walks roots with `os.scandir` while skipping `.git`, `node_modules`, `__pycache__`, `.venv`, `venv`, `.cache`, `.local`, `target`, `build`, and `dist`.
   - Stores precomputed `64`-dim `sim_vec` BLOBs alongside raw `512`-dim `vec` BLOBs for fast vectorized matrix ranking (`candidates_matrix @ query_vec`).
   - Supports `--recompute-vectors` (no disk re-crawl), `--incremental` (`mtime`-based partial sync), and `--stats`.

4. **Zsh Integration (`shell_integration.zsh`)**
   - Portable directory resolution (`FUZZY_CLI_DIR="${0:A:h}"`) — clone the repo anywhere.
   - Automatically `cd`s on unambiguous `NAVIGATE` hits (`CD:/path`).
   - Interactive `1`/`2`/`3` disambiguation prompt when multiple folders match closely.
   - Optional opt-in incremental sync on `cd` (`export FUZZY_CLI_AUTO_SYNC=1`) and manual `fuzzy-sync`.

## Quality-of-Life Features

- **Nested / Relational Path Queries**: Supports `"<child> of <parent>"`, `"<child> in <parent>"`, `"<child> inside <parent>"`, `"<child> under <parent>"`, and `"<parent>/<child>"` (e.g., `fuzzy where is src of CAD Project`, `fuzzy go to api inside lytrix`).
- **Readable Color-Coded Output**: Replaces `$HOME` with `~`, numbers results (top 8 with overflow count), highlights leaf names in bold cyan (folders) or green (files) when stdout is a TTY, and shows match percentage + relative modified time (`2h ago`, `5d ago`, `3mo ago`).
- **Shallow Project Root Priority**: When no child subfolder is requested, boosts shallow project roots (depth `<= 3` relative to `$HOME`) by `+0.08` and penalizes buried build/package paths (`/bin/`, `/build/`, `/src/`, `/legacy/`, `/node_modules/`) by `-0.08`.
- **Follow-Up Navigation Memory**: Saves the ordered result list from the last search to `~/.local/share/fuzzy-cli/last_results.json`, enabling `fuzzy take me to it` / `fuzzy go there` (`#1`) and `fuzzy take me to 2` / `fuzzy take me to second` (`#2`).
- **Greeting Guard**: Prompts like `hi`, `hello`, `hey`, `yo`, `sup`, or `help` print a quick usage tip and exit `0`.

## Useful Commands

```bash
python3 fuzzy_cli.py --json "move to parkin today"
python3 fuzzy_cli.py --debug "parkn tday folder to move"
python3 indexer.py --incremental --stats
python3 indexer.py --recompute-vectors --stats
```

## Project Layout

```text
.
├── tokenizer.py           # Normalization & deterministic CRC32 n-gram hashing
├── indexer.py             # SQLite indexer with sim_vec & --incremental support
├── gen_data.py            # Synthetic noisy prompt & triplet dataset generator
├── model.py               # Pure-NumPy HybridNavNet + Adam optimizer
├── train.py               # Mini-batch trainer with hard-negative mining
├── fuzzy_cli.py           # Fast CLI inference entrypoint
├── shell_integration.zsh  # Portable Zsh `fuzzy` wrapper & disambiguation
├── install.sh             # Idempotent installer
├── requirements.txt       # Python dependencies (numpy)
├── .gitignore             # Excludes __pycache__, *.npz, *.db, etc.
└── test_cli.py            # End-to-end tests & latency benchmark
```
