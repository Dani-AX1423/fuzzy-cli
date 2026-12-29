# fuzzy-cli (v2.0.1)

A lightweight, bare-metal CLI filesystem navigator and search tool for **Linux & Windows** built **purely with Python's standard library and `numpy`**—no PyTorch, TensorFlow, scikit-learn, or background daemons.

All runtime data (SQLite index, training dataset, and trained weights) lives in:
- **Linux**: `~/.local/share/fuzzy-cli/`
- **Windows**: `%LOCALAPPDATA%\fuzzy-cli\`

On first run, `fuzzy-cli` automatically indexes your default directories (`~/Projects`, `~/Documents`, `~/Downloads`, `~/Desktop`, `~/vault`), trains your local neural model, and immediately answers your query—zero setup required.

---

## Install

### Option 1: `npm install -g` (Windows & Linux)

Downloads the matching standalone binary (`fuzzy-engine` / `fuzzy-engine.exe`) from GitHub Releases automatically—no Python required. Works out of the box even with default npm `allowScripts` restrictions (if `postinstall` is blocked, the binary is automatically downloaded on your first `fuzzy` command).

```bash
npm install -g fuzzy-cli
fuzzy --setup-shell
```

Reload your shell (`source ~/.zshrc`, `source ~/.bashrc`, or `. $PROFILE` in PowerShell) to enable live `cd` and `[y/N]` `OPEN:` integration.

### Option 2: GitHub Releases (Standalone Binary)

Download the archive for your OS from the [Releases](https://github.com/Dani-AX1423/fuzzy-cli/releases) page:

- **Linux (`x64`)**: `fuzzy-cli-linux-x64.tar.gz`
  Contains `fuzzy-engine`, `shell_integration.zsh`, `shell_integration.bash`, and `install.sh`.
  ```bash
  tar -xzf fuzzy-cli-linux-x64.tar.gz && cd fuzzy-cli-linux-x64
  ./fuzzy-engine --setup
  source ./shell_integration.zsh   # or ./shell_integration.bash
  ```

- **Windows (`x64`)**: `fuzzy-cli-windows-x64.zip`
  Contains `fuzzy-engine.exe`, `fuzzy.bat`, `fuzzy.ps1`, and `install.ps1`.
  ```powershell
  Expand-Archive fuzzy-cli-windows-x64.zip -DestinationPath fuzzy-cli
  cd fuzzy-cli
  .\install.ps1
  ```

### Option 3: Build / Run From Source

```bash
git clone https://github.com/Dani-AX1423/fuzzy-cli.git && cd fuzzy-cli
./install.sh
```

Reload your shell (`source ~/.zshrc`) and start navigating. To compile a standalone single-file executable yourself:

```bash
pip install numpy pyinstaller
pyinstaller --onefile --name fuzzy-engine fuzzy_cli.py
```

---

## Usage

```zsh
fuzzy go to parkin today
fuzzy move me into the doodle lobby folder
fuzzy where is src of CAD Project
fuzzy open app.py in vscode
fuzzy peek README.md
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
   - **Intent Classifier MLP**: `(512,) → 64 (ReLU) → 5 (Softmax)` classifying prompts into `NAVIGATE`, `FIND_FILE`, `FIND_FOLDER`, `OPEN_TARGET`, or `PEEK_TARGET`.
   - **Token Scorer MLP**: `(1024,) → 32 (ReLU) → 1 (Sigmoid)` taking `[word_vec, prompt_vec]` to isolate target name tokens from verbs and filler words.
   - **Siamese Projection Encoder**: `(512,) → 64 (Tanh) → L2-norm` trained with cosine Triplet Margin Loss and hard-negative mining so typos (`prkin tday`) align with exact names (`ParkinToday-v2`).

3. **Unified CLI Entrypoint (`fuzzy_cli.py`)**
   - Bundles `indexer`, `gen_data`, and `train` directly for zero-dependency single-file execution.
   - Supports `--setup`, `--reindex`, `--incremental`, `--print-shell-hook zsh|bash|powershell|cmd`, `--json`, `--debug`, and `--version`.
   - Zero-config auto-bootstrap when `index.db` or `weights.npz` is missing.

4. **Cross-Platform Shell Wrappers**
   - `shell_integration.zsh`, `shell_integration.bash`, `fuzzy.ps1`, `fuzzy.bat`, and `install.ps1` work seamlessly with either standalone `fuzzy-engine(.exe)` or source `python3 fuzzy_cli.py`.

## Project Layout

```text
.
├── tokenizer.py                  # Normalization & deterministic CRC32 n-gram hashing
├── indexer.py                    # SQLite indexer with sim_vec & --incremental support
├── gen_data.py                   # Synthetic noisy prompt & triplet dataset generator
├── model.py                      # Pure-NumPy HybridNavNet + Adam optimizer
├── train.py                      # Mini-batch trainer with hard-negative mining
├── fuzzy_cli.py                  # Unified CLI entrypoint & auto-bootstrap
├── shell_integration.zsh         # Portable Zsh wrapper & disambiguation
├── shell_integration.bash        # Portable Bash wrapper & disambiguation
├── fuzzy.ps1                     # Windows PowerShell wrapper
├── fuzzy.bat                     # Windows Command Prompt wrapper
├── install.sh                    # Linux source installer
├── install.ps1                   # Windows installer
├── npm/                          # Zero-dependency npm auto-downloader package
├── .github/workflows/release.yml # Cross-platform PyInstaller release workflow
├── requirements.txt              # Python dependencies (numpy)
├── .gitignore                    # Excludes __pycache__, *.npz, *.db, dist/, build/, *.spec
└── test_cli.py                   # Isolated end-to-end tests & latency benchmark
```
