#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORAGE_DIR="$HOME/.local/share/fuzzy-cli"
ZSHRC="$HOME/.zshrc"
SOURCE_LINE="source \"$REPO_DIR/shell_integration.zsh\""

echo "==> Installing fuzzy-cli from: $REPO_DIR"
echo "==> Runtime storage directory: $STORAGE_DIR"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 is required. On Arch Linux: sudo pacman -S python" >&2
    exit 1
fi

if ! python3 -c "import numpy" >/dev/null 2>&1; then
    echo "Error: numpy is required. On Arch Linux: sudo pacman -S python-numpy" >&2
    exit 1
fi

mkdir -p "$STORAGE_DIR"

echo ""
echo "==> [1/4] Indexing default directories (~/Projects, ~/Documents, ~/Downloads)..."
python3 "$REPO_DIR/indexer.py" --stats

echo ""
echo "==> [2/4] Generating synthetic training dataset..."
python3 "$REPO_DIR/gen_data.py"

echo ""
echo "==> [3/4] Training pure-NumPy HybridNavNet..."
python3 "$REPO_DIR/train.py"

echo ""
echo "==> [4/4] Recomputing 64-dim Siamese vectors in SQLite..."
python3 "$REPO_DIR/indexer.py" --recompute-vectors --stats

echo ""
if [[ -f "$ZSHRC" ]] && grep -Fq "$REPO_DIR/shell_integration.zsh" "$ZSHRC"; then
    echo "==> Zsh integration already present in $ZSHRC"
else
    touch "$ZSHRC"
    {
        echo ""
        echo "# fuzzy-cli shell integration"
        echo "$SOURCE_LINE"
    } >> "$ZSHRC"
    echo "==> Added shell integration to $ZSHRC"
fi

echo ""
echo "Done! Reload your shell or run:"
echo "  source \"$REPO_DIR/shell_integration.zsh\""
