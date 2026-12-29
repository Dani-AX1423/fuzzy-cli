# Portable Bash integration for fuzzy-cli.
# Works with either standalone `fuzzy-engine` binary or source `python3 fuzzy_cli.py`.
# Source this file from ~/.bashrc.

FUZZY_CLI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_fuzzy_cli_run() {
    if [[ -x "$FUZZY_CLI_DIR/fuzzy-engine" ]]; then
        "$FUZZY_CLI_DIR/fuzzy-engine" "$@"
    elif command -v fuzzy-engine >/dev/null 2>&1; then
        fuzzy-engine "$@"
    elif [[ -f "$FUZZY_CLI_DIR/fuzzy_cli.py" ]]; then
        python3 "$FUZZY_CLI_DIR/fuzzy_cli.py" "$@"
    else
        echo "Error: fuzzy-engine binary or fuzzy_cli.py not found." >&2
        return 1
    fi
}

fuzzy() {
    if [[ $# -eq 0 ]]; then
        echo "Usage: fuzzy <natural language request>"
        return 1
    fi

    local err_file
    err_file=$(mktemp -t fuzzy_cli_err.XXXXXX) || return 1

    local out
    out=$(_fuzzy_cli_run "$@" 2>"$err_file")
    local exit_code=$?

    local err_content=""
    [[ -f "$err_file" ]] && err_content=$(<"$err_file")
    rm -f "$err_file"

    if [[ $exit_code -eq 0 && "$out" == CD:* ]]; then
        local target="${out#CD:}"
        [[ -n "$err_content" ]] && printf '%s\n' "$err_content" >&2
        builtin cd "$target" && pwd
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
    if [[ -x "$FUZZY_CLI_DIR/fuzzy-engine" ]]; then
        "$FUZZY_CLI_DIR/fuzzy-engine" --incremental "$@"
    elif command -v fuzzy-engine >/dev/null 2>&1; then
        fuzzy-engine --incremental "$@"
    elif [[ -f "$FUZZY_CLI_DIR/indexer.py" ]]; then
        python3 "$FUZZY_CLI_DIR/indexer.py" --incremental "$@"
    else
        echo "Error: fuzzy-engine binary or indexer.py not found." >&2
        return 1
    fi
}
