# Portable Zsh integration for fuzzy-cli.
# Source this file from ~/.zshrc (done automatically by ./install.sh).

FUZZY_CLI_DIR="${0:A:h}"

fuzzy() {
    if [[ $# -eq 0 ]]; then
        echo "Usage: fuzzy <natural language request>"
        return 1
    fi

    local err_file
    err_file=$(mktemp -t fuzzy_cli_err.XXXXXX) || return 1

    local out
    out=$(python3 "$FUZZY_CLI_DIR/fuzzy_cli.py" "$@" 2>"$err_file")
    local exit_code=$?

    local err_content=""
    [[ -f "$err_file" ]] && err_content=$(<"$err_file")
    rm -f "$err_file"

    if [[ $exit_code -eq 0 && "$out" == CD:* ]]; then
        local target="${out#CD:}"
        [[ -n "$err_content" ]] && print -r -u2 -- "$err_content"
        builtin cd "$target" && pwd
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
        local line path_match
        for line in "${(@f)err_content}"; do
            if [[ "$line" =~ '^[[:space:]]*[1-3]\.[[:space:]]+(.+)[[:space:]]+\([0-9.]+\)$' ]]; then
                path_match="${match[1]}"
                candidates+=("$path_match")
            fi
        done

        if [[ ${#candidates} -gt 0 && -t 0 ]]; then
            printf "Select [1-%d] (any other key to cancel): " "${#candidates}" >&2
            local choice=""
            read -k 1 choice
            echo "" >&2
            if [[ "$choice" == [1-3] ]]; then
                local idx=$((choice))
                if [[ $idx -ge 1 && $idx -le ${#candidates} ]]; then
                    builtin cd "${candidates[$idx]}" && pwd
                    return $?
                fi
            fi
        fi
        return 2
    fi

    [[ -n "$out" ]] && print -r -- "$out"
    [[ -n "$err_content" ]] && print -r -u2 -- "$err_content"
    return $exit_code
}

fuzzy-sync() {
    python3 "$FUZZY_CLI_DIR/indexer.py" --incremental "$@"
}

# Lightweight incremental sync on directory change (no daemons).
# Enabled by default; disable with: export FUZZY_CLI_NO_AUTO_SYNC=1
if [[ "${FUZZY_CLI_NO_AUTO_SYNC:-0}" != "1" ]]; then
    _fuzzy_cli_chpwd() {
        (python3 "$FUZZY_CLI_DIR/indexer.py" --incremental >/dev/null 2>&1 &)
    }
    autoload -Uz add-zsh-hook
    add-zsh-hook chpwd _fuzzy_cli_chpwd
fi
