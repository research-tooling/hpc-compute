#!/bin/sh
# shellcheck shell=dash
#
# Install `hpc` from this checkout, as an editable uv tool, plus the optional pieces around it.
#
#   ./install.sh                    install here (uv tool + checks)
#   ./install.sh --clusters DIR     ... and link ~/.config/compute/clusters -> DIR
#   ./install.sh --timer            ... and enable the 15-minute snapshot timer
#   ./install.sh --to HOST          copy this checkout to HOST and run the above there
#
# Without a checkout, `uv tool install git+https://github.com/research-tooling/hpc-compute` is
# all it takes. This script is for running from a checkout you edit, and for `--to HOST`, which
# copies the checkout over ssh to a machine that cannot clone from GitHub itself.
#
# What this cannot do: write your `~/.ssh/config` stanzas or install cluster keys and
# certificates (some sites issue short-lived ones through 2FA). Those are listed at the end of a
# run as the manual remainder.

set -u

# The public repository. `uv tool install $REPO_URL` installs without a checkout; the message at the
# start of a run names it for the next machine.
REPO_URL="git+https://github.com/research-tooling/hpc-compute"
# Where the checkout lands on the target, relative to the target's $HOME. Empty means "mirror this machine's
# layout", resolved in main() once SCRIPT_DIR is known — nobody's directory scheme is assumed, and a
# checkout kept outside $HOME falls back to the repo name.
REMOTE_DIR=""
UV_INSTALL_LINE="curl -LsSf https://astral.sh/uv/install.sh | sh"

TO_HOST=""
CLUSTERS_DIR=""
WANT_TIMER=0
WANT_PROBE=0
INSTALL_UV=0

# ------------------------------------------------------------------------------------- plumbing
say() { printf 'install: %s\n' "$1"; }
warn() { printf 'install: warning: %s\n' "$1" >&2; }
err() {
    printf 'install: error: %s\n' "$1" >&2
    exit 1
}
check_cmd() { command -v "$1" >/dev/null 2>&1; }
need_cmd() { check_cmd "$1" || err "need '$1' (command not found)"; }
ensure() { "$@" || err "command failed: $*"; }
# One argument as a single-quoted word for a remote shell. sh, bash and zsh read it back unchanged;
# fish does too unless the argument holds a backslash, because fish reads `\\` inside single quotes
# as one `\`. So push_install refuses a value with a backslash in it, and the target's login shell
# may be any of the four.
quote() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

usage() {
    cat <<EOF
Usage: install.sh [--to HOST [--remote-dir D]] [--clusters DIR] [--timer] [--probe] [--install-uv]

  --to HOST       push this checkout to HOST (rsync over ssh) and install it there
  --remote-dir D  where the checkout lands on HOST, relative to its \$HOME
                  (default: the same path this checkout has under \$HOME here)
  --clusters DIR  link ~/.config/compute/clusters -> DIR, an absolute path (typically a
                  checkout of your own private repository of cluster files). With --to, DIR
                  is a path on HOST. Without it, an existing config directory is left as it is.
  --timer         install and enable the user systemd timer that refreshes the snapshot page
  --probe         additionally run \`hpc doctor --probe\` (one live ssh round-trip per server)
  --install-uv    run the official uv installer if uv is missing (default: print it and stop)
  -h, --help      this text

Without a checkout: uv tool install $REPO_URL
EOF
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
        --to)
            [ $# -ge 2 ] || err "--to needs a HOST"
            TO_HOST="$2"
            shift
            ;;
        --to=*) TO_HOST="${1#--to=}" ;;
        --remote-dir)
            [ $# -ge 2 ] || err "--remote-dir needs a path"
            REMOTE_DIR="$2"
            shift
            ;;
        --remote-dir=*) REMOTE_DIR="${1#--remote-dir=}" ;;
        --clusters)
            [ $# -ge 2 ] || err "--clusters needs a directory"
            CLUSTERS_DIR="$2"
            shift
            ;;
        --clusters=*) CLUSTERS_DIR="${1#--clusters=}" ;;
        --timer) WANT_TIMER=1 ;;
        --probe) WANT_PROBE=1 ;;
        --install-uv) INSTALL_UV=1 ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) err "unknown argument: $1 (try --help)" ;;
        esac
        shift
    done
    case "$TO_HOST" in
    -*) err "--to needs a host name, not an option (got: $TO_HOST)" ;;
    esac
    if [ -n "$CLUSTERS_DIR" ]; then
        case "$CLUSTERS_DIR" in
        /*) ;;
        *) err "--clusters needs an absolute path (got: $CLUSTERS_DIR)" ;;
        esac
    fi
}

# ------------------------------------------------------------------------------------ local mode
ensure_uv() {
    check_cmd uv && return 0
    if [ "$INSTALL_UV" = 1 ]; then
        say "uv not found — running the official installer"
        ensure sh -c "$UV_INSTALL_LINE"
        PATH="$HOME/.local/bin:$PATH"
        export PATH
        check_cmd uv || err "uv still not on PATH after installing it"
        return 0
    fi
    printf 'install: uv is required and was not found. Install it with:\n\n    %s\n\n' "$UV_INSTALL_LINE"
    err "re-run this script afterward, or pass --install-uv to have it done for you"
}

# The directory `hpc` reads its cluster files from: the first of $COMPUTE_CONFIG_DIR and
# ~/.config/compute/clusters that exists (the same order as the tool; directories are never merged).
# Prints nothing and fails when neither exists.
config_dir() {
    if [ -n "${COMPUTE_CONFIG_DIR:-}" ] && [ -d "$COMPUTE_CONFIG_DIR" ]; then
        printf '%s\n' "$COMPUTE_CONFIG_DIR"
    elif [ -d "$HOME/.config/compute/clusters" ]; then
        printf '%s\n' "$HOME/.config/compute/clusters"
    else
        return 1
    fi
}

# True when the active config directory holds at least one cluster file.
has_cluster_files() {
    dir=$(config_dir) || return 1
    for file in "$dir"/*.yaml; do
        [ -f "$file" ] && return 0
    done
    return 1
}

# Link ~/.config/compute/clusters -> CLUSTERS_DIR, so a registry kept in its own git repository is
# what `hpc` reads, and `git pull` there is how every machine learns about a renewed grant.
link_configs() {
    target="$CLUSTERS_DIR"
    link="$HOME/.config/compute/clusters"
    [ -d "$target" ] || err "--clusters $target is not a directory"
    ensure mkdir -p "$HOME/.config/compute"

    if [ -L "$link" ]; then
        current=$(readlink "$link")
        if [ "$current" = "$target" ]; then
            say "configs: already linked -> $target"
        else
            say "configs: relinking (was -> $current)"
            ensure ln -sfn "$target" "$link"
        fi
    elif [ -e "$link" ]; then
        printf 'install: %s exists and is not a symlink.\n' "$link" >&2
        printf '  Those are hand-managed configs and this script will not touch them. Either move them\n' >&2
        printf '  aside (they are probably worth copying into %s first) or\n' "$target" >&2
        printf '  keep them and drop --clusters — hpc reads that directory either way.\n' >&2
        err "refusing to replace a real directory with a symlink"
    else
        ensure ln -s "$target" "$link"
        say "configs: linked $link -> $target"
    fi
    if [ -n "${COMPUTE_CONFIG_DIR:-}" ] && [ -d "$COMPUTE_CONFIG_DIR" ]; then
        warn "\$COMPUTE_CONFIG_DIR=$COMPUTE_CONFIG_DIR exists and takes precedence over the link"
    fi
}

install_timer() {
    unitdir="$HOME/.config/systemd/user"
    ensure mkdir -p "$unitdir"
    for unit in compute-snapshot.service compute-snapshot.timer; do
        ensure install -m 0644 "$SCRIPT_DIR/contrib/systemd/$unit" "$unitdir/$unit"
    done
    ensure systemctl --user daemon-reload
    ensure systemctl --user enable --now compute-snapshot.timer
    say "timer: compute-snapshot.timer enabled (every 15 min)"
}

# Units installed by an earlier run are a copy, so they go stale when the checkout changes (an
# ExecStart pointing at a binary that no longer exists fails every 15 minutes with nothing to report
# it). Without --timer, bring an EXISTING installation up to date and never create one: the timer
# stays opt-in.
refresh_timer() {
    unitdir="$HOME/.config/systemd/user"
    [ -f "$unitdir/compute-snapshot.service" ] || [ -f "$unitdir/compute-snapshot.timer" ] || return 0
    stale=0
    for unit in compute-snapshot.service compute-snapshot.timer; do
        cmp -s "$SCRIPT_DIR/contrib/systemd/$unit" "$unitdir/$unit" || stale=1
    done
    if [ "$stale" = 1 ]; then
        say "timer: the installed units differ from this checkout — reinstalling them"
        for unit in compute-snapshot.service compute-snapshot.timer; do
            ensure install -m 0644 "$SCRIPT_DIR/contrib/systemd/$unit" "$unitdir/$unit"
        done
        ensure systemctl --user daemon-reload
        systemctl --user reset-failed compute-snapshot.service >/dev/null 2>&1 || true
    fi
}

hpc_bin() {
    if check_cmd hpc; then
        command -v hpc
    elif [ -x "$HOME/.local/bin/hpc" ]; then
        printf '%s\n' "$HOME/.local/bin/hpc"
    else
        return 1
    fi
}

# The `ssh:` alias of every cluster file in the active config directory, one per line. Nothing,
# and no error, when there is no config directory or no cluster file in it.
cluster_aliases() {
    dir=$(config_dir) || return 0
    for file in "$dir"/*.yaml; do
        [ -f "$file" ] || continue
        awk '
            /^[[:space:]]*ssh:[[:space:]]*/ {
                line = $0
                sub(/^[[:space:]]*ssh:[[:space:]]*/, "", line)
                sub(/[[:space:]]*#.*$/, "", line)
                gsub(/["\047]/, "", line)
                if (line != "") print line
            }
        ' "$file"
    done | sort -u
}

# Is ALIAS the subject of a `Host` stanza in ~/.ssh/config? `Include`d files are not followed, so a
# stanza that lives in an included file reads as missing here — hence "check manually" in the report.
ssh_alias_known() {
    [ -f "$HOME/.ssh/config" ] || return 1
    awk -v want="$1" '
        { sub(/#.*/, "", $0) }
        tolower($1) == "host" {
            for (i = 2; i <= NF; i++) if (tolower($i) == tolower(want)) { found = 1; exit }
        }
        END { exit !found }
    ' "$HOME/.ssh/config"
}

report_ssh_aliases() {
    aliases=$(cluster_aliases)
    [ -n "$aliases" ] || return 0
    missing=""
    for alias in $aliases; do
        ssh_alias_known "$alias" || missing="$missing $alias"
    done
    if [ -z "$missing" ]; then
        say "ssh: every cluster alias has a Host stanza in ~/.ssh/config"
        return 0
    fi
    warn "no Host stanza found for:$missing"
    printf '  This is the part that cannot be automated: add the stanzas and the keys or certificates\n' >&2
    printf '  by hand. Verify each with: ssh <alias> true\n' >&2
    printf '  Stanzas reached through an Include line in ~/.ssh/config are invisible here — ignore it then.\n' >&2
}

local_install() {
    need_cmd ssh
    ensure_uv

    say "installing the editable package from $SCRIPT_DIR"
    # --force replaces an existing installation in one step, so a failed install (no network, say)
    # leaves the previous one in place.
    ensure uv tool install --force --editable "$SCRIPT_DIR"

    if [ -n "$CLUSTERS_DIR" ]; then
        link_configs
    elif dir=$(config_dir); then
        say "configs: using $dir (left as it is)"
    fi
    if [ "$WANT_TIMER" = 1 ]; then install_timer; else refresh_timer; fi

    bin=$(hpc_bin) || err "hpc is installed but not on PATH and not at ~/.local/bin/hpc"

    if has_cluster_files; then
        say "verifying: $bin doctor"
        # Exit 2 is "the registry has findings" — a grant that ends within 30 days is one. That is
        # something to read, not a broken install, and it must not stop a new machine from being set up.
        "$bin" doctor
        case $? in
        0) ;;
        2) warn "\`hpc doctor\` reported findings in the registry (above) — the install itself is complete" ;;
        *) err "\`hpc doctor\` failed to run — see above" ;;
        esac

        report_ssh_aliases

        if [ "$WANT_PROBE" = 1 ]; then
            say "verifying live: $bin doctor --probe"
            "$bin" doctor --probe || warn "the live probe did not pass — usually a lapsed key or a site being down, not a bad install"
        fi
    fi

    case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *)
        warn "$HOME/.local/bin is not on your PATH — add it:"
        printf '  fish:  fish_add_path %s/.local/bin\n' "$HOME" >&2
        printf "  posix: export PATH=\"%s/.local/bin:\$PATH\"\n" "$HOME" >&2
        ;;
    esac

    if has_cluster_files; then
        say "done. Next: \`hpc\` for the fleet, \`hpc --cached\` for the stored snapshot."
    else
        say "done. No cluster files yet. Next, either:"
        printf '  hpc add NAME [--ssh ALIAS]   detect a server over ssh and write its file\n'
        printf '  hpc example slurm            print a commented template to fill in by hand\n'
        printf '  (or re-run with --clusters DIR to link a directory of cluster files you already keep)\n'
    fi
    [ "$WANT_TIMER" = 1 ] || say "the snapshot page timer is opt-in: re-run with --timer to enable it."
}

# ------------------------------------------------------------------------------------- push mode
push_install() {
    # Both values reach the target inside a quoted command (see quote()), which fish would change.
    why="which a fish login shell on $TO_HOST would read differently"
    case "$REMOTE_DIR" in
    *\\*) err "the target directory $REMOTE_DIR contains a backslash, $why — choose another with --remote-dir" ;;
    esac
    case "$CLUSTERS_DIR" in
    *\\*) err "--clusters $CLUSTERS_DIR contains a backslash, $why — use a path without one" ;;
    esac
    need_cmd ssh
    need_cmd rsync
    say "checking ssh access to $TO_HOST"
    ssh -o BatchMode=yes -- "$TO_HOST" true ||
        err "cannot reach $TO_HOST non-interactively — set up the ssh key/alias first"

    # The copy below removes files on the target that are no longer in this checkout (a module that
    # was deleted here must not stay importable there). So the target directory has to be empty,
    # missing, or an earlier copy of this project; anything else is refused before a file is touched.
    # shellcheck disable=SC2016  # the script is expanded by the target's sh, not here
    prepare='d=$1
if [ -e "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ] && ! grep -q "^name = .hpc-compute.$" "$d/pyproject.toml" 2>/dev/null; then
    exit 3
fi
mkdir -p -- "$d"'
    ssh -- "$TO_HOST" "sh -c $(quote "$prepare") sh $(quote "$REMOTE_DIR")"
    case $? in
    0) ;;
    3) err "$TO_HOST:~/$REMOTE_DIR exists and is not a copy of this project — choose another --remote-dir" ;;
    *) err "cannot create $TO_HOST:~/$REMOTE_DIR" ;;
    esac

    say "copying this checkout to $TO_HOST:~/$REMOTE_DIR"
    # Files that .gitignore names (the virtual environment, caches, logs/) are neither copied nor
    # removed on the target. -s passes the target path to the remote rsync as one word.
    # parse_args refused a host that starts with `-`, so the destination cannot be read as an option;
    # `--` also covers a checkout path that starts with one.
    ensure rsync -a -s --delete --filter=':- .gitignore' -- \
        "$SCRIPT_DIR/" "$TO_HOST:$REMOTE_DIR/"

    remote_args=""
    [ -n "$CLUSTERS_DIR" ] && remote_args="$remote_args --clusters $(quote "$CLUSTERS_DIR")"
    [ "$WANT_TIMER" = 1 ] && remote_args="$remote_args --timer"
    [ "$WANT_PROBE" = 1 ] && remote_args="$remote_args --probe"
    [ "$INSTALL_UV" = 1 ] && remote_args="$remote_args --install-uv"

    say "running the installer on $TO_HOST"
    # shellcheck disable=SC2016
    run='cd -- "$1" && shift && exec ./install.sh "$@"'
    ensure ssh -- "$TO_HOST" "sh -c $(quote "$run") sh $(quote "$REMOTE_DIR")$remote_args"
    say "$TO_HOST is set up. Remaining there: the ssh aliases and keys or certificates for the clusters."
}

# ------------------------------------------------------------------------------------------ main
main() {
    parse_args "$@"
    SCRIPT_DIR=$(unset CDPATH && cd -- "$(dirname -- "$0")" && pwd -P) || err "cannot resolve my own directory"
    say "checkout: $SCRIPT_DIR (elsewhere: \`uv tool install $REPO_URL\`, or --to HOST from here)"
    if [ -z "$REMOTE_DIR" ]; then
        # Mirror this machine's layout on the target: strip $HOME from the checkout path. A checkout
        # outside $HOME (/opt, a scratch disk) has no sensible mirror, so use the directory name.
        case "$SCRIPT_DIR" in
        "$HOME"/*) REMOTE_DIR="${SCRIPT_DIR#"$HOME"/}" ;;
        *) REMOTE_DIR=$(basename -- "$SCRIPT_DIR") ;;
        esac
    fi
    if [ -n "$TO_HOST" ]; then
        push_install
    else
        local_install
    fi
}

main "$@"
