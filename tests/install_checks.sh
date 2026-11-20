#!/bin/bash
# Usage: bash tests/install_checks.sh [CHECKOUT]   (default: the repository this file is in)
#
# Runs install.sh against stand-ins for ssh, rsync, uv and systemctl, so nothing is installed and no
# host is contacted. "ssh HOST CMD" runs CMD with a chosen login shell in a scratch directory that
# plays the target's home; "rsync ... HOST:PATH" copies into that directory with the real rsync.
set -u
REPO=$(cd -- "${1:-$(dirname -- "$0")/..}" && pwd -P)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/install-test.XXXXXX")
STUBS="$WORK/stubs"
REAL_RSYNC=$(command -v rsync)
mkdir -p "$STUBS"
fails=0
ok() { printf 'ok    %s\n' "$1"; }
bad() { printf 'FAIL  %s\n' "$1"; fails=$((fails + 1)); }
check() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }

cat >"$STUBS/ssh" <<'EOF'
#!/bin/bash
# ssh [-o OPT]... HOST [CMD...] -> run CMD with $REMOTE_SHELL in $REMOTE_HOME
while [ "${1:-}" = "-o" ]; do shift 2; done
# install.sh puts `--` before the host, so a host name can never be read as an option
[ "${1:-}" = "--" ] || { echo "ssh stub: no -- before the host" >&2; exit 254; }
shift
shift  # the host
[ $# -eq 0 ] && exit 0
cd "$REMOTE_HOME" || exit 255
HOME="$REMOTE_HOME" exec "$REMOTE_SHELL" -c "$*"
EOF
cat >"$STUBS/rsync" <<EOF
#!/bin/bash
args=()
for a in "\$@"; do
    case "\$a" in
    testhost:*) args+=("\$REMOTE_HOME/\${a#testhost:}") ;;
    *) args+=("\$a") ;;
    esac
done
exec "$REAL_RSYNC" "\${args[@]}"
EOF
cat >"$STUBS/uv" <<'EOF'
#!/bin/bash
printf 'uv %s\n' "$*" >>"$HOME/uv.log"
if [ "${UV_FAILS:-0}" = 1 ]; then exit 1; fi
mkdir -p "$HOME/.local/bin"
printf '#!/bin/sh\nprintf "hpc %%s\\n" "$*" >>"$HOME/hpc.log"\nexit 0\n' >"$HOME/.local/bin/hpc"
chmod +x "$HOME/.local/bin/hpc"
EOF
cat >"$STUBS/systemctl" <<'EOF'
#!/bin/bash
printf 'systemctl %s\n' "$*" >>"$HOME/systemctl.log"
EOF
chmod +x "$STUBS"/*
BASE_PATH="$STUBS:/usr/bin:/bin"

# ---- syntax
for sh in sh dash bash; do
    command -v "$sh" >/dev/null && check "syntax under $sh" "$sh -n '$REPO/install.sh'"
done

# ---- local install
run_local() { # HOME, then install.sh arguments
    home=$1
    shift
    mkdir -p "$home"
    HOME="$home" PATH="$BASE_PATH" COMPUTE_CONFIG_DIR="" sh "$REPO/install.sh" "$@" >"$home/out.txt" 2>&1
}
h="$WORK/local-none"
run_local "$h"
check "no config directory: installs, does not run doctor" "grep -q 'tool install --force --editable' '$h/uv.log' && [ ! -e '$h/hpc.log' ]"
check "no config directory: never uninstalls first" "! grep -q uninstall '$h/uv.log'"
check "no config directory: the closing hint names hpc add NAME" "grep -q 'hpc add NAME' '$h/out.txt'"

h="$WORK/local-empty"
mkdir -p "$h/.config/compute/clusters"
run_local "$h"
check "empty config directory: does not run doctor" "[ ! -e '$h/hpc.log' ] && grep -q 'No cluster files yet' '$h/out.txt'"

h="$WORK/local-one"
mkdir -p "$h/.config/compute/clusters"
printf 'name: a\nssh: a\n' >"$h/.config/compute/clusters/a.yaml"
run_local "$h"
check "one cluster file: runs doctor" "grep -q '^hpc doctor' '$h/hpc.log'"

h="$WORK/local-fail"
mkdir -p "$h/.local/bin"
printf '#!/bin/sh\necho old\n' >"$h/.local/bin/hpc"
chmod +x "$h/.local/bin/hpc"
UV_FAILS=1 run_local "$h"
check "a failed install leaves the previous hpc in place" "[ \"\$('$h/.local/bin/hpc')\" = old ]"

h="$WORK/local-clusters"
mkdir -p "$h/my clusters"
printf 'name: a\nssh: a\n' >"$h/my clusters/a.yaml"
run_local "$h" --clusters "$h/my clusters" --timer
check "--clusters with a space links the directory" "[ \"\$(readlink '$h/.config/compute/clusters')\" = '$h/my clusters' ]"
check "--timer copies the units and enables the timer" "[ -f '$h/.config/systemd/user/compute-snapshot.timer' ] && grep -q 'enable --now compute-snapshot.timer' '$h/systemctl.log'"

# ---- push to another machine, with each login shell the target may have
SRC="$WORK/my checkout"   # a path with a space: every remote command has to quote it
mkdir -p "$SRC"
"$REAL_RSYNC" -a --exclude .git --exclude .venv --exclude logs --exclude __pycache__ "$REPO/" "$SRC/"
(cd "$SRC" && git init -q . 2>/dev/null)
for shell in sh bash zsh fish; do
    command -v "$shell" >/dev/null || { printf 'skip  --to with a %s login shell (not installed)\n' "$shell"; continue; }
    local_home="$WORK/push-$shell-local"
    remote_home="$WORK/push-$shell-remote"
    mkdir -p "$local_home" "$remote_home/data dir"
    push() {
        HOME="$local_home" PATH="$BASE_PATH" REMOTE_HOME="$remote_home" REMOTE_SHELL=$(command -v "$shell") \
            COMPUTE_CONFIG_DIR="" sh "$SRC/install.sh" --to testhost "$@" >"$local_home/out.txt" 2>&1
    }
    push --remote-dir "tools/hpc compute" --clusters "$remote_home/data dir"
    rc=$?
    check "$shell: push succeeds (exit $rc)" "[ $rc -eq 0 ]"
    check "$shell: the checkout arrives under the directory with a space" "[ -f '$remote_home/tools/hpc compute/src/compute/cli.py' ]"
    check "$shell: ignored files are not copied" "[ ! -e '$remote_home/tools/hpc compute/.venv' ] && [ ! -e '$remote_home/tools/hpc compute/logs' ]"
    check "$shell: the installer ran on the target" "grep -q 'tool install --force --editable' '$remote_home/uv.log'"
    check "$shell: --clusters with a space reached the target as one argument" "[ \"\$(readlink '$remote_home/.config/compute/clusters')\" = '$remote_home/data dir' ]"

    touch "$SRC/src/compute/gone.py"
    push --remote-dir "tools/hpc compute"
    rm "$SRC/src/compute/gone.py"
    mkdir -p "$remote_home/tools/hpc compute/logs" && touch "$remote_home/tools/hpc compute/logs/keep.txt"
    push --remote-dir "tools/hpc compute"
    check "$shell: a file removed from the checkout is removed on the target" "[ ! -e '$remote_home/tools/hpc compute/src/compute/gone.py' ]"
    check "$shell: an ignored file on the target survives the copy" "[ -f '$remote_home/tools/hpc compute/logs/keep.txt' ]"

    mkdir -p "$remote_home/other" && touch "$remote_home/other/precious.txt"
    push --remote-dir other
    rc=$?
    check "$shell: a directory that is not a copy of the project is refused (exit $rc)" "[ $rc -ne 0 ] && [ -f '$remote_home/other/precious.txt' ] && [ ! -e '$remote_home/other/install.sh' ]"
    push --remote-dir .
    rc=$?
    check "$shell: the target's home itself is refused (exit $rc)" "[ $rc -ne 0 ] && [ ! -e '$remote_home/install.sh' ]"

    HOME="$local_home" PATH="$BASE_PATH" REMOTE_HOME="$remote_home" REMOTE_SHELL=$(command -v "$shell") \
        sh "$SRC/install.sh" --to -oProxyCommand=touch\ "$remote_home/pwned" >"$local_home/out2.txt" 2>&1
    rc=$?
    check "$shell: a --to value that starts with a dash is refused (exit $rc)" \
        "[ $rc -ne 0 ] && grep -q 'not an option' '$local_home/out2.txt' && [ ! -e '$remote_home/pwned' ]"

    push --remote-dir 'tools\back'
    rc=$?
    check "$shell: a --remote-dir with a backslash is refused before anything is copied (exit $rc)" \
        "[ $rc -ne 0 ] && grep -q 'contains a backslash' '$local_home/out.txt' && [ -z \"\$(ls '$remote_home' | grep back)\" ]"
    push --remote-dir "tools/hpc compute" --clusters "$remote_home/data\\dir"
    rc=$?
    check "$shell: a --clusters path with a backslash is refused (exit $rc)" \
        "[ $rc -ne 0 ] && grep -q 'contains a backslash' '$local_home/out.txt'"
done

printf '\n%s failure(s); scratch directory: %s\n' "$fails" "$WORK"
exit "$((fails > 0))"
