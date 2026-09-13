#!/bin/bash
# Double-clickable launcher for the negative filter.
#
# Finder does not run your shell profile, so a launcher starts with a minimal
# PATH (/usr/bin:/bin:/usr/sbin:/sbin). uv is almost never on it, even when
# `uv` works perfectly in Terminal -- so it is looked up by path below rather
# than assumed. That single difference is why most double-click launchers fail.
#
# Written for bash 3.2, the version macOS ships.

set -uo pipefail

cd "$(dirname "$0")" || exit 1

fail() {
    echo ""
    echo "  $1"
    echo ""
    read -r -p "Press Return to close this window. "
    exit 1
}

find_uv() {
    for candidate in \
        "$HOME/.local/bin/uv" \
        /opt/homebrew/bin/uv \
        /usr/local/bin/uv \
        "$HOME/.cargo/bin/uv"
    do
        if [ -x "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    command -v uv 2>/dev/null
}

UV=$(find_uv)
[ -n "$UV" ] || fail "Could not find uv. Install it from https://docs.astral.sh/uv/"
[ -f app.py ] || fail "app.py is not next to this launcher. Keep them in the same folder."

# Take the first free port rather than failing if 8501 is busy -- a second copy
# of the app, or any other Streamlit, should not block this one.
#
# Tested with bash's own /dev/tcp rather than lsof. An absent or restricted
# lsof exits non-zero, which reads as "port is free" and is indistinguishable
# from the real thing, so the launcher would march on and then open the browser
# onto whatever else was already answering there.
port_in_use() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1
}

PORT=8501
while port_in_use "$PORT"; do
    PORT=$((PORT + 1))
    if [ "$PORT" -gt 8520 ]; then
        fail "No free port between 8501 and 8520."
    fi
done

echo ""
echo "  Negative filter"
echo "  http://localhost:$PORT"
echo ""
echo "  Starting (first run may take a moment while dependencies install)..."

# headless: skips Streamlit's first-run email prompt, which would silently hang
# a double-clicked launcher, and stops it opening a browser before the server
# is actually answering.
"$UV" run streamlit run app.py \
    --server.headless true \
    --server.port "$PORT" \
    --browser.gatherUsageStats false &
SERVER=$!

cleanup() {
    kill "$SERVER" 2>/dev/null
    wait "$SERVER" 2>/dev/null
}
trap cleanup EXIT INT TERM

READY=""
for _ in $(seq 1 60); do
    if port_in_use "$PORT"; then
        READY="yes"
        open "http://localhost:$PORT"
        break
    fi
    if ! kill -0 "$SERVER" 2>/dev/null; then
        fail "The app stopped while starting. See the messages above."
    fi
    sleep 0.5
done
[ -n "$READY" ] || fail "The app did not come up on port $PORT. See the messages above."

echo ""
echo "  Running. Close this window or press Ctrl-C to stop."
echo ""
wait "$SERVER"
