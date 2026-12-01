#!/bin/sh
# ADAM container entrypoint guard: refuse to start while the kill latch is set, then exec the real command.
# Exit 2 (HOLD) when the latch exists; see LLM_README.md §4–5. POSIX sh so it runs in alpine/debian/distroless-sh images.
set -eu
latch="${ADAM_HALT_FILE:-/opt/adam/latch/.adam_halt}"
if [ -e "$latch" ]; then
  echo "adam: HOLD — kill latch present at $latch; refusing to start: $*" >&2
  exit 2
fi
[ "$#" -gt 0 ] || { echo "adam: FAIL — entrypoint guard called without a command" >&2; exit 4; }
exec "$@"
