#!/bin/sh
# Double-click this file on a Mac to build Freefall from this folder and open it.
# Run it again after a change; macOS keeps the app's permissions (CHANGES.md).
cd "$(dirname "$0")" || exit 1

stop() {
  printf '\n%s\n' "$1"
  printf 'Press Return to close this window. '
  read -r _
  exit 1
}

[ "$(uname -s)" = Darwin ] || { echo "This builds the Mac app: run it on a Mac."; exit 1; }
[ "$(uname -m)" = arm64 ] || stop "This Mac has an Intel chip. Freefall needs Apple silicon (M1 or later)."

if ! xcode-select -p >/dev/null 2>&1; then
  xcode-select --install 2>/dev/null
  stop "Apple's free Command Line Tools are missing. A window to install them just opened. When that is done, double-click this file again."
fi

if pgrep -x Freefall >/dev/null 2>&1; then
  stop "Freefall is running. Quit it from the menu bar, then double-click this file again."
fi

# The brain needs Python 3.11 or newer, or uv, which brings its own Python.
# The one in Apple's Command Line Tools is older.
PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export PATH
have_python() {
  command -v uv >/dev/null 2>&1 && return 0
  for p in python3.13 python3.12 python3.11 python3; do
    "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1 && return 0
  done
  return 1
}
if ! have_python; then
  printf 'Freefall needs a newer Python than this Mac has.\n'
  printf 'Install uv from astral.sh? It is free, goes into your home folder and brings Python. [y/N] '
  read -r answer
  case "$answer" in
    y|Y|yes|Yes) curl -LsSf https://astral.sh/uv/install.sh | sh || stop "uv could not be installed. Check your internet connection and try again." ;;
    *) stop "Install Python 3.12 from python.org, then double-click this file again." ;;
  esac
  have_python || stop "uv was installed but not found. Close this window and double-click this file again."
fi

scripts/install.sh --open || stop "The build stopped. The reason is a few lines up: copy everything from the first line that says error."
printf '\nFreefall is open. It lives in this folder: keep the folder where it is.\n'
