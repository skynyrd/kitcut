#!/bin/bash
# Double-click this file (macOS) to start kitcut.
#
# It runs `make run` in a Terminal window: installs what is missing, builds
# the interface when needed, starts kitcut on http://127.0.0.1:8000 and opens
# it in your browser. Close the window or press Ctrl-C to stop kitcut.

cd "$(dirname "$0")" || exit 1

# A double-clicked script may not see the tools Homebrew installed
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

trap 'exit 0' INT  # Ctrl-C is how kitcut is stopped, not an error

fail() {
  echo
  echo "kitcut could not start: $1"
  echo
  read -r -p "Press Return to close this window. " _
  exit 1
}

need=()
command -v python3 >/dev/null 2>&1 || need+=(python)
command -v node >/dev/null 2>&1 || need+=(node)
command -v ffmpeg >/dev/null 2>&1 || need+=(ffmpeg)
if ((${#need[@]})); then
  if command -v brew >/dev/null 2>&1; then
    fail "it needs ${need[*]}. Install with:  brew install ${need[*]}"
  else
    fail "it needs ${need[*]}. Install Homebrew from https://brew.sh, then run:  brew install ${need[*]}"
  fi
fi
command -v make >/dev/null 2>&1 \
  || fail "it needs Apple's command line tools. Install them with:  xcode-select --install"

make run || fail "see the messages above."
