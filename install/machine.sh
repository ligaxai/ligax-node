#!/bin/sh
# Installs ligax-node on Linux or a Mac and joins this machine to a LigaX workspace:
#
#   curl -fsSL https://<LigaX>/install/machine | sudo LIGAX_JOIN=<code> sh     (Linux)
#   curl -fsSL https://<LigaX>/install/machine | LIGAX_JOIN=<code> sh          (Mac)
#
# LigaX's platform serves this file from its own address and fills in the three values below from the release
# list it checked itself against LigaX's release key (docs/release-list.md, "The install script"). This script
# downloads the program for this machine, refuses it unless its size and SHA-256 are the ones listed, and runs
# `ligax-node join`, which asks LigaX for approval and installs the service. From its first start the program
# checks every later list and update against the release key built into it.
#
# Everything runs inside main, called on the last line: if the download of this script stops halfway, nothing
# runs.
set -eu

ADDRESS='@@LIGAX_RELEASE_ADDRESS@@'
VERSION='@@LIGAX_VERSION@@'
# One line per build: <os>-<arch> <archive> <sha256> <size>
BUILDS='@@LIGAX_BUILDS@@'

say() { printf '%s\n' "$*"; }
stop() { printf 'LigaX: %s\n' "$*" >&2; exit 1; }

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
  else stop "this machine has neither sha256sum nor shasum, so the download cannot be checked."
  fi
}

main() {
  code=${LIGAX_JOIN:-}
  case $code in
    '') stop "no join code. Copy the whole command from the LigaX screen." ;;
    *[!A-Za-z0-9_-]*) stop "the join code is not one LigaX gave. Copy the whole command from the LigaX screen." ;;
  esac

  case $(uname -s) in
    Linux) os=linux ;;
    Darwin) os=darwin ;;
    *) stop "this command is for Linux and Mac. On Windows, use the Windows command on the LigaX screen." ;;
  esac
  case $(uname -m) in
    x86_64 | amd64) arch=amd64 ;;
    arm64 | aarch64) arch=arm64 ;;
    *) stop "LigaX has no build for a $(uname -m) processor." ;;
  esac
  # A Terminal opened with Rosetta reports x86_64 on Apple silicon: the Intel build would then run under
  # Rosetta for good and never get the Mac's Metal packs.
  if [ "$os" = darwin ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = 1 ]; then arch=arm64; fi
  if [ "$os" = linux ] && [ "$(id -u)" -ne 0 ]; then
    stop "the service runs as root on Linux: run the command with sudo, as the LigaX screen shows it."
  fi
  if [ "$os" = darwin ] && [ "$(id -u)" -eq 0 ]; then
    # A LaunchAgent belongs to the person signed in: under sudo it would land in root's session and never start.
    stop "on a Mac, run the command without sudo."
  fi

  line=$(printf '%s\n' "$BUILDS" | awk -v t="$os-$arch" '$1 == t { print; exit }')
  [ -n "$line" ] || stop "LigaX has no build for $os-$arch yet."
  set -- $line
  archive=$2 sum=$3 size=$4

  # On Linux the work folder is beside where join puts the program, not in /tmp: a hardened server mounts
  # /tmp noexec, and the program runs from here before join copies it.
  if [ "$os" = linux ]; then
    mkdir -p /usr/local/lib
    work=$(mktemp -d /usr/local/lib/ligax-node-install.XXXXXX)
  else
    work=$(mktemp -d)
  fi
  trap 'rm -rf -- "$work"' EXIT
  trap 'rm -rf -- "$work"; exit 130' INT TERM
  say "Downloading ligax-node $VERSION for $os-$arch ($((size / 1048576 + 1)) MB)…"
  curl -fL --proto '=https' --tlsv1.2 --retry 3 --progress-bar -o "$work/$archive" "$ADDRESS/$archive" ||
    stop "the download failed. Check this machine can reach the internet, then run the command again."
  got_size=$(wc -c <"$work/$archive" | tr -d ' ')
  [ "$got_size" = "$size" ] || stop "the download is $got_size bytes, not the $size LigaX listed. Nothing was installed."
  [ "$(sha256_of "$work/$archive")" = "$sum" ] ||
    stop "the download is not the build LigaX listed (its SHA-256 differs). Nothing was installed."
  mkdir "$work/x"
  tar -xzf "$work/$archive" -C "$work/x" ligax-node
  program=$work/x/ligax-node

  if [ "$os" = darwin ]; then
    # The Mac's LaunchAgent runs the program from where join ran it, so it needs a home that lasts: never the
    # temporary folder, which macOS clears. Moved into place in one step, so a copy running already is untouched.
    home="$HOME/Library/Application Support/LigaX/bin"
    mkdir -p "$home"
    chmod 755 "$work/x/ligax-node"
    mv -f "$work/x/ligax-node" "$home/ligax-node"
    program=$home/ligax-node
  fi

  say "Joining LigaX. Compare the match code below with the one on the LigaX screen, then approve it there."
  # The program may ask questions (`check` offers missing tools): give it the terminal, not this script's input.
  if (: </dev/tty) 2>/dev/null; then
    "$program" join "$code" </dev/tty
  else
    "$program" join "$code" </dev/null
  fi
  if [ "$os" = darwin ]; then
    say "ligax-node is in $program"
    say "Before the first run, quit large apps (Docker, Chrome): the first check needs the memory."
  else
    say "ligax-node is in /usr/local/lib/ligax-node/ligax-node"
  fi
}

main "$@"
