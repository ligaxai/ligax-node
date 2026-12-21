#!/bin/sh
# LigaX: connect this computer to a LigaX workspace (Linux or a Mac).
#
# What this script does, in order:
#   1. Checks the computer: Linux or a Mac, with an Intel, AMD or Arm processor.
#   2. Downloads the LigaX program, ligax-node, for it over HTTPS.
#   3. Refuses the download unless its size and SHA-256 fingerprint match the values below. LigaX checked
#      them against its signed list of releases before it served this script.
#   4. Runs `ligax-node join`. That sends LigaX a public key made on this computer, the computer's name,
#      its system, processor and graphics card, and whether it is a laptop; the workspace's managers see
#      them. It then shows a match code and waits.
#   5. Installs nothing until a manager of the workspace types that code on the LigaX screen. If
#      they choose "Not this one", or nobody approves it within an hour, it deletes what it downloaded.
#   6. Once approved, installs the background service: a system service on Linux, and on a Mac a login item
#      for the person who ran this command.
#   7. While it runs, it reports the computer's load about every 20 seconds (processor, graphics and memory
#      use, temperature, power draw, free disk space, whether it is on battery), which LigaX models it holds
#      and runs, the result of its own check of how large a model it can train or run and how fast, its
#      program version, and any limits or pause set on the computer itself. It does not open anyone's files
#      on the computer.
#
# The code in the command only lets this computer ask to join: it cannot read any data. After approval the
# program takes only orders and updates signed by LigaX, and runs a fixed list of actions: there is no
# remote shell.
#
# To remove it later, run on this computer:
#   sudo /usr/local/lib/ligax-node/ligax-node uninstall                         (Linux)
#   "$HOME/Library/Application Support/LigaX/bin/ligax-node" uninstall          (Mac)
#
# Run it as the LigaX screen shows it:
#   curl -fsSL https://<LigaX>/install/machine | sudo LIGAX_JOIN=<code> sh      (Linux)
#   curl -fsSL https://<LigaX>/install/machine | LIGAX_JOIN=<code> sh           (Mac)
#
# Everything runs inside main, called on the last line: if the download of this script stops halfway,
# nothing runs.
set -eu

ADDRESS='@@LIGAX_RELEASE_ADDRESS@@'
VERSION='@@LIGAX_VERSION@@'
# One line per build: <os>-<arch> <archive> <sha256> <size>
BUILDS='@@LIGAX_BUILDS@@'

say() { printf '%s\n' "$*"; }
stop() { printf 'LigaX: %s\n' "$*" >&2; exit 1; }

# root_only succeeds when only root can change $1 and every folder above it: owned by root, writable by no
# other user, and writable by the group only for root's group or Debian's "staff" (root's equal there).
# A link counts when root made it; check where it leads separately. Root runs the program from the folder
# below, so a user who could change any of these could swap it before it runs (security review 2026-12-21).
root_only() {
  p=$1
  while :; do
    facts=$(stat -c '%u %a %G' "$p" 2>/dev/null) || return 1
    set -- $facts
    [ "$1" = 0 ] || return 1
    if [ ! -L "$p" ]; then
      others=${2#"${2%?}"}
      group=${2%?}; group=${group#"${group%?}"}
      case $others in 2 | 3 | 6 | 7) return 1 ;; esac
      case $group in 2 | 3 | 6 | 7) [ "$3" = root ] || [ "$3" = staff ] || return 1 ;; esac
    fi
    [ "$p" = / ] && return 0
    p=$(dirname "$p")
  done
}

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
    if ! root_only /usr/local/lib || ! root_only "$(readlink -f /usr/local/lib)"; then
      stop "/usr/local/lib, or a folder above it, can be changed by users other than root, so the program cannot be kept there safely. Ask the machine's administrator to make it root's and writable by root only, then run the command again."
    fi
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

  say "Joining LigaX…"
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
