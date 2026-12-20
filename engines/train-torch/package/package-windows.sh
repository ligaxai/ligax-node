#!/usr/bin/env bash
# package-windows.sh OUT — builds train-torch as a native Windows pack (R6a.2, no WSL2) into OUT:
#   OUT/train-torch-<version>-windows-amd64-cuda13.zip, plus its .sha256
#
# Run in Git Bash on Windows x64 (CI: windows-latest). The pack folder holds a standalone Python
# (python-build-standalone, pinned in ../PINNED), every dependency from the hash-locked requirements-win-amd64.lock
# (binary wheels only; torch from PyTorch's CUDA 13.2 index, by hash like the rest), train_torch in its
# site-packages, and pack.json, which gives the command the program runs:
#   python\python.exe -I -B -m train_torch <verb>
# -I: no PYTHONPATH, no user site, no current folder on the path. -B: no bytecode written, since the pack is
# read-only and checked file by file before each run (-I drops PYTHONDONTWRITEBYTECODE). Nothing is installed on the customer's machine.
# The program runs the pack in its own Job Object (engine/proc_windows.go), so a stop or kill ends Python too.
# PY_CACHE may name a folder already holding the Python archive; it is checked by sha256 either way. Signing
# comes after this, in the release workflow (D16).
set -euo pipefail
out=${1:?output folder}
target=windows-amd64-cuda13
here=$(cd "$(dirname "$0")/.." && pwd)
version=$(sed -n 's/^VERSION = "\(.*\)"$/\1/p' "$here/train_torch/__init__.py")
[ -n "$version" ] || { echo "no VERSION in train_torch/__init__.py" >&2; exit 1; }
read -r asset sum < <(awk -v t="$target" '$1 == t { print $2 " " $3 }' "$here/PINNED")
[ -n "${asset:-}" ] || { echo "no $target line in PINNED" >&2; exit 1; }
release=${asset#*+}; release=${release%%-*}
name="train-torch-$version-$target"
[ ! -e "$out/$name.zip" ] || { echo "$out/$name.zip exists; package into an empty folder" >&2; exit 1; }
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) ;; *) echo "build on Windows: wheels are installed by its Python" >&2; exit 1 ;; esac

# Git Bash's sha256sum puts a \ before the hash when the path holds one.
sha() { sha256sum "$1" | cut -d' ' -f1 | tr -d '\\'; }
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
cache=${PY_CACHE:-$work/cache}; mkdir -p "$cache" "$out"
out=$(cd "$out" && pwd)
file="$cache/$asset"
if [ ! -f "$file" ]; then
  curl -fsSL --retry 3 -o "$file" \
    "https://github.com/astral-sh/python-build-standalone/releases/download/$release/${asset//+/%2B}"
fi
got=$(sha "$file")
[ "$got" = "$sum" ] || { echo "$asset has sha256 $got, want $sum" >&2; exit 1; }

stage="$work/$name/train-torch"; mkdir -p "$stage"
tar -xzf "$file" -C "$stage"   # → $stage/python
py="$stage/python/python.exe"
PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 "$py" -I -m pip install --quiet --no-deps --require-hashes \
  --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu132 \
  -r "$(cygpath -w "$here/requirements-win-amd64.lock")"
site=$("$py" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' | tr -d '\r')
site=$(cygpath -u "$site")
cp -R "$here/train_torch" "$site/train_torch"
find "$site/train_torch" -name '__pycache__' -type d -prune -exec rm -r -- {} +
"$py" -I -m pip uninstall --quiet --yes pip   # a build tool, not part of the pack
cat > "$stage/pack.json" <<JSON
{"name": "train-torch", "version": "$version", "target": "$target",
 "command": ["python\\\\python.exe", "-I", "-B", "-m", "train_torch"]}
JSON
cp "$here/PINNED" "$stage/PINNED"
# The pack must answer describe from its own Python before it is shipped.
echo '{"v":1}' | "$py" -I -B -m train_torch describe | grep -q '"t": *"describe"' || { echo "the pack does not describe itself" >&2; exit 1; }

(cd "$work/$name" && 7z a -tzip -mx=5 -bso0 -bsp0 "$(cygpath -w "$out/$name.zip")" train-torch)
(cd "$out" && sha "$name.zip" > "$name.zip.sha256")
echo "$out/$name.zip"
