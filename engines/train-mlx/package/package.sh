#!/usr/bin/env bash
# package.sh OUT — builds the train-mlx pack for darwin-arm64-metal into OUT:
#   OUT/train-mlx-<version>-darwin-arm64-metal.tar.gz, plus its .sha256
#
# The pack folder holds a standalone Python (python-build-standalone, pinned in ../PINNED), every dependency
# installed from the hash-locked requirements-macos-arm64.lock (binary wheels only), train_mlx in its
# site-packages, and `train-mlx`, the command the program runs (`train-mlx <verb>`, as pack.json says). Nothing is installed on the
# customer's Mac. PY_CACHE may name a folder already holding the Python archive; it is checked by sha256 either
# way. Signing and notarisation happen after this, in the release workflow (D16).
set -euo pipefail
out=${1:?output folder}
target=darwin-arm64-metal
here=$(cd "$(dirname "$0")/.." && pwd)
version=$(sed -n 's/^VERSION = "\(.*\)"$/\1/p' "$here/train_mlx/__init__.py")
[ -n "$version" ] || { echo "no VERSION in train_mlx/__init__.py" >&2; exit 1; }
read -r asset sum < <(awk -v t="$target" '$1 == t { print $2 " " $3 }' "$here/PINNED")
[ -n "${asset:-}" ] || { echo "no $target line in PINNED" >&2; exit 1; }
release=${asset#*+}; release=${release%%-*}
name="train-mlx-$version-$target"
[ ! -e "$out/$name.tar.gz" ] || { echo "$out/$name.tar.gz exists; package into an empty folder" >&2; exit 1; }
[ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || { echo "build on an Apple silicon Mac: wheels are installed by its Python" >&2; exit 1; }

sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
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

stage="$work/$name/train-mlx"; mkdir -p "$stage"
tar -xzf "$file" -C "$stage"   # → $stage/python
py="$stage/python/bin/python3"
PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 "$py" -I -m pip install --quiet --no-deps --require-hashes \
  --only-binary=:all: -r "$here/requirements-macos-arm64.lock"
site=$("$py" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cp -R "$here/train_mlx" "$site/train_mlx"
find "$site/train_mlx" -name '__pycache__' -type d -prune -exec rm -r -- {} +
# pip is a build tool, not part of the pack.
"$py" -I -m pip uninstall --quiet --yes pip
cat > "$stage/train-mlx" <<'SH'
#!/bin/sh
# The program runs `train-mlx <verb>` (engine/SPEC.md). -I: no PYTHONPATH, no user site, no current folder.
# -B: no bytecode written; the pack is read-only and checked file by file (-I drops PYTHONDONTWRITEBYTECODE).
here=$(cd "$(dirname "$0")" && pwd)
exec "$here/python/bin/python3" -I -B -m train_mlx "$@"
SH
chmod 755 "$stage/train-mlx"
cat > "$stage/pack.json" <<JSON
{"name": "train-mlx", "version": "$version", "target": "$target", "command": ["train-mlx"]}
JSON
cp "$here/PINNED" "$stage/PINNED"
# The pack must answer describe from its own Python before it is shipped.
echo '{"v":1}' | "$stage/train-mlx" describe | grep -q '"t": *"describe"' || { echo "the pack does not describe itself" >&2; exit 1; }

# COPYFILE_DISABLE: a Mac's tar otherwise adds a hidden ._<name> entry beside every file (its extended
# attributes), which the program's launcher refuses (internal/runs/native.go). Checked after, not trusted.
COPYFILE_DISABLE=1 tar -czf "$out/$name.tar.gz" -C "$work/$name" train-mlx
"$py" -I -c 'import sys, tarfile; bad = [n for n in tarfile.open(sys.argv[1]).getnames() if n.rsplit("/", 1)[-1].startswith("._")]; sys.exit("the archive holds macOS metadata entries: " + bad[0] if bad else 0)' "$out/$name.tar.gz"
(cd "$out" && sha "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$out/$name.tar.gz"
