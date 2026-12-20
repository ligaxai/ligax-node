#!/usr/bin/env bash
# package.sh TARGET OUT — builds one serve-llamacpp pack for TARGET (a line of ../PINNED) into OUT.
#
#   darwin-*, windows-*  OUT/serve-llamacpp-<version>-<target>.tar.gz | .zip, plus its .sha256
#   linux-*              OUT/serve-llamacpp-<version>-<target>/, a Docker build context: SPEC says a
#                        Linux pack is an image by digest, built from this with BASE_IMAGE pinned
#
# The pack folder holds the Go pack and, in bin/, llama-server and the libraries beside it (llama.cpp
# links them by $ORIGIN / @loader_path / the exe's folder). Nothing else of llama.cpp is shipped.
# LLAMA_CACHE may name a folder already holding the assets; anything fetched is checked by sha256
# first either way. Signing happens after this, in the release workflow.
set -euo pipefail
target=${1:?target, e.g. darwin-arm64-metal}
out=${2:?output folder}
here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/../.." && pwd)
version=$(sed -n 's/^const Version = "\(.*\)"$/\1/p' "$here/main.go")
[ -n "$version" ] || { echo "no Version in main.go" >&2; exit 1; }

assets=$(awk -v t="$target" '$1 == t { print $2 " " $3 }' "$here/PINNED")
[ -n "$assets" ] || { echo "unknown target $target (see PINNED)" >&2; exit 1; }
build=$(awk '$1 !~ /^#/ && $2 ~ /^llama-b/ { sub(/^llama-/, "", $2); sub(/-bin.*/, "", $2); print $2; exit }' "$here/PINNED")
goos=${target%%-*}; rest=${target#*-}; goarch=${rest%%-*}
name="serve-llamacpp-$version-$target"
for f in "$out/$name" "$out/$name.zip" "$out/$name.tar.gz"; do
  [ ! -e "$f" ] || { echo "$f exists; package into an empty folder" >&2; exit 1; }
done

# Git Bash's sha256sum puts a \ before the hash when the path holds one.
sha() { (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -d' ' -f1 | tr -d '\\'; }
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
cache=${LLAMA_CACHE:-$work/cache}; mkdir -p "$cache" "$out"
out=$(cd "$out" && pwd)
stage="$work/$name/serve-llamacpp"; mkdir -p "$stage/bin"

while read -r asset sum; do
  file="$cache/$asset"
  if [ ! -f "$file" ]; then
    curl -fsSL --retry 3 -o "$file" "https://github.com/ggml-org/llama.cpp/releases/download/$build/$asset"
  fi
  got=$(sha "$file")
  [ "$got" = "$sum" ] || { echo "$asset has sha256 $got, want $sum" >&2; exit 1; }
  x="$work/x-$asset"; mkdir -p "$x"
  case "$asset" in *.zip) unzip -q "$file" -d "$x" ;; *) tar -xzf "$file" -C "$x" ;; esac
  # Each archive is one folder or flat. Take llama-server, its libraries (not the other tools' *-impl
  # ones) and every licence file.
  find "$x" -type f \( -name 'llama-server' -o -name 'llama-server.exe' -o -name 'LICENSE*' \) -exec cp -p {} "$stage/bin/" \;
  find "$x" \( -type f -o -type l \) \( -name '*.so' -o -name '*.so.*' -o -name '*.dylib' -o -name '*.dll' \) \
    ! \( -name '*-impl*' ! -name '*server-impl*' \) -exec cp -P {} "$stage/bin/" \;
done <<<"$assets"
ls "$stage/bin" | grep -qE '^llama-server(\.exe)?$' || { echo "no llama-server in $target's assets" >&2; exit 1; }

exe=serve-llamacpp; [ "$goos" = windows ] && exe=serve-llamacpp.exe
(cd "$root" && CGO_ENABLED=0 GOOS=$goos GOARCH=$goarch go build -trimpath -ldflags "-s -w" \
  -o "$stage/$exe" ./engines/serve-llamacpp)
cp "$here/PINNED" "$stage/PINNED"
# llama.cpp is MIT; its Windows archives carry no copy of the licence, so every pack ships ours.
cp "$here/package/LICENSE-llama.cpp" "$stage/bin/LICENSE-llama.cpp"

case "$goos" in
  linux)
    mkdir "$out/$name"
    cp -R "$stage" "$out/$name/"
    cp "$here/package/Dockerfile" "$out/$name/Dockerfile"
    echo "$out/$name"
    ;;
  windows)
    (cd "$work/$name" && zip -qry "$out/$name.zip" serve-llamacpp)
    sha "$out/$name.zip" >"$out/$name.zip.sha256"; echo "$out/$name.zip"
    ;;
  *)
    # COPYFILE_DISABLE: no hidden ._<name> entries from a Mac's tar, which the launcher refuses.
    COPYFILE_DISABLE=1 tar -czf "$out/$name.tar.gz" -C "$work/$name" serve-llamacpp
    sha "$out/$name.tar.gz" >"$out/$name.tar.gz.sha256"; echo "$out/$name.tar.gz"
    ;;
esac
