#!/usr/bin/env bash
# build.sh OUT — builds ligax-node for every system with one environment's values built in, and packs each
# build into OUT as ligax-node-<version>-<target>.tar.gz (.zip for Windows), the names the release list uses.
#
# The values come from the environment, never from this repository: they name LigaX's services, and each
# environment (dev, production) has its own. In CI they are the release environment's variables.
#
#   LIGAX_VERSION          x.y.z, above every version released before
#   LIGAX_WEDGE            Wedge's machine address, https://…/api/platform
#   LIGAX_ORDER_KEY        the order key's public half, base64url
#   LIGAX_RELEASE_KEYS     the release key's public half (two during a rotation), base64url, comma-separated
#   LIGAX_RELEASE_ADDRESS  where the release list and archives are read, https://…
#   LIGAX_RELAY_HOSTS      the two chat relays' host names, comma-separated
#   LIGAX_PACK_REGISTRY    the registry Linux image packs are pulled from by digest (may be empty)
#   LIGAX_POOL_REGISTRY    optional: the registry pool packs are pulled from by digest, with a token Wedge gives
#                          only LigaX's own machines (docs/release-list.md, "The pool list"). Empty: never asked
#   LIGAX_TARGETS          optional: the targets to build, space-separated (default: all six)
#   LIGAX_SIGN_DARWIN      optional: a program that signs (and notarises) a Mac build in place, given its path
#   LIGAX_SIGN_WINDOWS     optional: a program that signs a Windows build in place, given its path
#   LIGAX_REQUIRE_SIGNED   optional: 1 refuses to build a Mac or Windows target with no signing program
#
# Signing runs between `go build` and `pack`, so the archive's sha256 in the signed release list covers the
# signed bytes (publish.sh only hashes and uploads archives that exist). Each program is run directly, never
# through a shell, with one argument: the built file. It must change the file in place and exit 0, or the build
# stops. Unset, the build is unsigned, as dev's is; a production release sets LIGAX_REQUIRE_SIGNED=1 so a
# missing key cannot ship an unsigned build. release/sign-darwin.sh is the Mac program.
#
# Builds are reproducible (-trimpath, no build id, no VCS stamp): the same commit and values make the same
# bytes, so anyone can check a published Linux archive against the source. A signature is not reproducible, so
# OUT/ligax-node-<version>.unsigned.sha256 keeps each program's hash before signing, one line per target;
# publish.sh publishes it beside the archives. Rebuilding with no signer and comparing proves the source makes
# those bytes. It does not prove a signed program was signed from them: that rests on the release identity.
set -euo pipefail
out=${1:?output folder}
: "${LIGAX_VERSION:?}" "${LIGAX_WEDGE:?}" "${LIGAX_ORDER_KEY:?}" "${LIGAX_RELEASE_KEYS:?}"
: "${LIGAX_RELEASE_ADDRESS:?}" "${LIGAX_RELAY_HOSTS:?}"
[[ $LIGAX_VERSION =~ ^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$ ]] || { echo "LIGAX_VERSION is not x.y.z" >&2; exit 1; }
for v in LIGAX_WEDGE LIGAX_RELEASE_ADDRESS; do
  [[ ${!v} == https://* ]] || { echo "$v must be https://" >&2; exit 1; }
done
targets=${LIGAX_TARGETS:-linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64 windows/arm64}
# sha256 of a file: sha256sum on Linux, shasum on a Mac (darwin targets are signed on one).
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
# Checked before anything is built: a release that must be signed fails at once, not after four targets.
signer_for() {
  case $1 in
    darwin) printf '%s' "${LIGAX_SIGN_DARWIN:-}" ;;
    windows) printf '%s' "${LIGAX_SIGN_WINDOWS:-}" ;;
  esac
}
for t in $targets; do
  os=${t%/*}
  case $os in darwin | windows) ;; *) continue ;; esac
  signer=$(signer_for "$os")
  if [ -z "$signer" ]; then
    [ "${LIGAX_REQUIRE_SIGNED:-}" = 1 ] && { echo "LIGAX_REQUIRE_SIGNED=1 but no signing program for $os" >&2; exit 1; }
  elif [ ! -f "$signer" ] || [ ! -x "$signer" ]; then
    echo "the $os signing program is not an executable file: $signer" >&2; exit 1
  fi
done
# Absolute now, before `cd "$here"`: a path checked from the caller's folder is the one run, never another file
# of the same relative name in the repository (review, 2026-12-22).
[ -n "${LIGAX_SIGN_DARWIN:-}" ] && LIGAX_SIGN_DARWIN=$(cd "$(dirname "$LIGAX_SIGN_DARWIN")" && pwd)/$(basename "$LIGAX_SIGN_DARWIN")
[ -n "${LIGAX_SIGN_WINDOWS:-}" ] && LIGAX_SIGN_WINDOWS=$(cd "$(dirname "$LIGAX_SIGN_WINDOWS")" && pwd)/$(basename "$LIGAX_SIGN_WINDOWS")
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT

ldflags="-s -w -buildid=
 -X main.version=$LIGAX_VERSION
 -X main.defaultWedge=$LIGAX_WEDGE
 -X main.defaultOrderKey=$LIGAX_ORDER_KEY
 -X main.releaseKeys=$LIGAX_RELEASE_KEYS
 -X main.releaseAddress=$LIGAX_RELEASE_ADDRESS
 -X main.relayHosts=$LIGAX_RELAY_HOSTS
 -X main.packRegistry=${LIGAX_PACK_REGISTRY:-}
 -X main.poolRegistry=${LIGAX_POOL_REGISTRY:-}"
ldflags=$(echo $ldflags)

cd "$here"
go build -trimpath -o "$work/ligax-release" ./cmd/ligax-release
# One file per version. A release is often built in parts (Mac targets on a Mac): each run replaces only the
# lines of the targets it builds, and keeps the rest.
hashes=$out/ligax-node-$LIGAX_VERSION.unsigned.sha256
touch "$hashes"
for t in $targets; do
  os=${t%/*} arch=${t#*/}
  exe=ligax-node; [ "$os" = windows ] && exe=ligax-node.exe
  mkdir -p "$work/$os-$arch"
  GOOS=$os GOARCH=$arch CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags "$ldflags" \
    -o "$work/$os-$arch/$exe" ./cmd/ligax-node
  before=$(sha256 "$work/$os-$arch/$exe")
  signer=$(signer_for "$os")
  if [ -n "$signer" ]; then
    # The signer gets no key of LigaX's: the build's public halves and any release-key name are taken out
    # of its environment. It keeps its own (the notary key) and nothing else of ours it does not need.
    env -u LIGAX_ORDER_KEY -u LIGAX_RELEASE_KEYS -u LIGAX_RELEASE_KMS_KEY -u LIGAX_SIGN_DARWIN \
      -u LIGAX_SIGN_WINDOWS "$signer" "$work/$os-$arch/$exe"
    after=$(sha256 "$work/$os-$arch/$exe")
    # A program that exits 0 and signs nothing would ship an unsigned build as a signed one.
    [ "$after" != "$before" ] || { echo "the $os signing program left $exe unchanged" >&2; exit 1; }
    echo "signed ligax-node $LIGAX_VERSION $os-$arch"
  fi
  "$work/ligax-release" pack -version "$LIGAX_VERSION" -target "$os-$arch" -bin "$work/$os-$arch/$exe" -out "$out"
  # Only once its archive is in OUT: a run that fails at the signer or the pack leaves the line that matches the
  # archive already there, never one for bytes OUT does not hold (lane 1, 2026-12-22).
  { grep -v " $os-$arch/$exe\$" "$hashes" || true; echo "$before  $os-$arch/$exe"; } | sort -k2 >"$work/hashes"
  cp "$work/hashes" "$hashes"
  echo "built ligax-node $LIGAX_VERSION $os-$arch"
done
