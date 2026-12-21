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
#   LIGAX_TARGETS          optional: the targets to build, space-separated (default: all six)
#
# Builds are reproducible (-trimpath, no build id, no VCS stamp): the same commit and values make the same
# bytes, so anyone can check a published archive against the source.
set -euo pipefail
out=${1:?output folder}
: "${LIGAX_VERSION:?}" "${LIGAX_WEDGE:?}" "${LIGAX_ORDER_KEY:?}" "${LIGAX_RELEASE_KEYS:?}"
: "${LIGAX_RELEASE_ADDRESS:?}" "${LIGAX_RELAY_HOSTS:?}"
[[ $LIGAX_VERSION =~ ^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$ ]] || { echo "LIGAX_VERSION is not x.y.z" >&2; exit 1; }
for v in LIGAX_WEDGE LIGAX_RELEASE_ADDRESS; do
  [[ ${!v} == https://* ]] || { echo "$v must be https://" >&2; exit 1; }
done
targets=${LIGAX_TARGETS:-linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64 windows/arm64}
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
 -X main.packRegistry=${LIGAX_PACK_REGISTRY:-}"
ldflags=$(echo $ldflags)

cd "$here"
go build -trimpath -o "$work/ligax-release" ./cmd/ligax-release
for t in $targets; do
  os=${t%/*} arch=${t#*/}
  exe=ligax-node; [ "$os" = windows ] && exe=ligax-node.exe
  mkdir -p "$work/$os-$arch"
  GOOS=$os GOARCH=$arch CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags "$ldflags" \
    -o "$work/$os-$arch/$exe" ./cmd/ligax-node
  "$work/ligax-release" pack -version "$LIGAX_VERSION" -target "$os-$arch" -bin "$work/$os-$arch/$exe" -out "$out"
  echo "built ligax-node $LIGAX_VERSION $os-$arch"
done
