#!/usr/bin/env bash
# publish-pool.sh pool-packs.json — builds the pool list from the image packs named, has the release key sign it
# under the pool domain, checks it as a machine would, and publishes the signature, then the list, under pool/
# in the release bucket (docs/release-list.md, "The pool list").
#
# Run by the release signer, with the same key and bucket as publish.sh. This script holds no key: the KMS signs,
# and only the signature comes back. Pool images are pushed to the pool registry by digest beforehand; the list
# names only their digests, never the registry, which is built into the program (-X main.poolRegistry).
#
#   LIGAX_RELEASE_KMS_KEY  the key version, or two during a key rotation (as publish.sh)
#   LIGAX_RELEASE_KEYS     the public halves machines carry, base64url, comma-separated
#   LIGAX_RELEASE_BUCKET   gs://… the release bucket
#   LIGAX_LIST_DAYS        optional: days until the list expires (default 30, at most 45)
#
# To take every pool pack away, remove both objects under pool/: a machine then gets 404, which is no pool list.
# The serial is the time in seconds: above every pool list published before.
set -euo pipefail
packs=${1:?pool-packs.json}
: "${LIGAX_RELEASE_KMS_KEY:?}" "${LIGAX_RELEASE_KEYS:?}" "${LIGAX_RELEASE_BUCKET:?}"
IFS=, read -r -a kms_keys <<<"$LIGAX_RELEASE_KMS_KEY"
[ "${#kms_keys[@]}" -ge 1 ] && [ "${#kms_keys[@]}" -le 2 ] ||
  { echo "LIGAX_RELEASE_KMS_KEY names one key version, or two during a rotation" >&2; exit 1; }
for k in "${kms_keys[@]}"; do
  [[ $k =~ ^projects/[^/]+/locations/[^/]+/keyRings/[^/]+/cryptoKeys/[^/]+/cryptoKeyVersions/[0-9]+$ ]] ||
    { echo "LIGAX_RELEASE_KMS_KEY: $k is not a key version" >&2; exit 1; }
done
[[ $LIGAX_RELEASE_BUCKET =~ ^gs://([a-z0-9][a-z0-9._-]{1,61}[a-z0-9])/?$ ]] ||
  { echo "LIGAX_RELEASE_BUCKET is not gs://<bucket>" >&2; exit 1; }
bucket=${LIGAX_RELEASE_BUCKET%/}
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
(cd "$here" && go build -trimpath -o "$work/ligax-release" ./cmd/ligax-release)
tool=$work/ligax-release

"$tool" pool -serial "$(date +%s)" -packs "$packs" -days "${LIGAX_LIST_DAYS:-30}" >"$work/pool-list.json"
# The pool domain, not the release list's: -pool on msg, sig and verify alike.
"$tool" msg -pool -list "$work/pool-list.json" >"$work/msg.bin"
raws=
n=0
for k in "${kms_keys[@]}"; do
  n=$((n + 1))
  IFS=/ read -r _ project _ location _ keyring _ key _ version <<<"$k"
  gcloud kms asymmetric-sign --project "$project" --location "$location" --keyring "$keyring" --key "$key" \
    --version "$version" --input-file "$work/msg.bin" --signature-file "$work/sig$n.bin" --quiet
  raws=${raws:+$raws,}$work/sig$n.bin
done
"$tool" sig -pool -list "$work/pool-list.json" -key "$LIGAX_RELEASE_KEYS" -raw "$raws" >"$work/pool-list.json.sig" ||
  { echo "a KMS key is not one of LIGAX_RELEASE_KEYS, or both name one key" >&2; exit 1; }
"$tool" verify -pool -list "$work/pool-list.json" -sig "$work/pool-list.json.sig" -keys "$LIGAX_RELEASE_KEYS"

# The signature before the list, both never cached on the way (as publish.sh).
gcloud storage cp --cache-control=no-store --content-type=application/json "$work/pool-list.json.sig" "$bucket/pool/pool-list.json.sig"
gcloud storage cp --cache-control=no-store --content-type=application/json "$work/pool-list.json" "$bucket/pool/pool-list.json"
echo "pool list published"
