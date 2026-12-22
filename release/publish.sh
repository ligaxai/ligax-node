#!/usr/bin/env bash
# publish.sh DIR [packs.json] — builds the release list from the archives in DIR, has the release key sign it,
# checks it as a machine would, and publishes the archives, then the signature and the list.
#
# Run by the release signer: the one identity that may use the release key and write the release bucket. CI and
# Wedge can do neither (docs/release-list.md). This script holds no key: the KMS signs, and only the signature
# comes back.
#
#   LIGAX_RELEASE_KMS_KEY  the key version, projects/…/cryptoKeyVersions/N (EC_SIGN_ED25519); during a key
#                          rotation two, comma-separated, and the list is signed by both (docs/release-list.md)
#   LIGAX_RELEASE_KEYS     the public halves machines carry, base64url, comma-separated (each KMS key's among them)
#   LIGAX_RELEASE_BUCKET   gs://… the release bucket
#   LIGAX_STORAGE          host/bucket,… order links may point into. The release bucket is added to it: an
#                          `update` order's link points at a program archive there (from 0.1.6)
#   LIGAX_LIST_DAYS        optional: days until the list expires (default 30, at most 45)
#
# DIR holds every program build the list offers (each supported version, at most three) and every native pack
# archive packs.json names. The serial is the time in seconds: above every list published before.
set -euo pipefail
dir=${1:?folder of archives}
packs=${2:-}
: "${LIGAX_RELEASE_KMS_KEY:?}" "${LIGAX_RELEASE_KEYS:?}" "${LIGAX_RELEASE_BUCKET:?}" "${LIGAX_STORAGE:?}"
IFS=, read -r -a kms_keys <<<"$LIGAX_RELEASE_KMS_KEY"
[ "${#kms_keys[@]}" -ge 1 ] && [ "${#kms_keys[@]}" -le 2 ] ||
  { echo "LIGAX_RELEASE_KMS_KEY names one key version, or two during a rotation" >&2; exit 1; }
for k in "${kms_keys[@]}"; do
  [[ $k =~ ^projects/[^/]+/locations/[^/]+/keyRings/[^/]+/cryptoKeys/[^/]+/cryptoKeyVersions/[0-9]+$ ]] ||
    { echo "LIGAX_RELEASE_KMS_KEY: $k is not a key version" >&2; exit 1; }
done
[[ $LIGAX_RELEASE_BUCKET =~ ^gs://([a-z0-9][a-z0-9._-]{1,61}[a-z0-9])/?$ ]] ||
  { echo "LIGAX_RELEASE_BUCKET is not gs://<bucket>" >&2; exit 1; }
release_bucket=${BASH_REMATCH[1]}
storage=$LIGAX_STORAGE
case ",$storage," in
  *",storage.googleapis.com/$release_bucket,"*) ;;
  *) storage=${storage:+$storage,}storage.googleapis.com/$release_bucket ;;
esac
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
(cd "$here" && go build -trimpath -o "$work/ligax-release" ./cmd/ligax-release)
# The sha256 of a published object, read whole into $work first: a read cut short (IncompleteRead) must say
# "run again", never "published with other bytes", which would send the operator to a new version.
published_sha() {
  rm -f "$work/readback"
  gcloud storage cp "$LIGAX_RELEASE_BUCKET/$1" "$work/readback" >/dev/null 2>&1 ||
    { echo "could not read $1 back from the bucket: run again" >&2; exit 1; }
  shasum -a 256 <"$work/readback" | cut -d' ' -f1
}
tool=$work/ligax-release

"$tool" list -dir "$dir" -serial "$(date +%s)" -storage "$storage" ${packs:+-packs "$packs"} \
  -days "${LIGAX_LIST_DAYS:-30}" >"$work/release-list.json"
"$tool" msg -list "$work/release-list.json" >"$work/msg.bin"
# One signature per KMS key version: two during a rotation, so a machine that carries only the old key keeps
# taking lists, and one that carries only the new key takes them too.
raws=
n=0
for k in "${kms_keys[@]}"; do
  n=$((n + 1))
  IFS=/ read -r _ project _ location _ keyring _ key _ version <<<"$k"
  gcloud kms asymmetric-sign --project "$project" --location "$location" --keyring "$keyring" --key "$key" \
    --version "$version" --input-file "$work/msg.bin" --signature-file "$work/sig$n.bin" --quiet
  raws=${raws:+$raws,}$work/sig$n.bin
done
# Each signature is wrapped under the built-in key it checks out against; a signature by any other key, or
# two by one key, is refused.
"$tool" sig -list "$work/release-list.json" -key "$LIGAX_RELEASE_KEYS" -raw "$raws" >"$work/release-list.json.sig" ||
  { echo "a KMS key is not one of LIGAX_RELEASE_KEYS, or both name one key" >&2; exit 1; }
"$tool" verify -list "$work/release-list.json" -sig "$work/release-list.json.sig" -keys "$LIGAX_RELEASE_KEYS"

# Archives first, never replaced: one name is one set of bytes (a machine keeps an archive under its name).
names=$(python3 -c 'import json,sys
l=json.load(open(sys.argv[1]))
print("\n".join([p["archive"] for p in l["programs"]]+[p["archive"] for p in l["packs"] if "archive" in p]))' "$work/release-list.json")
for name in $names; do
  if gcloud storage objects describe "$LIGAX_RELEASE_BUCKET/$name" --format='value(name)' >/dev/null 2>&1; then
    want=$(python3 -c 'import json,sys
l=json.load(open(sys.argv[1]))
print(next(p["sha256"] for p in l["programs"]+l["packs"] if p.get("archive")==sys.argv[2]))' "$work/release-list.json" "$name")
    got=$(published_sha "$name")
    [ "$got" = "$want" ] || { echo "$name is published already with other bytes: give the build a new version" >&2; exit 1; }
    echo "$name: published already"
  else
    gcloud storage cp --no-clobber "$dir/$name" "$LIGAX_RELEASE_BUCKET/$name"
  fi
done
# Each version's pre-signing hashes (build.sh) beside its archives, under the same rule: never replaced. A rebuild
# from source is checked against them; the list ignores the file.
for v in $(printf '%s\n' $names | sed -n 's/^ligax-node-\([0-9][0-9.]*[0-9]\)-.*/\1/p' | sort -u); do
  f=ligax-node-$v.unsigned.sha256
  [ -f "$dir/$f" ] || continue
  # Whole, or not at all: a release built on two machines has two partial files, and one published half
  # could never be completed (it is never replaced). Every program archive of v must have its line.
  for name in $(printf '%s\n' $names | grep "^ligax-node-$v-"); do
    t=${name#ligax-node-$v-}; t=${t%.tar.gz}; t=${t%.zip}
    exe=ligax-node; case $t in windows-*) exe=ligax-node.exe ;; esac
    grep -q "  $t/$exe\$" "$dir/$f" || { echo "$f has no line for $t: merge the parts' files (sort -u -k2) first" >&2; exit 1; }
  done
  if gcloud storage objects describe "$LIGAX_RELEASE_BUCKET/$f" --format='value(name)' >/dev/null 2>&1; then
    # Assigned, not tested inline: under set -e only an assignment stops on a failed read inside $(…).
    got=$(published_sha "$f")
    [ "$got" = "$(shasum -a 256 <"$dir/$f" | cut -d' ' -f1)" ] ||
      { echo "$f is published already with other lines: give the build a new version" >&2; exit 1; }
  else
    gcloud storage cp --no-clobber --content-type=text/plain "$dir/$f" "$LIGAX_RELEASE_BUCKET/$f"
  fi
done
# The signature before the list: a machine that reads between the two gets a mismatch and tries again in a
# minute, never a list it takes under an old signature. Both never cached on the way.
gcloud storage cp --cache-control=no-store --content-type=application/json "$work/release-list.json.sig" "$LIGAX_RELEASE_BUCKET/release-list.json.sig"
gcloud storage cp --cache-control=no-store --content-type=application/json "$work/release-list.json" "$LIGAX_RELEASE_BUCKET/release-list.json"
echo "published"
