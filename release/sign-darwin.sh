#!/usr/bin/env bash
# sign-darwin.sh FILE — signs a Mac build of ligax-node with LigaX's Developer ID and has Apple notarise it, in
# place. build.sh runs it as LIGAX_SIGN_DARWIN, on a Mac, between `go build` and `pack` (D16, R3.2).
#
#   LIGAX_APPLE_IDENTITY  the signing identity in this Mac's keychain: "Developer ID Application: … (TEAMID)"
#   LIGAX_APPLE_TEAM_ID   LigaX's Apple team id: the signature must be Apple-issued to that team
#   LIGAX_NOTARY_KEY      path to the App Store Connect API key (.p8) notarytool signs in with
#   LIGAX_NOTARY_KEY_ID   that key's id
#   LIGAX_NOTARY_ISSUER   its issuer id
#
# The key file is read by notarytool only; nothing here prints it. A bare program cannot carry a stapled ticket
# (stapling is for apps, disk images and installers), so Gatekeeper finds the ticket online on first run; the
# install command fetches with curl, which sets no quarantine mark, so a person is not asked either way.
set -euo pipefail
file=${1:?file}
: "${LIGAX_APPLE_IDENTITY:?}" "${LIGAX_APPLE_TEAM_ID:?}" "${LIGAX_NOTARY_KEY:?}" "${LIGAX_NOTARY_KEY_ID:?}" "${LIGAX_NOTARY_ISSUER:?}"
[[ $LIGAX_APPLE_TEAM_ID =~ ^[A-Z0-9]{10}$ ]] || { echo "LIGAX_APPLE_TEAM_ID is not a 10-character team id" >&2; exit 1; }
[ "$(uname -s)" = Darwin ] || { echo "sign-darwin.sh runs on a Mac (codesign, notarytool)" >&2; exit 1; }
[ -f "$file" ] || { echo "no such file: $file" >&2; exit 1; }

# Hardened runtime and a secure timestamp: notarisation refuses a build without either.
codesign --force --options runtime --timestamp --sign "$LIGAX_APPLE_IDENTITY" "$file"
# Changed bytes are not enough (build.sh's check): an ad-hoc or another team's signature would pass that. The
# two fields are Apple's Developer ID markers (intermediate and leaf), so a Development or App Store
# certificate of the same team is refused here too, not only later by notarisation.
codesign --verify --strict --verbose=2 \
  -R="anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13] and certificate leaf[subject.OU] = \"$LIGAX_APPLE_TEAM_ID\"" "$file"

work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
# notarytool takes a zip, a disk image or an installer, not a bare program.
ditto -c -k --keepParent "$file" "$work/submit.zip"
auth=(--key "$LIGAX_NOTARY_KEY" --key-id "$LIGAX_NOTARY_KEY_ID" --issuer "$LIGAX_NOTARY_ISSUER")
rc=0
xcrun notarytool submit "$work/submit.zip" "${auth[@]}" --wait --timeout 30m --output-format json \
  >"$work/answer.json" || rc=$?
read -r id status < <(python3 -c 'import json,sys
try: a=json.load(open(sys.argv[1]))
except Exception: a={}
print(a.get("id") or "-", a.get("status") or "-")' "$work/answer.json")
# Only "Accepted" passes: --wait may exit 0 for a refused submission, and non-zero on a timeout or sign-in
# failure. Either way the operator gets the submission id and Apple's log, which name what to fix.
if [ "$rc" -ne 0 ] || [ "$status" != Accepted ]; then
  echo "Apple did not accept the notarisation: submission $id, status $status, notarytool exit $rc" >&2
  [ "$id" != - ] && xcrun notarytool log "$id" "${auth[@]}" >&2 || true
  exit 1
fi
echo "notarised $(basename "$file")"
