#!/usr/bin/env bash
# sign-darwin.sh FILE — signs a Mac build of ligax-node with LigaX's Developer ID and has Apple notarise it, in
# place. build.sh runs it as LIGAX_SIGN_DARWIN, on a Mac, between `go build` and `pack` (D16, R3.2).
#
#   LIGAX_APPLE_IDENTITY  the signing identity in this Mac's keychain: "Developer ID Application: … (TEAMID)"
#   LIGAX_NOTARY_KEY      path to the App Store Connect API key (.p8) notarytool signs in with
#   LIGAX_NOTARY_KEY_ID   that key's id
#   LIGAX_NOTARY_ISSUER   its issuer id
#
# The key file is read by notarytool only; nothing here prints it. A bare program cannot carry a stapled ticket
# (stapling is for apps, disk images and installers), so Gatekeeper finds the ticket online on first run; the
# install command fetches with curl, which sets no quarantine mark, so a person is not asked either way.
set -euo pipefail
file=${1:?file}
: "${LIGAX_APPLE_IDENTITY:?}" "${LIGAX_NOTARY_KEY:?}" "${LIGAX_NOTARY_KEY_ID:?}" "${LIGAX_NOTARY_ISSUER:?}"
[ "$(uname -s)" = Darwin ] || { echo "sign-darwin.sh runs on a Mac (codesign, notarytool)" >&2; exit 1; }
[ -f "$file" ] || { echo "no such file: $file" >&2; exit 1; }

# Hardened runtime and a secure timestamp: notarisation refuses a build without either.
codesign --force --options runtime --timestamp --sign "$LIGAX_APPLE_IDENTITY" "$file"
codesign --verify --strict --verbose=2 "$file"

work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
# notarytool takes a zip, a disk image or an installer, not a bare program.
ditto -c -k --keepParent "$file" "$work/submit.zip"
xcrun notarytool submit "$work/submit.zip" --key "$LIGAX_NOTARY_KEY" --key-id "$LIGAX_NOTARY_KEY_ID" \
  --issuer "$LIGAX_NOTARY_ISSUER" --wait --timeout 30m --output-format json >"$work/answer.json"
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$work/answer.json")
# --wait exits 0 for a refused submission too: only "Accepted" passes.
[ "$status" = Accepted ] || { echo "Apple did not accept the notarisation: ${status:-no answer}" >&2; exit 1; }
echo "notarised $(basename "$file")"
