#!/bin/sh
# Sign the Windows executable (Authenticode) when a certificate is available,
# so SmartScreen and antivirus software can tell who published it.
#
#   scripts/sign-windows.sh dist/windows/ml-academy.exe
#
# The certificate comes from the environment (in CI, from repository secrets):
#   WINDOWS_CERT_PFX       the .pfx/.p12 file, base64-encoded (base64 -w0 cert.pfx)
#   WINDOWS_CERT_PASSWORD  its password (may be empty)
#   SIGN_TIMESTAMP_URL     RFC 3161 timestamp server; the signature then stays
#                          valid after the certificate expires. Defaults to
#                          DigiCert's; set it empty to skip timestamping.
#   SIGN_VERIFY_CAFILE     optional CA bundle to verify the signature against
#                          (for a self-signed test certificate)
#
# Without WINDOWS_CERT_PFX the file is left unsigned and the script succeeds,
# so releases keep working before a certificate has been bought.
# Needs osslsigncode (apt install osslsigncode).
set -eu
exe=${1:?usage: sign-windows.sh FILE.exe}
[ -f "$exe" ] || { echo "sign-windows.sh: no such file: $exe" >&2; exit 1; }
if [ -z "${WINDOWS_CERT_PFX:-}" ]; then
    echo "No WINDOWS_CERT_PFX set: leaving $exe unsigned."
    exit 0
fi
command -v osslsigncode >/dev/null || { echo "sign-windows.sh: osslsigncode is needed to sign" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
umask 077
printf '%s' "$WINDOWS_CERT_PFX" | base64 -d > "$work/cert.pfx"
# the password goes through a file rather than the command line, which other
# processes can read
printf '%s' "${WINDOWS_CERT_PASSWORD:-}" > "$work/pass"

set -- sign -pkcs12 "$work/cert.pfx" -readpass "$work/pass" -h sha256 -n "ML Academy" -in "$exe" -out "$work/signed.exe"
if [ -n "${GITHUB_REPOSITORY:-}" ]; then
    set -- "$@" -i "${GITHUB_SERVER_URL:-https://github.com}/$GITHUB_REPOSITORY"
fi
timestamp=${SIGN_TIMESTAMP_URL-http://timestamp.digicert.com}
if [ -n "$timestamp" ]; then
    set -- "$@" -ts "$timestamp"
fi
osslsigncode "$@"

if [ -n "${SIGN_VERIFY_CAFILE:-}" ]; then
    osslsigncode verify -in "$work/signed.exe" -CAfile "$SIGN_VERIFY_CAFILE"
else
    osslsigncode verify -in "$work/signed.exe"
fi
mv "$work/signed.exe" "$exe"
echo "Signed $exe"
