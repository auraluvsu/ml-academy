#!/bin/sh
# Stamp a version into the build without committing it: Cargo.toml (so
# `ml-academy --version`, the macOS bundle and the release file names agree)
# and the ml-academy entry in Cargo.lock. Used by CI before release builds.
#
#   scripts/set-version.sh 1.2.0
set -eu
cd "$(dirname "$0")/.."
version=${1:?usage: set-version.sh <version>}
case $version in
    [0-9]*.[0-9]*.[0-9]*) ;;
    *) echo "set-version.sh: '$version' is not a version like 1.2.3" >&2; exit 2 ;;
esac
# (awk rather than sed -i, which differs between GNU and macOS)
stamp() { awk -v v="$version" "$2" "$1" > "$1.tmp" && mv "$1.tmp" "$1"; }
# the first version line in Cargo.toml is the package's own
stamp Cargo.toml '!done && /^version = "/ { print "version = \"" v "\""; done = 1; next } { print }'
# in Cargo.lock, the version line straight after name = "ml-academy"
stamp Cargo.lock 'mine && /^version = "/ { print "version = \"" v "\""; mine = 0; next } { mine = ($0 == "name = \"ml-academy\"") } { print }'
grep -m1 '^version' Cargo.toml
