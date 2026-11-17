#!/bin/sh
# Print the version the next release should have, from the conventional
# commits since the last v* tag:
#
#   a breaking change ("type!:" or a "BREAKING CHANGE" footer) -> next major
#   any "feat:"                                                -> next minor
#   anything else                                              -> next patch
#
# With no tag yet, the version in Cargo.toml is used as it is.
#
#   scripts/next-version.sh          # e.g. 1.2.0
#   scripts/next-version.sh HEAD~3   # as of another commit
set -eu
cd "$(dirname "$0")/.."
ref=${1:-HEAD}

if ! last=$(git describe --tags --abbrev=0 --match 'v[0-9]*' "$ref" 2>/dev/null); then
    sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1
    exit 0
fi

version=${last#v}
major=${version%%.*}
rest=${version#*.}
minor=${rest%%.*}
patch=${rest#*.}
patch=${patch%%[-+]*}

subjects=$(git log --no-merges --format='%s' "$last..$ref")
bodies=$(git log --no-merges --format='%b' "$last..$ref")
if printf '%s\n' "$subjects" | grep -Eq '^[a-z]+(\([^)]*\))?!:' || printf '%s\n' "$bodies" | grep -q '^BREAKING[ -]CHANGE'; then
    echo "$((major + 1)).0.0"
elif printf '%s\n' "$subjects" | grep -Eq '^feat(\([^)]*\))?:'; then
    echo "$major.$((minor + 1)).0"
else
    echo "$major.$minor.$((patch + 1))"
fi
