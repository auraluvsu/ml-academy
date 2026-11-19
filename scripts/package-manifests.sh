#!/bin/sh
# Fill in the package definitions in packaging/ for a published release:
# its version, the SHA-256 of each file (from the release's SHA256SUMS) and
# of the licence files at that tag.
#
#   scripts/package-manifests.sh 1.5.0 [SHA256SUMS] [OUT]
#
# SHA256SUMS defaults to downloading the release's own with gh; OUT defaults
# to dist/packaging/<version>. Then follow packaging/README.md to publish.
set -eu
cd "$(dirname "$0")/.."
version=${1:?usage: package-manifests.sh VERSION [SHA256SUMS] [OUT]}
version=${version#v}
sums=${2:-}
out=${3:-dist/packaging/$version}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [ -z "$sums" ]; then
    gh release download "v$version" --pattern SHA256SUMS --dir "$tmp"
    sums=$tmp/SHA256SUMS
fi
sha() {
    awk -v f="$1" '$2 == f || $2 == "*" f { print $1; found = 1 } END { if (!found) exit 1 }' "$sums" ||
        { echo "package-manifests.sh: $1 is not in $sums" >&2; exit 1; }
}
linux=$(sha "ml-academy-$version-linux-x86_64.tar.gz")
gui=$(sha "ml-academy-gui-$version-linux-x86_64.tar.gz")
exe=$(sha "ml-academy-$version-windows-x86_64.exe")
# the licence files as they are at the release's tag (PACKAGE_REF overrides
# it, for the Release workflow, which runs before the tag exists)
ref=${PACKAGE_REF:-v$version}
licence=$(git show "$ref:LICENSE" | sha256sum | cut -d' ' -f1)
ofl=$(git show "$ref:assets/fonts/OFL.txt" | sha256sum | cut -d' ' -f1)
exe_upper=$(printf '%s' "$exe" | tr 'a-f' 'A-F')
date=$(LC_ALL=C date -u '+%a %b %d %Y')

mkdir -p "$out"
render() {
    mkdir -p "$(dirname "$out/$2")"
    sed -e "s/@VERSION@/$version/g" -e "s/@SHA256_LINUX@/$linux/g" -e "s/@SHA256_GUI@/$gui/g" \
        -e "s/@SHA256_EXE@/$exe/g" -e "s/@SHA256_EXE_UPPER@/$exe_upper/g" \
        -e "s/@SHA256_LICENSE@/$licence/g" -e "s/@SHA256_OFL@/$ofl/g" -e "s/@DATE@/$date/g" \
        "packaging/$1" > "$out/$2"
}
render aur/PKGBUILD aur/PKGBUILD
render rpm/ml-academy.spec rpm/ml-academy.spec
render scoop/ml-academy.json scoop/ml-academy.json
for f in packaging/winget/*.yaml; do
    name=$(basename "$f")
    render "winget/$name" "winget/manifests/a/auraluvsu/MLAcademy/$version/$name"
done
render flatpak/io.github.auraluvsu.maths.yml flatpak/io.github.auraluvsu.maths.yml
if grep -rn '@[A-Z0-9_]*@' "$out"; then
    echo "package-manifests.sh: a placeholder was left unfilled" >&2
    exit 1
fi
echo "Wrote the package definitions for $version to $out"
