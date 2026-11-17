#!/bin/sh
# Build the window app for Apple silicon and Intel Macs, join the two into a
# universal binary and wrap it in an app bundle. Runs on macOS only (needs
# lipo, sips, iconutil and codesign from the Xcode command-line tools):
#
#   rustup target add aarch64-apple-darwin x86_64-apple-darwin
#   ./scripts/package-macos.sh
#
# Output: "dist/macos/ML Academy.app" and dist/macos/ml-academy-macos-universal.zip.
# The bundle is signed ad hoc, not notarised, so Gatekeeper asks before the
# first launch (right-click the app and choose Open).
set -eu
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
for target in aarch64-apple-darwin x86_64-apple-darwin; do
    cargo build --release --features gui --bin ml-academy-gui --target "$target"
done

app="dist/macos/ML Academy.app"
rm -rf dist/macos
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
lipo -create -output "$app/Contents/MacOS/ml-academy" \
    target/aarch64-apple-darwin/release/ml-academy-gui \
    target/x86_64-apple-darwin/release/ml-academy-gui
sed "s/@VERSION@/$version/g" assets/macos/Info.plist > "$app/Contents/Info.plist"

# the icon: every size the .icns format wants, scaled from the 512 px PNG
iconset=dist/macos/ml-academy.iconset
mkdir -p "$iconset"
for size in 16 32 128 256 512; do
    sips -z "$size" "$size" assets/icons/ml-academy-512.png --out "$iconset/icon_${size}x${size}.png" >/dev/null
    double=$((size * 2))
    [ "$double" -le 512 ] && sips -z "$double" "$double" assets/icons/ml-academy-512.png --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/ml-academy.icns"
rm -rf "$iconset"

codesign --force --deep --sign - "$app"
lipo -info "$app/Contents/MacOS/ml-academy"
(cd dist/macos && ditto -c -k --keepParent "ML Academy.app" ml-academy-macos-universal.zip)
ls -l dist/macos/ml-academy-macos-universal.zip
