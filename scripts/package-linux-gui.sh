#!/bin/sh
# Build the window app for Linux and package it with a menu entry, an icon
# and a per-user installer.
#
# Output: dist/linux-gui/ml-academy-gui-linux-x86_64.tar.gz, which unpacks to
# ml-academy-gui/{ml-academy-gui, ml-academy.desktop, ml-academy.png, install.sh}.
# Set SKIP_BUILD=1 to package an existing target/release/ml-academy-gui.
set -eu
cd "$(dirname "$0")/.."
[ "${SKIP_BUILD:-0}" = 1 ] || cargo build --release --features gui --bin ml-academy-gui
stage=dist/linux-gui/ml-academy-gui
rm -rf dist/linux-gui
mkdir -p "$stage"
install -m 755 target/release/ml-academy-gui "$stage/ml-academy-gui"
install -m 644 assets/linux/ml-academy.desktop "$stage/ml-academy.desktop"
install -m 644 assets/icons/ml-academy-256.png "$stage/ml-academy.png"
install -m 755 assets/linux/install.sh "$stage/install.sh"
tar -C dist/linux-gui -czf dist/linux-gui/ml-academy-gui-linux-x86_64.tar.gz ml-academy-gui
ls -l dist/linux-gui/ml-academy-gui-linux-x86_64.tar.gz
