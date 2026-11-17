#!/bin/sh
# Cross-compile the Windows application from Linux.
#
# Needs: rustup, zig (https://ziglang.org) and cargo-zigbuild:
#   rustup target add x86_64-pc-windows-gnu
#   cargo install cargo-zigbuild
#
# Output: dist/windows/ml-academy.exe (a single self-contained file).
set -eu
cd "$(dirname "$0")/.."
cargo zigbuild --release --features gui --bin ml-academy-gui --target x86_64-pc-windows-gnu
mkdir -p dist/windows
cp target/x86_64-pc-windows-gnu/release/ml-academy-gui.exe dist/windows/ml-academy.exe
ls -l dist/windows/ml-academy.exe
