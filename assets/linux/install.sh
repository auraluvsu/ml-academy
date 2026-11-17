#!/bin/sh
# Install ML Academy's window app for the current user (no root needed):
# the program in ~/.local/bin, a menu entry and its icon.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
bin="${XDG_BIN_HOME:-$HOME/.local/bin}"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
install -Dm755 "$here/ml-academy-gui" "$bin/ml-academy-gui"
install -Dm644 "$here/ml-academy.desktop" "$data/applications/ml-academy.desktop"
install -Dm644 "$here/ml-academy.png" "$data/icons/hicolor/256x256/apps/ml-academy.png"
command -v update-desktop-database >/dev/null && update-desktop-database "$data/applications" || true
echo "Installed. Start ML Academy from your applications menu, or run: $bin/ml-academy-gui"
case ":$PATH:" in *":$bin:"*) ;; *) echo "(note: $bin is not on your PATH)" ;; esac
