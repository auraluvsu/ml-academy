# Packages

Definitions for publishing ML Academy through package managers. The files
here are templates with `@VERSION@` and checksum placeholders; every release
attaches them filled in (`ml-academy-<version>-packaging.tar.gz`), and
`scripts/package-manifests.sh <version>` renders them locally into
`dist/packaging/<version>/`.

| Directory | For | What it installs |
| --- | --- | --- |
| `aur/` | Arch Linux, AUR package `ml-academy-bin` | both Linux binaries, desktop entry, icon |
| `rpm/` | Fedora and friends, through COPR | the same, as an RPM |
| `flatpak/` | Flathub, app id `io.github.auraluvsu.maths` | the window app, built from source |
| `scoop/` | Windows, Scoop | `ml-academy.exe` with a Start-menu shortcut |
| `winget/` | Windows, winget | `ml-academy.exe` as a portable command |

The AppStream metadata used by Flathub and software centres is
`assets/linux/io.github.auraluvsu.maths.metainfo.xml`
(`appstreamcli validate` it after editing).

## Before anything can be published

Every one of these downloads the release files anonymously, so **the GitHub
repository (or at least its releases) must be public**. While it is private,
the download URLs return 404 to everyone else.

## Publishing

All of these need an account of your own; none can be done from CI without
your credentials.

- **AUR**: create the `ml-academy-bin` package (an SSH key on
  aur.archlinux.org), copy in the rendered `PKGBUILD`, run `makepkg
  --printsrcinfo > .SRCINFO` on an Arch machine, then commit and push both.
  For each new version, replace the PKGBUILD and regenerate `.SRCINFO`.
- **COPR**: create a project at copr.fedorainfracloud.org, then
  `copr-cli build <project> ml-academy.spec`, or add the spec as a package
  with `spectool` fetching the sources. The rendered spec builds with
  `rpmbuild -bb` once its four sources are in `SOURCES/`.
- **Flathub**: generate the Rust dependencies first,
  `flatpak-cargo-generator.py Cargo.lock -o cargo-sources.json` (from
  flatpak-builder-tools), build locally with `flatpak-builder --user
  --install build io.github.auraluvsu.maths.yml`, then open a submission pull
  request against `flathub/flathub` with both files. Flathub also wants
  screenshots in the metainfo, and checks that the app id matches a GitHub
  repository you control.
- **Scoop**: submit `ml-academy.json` to a bucket (your own
  `scoop-bucket` repository, or the Extras bucket). `checkver` and
  `autoupdate` let Scoop follow new releases by itself.
- **winget**: submit the three files under
  `manifests/a/auraluvsu/MLAcademy/<version>/` as a pull request to
  `microsoft/winget-pkgs` (or use `wingetcreate submit`). Unsigned
  executables are accepted but may be held for a closer review (see #9).

## What was checked

For version 1.5.0: the rendered spec builds an RPM with `rpmbuild` and
installs both binaries, the desktop entry, the icon and both licence
files; the Scoop JSON and the winget and Flatpak YAML parse; the metainfo
and desktop entry pass `appstreamcli validate` and `desktop-file-validate`;
the licence checksums match the files GitHub serves at the tag. The
PKGBUILD (needs Arch's `makepkg`) and the Flatpak build (needs
`flatpak-builder` and the generated cargo sources) have not been run.
