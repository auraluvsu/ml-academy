# Repackages the released Linux binaries (for COPR). Rendered for a version
# by scripts/package-manifests.sh.
Name:           ml-academy
Version:        @VERSION@
Release:        1%{?dist}
Summary:        A self-paced course from GCSE maths to neural networks built from scratch
# the program is GPL; the embedded Adwaita Mono font is under the SIL OFL
License:        GPL-3.0-or-later AND OFL-1.1
URL:            https://github.com/auraluvsu/maths
Source0:        %{url}/releases/download/v%{version}/ml-academy-%{version}-linux-x86_64.tar.gz
Source1:        %{url}/releases/download/v%{version}/ml-academy-gui-%{version}-linux-x86_64.tar.gz
Source2:        %{url}/raw/v%{version}/LICENSE
Source3:        %{url}/raw/v%{version}/assets/fonts/OFL.txt
ExclusiveArch:  x86_64
# the binaries are already stripped and carry no debug information
%global debug_package %{nil}
# the window app loads these at run time
Requires:       libxkbcommon
Requires:       libxkbcommon-x11
Requires:       libwayland-client
Requires:       libX11
Requires:       libX11-xcb
Requires:       libXcursor
Requires:       libXi

%description
ML Academy is a self-paced course from foundation GCSE maths to building and
training neural networks from scratch: lessons with worked examples, practice
problems with instant feedback, interactive labs, exams and spaced
repetition. It runs offline. ml-academy is the terminal app and
ml-academy-gui the same course in its own window.

%prep
%setup -q -c -n %{name}-%{version}
tar xzf %{SOURCE1}
cp %{SOURCE2} LICENSE
cp %{SOURCE3} OFL.txt

%install
install -Dm755 ml-academy-%{version}-linux-x86_64/ml-academy %{buildroot}%{_bindir}/ml-academy
install -Dm755 ml-academy-gui/ml-academy-gui %{buildroot}%{_bindir}/ml-academy-gui
install -Dm644 ml-academy-gui/ml-academy.desktop %{buildroot}%{_datadir}/applications/io.github.auraluvsu.maths.desktop
install -Dm644 ml-academy-gui/ml-academy.png %{buildroot}%{_datadir}/icons/hicolor/256x256/apps/ml-academy.png

%files
%license LICENSE OFL.txt
%doc ml-academy-%{version}-linux-x86_64/README.md
%{_bindir}/ml-academy
%{_bindir}/ml-academy-gui
%{_datadir}/applications/io.github.auraluvsu.maths.desktop
%{_datadir}/icons/hicolor/256x256/apps/ml-academy.png

%changelog
* @DATE@ auraluvsu - @VERSION@-1
- Release @VERSION@
