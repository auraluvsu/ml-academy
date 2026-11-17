#!/bin/sh
# Write Markdown release notes for a tag from its conventional commits.
#
#   scripts/release-notes.sh v1.1.0 > notes.md
#   scripts/release-notes.sh v1.1.0 HEAD   # before the tag exists
#
# Commits since the previous tag (or since the start, for the first release)
# are grouped by type: feat, fix, perf, docs, then everything else. A "!"
# after the type or scope marks a breaking change.
set -eu
cd "$(dirname "$0")/.."

tag=${1:?usage: release-notes.sh <tag> [commit]}
# the commit being released: the tag itself if it exists, else the given commit
target=${2:-$tag}
if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
    target=$tag
fi
if [ "$target" = "$tag" ]; then
    previous=$(git describe --tags --abbrev=0 --match 'v[0-9]*' "$tag^" 2>/dev/null) || previous=""
else
    previous=$(git describe --tags --abbrev=0 --match 'v[0-9]*' "$target" 2>/dev/null) || previous=""
fi
if [ -n "$previous" ]; then
    range="$previous..$target"
else
    range="$target"
fi

git log --no-merges --reverse --format='%h %s' "$range" | awk -v repo="${GITHUB_REPOSITORY:-}" '
    function add(group, line) { body[group] = body[group] line "\n" }
    {
        hash = $1
        subject = substr($0, length(hash) + 2)
        # type(scope)!: description
        if (match(subject, /^[a-z]+(\([^)]*\))?!?: /)) {
            head = substr(subject, 1, RLENGTH - 2)
            text = substr(subject, RLENGTH + 1)
            breaking = (head ~ /!$/)
            sub(/!$/, "", head)
            type = head; scope = ""
            if (match(head, /\(.*\)/)) {
                scope = substr(head, RSTART + 1, RLENGTH - 2)
                type = substr(head, 1, RSTART - 1)
            }
        } else {
            type = "other"; scope = ""; text = subject; breaking = 0
        }
        line = "- " (scope != "" ? "**" scope ":** " : "") text " (" hash ")"
        if (breaking) add("breaking", line)
        if (type == "feat") add("feat", line)
        else if (type == "fix") add("fix", line)
        else if (type == "perf") add("perf", line)
        else if (type == "docs") add("docs", line)
        else add("other", line)
    }
    END {
        n = split("breaking feat fix perf docs other", order, " ")
        title["breaking"] = "Breaking changes"; title["feat"] = "Features"
        title["fix"] = "Fixes"; title["perf"] = "Performance"
        title["docs"] = "Documentation"; title["other"] = "Maintenance"
        for (i = 1; i <= n; i++)
            if (order[i] in body) printf "### %s\n\n%s\n", title[order[i]], body[order[i]]
    }'

cat <<EOF
### Downloads

| File | For |
| --- | --- |
| \`ml-academy-${tag#v}-windows-x86_64.exe\` | Windows 10/11 desktop application — download and run, no installer |
| \`ml-academy-${tag#v}-linux-x86_64.tar.gz\` | Linux terminal application — extract and run \`./ml-academy\` |
| \`ml-academy-gui-${tag#v}-linux-x86_64.tar.gz\` | Linux window application — extract and run \`./install.sh\` to add it to your applications menu |
| \`ml-academy-${tag#v}-macos-universal.zip\` | macOS 11+ app for Apple silicon and Intel — unzip and move *ML Academy* to Applications |
| \`SHA256SUMS\` | Checksums: \`sha256sum -c SHA256SUMS --ignore-missing\` |

The Windows executable is not code-signed yet, so SmartScreen may warn on first
launch: choose **More info → Run anyway**. The macOS app is not notarised, so
the first time, right-click it and choose **Open**.
EOF

if [ -n "$previous" ] && [ -n "${GITHUB_REPOSITORY:-}" ]; then
    printf '\n**Full changelog:** https://github.com/%s/compare/%s...%s\n' "$GITHUB_REPOSITORY" "$previous" "$tag"
fi
