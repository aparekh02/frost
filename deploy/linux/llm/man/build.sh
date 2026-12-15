#!/bin/sh
# Regenerate the man pages from their Markdown sources (needs pandoc; the generated pages
# are committed, so the Mac mini doesn't need it). Run after editing a *.md here.
set -eu
cd "$(dirname "$0")"
for src in *.[0-9].md; do
    page=${src%.md}
    # -smart: keep "--force" as typed. Then write every hyphen in text lines as \- (man(7)):
    # some groff setups render a bare "-" as U+2010, which breaks copying options.
    pandoc --standalone --from markdown-smart --to man "$src" | sed '/^[.'"'"']/!s/-/\\-/g' >"$page"
    echo "built $page"
done
