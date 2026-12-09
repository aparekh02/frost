#!/usr/bin/env bash
# Base build toolchain the launcher needs regardless of backend.
. "$(dirname "$0")/../lib.sh"
need_linux; need_root
step "Base toolchain"
apt_install build-essential pkg-config cmake curl git ca-certificates libssl-dev
ok "base toolchain ready"
