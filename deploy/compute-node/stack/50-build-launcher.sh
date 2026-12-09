#!/usr/bin/env bash
# Build the fb-compute launcher with exactly the backends this box supports, and install
# the binary to /usr/local/bin. Feature set comes from FB_FEATURES (comma list), e.g.
# "cuda,opencl"; empty means CPU-only.
. "$(dirname "$0")/../lib.sh"
need_linux; need_root

export RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo
export PATH="$CARGO_HOME/bin:$PATH"
need_cmd cargo

CN="$(CN_DIR)"
LAUNCHER="$CN/launcher"
FEATURES="${FB_FEATURES:-}"

step "Building fb-compute launcher (features: ${FEATURES:-none / cpu-only})"
FLAG=""
[ -n "$FEATURES" ] && FLAG="--features $FEATURES"

# Build as the invoking user's cargo cache if possible, but output is root-owned here.
( cd "$LAUNCHER" && cargo build --release $FLAG )

install -m 0755 "$LAUNCHER/target/release/fb-compute" /usr/local/bin/fb-compute
ok "installed /usr/local/bin/fb-compute"
/usr/local/bin/fb-compute info || warn "fb-compute info returned non-zero (check backends)"
