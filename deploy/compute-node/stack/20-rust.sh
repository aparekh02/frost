#!/usr/bin/env bash
# Install the Rust toolchain system-wide (rustup into /opt/rust, on PATH for all users).
. "$(dirname "$0")/../lib.sh"
need_linux; need_root

step "Rust toolchain"
export RUSTUP_HOME=/opt/rust/rustup
export CARGO_HOME=/opt/rust/cargo

if [ -x "$CARGO_HOME/bin/rustc" ]; then
  info "rust already present: $("$CARGO_HOME/bin/rustc" --version)"
else
  install -d -m 0755 /opt/rust
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable
  ok "installed $("$CARGO_HOME/bin/rustc" --version)"
fi

# Make cargo/rustc available to every login shell and to the service.
cat > /etc/profile.d/rust.sh <<'EOF'
export RUSTUP_HOME=/opt/rust/rustup
export CARGO_HOME=/opt/rust/cargo
export PATH="$CARGO_HOME/bin:$PATH"
EOF
chmod 0644 /etc/profile.d/rust.sh
ok "rust on PATH via /etc/profile.d/rust.sh"
