#!/usr/bin/env bash
# In-place conversion: turn the existing Kubuntu/KDE install into a lean, headless
# compute node WITHOUT repartitioning or reinstalling the OS. No disk is wiped; this
# only removes the desktop stack and disables the graphical target. User data is left
# untouched. This is the recommended path (reversible-ish: you can reinstall a desktop).
#
# Run on the Mac mini:  sudo deploy/compute-node/in-place/strip-to-headless.sh

. "$(dirname "$0")/../lib.sh"
need_linux
need_root

DISTRO=unknown; [ -r /etc/os-release ] && { . /etc/os-release; DISTRO="${ID:-unknown}"; }
case "$DISTRO" in
  ubuntu|kubuntu|debian|pop|neon) : ;;
  *) warn "This script targets Debian/Ubuntu-family (apt). Detected: $DISTRO. Proceeding, but review it first." ;;
esac

step "Convert to a headless compute node (in place)"
warn "This removes the KDE/desktop packages and switches the machine to boot without a GUI."
warn "It does NOT touch your files or partitions."
confirm_phrase "STRIP DESKTOP" "remove the desktop environment and disable the graphical login"

# 1) Default to multi-user (no GUI) on next boot; stop the display manager now.
step "Disabling the graphical target"
systemctl set-default multi-user.target || warn "could not set default target"
for dm in sddm gdm3 gdm lightdm; do
  systemctl disable "$dm" 2>/dev/null || true
done
ok "System will boot to a console. (Undo later: systemctl set-default graphical.target)"

# 2) Remove the heavy desktop metapackages. Kept deliberately conservative — we remove
#    the desktop bundles and let autoremove clean the orphans, rather than blasting X.
step "Removing desktop packages"
DESKTOP_PKGS="kubuntu-desktop kde-plasma-desktop plasma-desktop plasma-workspace \
ubuntu-desktop ubuntu-desktop-minimal gnome-shell kwin-x11 kwin-wayland \
sddm libreoffice-core firefox thunderbird"
PRESENT=""
for p in $DESKTOP_PKGS; do dpkg -s "$p" >/dev/null 2>&1 && PRESENT="$PRESENT $p"; done
if [ -n "${PRESENT# }" ]; then
  info "removing:$PRESENT"
  DEBIAN_FRONTEND=noninteractive apt-get purge -y $PRESENT || warn "some packages were already gone"
  DEBIAN_FRONTEND=noninteractive apt-get autoremove --purge -y || true
  ok "desktop packages removed"
else
  info "no known desktop metapackages present; nothing to purge"
fi

# 3) Base tooling + SSH so the box is reachable headless.
step "Installing base server tooling"
apt_install openssh-server build-essential pkg-config curl git ca-certificates \
            htop tmux ufw jq
systemctl enable --now ssh || warn "could not enable ssh"

# 4) A minimal firewall: allow SSH only (operator can open more later).
step "Firewall (allow SSH)"
ufw allow OpenSSH >/dev/null 2>&1 || ufw allow 22/tcp >/dev/null 2>&1 || true
yes | ufw enable >/dev/null 2>&1 || true
ok "ufw enabled, SSH allowed"

echo
ok "Headless conversion complete."
info "Next: run the compute stack ->  sudo deploy/compute-node/provision.sh"
info "You can reboot now; the machine will come up on a text console with SSH available."
