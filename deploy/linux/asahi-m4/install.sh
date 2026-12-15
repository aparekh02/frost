#!/usr/bin/env bash
# Install the patched asahi_m4 (fault handling + MMU fault dump) alongside the stock one.
# The stock module is not touched; modules in updates/ take precedence after depmod.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
kr="$(uname -r)"
[ "$(modinfo -F vermagic "$here/asahi_m4.ko" | cut -d' ' -f1)" = "$kr" ] || { echo "vermagic mismatch"; exit 1; }
sudo install -D -m 0644 "$here/asahi_m4.ko" "/lib/modules/$kr/updates/asahi_m4.ko"
sudo depmod -a "$kr"
# The initramfs carries asahi_m4, so rebuild it or the stock driver still loads at boot.
sudo cp -n "/boot/initramfs-$kr.img" "/boot/initramfs-$kr.img.stock-asahi"
sudo dracut -f --kver "$kr"
lsinitrd "/boot/initramfs-$kr.img" | grep asahi_m4
echo "Installed: $(modinfo -n asahi_m4). Takes effect at the next boot."
echo "Undo: sudo rm /lib/modules/$kr/updates/asahi_m4.ko && sudo depmod -a && sudo cp /boot/initramfs-$kr.img.stock-asahi /boot/initramfs-$kr.img"
