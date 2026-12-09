#!/usr/bin/env bash
# Write an Ubuntu Server ISO to a USB stick and attach this directory's autoinstall config
# (user-data + meta-data) as a second FAT32 partition labelled CIDATA, which the Ubuntu
# installer auto-detects for a fully unattended, disk-wiping install.
#
# Run this on a WORKING machine (not the one you are about to wipe), Linux, as root:
#   sudo make-bootable-usb.sh /path/to/ubuntu-24.04-live-server-amd64.iso /dev/sdX
#
# macOS alternative (no CIDATA automation): write the ISO with
#   sudo dd if=ubuntu.iso of=/dev/rdiskN bs=4m   (then use a 2nd FAT32 USB labelled CIDATA).

. "$(dirname "$0")/../lib.sh"
need_linux; need_root
need_cmd dd; need_cmd parted; need_cmd mkfs.vfat; need_cmd lsblk; need_cmd partprobe

ISO="${1:-}"; DEV="${2:-}"
[ -f "$ISO" ] || die "usage: $0 <ubuntu-server.iso> </dev/sdX>   (ISO not found)"
[ -b "$DEV" ] || die "usage: $0 <ubuntu-server.iso> </dev/sdX>   ($DEV is not a block device)"

case "$DEV" in /dev/sda|/dev/nvme0n1|/dev/vda) die "refusing: $DEV looks like a system disk";; esac

step "Target device"
lsblk -o NAME,SIZE,MODEL,TRAN,MOUNTPOINT "$DEV" || true
confirm_phrase "WIPE $DEV" "ERASE all data on $DEV and write the Ubuntu installer to it"

step "Unmounting any mounted partitions on $DEV"
for p in "${DEV}"?* ; do umount "$p" 2>/dev/null || true; done

step "Writing ISO (this takes a few minutes)"
dd if="$ISO" of="$DEV" bs=4M conv=fsync status=progress
sync; partprobe "$DEV" || true

step "Appending a CIDATA partition for autoinstall"
# The hybrid ISO leaves the rest of the stick unused; add a partition in the free space.
# Start at 100% of the ISO end is awkward to compute portably; instead create a new
# partition spanning a trailing slice. 'parted ... mkpart' with a late start is reliable
# when the stick is comfortably larger than the ISO.
ISO_MB=$(( ( $(stat -c%s "$ISO") / 1024 / 1024 ) + 8 ))
parted -s "$DEV" mkpart CIDATA fat32 "${ISO_MB}MiB" 100% || \
  die "could not add CIDATA partition (is the USB larger than the ISO? ${ISO_MB}MiB needed)"
partprobe "$DEV"; sleep 2

# Find the new last partition node (handles sdX3 and nvme..p3 naming).
NEWP="$(lsblk -lnp -o NAME "$DEV" | tail -1)"
[ -b "$NEWP" ] || die "new partition node not found after partprobe"
mkfs.vfat -n CIDATA "$NEWP" >/dev/null

MNT="$(mktemp -d)"
mount "$NEWP" "$MNT"
cp "$(dirname "$0")/user-data" "$MNT/user-data"
cp "$(dirname "$0")/meta-data" "$MNT/meta-data"
sync; umount "$MNT"; rmdir "$MNT"

ok "Bootable installer + autoinstall ready on $DEV."
warn "Reminder: edit user-data first (username, password hash, SSH key) — it WIPES the target disk."
info "Boot the Mac mini from this USB (hold Option on Intel Macs / use the boot picker) to install."
