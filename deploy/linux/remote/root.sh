#!/bin/sh
# Root half of the remote-access setup (run by setup.sh through pkexec).
#   - Tailscale (WireGuard VPN with NAT traversal) from Fedora's own repo
#   - firewall: RDP reachable ONLY on the tailnet interface
#   - never suspend, so the box stays reachable
set -eu
user="${1:?usage: root.sh <desktop-user>}"

dnf install -y tailscale
systemctl enable --now tailscaled
# let the desktop user run `tailscale up/status/set` without root
tailscale set --operator="$user"

# Fedora Workstation's default zone opens TCP/UDP 1025-65535 to the LAN, which would expose
# RDP (3389) to everyone on the local network. Allow it only on tailscale0 and reject it in
# the zones that face real networks.
firewall-cmd --permanent --get-zones | tr ' ' '\n' | grep -qx tailnet || firewall-cmd --permanent --new-zone=tailnet
firewall-cmd --permanent --zone=tailnet --change-interface=tailscale0
firewall-cmd --permanent --zone=tailnet --add-port=3389/tcp
for z in FedoraWorkstation public home work trusted; do
    firewall-cmd --permanent --zone="$z" --query-rich-rule='rule family="ipv4" port port="3389" protocol="tcp" reject' >/dev/null 2>&1 ||
        firewall-cmd --permanent --zone="$z" --add-rich-rule='rule family="ipv4" port port="3389" protocol="tcp" reject'
    firewall-cmd --permanent --zone="$z" --query-rich-rule='rule family="ipv6" port port="3389" protocol="tcp" reject' >/dev/null 2>&1 ||
        firewall-cmd --permanent --zone="$z" --add-rich-rule='rule family="ipv6" port port="3389" protocol="tcp" reject'
done
firewall-cmd --reload

# A remote box must not fall asleep. Undo: systemctl unmask <same targets>
systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target suspend-then-hibernate.target

sh "$(dirname "$0")/sshd-fallback.sh"
echo "root setup done"
