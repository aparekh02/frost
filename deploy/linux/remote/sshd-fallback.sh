#!/bin/sh
# OpenSSH fallback for Tailscale SSH (which SELinux can interfere with): sshd on port 2222,
# reachable only through the tailnet; password login allowed only from tailnet addresses.
# Run as root (root.sh calls it). Undo: rm /etc/ssh/sshd_config.d/50-frost-tailnet.conf,
# systemctl disable --now sshd, and drop the 2222 firewall rules.
set -eu
cat > /etc/ssh/sshd_config.d/50-frost-tailnet.conf <<'EOF'
# frost remote access: OpenSSH fallback on 2222. The firewall only admits it on tailscale0.
Port 2222
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
Match Address 100.64.0.0/10,fd7a:115c:a1e0::/48
    PasswordAuthentication yes
EOF
semanage port -l | grep -qE '^ssh_port_t.*\b2222\b' || semanage port -a -t ssh_port_t -p tcp 2222
firewall-cmd --permanent --zone=tailnet --add-port=2222/tcp
for z in FedoraWorkstation public home work trusted; do
    for fam in ipv4 ipv6; do
        r="rule family=\"$fam\" port port=\"2222\" protocol=\"tcp\" reject"
        firewall-cmd --permanent --zone="$z" --query-rich-rule="$r" >/dev/null 2>&1 ||
            firewall-cmd --permanent --zone="$z" --add-rich-rule="$r"
    done
done
firewall-cmd --reload
sshd -t
systemctl enable sshd
systemctl restart sshd
echo "sshd fallback on :2222 (tailnet only)"
