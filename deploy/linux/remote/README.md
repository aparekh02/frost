# Remote access: drive the Mac mini from a MacBook anywhere

This sets up a private Tailscale network (WireGuard). Only devices signed in to **your** Tailscale
account can see the Mac mini; nothing is opened to the internet or to the local network.
It works through NAT (campus Wi-Fi, home routers, hotspots) with no port forwarding.

| What | How | Where |
|---|---|---|
| Shell, compute, files | Tailscale SSH | `ssh user@frost-mini` |
| Shell (fallback) | OpenSSH, tailnet only | `ssh -p 2222 user@frost-mini` (Linux password) |
| Full desktop | KDE KRdp (RDP) | `frost-mini:3389`, tailnet only |
| GPU / capsule console | Frost Console via `tailscale serve` | `http://frost-mini:8080/?t=<token>` |

## Mac mini side (once)

    deploy/linux/remote/setup.sh

It asks for your password (pkexec), installs Tailscale from Fedora's repo, locks the firewall,
disables suspend, starts the console and RDP services, and prints a Tailscale sign-in URL.

What it changes, and how to undo each part:
- Package `tailscale` and `tailscaled.service`. Undo: `sudo tailscale down; sudo dnf remove tailscale`.
- sshd on port 2222 (`/etc/ssh/sshd_config.d/50-frost-tailnet.conf`, an SELinux port label, and
  firewall rules limiting it to tailscale0). Password login works only from tailnet addresses.
  Undo: delete that file and run `sudo systemctl disable --now sshd`.
- firewalld: a `tailnet` zone (tailscale0, 3389/tcp), plus a rule rejecting 3389 in the LAN zones.
- Suspend is masked. Undo: `sudo systemctl unmask sleep.target suspend.target hibernate.target hybrid-sleep.target suspend-then-hibernate.target`.
- User units: `app-org.kde.krdpserver.service` (with the drop-in `frost-tailnet.conf`) and `frost-console.service`.

## MacBook side

1. **Install Tailscale.** Use the Mac App Store ("Tailscale") or `brew install --cask tailscale`.
   Open it and sign in with the **same account** you used on the Mac mini.
   - Check: `ping frost-mini` (or `tailscale ping frost-mini`) replies.
2. **Shell and compute.**

       ssh user@frost-mini

   There are no keys to set up; Tailscale vouches for you. Tailscale may now and then open a
   browser page to re-confirm it's you. Things to try once you're in:

       frostd gpu-selftest                    # GPU health
       frostd ctl ps                          # capsules: GPU share, arena memory
       ~/Documents/frost/target/release/examples/saxpy

   If that fails (Tailscale warns that SELinux, which is enforcing here, can block Tailscale
   SSH), use the OpenSSH fallback: `ssh -p 2222 user@frost-mini` with your Linux password.
   To stop typing the password, run `ssh-copy-id -p 2222 user@frost-mini` once.

   VS Code: install "Remote - SSH" and connect to `user@frost-mini` to edit and build on the mini.
   Files: `scp`/`rsync` to `user@frost-mini:`, or use Taildrop from the Tailscale menu.
3. **Full desktop.** Install **Windows App** (Microsoft's free RDP client, formerly "Microsoft
   Remote Desktop") from the Mac App Store.
   - Add PC → PC name `frost-mini` → user account: `user` with your Linux password.
   - Connect. The first time it warns about a self-signed certificate; accept it. That warning
     is expected because KRdp made its own certificate. To be sure you're talking to the mini,
     compare the SHA-256 fingerprint with the one printed on the mini by
     `openssl x509 -in ~/.local/share/krdpserver/krdp.crt -noout -fingerprint -sha256`.
4. **Frost Console in your Mac's browser.** Get the token once, then open the link (no tunnel):

       ssh user@frost-mini cat .config/frost-console/token

   Open `http://frost-mini:8080/?t=<token>`. It's plain HTTP, but it travels inside the
   encrypted WireGuard tunnel, and only devices in your tailnet can reach it.

## Notes
- **Device-key expiry.** In the Tailscale admin console (Machines → frost-mini → ⋯), choose
  "Disable key expiry". Otherwise the mini drops off the network after 180 days.
- **After the mini reboots,** SSH comes back on its own. The desktop needs someone to log in to
  Plasma, because KRdp runs inside your desktop session. For unattended desktop access after
  power cuts, turn on auto-login in System Settings → Login Screen (SDDM). The trade-off: anyone
  with physical access gets your session.
- **Revoking access:** remove the device in the Tailscale admin console.
- **If the desktop won't connect:** check `systemctl --user status app-org.kde.krdpserver` on the
  mini (over SSH). It binds only to the mini's Tailscale IP and retries until Tailscale is up.
