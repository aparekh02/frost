#!/usr/bin/env bash
# Install the job-runner as a systemd service with a dedicated unprivileged user and a
# watched jobs directory.
. "$(dirname "$0")/../lib.sh"
need_linux; need_root

CN="$(CN_DIR)"
step "Job-runner service"

# Dedicated service account (no login, no home spill).
if ! id fbcompute >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin fbcompute
  ok "created service user 'fbcompute'"
fi

install -d -o fbcompute -g fbcompute -m 0775 /var/lib/fb-compute/jobs /var/lib/fb-compute/results
# Let members of the 'render'/'video' groups' devices be used by the GPU backends.
for grp in render video; do getent group "$grp" >/dev/null 2>&1 && usermod -aG "$grp" fbcompute || true; done

install -m 0644 "$CN/stack/fb-compute.service" /etc/systemd/system/fb-compute.service
systemctl daemon-reload
systemctl enable --now fb-compute.service || warn "service failed to start; check: journalctl -u fb-compute"
ok "fb-compute.service enabled"
info "Submit a job by copying a *.toml into /var/lib/fb-compute/jobs (see README 'Managing jobs')."
info "Watch:  journalctl -u fb-compute -f"
