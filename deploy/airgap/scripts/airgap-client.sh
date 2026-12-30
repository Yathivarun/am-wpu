#!/usr/bin/env bash
# Run ON a WPU unit (Raspberry Pi OS bookworm) to make it install everything
# from the site package host, with no internet:
#   curl -fsS http://<host>:8081/repository/raw-hosted/bootstrap/airgap-client.sh \
#     | sudo bash -s -- http://<host>:8081/repository
# Does, idempotently:
#   1. clock: set from the package host's HTTP Date if more than 2 min off
#      (no RTC; apt refuses a signed repo dated "in the future"), then
#      systemd-timesyncd pointed at the host's NTP (udp/123);
#   2. apt: the host's signing key + source; stock online sources renamed *.wpu-disabled;
#   3. pip: /etc/pip.conf -> the host's index (replaces piwheels/PyPI);
#   4. apt-get update.
set -euo pipefail
URL="${1:?package host URL, e.g. http://192.168.1.11:8081/repository}"
URL="${URL%/}"
HOST="$(echo "$URL" | sed -E 's#^https?://([^:/]+).*#\1#')"
NTP="${2:-$HOST}"
SUITE="${AIRGAP_SUITE:-bookworm}"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }
say() { printf '== %s\n' "$*"; }

say "clock"
hdate="$(curl -fsSI "$URL/raw-hosted/keys/wpu-apt.asc" | tr -d '\r' | sed -n 's/^[Dd]ate: //p')"
host_s="$(date -u -d "$hdate" +%s)"; unit_s="$(date -u +%s)"; off=$(( unit_s - host_s ))
if [ "${off#-}" -gt 120 ]; then date -u -s "@$host_s" >/dev/null; say "   was ${off}s off, set to $(date -u '+%F %T') UTC"; else say "   ok (${off}s)"; fi
cat > /etc/systemd/timesyncd.conf <<CONF
# Written by airgap-client.sh. Site NTP only: the unit has no internet.
[Time]
NTP=$NTP
FallbackNTP=
CONF
timedatectl set-ntp true
systemctl restart systemd-timesyncd
for _ in $(seq 1 12); do [ "$(timedatectl show -p NTPSynchronized --value)" = yes ] && break; sleep 5; done
say "   NTP $NTP synchronised: $(timedatectl show -p NTPSynchronized --value)"

say "apt"
install -d -m 755 /etc/apt/keyrings
curl -fsS "$URL/raw-hosted/keys/wpu-apt.asc" -o /etc/apt/keyrings/wpu-airgap.asc
echo "deb [signed-by=/etc/apt/keyrings/wpu-airgap.asc] $URL/apt-hosted/ $SUITE main" > /etc/apt/sources.list.d/wpu-airgap.list
for f in /etc/apt/sources.list /etc/apt/sources.list.d/raspi.list /etc/apt/sources.list.d/debian.sources; do
  [ -s "$f" ] && { mv "$f" "$f.wpu-disabled"; say "   disabled $f"; } || true
done

say "pip"
cat > /etc/pip.conf <<CONF
# Written by airgap-client.sh: Python packages only from the site package host.
[global]
index-url = $URL/pypi-hosted/simple/
trusted-host = $HOST
timeout = 120
retries = 5
disable-pip-version-check = true
CONF

say "apt-get update"
apt-get update -q 2>&1 | tail -2
say "done: apt, pip and time now come from $HOST"
