#!/usr/bin/env bash
# Record a unit's SSH host key on this control machine, after a person has
# compared it with the key shown on the unit's own screen.
#
#   scripts/enroll-host.sh <ip>             enroll a new unit
#   scripts/enroll-host.sh --replace <ip>   re-enroll after a reimage
#
# ansible.cfg refuses unknown host keys, so a unit must be enrolled before any
# playbook touches it. The comparison is the point: whatever answers on <ip>
# over the network could be something else; the unit's console cannot.
set -euo pipefail

KNOWN_HOSTS="${HOME}/.ssh/known_hosts"

replace=0
if [ "${1:-}" = "--replace" ]; then replace=1; shift; fi
ip="${1:-}"
[ -n "$ip" ] || { echo "usage: scripts/enroll-host.sh [--replace] <ip>" >&2; exit 2; }

if ssh-keygen -F "$ip" -f "$KNOWN_HOSTS" >/dev/null 2>&1 && [ "$replace" -eq 0 ]; then
  echo "$ip is already enrolled. If the unit was reimaged: --replace $ip" >&2
  exit 1
fi

scanned="$(mktemp)"
trap 'rm -f "$scanned"' EXIT
ssh-keyscan -t ed25519 "$ip" 2>/dev/null > "$scanned"
[ -s "$scanned" ] || { echo "no ed25519 host key from $ip: is it up, is sshd running?" >&2; exit 1; }

echo "Key offered by $ip:"
ssh-keygen -lf "$scanned" | sed 's/^/    /'
echo
echo "On the unit's own console (screen and keyboard), run:"
echo "    ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub"
echo
read -r -p "Do the two SHA256 fingerprints match exactly? [y/N] " answer
case "$answer" in
  y|Y) ;;
  *) echo "Not enrolled. A mismatch means something other than that unit answered on $ip." >&2; exit 1 ;;
esac

mkdir -p "$(dirname "$KNOWN_HOSTS")"
[ "$replace" -eq 1 ] && ssh-keygen -R "$ip" -f "$KNOWN_HOSTS" >/dev/null 2>&1
cat "$scanned" >> "$KNOWN_HOSTS"
echo "Enrolled $ip."
