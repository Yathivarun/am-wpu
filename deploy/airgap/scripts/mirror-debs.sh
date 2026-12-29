#!/usr/bin/env bash
# Internet side. Download the Pi's apt packages and every dependency, for
# Debian/Raspberry Pi OS ${PI_SUITE} ${PI_ARCH}, into a transfer folder.
# Runs apt inside a throwaway Debian container, told that the native
# architecture is ${PI_ARCH} and that nothing is installed (empty dpkg status),
# so it downloads the complete dependency closure. Download only: nothing runs,
# so no emulation is needed.
#   scripts/mirror-debs.sh <transfer-dir> [--with-build]
. "$(dirname "$0")/lib.sh"
OUT="$(mkdir -p "${1:?transfer dir}/debs" && cd "$1" && pwd)"
LISTS=("$AIRGAP_DIR/packages/pi-apt.txt")
[ "${2:-}" = "--with-build" ] && LISTS+=("$AIRGAP_DIR/packages/pi-apt-build.txt")
PKGS="$(cat "${LISTS[@]}" | sed 's/#.*//' | tr -s ' \n' '\n' | sed '/^$/d' | sort -u | tr '\n' ' ')"
log "resolving for ${PI_SUITE}/${PI_ARCH}: $PKGS"
docker run --rm -e PKGS="$PKGS" -e SUITE="$PI_SUITE" -e ARCH="$PI_ARCH" -e HOST_UID="$(id -u)" \
  -v "$OUT/debs:/out" debian:bookworm-slim bash -euo pipefail -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq && apt-get install -y -qq ca-certificates curl gpg >/dev/null 2>&1
    curl -fsSL http://archive.raspberrypi.com/debian/raspberrypi.gpg.key | gpg --dearmor > /usr/share/keyrings/raspberrypi.gpg
    rm -f /etc/apt/sources.list.d/debian.sources
    D=/usr/share/keyrings/debian-archive-keyring.gpg
    cat > /etc/apt/sources.list.d/pi.list <<SRC
deb [signed-by=$D] http://deb.debian.org/debian $SUITE main contrib non-free non-free-firmware
deb [signed-by=$D] http://deb.debian.org/debian $SUITE-updates main contrib non-free non-free-firmware
deb [signed-by=$D] http://deb.debian.org/debian-security $SUITE-security main contrib non-free non-free-firmware
deb [signed-by=/usr/share/keyrings/raspberrypi.gpg] http://archive.raspberrypi.com/debian $SUITE main
SRC
    : > /tmp/status
    A=(-o APT::Architecture=$ARCH -o APT::Architectures::=$ARCH -o Dir::State::status=/tmp/status
       -o Dir::State::Lists=/tmp/lists -o Dir::Cache=/tmp/cache)
    mkdir -p /tmp/lists/partial /tmp/cache/archives/partial
    apt-get "${A[@]}" update -qq
    apt-get "${A[@]}" install -y -qq --download-only --no-install-recommends \
      -o Dir::Cache::archives=/out $PKGS
    rm -rf /out/partial /out/lock
    chown -R "$HOST_UID" /out'
n=$(ls "$OUT/debs"/*.deb | wc -l)
( cd "$OUT/debs" && sha256sum *.deb > SHA256SUMS )
log "$n packages, $(du -sh "$OUT/debs" | cut -f1) in $OUT/debs"
