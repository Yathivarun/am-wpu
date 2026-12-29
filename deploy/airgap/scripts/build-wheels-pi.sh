#!/usr/bin/env bash
# Run ON one Pi (Raspberry Pi OS bookworm arm64) to turn the four source-only
# packages into aarch64 wheels, using only the package host. Not needed on
# every unit: build once per version change, then import the wheels.
#   AIRGAP_URL=http://192.168.1.11:8081/repository bash build-wheels-pi.sh [out-dir]
# Then on the package host:  scripts/import.sh <dir containing wheels/>
set -euo pipefail
URL="${AIRGAP_URL:?e.g. http://192.168.1.11:8081/repository}"
HOST="$(echo "$URL" | sed -E 's#^https?://([^:/]+).*#\1#')"
OUT="${1:-$HOME/wpu-built-wheels}"; mkdir -p "$OUT/wheels"
BUILD_PKGS="build-essential pkg-config libcairo2-dev libgirepository1.0-dev libcap-dev python3-dev"
SRC=(pidng==4.0.9 pycairo==1.29.0 pygobject==3.42.2 python-prctl==1.8.1)
# Build packages from the host's apt repo (apt sources set up by Ansible's airgap_client role).
sudo apt-get install -y --no-install-recommends $BUILD_PKGS
V="$(mktemp -d)"; python3 -m venv "$V"
PIP=("$V/bin/pip" --disable-pip-version-check --index-url "$URL/pypi-hosted/simple/" --trusted-host "$HOST")
"${PIP[@]}" install -q "setuptools<81" wheel meson-python meson ninja
"${PIP[@]}" wheel --no-deps -w "$OUT/wheels" "${SRC[@]}"
( cd "$OUT" && sha256sum wheels/* > SHA256SUMS.wheels )
rm -rf "$V"
echo "== built: $(ls "$OUT/wheels" | tr '\n' ' ') -> copy $OUT to the package host and run scripts/import.sh"
