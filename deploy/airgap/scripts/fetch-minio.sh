#!/usr/bin/env bash
# Put the production MinIO binary where docker-compose.yml expects it.
# MinIO no longer publishes images, so the stand-in runs the same binary
# production uses (192.168.1.19), checked against its sha256.
#   scripts/fetch-minio.sh [path-to-minio-binary]
. "$(dirname "$0")/lib.sh"
SRC="${1:-${MINIO_SRC:-$HOME/sources/minio-rustfs-benchmark/bin/minio}}"
WANT="${MINIO_SHA256:-bc7063c77f5c97d42d8fad9062f514c5c97f3134198603cdf158bd7b9d64a153}"
mkdir -p "$AIRGAP_DIR/bin"
echo "$WANT  $SRC" | sha256sum -c --quiet || { echo "sha256 mismatch for $SRC" >&2; exit 1; }
install -m 755 "$SRC" "$AIRGAP_DIR/bin/minio"
log "minio binary in place ($AIRGAP_DIR/bin/minio)"
