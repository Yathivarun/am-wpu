#!/usr/bin/env bash
# Serve the WPU art set (data/assets.manifest) from the package host, so a unit
# pulls it with the repo's own fetcher:
#   ASSETS_URL=http://<host>:8081/repository/raw-hosted/wpu-assets scripts/fetch_assets.sh
# Run from a checkout that holds the art (see scripts/make_assets.sh). Only
# files whose sha256 matches the manifest are published; the rest are listed.
#   scripts/publish-assets.sh [checkout-dir]
. "$(dirname "$0")/lib.sh"
SRC="$(cd "${1:-$REPO_ROOT}" && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
ok=0; bad=0
while IFS=$'\t' read -r sum size path; do
  case "$path" in ""|\#*) continue ;; esac
  if [ -f "$SRC/$path" ] && [ "$(sha256sum "$SRC/$path" | cut -d' ' -f1)" = "$sum" ]; then
    mkdir -p "$T/raw/wpu-assets/$(dirname "$path")"
    ln "$SRC/$path" "$T/raw/wpu-assets/$path" 2>/dev/null || cp "$SRC/$path" "$T/raw/wpu-assets/$path"
    ok=$((ok + 1))
  else
    echo "  not published (missing or different): $path"; bad=$((bad + 1))
  fi
done < "$SRC/data/assets.manifest"
"$AIRGAP_DIR/scripts/import.sh" "$T" >/dev/null
log "published $ok art files ($bad skipped) -> $(base_url)/raw-hosted/wpu-assets/"
