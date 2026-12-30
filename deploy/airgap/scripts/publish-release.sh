#!/usr/bin/env bash
# Build a WPU release from a git ref and put it on the package host.
#   scripts/publish-release.sh <ref> [version]
#     ref      a tag (v1.4.0) or a branch (production)
#     version  default: the tag name, or <branch>-<short sha> for a branch
# Builds from a clean worktree of <ref>, never from the working copy, so the
# bundle is exactly what git holds. Result:
#   raw-hosted/wpu-client/<version>/wpu-client-<version>.zip (+ .sha256)
#   raw-hosted/wpu-client/<version>/requirements-pi.txt (+ .sha256), pinned from uv.lock
#   raw-hosted/wpu-client/<channel>.txt  (channel = branch name, or "release")
. "$(dirname "$0")/lib.sh"
REF="${1:?ref (tag or branch)}"
cd "$REPO_ROOT"
SHA="$(git rev-parse --short=10 "$REF^{commit}")"
if git show-ref -q --tags "$REF"; then VER="${2:-$REF}"; CHANNEL=release
else VER="${2:-${REF//\//-}-$SHA}"; CHANNEL="${REF//\//-}"; fi
WT="$(mktemp -d)"; T="$(mktemp -d)"
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true; rm -rf "$T"' EXIT
git worktree add -q --detach "$WT" "$SHA"
# .python-version is untracked by design but the bundle needs it (see make_release.sh).
cp -n .python-version "$WT/" 2>/dev/null || echo "$PI_PYTHON" > "$WT/.python-version"
( cd "$WT" && scripts/make_release.sh "$VER" >/dev/null )
mkdir -p "$T/raw/wpu-client/$VER"
mv "$WT/wpu-client-$VER.zip" "$T/raw/wpu-client/$VER/"
# Exact Python packages for the Pi, from the ref's own uv.lock (the zip carries
# uv.lock, but pip on the unit installs from this pinned list).
( cd "$WT" && uv export --frozen --no-dev --no-emit-project --no-hashes -q ) \
  | grep -v '^#' | grep -v '^ ' | grep -v "sys_platform == 'win32'" | sed 's/ *;.*//' | sed '/^$/d' \
  > "$T/raw/wpu-client/$VER/requirements-pi.txt"
( cd "$T/raw/wpu-client/$VER" && sha256sum "wpu-client-$VER.zip" > "wpu-client-$VER.zip.sha256" \
  && sha256sum requirements-pi.txt > requirements-pi.txt.sha256 )
printf '%s\n' "$VER" > "$T/raw/wpu-client/$CHANNEL.txt"
"$AIRGAP_DIR/scripts/import.sh" "$T" >/dev/null
# The channel pointer must move even though import.sh never overwrites files.
[ "${REPO_BACKEND:-standin}" = standin ] && cp "$T/raw/wpu-client/$CHANNEL.txt" "$RAW_DIR/wpu-client/"
log "published $VER ($SHA) -> $(base_url)/raw-hosted/wpu-client/$VER/ ; channel $CHANNEL"
