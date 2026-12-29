# Shared settings for the air-gap scripts. Sourced, not run.
set -euo pipefail
AIRGAP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$AIRGAP_DIR/../.." && pwd)"
ENV_FILE="${AIRGAP_ENV:-$AIRGAP_DIR/airgap.env}"
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE (copy airgap.env.example)" >&2; exit 1; }
set -a; . "$ENV_FILE"; set +a
: "${AIRGAP_DATA:?}" "${PI_SUITE:=bookworm}" "${PI_ARCH:=arm64}" "${PI_PYTHON:=3.11}"
REPO_DIR="$AIRGAP_DATA/repository"
APT_DIR="$REPO_DIR/apt-hosted"
PYPI_DIR="$REPO_DIR/pypi-hosted"
RAW_DIR="$REPO_DIR/raw-hosted"
GNUPGHOME="$AIRGAP_DATA/keys/gnupg"; export GNUPGHOME
APT_KEY_UID="WPU air-gap apt repo"
base_url() { echo "http://${AIRGAP_HOST}:${AIRGAP_REPO_PORT:-8081}/repository"; }
log() { printf '== %s\n' "$*"; }
