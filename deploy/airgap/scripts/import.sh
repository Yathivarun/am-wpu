#!/usr/bin/env bash
# Air-gapped side. Load a transfer folder into the package host.
#   scripts/import.sh <transfer-dir>
# The transfer folder may hold any of:
#   debs/*.deb            -> apt-hosted   (signed apt repo for the Pis)
#   wheels/*, sdists/*    -> pypi-hosted  (PEP 503 simple index)
#   raw/<path>            -> raw-hosted/<path>  (releases, keys, any file)
# REPO_BACKEND=standin writes into this host's tree and re-indexes;
# REPO_BACKEND=nexus uploads the same files through the Nexus REST API.
. "$(dirname "$0")/lib.sh"
T="$(cd "${1:?transfer dir}" && pwd)"

verify() {  # checksums written by the mirror scripts, if present
  for s in "$T/debs/SHA256SUMS" ; do [ -f "$s" ] && (cd "$(dirname "$s")" && sha256sum -c --quiet SHA256SUMS); done
  [ -f "$T/SHA256SUMS.wheels" ] && (cd "$T" && sha256sum -c --quiet SHA256SUMS.wheels)
  return 0
}

ensure_key() {
  mkdir -p "$GNUPGHOME" && chmod 700 "$GNUPGHOME"
  if ! gpg -q --list-secret-keys "$APT_KEY_UID" >/dev/null 2>&1; then
    log "creating apt signing key ($GNUPGHOME)"
    gpg -q --batch --passphrase '' --quick-gen-key "$APT_KEY_UID" rsa4096 sign never
  fi
  mkdir -p "$RAW_DIR/keys"
  gpg -q --export --armor "$APT_KEY_UID" > "$RAW_DIR/keys/wpu-apt.asc"
}

index_apt() {
  local d="$APT_DIR/dists/$PI_SUITE" b="main/binary-$PI_ARCH"
  mkdir -p "$d/$b"
  ( cd "$APT_DIR" && apt-ftparchive packages pool > "dists/$PI_SUITE/$b/Packages" )
  gzip -9fk "$d/$b/Packages"
  apt-ftparchive \
    -o APT::FTPArchive::Release::Origin=wpu-airgap -o APT::FTPArchive::Release::Label=wpu-airgap \
    -o APT::FTPArchive::Release::Suite="$PI_SUITE" -o APT::FTPArchive::Release::Codename="$PI_SUITE" \
    -o APT::FTPArchive::Release::Architectures="$PI_ARCH" -o APT::FTPArchive::Release::Components=main \
    release "$d" > "$d/Release.tmp" && mv "$d/Release.tmp" "$d/Release"
  gpg -q --batch --yes -u "$APT_KEY_UID" --clearsign -o "$d/InRelease" "$d/Release"
  gpg -q --batch --yes -u "$APT_KEY_UID" -abs -o "$d/Release.gpg" "$d/Release"
}

index_pypi() {
  python3 - "$PYPI_DIR" <<'PY'
import hashlib, html, pathlib, re, sys
root = pathlib.Path(sys.argv[1]); pkgs = root / "packages"; simple = root / "simple"
def norm(n): return re.sub(r"[-_.]+", "-", n).lower()
def project(f):
    if f.endswith(".whl"): return f.split("-")[0]
    stem = re.sub(r"\.(tar\.gz|zip|tar\.bz2)$", "", f)
    return stem.rsplit("-", 1)[0]
groups = {}
for p in sorted(pkgs.iterdir()):
    if p.is_file(): groups.setdefault(norm(project(p.name)), []).append(p)
simple.mkdir(parents=True, exist_ok=True)
for name, files in groups.items():
    d = simple / name; d.mkdir(exist_ok=True)
    links = "".join(
        f'<a href="../../packages/{html.escape(f.name)}#sha256={hashlib.sha256(f.read_bytes()).hexdigest()}">{html.escape(f.name)}</a><br>\n'
        for f in files)
    (d / "index.html").write_text(f"<!DOCTYPE html><html><body>\n{links}</body></html>\n")
(simple / "index.html").write_text("<!DOCTYPE html><html><body>\n" + "".join(
    f'<a href="{n}/">{n}</a><br>\n' for n in sorted(groups)) + "</body></html>\n")
print(f"pypi index: {len(groups)} projects, {sum(map(len, groups.values()))} files")
PY
}

standin() {
  if compgen -G "$T/debs/*.deb" >/dev/null; then
    ensure_key; mkdir -p "$APT_DIR/pool/main"
    rsync -a --ignore-existing "$T"/debs/*.deb "$APT_DIR/pool/main/"
    index_apt; log "apt: $(ls "$APT_DIR/pool/main" | wc -l) packages, signed"
  fi
  if compgen -G "$T/wheels/*" >/dev/null || compgen -G "$T/sdists/*" >/dev/null; then
    mkdir -p "$PYPI_DIR/packages"
    rsync -a --ignore-existing "$T"/wheels/ "$T"/sdists/ "$PYPI_DIR/packages/" 2>/dev/null || true
    index_pypi
  fi
  if [ -d "$T/raw" ]; then
    mkdir -p "$RAW_DIR"; rsync -a --ignore-existing "$T/raw/" "$RAW_DIR/"; log "raw: copied $(find "$T/raw" -type f | wc -l) files"
  fi
}

nexus() {  # same content, uploaded through the Nexus REST API (not yet run against Nexus)
  : "${NEXUS_URL:?}" "${NEXUS_USER:?}" "${NEXUS_PASSWORD:?}"
  local auth=(-fsS -u "$NEXUS_USER:$NEXUS_PASSWORD")
  for deb in "$T"/debs/*.deb; do [ -e "$deb" ] || break
    curl "${auth[@]}" -X POST "$NEXUS_URL/service/rest/v1/components?repository=$NEXUS_APT_REPO" \
      -F "apt.asset=@$deb;type=application/vnd.debian.binary-package"; done
  if compgen -G "$T/wheels/*" >/dev/null; then
    TWINE_USERNAME="$NEXUS_USER" TWINE_PASSWORD="$NEXUS_PASSWORD" uv run --no-project -q --with twine \
      twine upload --skip-existing --repository-url "$NEXUS_URL/repository/$NEXUS_PYPI_REPO/" "$T"/wheels/* "$T"/sdists/*
  fi
  [ -d "$T/raw" ] && (cd "$T/raw" && find . -type f | while read -r f; do
    curl "${auth[@]}" --upload-file "$f" "$NEXUS_URL/repository/$NEXUS_RAW_REPO/${f#./}"; done)
}

bootstrap() {  # unit-side scripts, fetched with plain curl on a fresh Pi
  mkdir -p "$RAW_DIR/bootstrap"
  install -m 644 "$AIRGAP_DIR/scripts/airgap-client.sh" "$AIRGAP_DIR/scripts/build-wheels-pi.sh" "$RAW_DIR/bootstrap/"
}

verify
[ "${REPO_BACKEND:-standin}" = standin ] && bootstrap
case "${REPO_BACKEND:-standin}" in standin) standin ;; nexus) nexus ;; *) echo "REPO_BACKEND?" >&2; exit 1 ;; esac
log "done: $(base_url)"
