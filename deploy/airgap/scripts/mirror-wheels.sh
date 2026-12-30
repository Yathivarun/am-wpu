#!/usr/bin/env bash
# Internet side. Download every Python package in uv.lock for the Pi
# (CPython ${PI_PYTHON}, aarch64): wheels where they exist, sources for the few
# that ship none (built later on a Pi with scripts/build-wheels-pi.sh).
#   scripts/mirror-wheels.sh <transfer-dir>
. "$(dirname "$0")/lib.sh"
OUT="$(mkdir -p "${1:?transfer dir}/wheels" "$1/sdists" && cd "$1" && pwd)"
PYV="${PI_PYTHON/./}"
REQ="$OUT/requirements-pi.txt"
( cd "$REPO_ROOT" && uv export --frozen --no-dev --no-emit-project --no-hashes -q -o "$REQ.all" )
# Packages for other platforms (pywin32-style markers) are not needed.
grep -v '^#' "$REQ.all" | grep -v '^ ' | grep -v "sys_platform == 'win32'" | sed 's/ *;.*//' | sed '/^$/d' > "$REQ"
rm -f "$REQ.all"
PIP=(uv run --no-project -q --with pip python -m pip download -q --no-deps)
PLAT=(--platform manylinux_2_36_aarch64 --platform manylinux_2_28_aarch64 --platform manylinux_2_17_aarch64
      --platform manylinux2014_aarch64 --platform linux_aarch64 --platform any)
# Source archive straight from PyPI's JSON API, checked against its sha256
# (pip download would try to build it here just to read its metadata).
fetch_sdist() {
  python3 - "$1" "$OUT/sdists" <<'PY'
import hashlib, json, pathlib, sys, urllib.request
name, ver = sys.argv[1].split("==")
meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{ver}/json", timeout=60))
sd = [u for u in meta["urls"] if u["packagetype"] == "sdist"]
if not sd: sys.exit(f"no wheel and no sdist for {name}=={ver}")
u = sd[0]; data = urllib.request.urlopen(u["url"], timeout=300).read()
if hashlib.sha256(data).hexdigest() != u["digests"]["sha256"]: sys.exit(f"sha256 mismatch: {u['filename']}")
(pathlib.Path(sys.argv[2]) / u["filename"]).write_bytes(data)
PY
}
: > "$OUT/sdist-only.txt"
while read -r pkg; do
  if ! "${PIP[@]}" -d "$OUT/wheels" --only-binary=:all: --python-version "$PI_PYTHON" \
       --implementation cp --abi "cp$PYV" "${PLAT[@]}" "$pkg" >/dev/null 2>&1; then
    fetch_sdist "$pkg"
    echo "$pkg" >> "$OUT/sdist-only.txt"
  fi
done < "$REQ"
# Build tools the Pi needs to turn the sources into wheels offline.
# With their dependencies (meson-python needs pyproject-metadata, packaging, ...).
TOOLS=(uv run --no-project -q --with pip python -m pip download -q)
for tool in "setuptools<81" wheel "meson-python" meson ninja patchelf "Cython<3.1" pip; do
  "${TOOLS[@]}" -d "$OUT/wheels" --only-binary=:all: --python-version "$PI_PYTHON" \
    --implementation cp --abi "cp$PYV" "${PLAT[@]}" "$tool" >/dev/null 2>&1 || echo "note: no wheel for $tool"
done
( cd "$OUT" && sha256sum wheels/* sdists/* > SHA256SUMS.wheels )
log "$(ls "$OUT/wheels" | wc -l) wheels, $(ls "$OUT/sdists" | wc -l) sources ($(tr '\n' ' ' < "$OUT/sdist-only.txt")) in $OUT"
