# Air-gapped package host (stand-in for Nexus + MinIO)

WPU units have no internet. Everything they install comes from one host on the
site network. Until the production Nexus and MinIO are in use, this folder runs
a small stand-in with the **same URL layout**, so switching later changes
addresses and logins, not scripts or Ansible roles.

| What | URL (stand-in) | Production equivalent |
| --- | --- | --- |
| apt repo, signed (Pi OS bookworm arm64) | `http://<host>:8081/repository/apt-hosted/` | Nexus `apt (hosted)` |
| apt signing key | `http://<host>:8081/repository/raw-hosted/keys/wpu-apt.asc` | Nexus raw repo |
| Python wheels (PEP 503) | `http://<host>:8081/repository/pypi-hosted/simple/` | Nexus `pypi (hosted)` |
| Releases, files | `http://<host>:8081/repository/raw-hosted/<path>` | Nexus `raw (hosted)` |
| Object storage (S3) | `http://<host>:9000`, console `:9001` | production MinIO |

S3 buckets: `wpu-captures` and `wpu-logs` (objects expire after 7 days),
`docker-images` (kept).

## Set up the host (once)

```bash
cd deploy/airgap
cp airgap.env.example airgap.env      # set AIRGAP_HOST, AIRGAP_DATA, a MinIO password
scripts/fetch-minio.sh                # production MinIO binary, sha256 checked
docker compose --env-file airgap.env -p wpu-airgap up -d
set -a; . ./airgap.env; set +a
uv run --no-project --with minio python scripts/s3-init.py
```

## Fill it (repeat when packages change)

On a machine **with internet** (today: the same GPU box):

```bash
scripts/mirror-debs.sh   /path/to/transfer --with-build   # apt closure for the Pi list (packages/*.txt)
scripts/mirror-wheels.sh /path/to/transfer                # every package in uv.lock, aarch64 cp311
```

Carry the transfer folder across if the host is air-gapped, then:

```bash
scripts/import.sh /path/to/transfer       # verifies checksums, indexes, signs
```

Four packages ship only as source (pidng, pycairo, pygobject, python-prctl).
Build them once on any Pi that can reach the host, then import the result:

```bash
AIRGAP_URL=http://<host>:8081/repository bash build-wheels-pi.sh ~/wpu-built-wheels
# copy ~/wpu-built-wheels back, then: scripts/import.sh ~/wpu-built-wheels
```

## Publish a WPU release

```bash
scripts/publish-release.sh production     # head of production -> production-<sha>
scripts/publish-release.sh v1.4.0         # a tag
```

Builds from a clean worktree of the ref (never the working copy) and writes
`raw-hosted/wpu-client/<version>/wpu-client-<version>.zip` with a `.sha256`,
plus a channel pointer (`production.txt`, `release.txt`) holding the newest
version on that channel.

## Switching to Nexus / production MinIO

1. In `airgap.env`: `REPO_BACKEND=nexus`, `NEXUS_URL`, `NEXUS_USER`,
   `NEXUS_PASSWORD`; repository names must match the ones on Nexus
   (`apt-hosted`, `pypi-hosted`, `raw-hosted` by default).
2. `scripts/import.sh` then uploads through the Nexus REST API instead of
   writing files (Nexus signs the apt repo with its own key; clients take
   that key instead of `wpu-apt.asc`).
3. In the Ansible inventory, point the package and S3 URLs at Nexus and MinIO.

The Nexus upload path is written but has not yet been run against Nexus
(no account on 192.168.1.14 yet).

## Notes

- Plain HTTP on the site network for now. pip needs `--trusted-host <host>`
  (set in the Pi's `pip.conf` by Ansible). For production: TLS in front of
  Nexus and MinIO, and per-unit S3 keys limited to their own prefix.
- The stand-in host is read-only over HTTP; only `import.sh` on the host
  writes to it.
- `airgap.env` and `bin/` are git-ignored. Back up `AIRGAP_DATA/keys`: a lost
  signing key means re-keying every unit.
