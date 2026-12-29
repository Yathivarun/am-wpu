"""Create the stand-in's S3 buckets (MinIO API; also works against production MinIO).

    set -a; . ./airgap.env; set +a
    uv run --no-project --with minio python scripts/s3-init.py

Buckets:
  wpu-captures   capture backups from the Pis, <site>/<unit>/<date>/<session>/ (expire after CAPTURE_DAYS)
  wpu-logs       monitor CSV, events and app logs from the Pis (expire after CAPTURE_DAYS)
  docker-images  image tarballs for the server compose stacks (kept)
"""
import os

from minio import Minio
from minio.commonconfig import ENABLED, Filter
from minio.lifecycleconfig import Expiration, LifecycleConfig, Rule

DAYS = int(os.environ.get("CAPTURE_DAYS", "7"))
host = f"{os.environ.get('AIRGAP_S3_HOST', '127.0.0.1')}:{os.environ.get('AIRGAP_S3_PORT', '9000')}"
c = Minio(host, os.environ["AIRGAP_S3_USER"], os.environ["AIRGAP_S3_PASSWORD"], secure=False)

for bucket, days in (("wpu-captures", DAYS), ("wpu-logs", DAYS), ("docker-images", None)):
    if not c.bucket_exists(bucket):
        c.make_bucket(bucket)
    if days:
        c.set_bucket_lifecycle(bucket, LifecycleConfig([Rule(
            ENABLED, rule_filter=Filter(prefix=""), rule_id=f"expire-{days}d",
            expiration=Expiration(days=days))]))
    print(f"{bucket}: ok" + (f", objects expire after {days} days" if days else ""))
