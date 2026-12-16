"""Publish forecast JSON to Cloudflare R2 (S3-compatible) or local dry-run folder."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import boto3


def _client():
    endpoint = os.environ["R2_ENDPOINT"]
    key = os.environ["R2_ACCESS_KEY_ID"]
    secret = os.environ["R2_SECRET_ACCESS_KEY"]
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        region_name="auto",
    )


def put_json(obj: Any, key: str, *, bucket: Optional[str] = None, dry_run: bool = False, local_root: str = "out") -> str:
    body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if dry_run or not os.environ.get("R2_ENDPOINT"):
        path = Path(local_root) / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return str(path)
    b = bucket or os.environ["R2_BUCKET"]
    _client().put_object(
        Bucket=b,
        Key=key,
        Body=body,
        ContentType="application/json; charset=utf-8",
        CacheControl="public, max-age=300",
    )
    return f"s3://{b}/{key}"


def get_json(key: str, *, bucket: Optional[str] = None, local_root: str = "out") -> Optional[Any]:
    # local-first for dry runs/tests
    path = Path(local_root) / key
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if not os.environ.get("R2_ENDPOINT"):
        return None
    b = bucket or os.environ["R2_BUCKET"]
    try:
        obj = _client().get_object(Bucket=b, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception:
        return None
