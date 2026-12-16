"""Publish JSON to Cloudflare R2 (S3-compatible).  python -m pipeline.publish --test"""
import argparse
import datetime as dt
import json
import os
import boto3
from botocore.config import Config


def client():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )


def put_json(key: str, obj, cache_control: str = "public, max-age=300"):
    body = json.dumps(obj, separators=(",", ":")).encode()
    client().put_object(
        Bucket=os.environ["R2_BUCKET"], Key=key, Body=body,
        ContentType="application/json", CacheControl=cache_control,
    )
    print(f"uploaded {key} ({len(body)} bytes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        put_json("meta/phase0_test.json",
                 {"ok": True, "written_utc": dt.datetime.utcnow().isoformat() + "Z"})
