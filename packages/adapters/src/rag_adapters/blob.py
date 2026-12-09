"""S3-compatible object storage (MinIO locally, S3/GCS/R2 in production).

Uploads never pass through our API: the browser PUTs straight to storage with a short-lived
presigned URL, so the API stays small and stateless regardless of file size.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

log = logging.getLogger(__name__)


class S3BlobStore:
    def __init__(
        self,
        *,
        endpoint: str | None,
        public_endpoint: str | None,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str,
        cors_origins: list[str] | None = None,
    ) -> None:
        self._cors_origins = cors_origins or []
        cfg = Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 5, "mode": "standard"},
        )
        common = dict(
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=cfg,
        )
        self._c = boto3.client("s3", endpoint_url=endpoint or None, **common)
        # Presigned URLs embed the host in the signature, so sign against the public host.
        self._pub = boto3.client("s3", endpoint_url=public_endpoint or endpoint or None, **common)
        self.bucket = bucket

    def ensure_bucket(self) -> None:
        try:
            self._c.head_bucket(Bucket=self.bucket)
        except ClientError:
            try:
                self._c.create_bucket(Bucket=self.bucket)
            except ClientError as exc:
                if exc.response["Error"]["Code"] not in (
                    "BucketAlreadyOwnedByYou",
                    "BucketAlreadyExists",
                ):
                    raise
        if self._cors_origins:
            # The browser uploads straight to storage, so the bucket must answer the CORS
            # preflight for the web app's origin (the server-wide flag alone is not enough).
            try:
                self._c.put_bucket_cors(
                    Bucket=self.bucket,
                    CORSConfiguration={
                        "CORSRules": [
                            {
                                "AllowedOrigins": self._cors_origins,
                                "AllowedMethods": ["GET", "PUT", "HEAD"],
                                "AllowedHeaders": ["*"],
                                "ExposeHeaders": ["ETag"],
                                "MaxAgeSeconds": 3000,
                            }
                        ]
                    },
                )
            except ClientError as exc:  # stores without bucket CORS support
                log.warning("bucket CORS not set: %s", exc)

    async def put_bytes(self, key: str, data: bytes, content_type: str) -> None:
        await asyncio.to_thread(
            self._c.put_object, Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )

    async def get_bytes(self, key: str) -> bytes:
        def _get() -> bytes:
            return self._c.get_object(Bucket=self.bucket, Key=key)["Body"].read()

        return await asyncio.to_thread(_get)

    async def put_json(self, key: str, obj: Any) -> None:
        await self.put_bytes(
            key, json.dumps(obj, separators=(",", ":")).encode(), "application/json"
        )

    async def get_json(self, key: str) -> Any:
        return json.loads(await self.get_bytes(key))

    async def head(self, key: str) -> int | None:
        def _head() -> int | None:
            try:
                return int(self._c.head_object(Bucket=self.bucket, Key=key)["ContentLength"])
            except ClientError as exc:
                if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                    return None
                raise

        return await asyncio.to_thread(_head)

    async def delete_prefix(self, prefix: str) -> None:
        def _delete() -> None:
            paginator = self._c.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
                if objs:
                    self._c.delete_objects(Bucket=self.bucket, Delete={"Objects": objs})

        await asyncio.to_thread(_delete)

    def presign_put(self, key: str, content_type: str, expires: int = 900) -> str:
        return self._pub.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key, "ContentType": content_type},
            ExpiresIn=expires,
        )

    def presign_get(self, key: str, filename: str, expires: int = 300) -> str:
        safe = filename.replace('"', "")
        return self._pub.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": self.bucket,
                "Key": key,
                "ResponseContentDisposition": f'inline; filename="{safe}"',
            },
            ExpiresIn=expires,
        )
