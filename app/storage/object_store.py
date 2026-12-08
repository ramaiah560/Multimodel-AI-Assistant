"""Raw files and derived images (figure crops, page renders, thumbnails) in S3 / MinIO or local disk.

Key layout:
  raw/{owner}/{sha[:2]}/{sha}                  original upload, content-addressed
  derived/{source_id}/{chunk_id}.png           figure / page / image used for LLM input
  derived/{source_id}/{chunk_id}.thumb.jpg     citation thumbnail
"""
from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.config import get_settings


class ObjectStore:
    def __init__(self) -> None:
        s = get_settings()
        self.bucket = s.s3_bucket
        self.ttl = s.presign_ttl_s
        self.local_root: Path | None = None
        if s.s3_endpoint in ("local", ""):
            self.local_root = Path(s.storage_dir).resolve()
            self.client = None
            self._presign_client = None
            return

        cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"})
        self.client = boto3.client(
            "s3",
            endpoint_url=s.s3_endpoint,
            aws_access_key_id=s.s3_access_key,
            aws_secret_access_key=s.s3_secret_key,
            region_name=s.s3_region,
            config=cfg,
        )
        if s.s3_public_endpoint and s.s3_public_endpoint != s.s3_endpoint:
            self._presign_client = boto3.client(
                "s3",
                endpoint_url=s.s3_public_endpoint,
                aws_access_key_id=s.s3_access_key,
                aws_secret_access_key=s.s3_secret_key,
                region_name=s.s3_region,
                config=cfg,
            )
        else:
            self._presign_client = self.client

    def _local_path(self, key: str) -> Path:
        assert self.local_root is not None
        p = (self.local_root / key.lstrip("/")).resolve()
        if not str(p).startswith(str(self.local_root)):
            raise ValueError(f"invalid object key: {key}")
        return p

    def ensure_bucket(self) -> None:
        if self.local_root is not None:
            self.local_root.mkdir(parents=True, exist_ok=True)
            return
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

    def put_bytes(self, key: str, data: bytes, content_type: str) -> None:
        if self.local_root is not None:
            p = self._local_path(key)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            return
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def put_stream(self, key: str, fileobj: BinaryIO, content_type: str) -> None:
        if self.local_root is not None:
            p = self._local_path(key)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("wb") as out:
                shutil.copyfileobj(fileobj, out)
            return
        self.client.upload_fileobj(fileobj, self.bucket, key, ExtraArgs={"ContentType": content_type})

    def get_bytes(self, key: str) -> bytes:
        if self.local_root is not None:
            return self._local_path(key).read_bytes()
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def download_to(self, key: str, path: str) -> None:
        if self.local_root is not None:
            shutil.copyfile(self._local_path(key), path)
            return
        self.client.download_file(self.bucket, key, path)

    def delete_object(self, key: str) -> None:
        if self.local_root is not None:
            self._local_path(key).unlink(missing_ok=True)
            return
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def delete_prefix(self, prefix: str) -> None:
        if self.local_root is not None:
            target = self._local_path(prefix.rstrip("/"))
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            return
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})

    def presigned_url(self, key: str) -> str:
        if self.local_root is not None:
            return f"/v1/assets/{key.lstrip('/')}"
        return self._presign_client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=self.ttl)


@lru_cache
def get_object_store() -> ObjectStore:
    return ObjectStore()
