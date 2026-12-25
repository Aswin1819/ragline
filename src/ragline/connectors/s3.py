"""S3 / S3-compatible object store connector (AWS, MinIO, R2, ...)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..interfaces import Connector
from ..registry import register
from ..types import RawDocument
from .local import guess_mime


@register("connector", "s3")
class S3Connector(Connector):
    """Yield every object under ``s3://bucket/prefix``.

    Credentials are resolved only by boto3's standard chain (env vars, shared
    config, instance role). Accepting keys as parameters would invite secrets
    into pipeline YAML files, so it is intentionally unsupported.

    ``client`` lets tests (or callers with custom session setup) inject any
    object exposing ``get_paginator("list_objects_v2")`` and ``get_object``.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        endpoint_url: str | None = None,
        name: str = "s3",
        client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix
        self.endpoint_url = endpoint_url
        self.name = name
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import boto3
            except ImportError as e:
                raise ImportError("The s3 connector needs boto3: pip install 'ragline[s3]'") from e
            self._client = boto3.client("s3", endpoint_url=self.endpoint_url)
        return self._client

    def iter_documents(self) -> Iterator[RawDocument]:
        client = self._get_client()
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):  # "folder" placeholder objects
                    continue
                resp = client.get_object(Bucket=self.bucket, Key=key)
                body = resp["Body"].read()
                mime = guess_mime(key)
                if mime == "application/octet-stream":
                    mime = (resp.get("ContentType") or mime).split(";")[0].strip()
                modified = obj.get("LastModified")
                yield RawDocument(
                    doc_id=key,
                    uri=f"s3://{self.bucket}/{key}",
                    data=body,
                    mime=mime,
                    metadata={
                        "source": self.name,
                        "bucket": self.bucket,
                        "key": key,
                        "etag": str(obj.get("ETag", "")).strip('"'),
                        "size": obj.get("Size", len(body)),
                        "mtime": modified.timestamp() if hasattr(modified, "timestamp") else modified,
                    },
                )
