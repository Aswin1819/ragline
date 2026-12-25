"""Built-in connectors. Importing this package registers all of them.

Optional heavy dependencies (boto3) are imported lazily inside the
connectors that need them, so this import stays cheap.
"""

from .jsonl import JsonlConnector
from .local import LocalFolderConnector, guess_mime
from .rest import RestConnector
from .s3 import S3Connector
from .web import WebConnector

__all__ = ["JsonlConnector", "LocalFolderConnector", "RestConnector", "S3Connector", "WebConnector", "guess_mime"]
