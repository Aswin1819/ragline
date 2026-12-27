"""Built-in parsers (raw bytes -> structural blocks). Importing registers them.

Third-party parsing libraries are imported inside each ``parse`` call, so
importing this package is cheap and a missing optional extra only affects
the formats that need it.
"""

from .auto import AutoParser
from .base import ParseError, rows_to_markdown
from .docx import DocxParser
from .html import HtmlParser
from .image import ImageParser
from .markdown import MarkdownParser
from .pdf import PdfParser

__all__ = [
    "AutoParser",
    "DocxParser",
    "HtmlParser",
    "ImageParser",
    "MarkdownParser",
    "ParseError",
    "PdfParser",
    "rows_to_markdown",
]
