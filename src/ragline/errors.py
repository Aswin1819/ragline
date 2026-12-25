"""Errors a user can act on. The CLI prints them without a traceback; the API maps them to 4xx."""

from __future__ import annotations


class RaglineError(Exception):
    """Base class: something the user can fix (config, arguments, index state)."""


class ConfigError(RaglineError, ValueError):
    """The configuration or an argument is invalid. HTTP 422."""


class NotFoundError(RaglineError, KeyError):
    """A named thing (version, document, component) does not exist. HTTP 404.

    Also a ``KeyError`` so existing ``except KeyError`` code keeps working."""

    def __str__(self) -> str:  # KeyError would wrap the message in quotes
        return str(self.args[0]) if self.args else ""


class ConflictError(RaglineError):
    """The request is valid but the index is in the wrong state for it. HTTP 409."""
