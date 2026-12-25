"""Vector stores. ``local`` (SQLite + NumPy, zero services) and ``pgvector``.

Importing ``pgvector`` is lazy-safe: its module only imports psycopg when the
store is constructed, so registering it costs nothing.
"""

from . import local, pgvector  # noqa: F401  (registers "local" and "pgvector")
