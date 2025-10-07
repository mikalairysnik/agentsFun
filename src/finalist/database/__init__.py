"""Database package for data persistence and initialization."""

from finalist.database.init import init_database, get_connection

__all__ = ["init_database", "get_connection"]
