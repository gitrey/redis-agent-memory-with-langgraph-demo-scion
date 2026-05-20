"""Shared fixtures and helpers for the test suite."""
from __future__ import annotations

import pytest


def make_not_found_error() -> Exception:
    """Build a mock exception representing a Resource Not Found error."""
    exc = Exception("Resource not found")
    exc.status_code = 404
    return exc
