"""Retrievers turn a query string into ranked chunk hits."""

from __future__ import annotations

from typing import Protocol

from raglab.types import Hit


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[Hit]: ...
