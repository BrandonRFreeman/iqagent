from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from .models import MemoryWrite


class InMemoryMemoryStore:
    """Simple namespace-scoped memory for private and shared writes."""

    def __init__(self) -> None:
        self._namespaces: dict[str, list[MemoryWrite]] = defaultdict(list)

    def write(self, entry: MemoryWrite) -> None:
        self._namespaces[entry.namespace].append(replace(entry))

    def write_many(self, entries: list[MemoryWrite]) -> None:
        for entry in entries:
            self.write(entry)

    def read(self, namespace: str) -> list[MemoryWrite]:
        return [replace(entry) for entry in self._namespaces.get(namespace, [])]

    def dump(self) -> dict[str, list[dict[str, object]]]:
        return {
            namespace: [entry.to_dict() for entry in entries]
            for namespace, entries in self._namespaces.items()
        }
