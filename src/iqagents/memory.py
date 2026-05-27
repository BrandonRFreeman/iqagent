from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from typing import Protocol

from .models import MemoryWrite


class MemoryStore(Protocol):
    def write(self, entry: MemoryWrite) -> None: ...

    def write_many(self, entries: list[MemoryWrite]) -> None: ...

    def read(self, namespace: str) -> list[MemoryWrite]: ...

    def dump(self) -> dict[str, list[dict[str, object]]]: ...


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


class JsonFileMemoryStore(InMemoryMemoryStore):
    """JSON-backed memory store for durable private and shared memory."""

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        self.path = Path(path)
        self._load()

    def write(self, entry: MemoryWrite) -> None:
        super().write(entry)
        self._persist()

    def write_many(self, entries: list[MemoryWrite]) -> None:
        for entry in entries:
            super().write(entry)
        self._persist()

    def _load(self) -> None:
        if not self.path.exists():
            return

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        for namespace, entries in raw.items():
            self._namespaces[namespace] = [
                MemoryWrite.from_dict(entry)
                for entry in entries
            ]

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.dump(), indent=2),
            encoding="utf-8",
        )
