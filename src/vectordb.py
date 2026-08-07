from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SearchHit:
    id: str
    distance: float | None
    metadata: dict[str, Any]
    document: str | None = None


class EventVectorDB:
    """Small ChromaDB adapter for event crop embeddings."""

    def __init__(self, path: str = "chroma", collection: str = "security_events") -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("ChromaDB is missing. Install requirements before using semantic search.") from exc

        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(collection)

    def add_event(
        self,
        embedding: list[float],
        image_path: str,
        label: str,
        timestamp: str,
        metadata: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> str:
        event_id = event_id or str(uuid.uuid4())
        payload = {
            "image_path": image_path,
            "class": label,
            "timestamp": timestamp,
            **(metadata or {}),
        }
        self.collection.add(
            ids=[event_id],
            embeddings=[embedding],
            metadatas=[payload],
            documents=[json.dumps(payload, sort_keys=True)],
        )
        return event_id

    def search(self, embedding: list[float], top_k: int = 5, where: dict[str, Any] | None = None) -> list[SearchHit]:
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where,
            include=["metadatas", "documents", "distances"],
        )
        hits: list[SearchHit] = []
        for index, event_id in enumerate(result.get("ids", [[]])[0]):
            distances = result.get("distances", [[]])[0]
            metadatas = result.get("metadatas", [[]])[0]
            documents = result.get("documents", [[]])[0]
            hits.append(
                SearchHit(
                    id=event_id,
                    distance=distances[index] if index < len(distances) else None,
                    metadata=metadatas[index] if index < len(metadatas) else {},
                    document=documents[index] if index < len(documents) else None,
                )
            )
        return hits

    def latest(self, limit: int = 1, where: dict[str, Any] | None = None) -> list[SearchHit]:
        kwargs: dict[str, Any] = {"include": ["metadatas", "documents"], "limit": 1000}
        if where:
            kwargs["where"] = where
        data = self.collection.get(**kwargs)
        rows = []
        for index, event_id in enumerate(data.get("ids", [])):
            metadata = data.get("metadatas", [])[index] or {}
            rows.append(
                SearchHit(
                    id=event_id,
                    distance=None,
                    metadata=metadata,
                    document=(data.get("documents", [None])[index] if data.get("documents") else None),
                )
            )
        rows.sort(key=lambda item: str(item.metadata.get("timestamp", "")), reverse=True)
        return rows[:limit]
