"""
vectorstore.py — Pure-Python local vector store using numpy.
No compilation required. Persists as embeddings.npy + records.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class VectorCollection:
    def __init__(self, store_dir: str):
        self._dir = Path(store_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._emb_path = self._dir / "embeddings.npy"
        self._rec_path = self._dir / "records.json"
        self._embeddings: np.ndarray | None = None
        self._records: list[dict] = []
        self._id_index: dict[str, int] = {}
        self._load()

    def _load(self):
        if self._emb_path.exists() and self._rec_path.exists():
            self._embeddings = np.load(str(self._emb_path))
            with open(self._rec_path, encoding="utf-8") as f:
                self._records = json.load(f)
            self._id_index = {r["id"]: i for i, r in enumerate(self._records)}

    def _save(self):
        np.save(str(self._emb_path), self._embeddings)
        with open(self._rec_path, "w", encoding="utf-8") as f:
            json.dump(self._records, f, ensure_ascii=False)

    def count(self) -> int:
        return len(self._records)

    def upsert(self, ids: list[str], embeddings: list[list[float]],
               documents: list[str], metadatas: list[dict]):
        new_embs = np.array(embeddings, dtype=np.float32)
        for i, (rid, doc, meta) in enumerate(zip(ids, documents, metadatas)):
            record = {"id": rid, "document": doc, "metadata": meta}
            if rid in self._id_index:
                row = self._id_index[rid]
                self._records[row] = record
                self._embeddings[row] = new_embs[i]
            else:
                row = len(self._records)
                self._id_index[rid] = row
                self._records.append(record)
                self._embeddings = (
                    new_embs[i:i+1] if self._embeddings is None
                    else np.vstack([self._embeddings, new_embs[i:i+1]])
                )
        self._save()

    def query(self, query_embeddings: list[list[float]], n_results: int = 5,
              where: dict | None = None) -> dict:
        if self._embeddings is None or not self._records:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        q = np.array(query_embeddings[0], dtype=np.float32)
        indices = self._filter_indices(where)
        if not indices:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        cand = self._embeddings[indices]
        q_n = q / (np.linalg.norm(q) + 1e-10)
        e_n = cand / (np.linalg.norm(cand, axis=1, keepdims=True) + 1e-10)
        sims = e_n @ q_n
        k = min(n_results, len(indices))
        top = np.argsort(sims)[::-1][:k]
        docs, metas, dists = [], [], []
        for li in top:
            r = self._records[indices[li]]
            docs.append(r["document"])
            metas.append(r["metadata"])
            dists.append(float(1.0 - sims[li]))
        return {"documents": [docs], "metadatas": [metas], "distances": [dists]}

    def get(self, where: dict | None = None, limit: int = 10_000) -> dict:
        indices = self._filter_indices(where)[:limit]
        rows = [self._records[i] for i in indices]
        return {
            "documents": [r["document"] for r in rows],
            "metadatas": [r["metadata"] for r in rows],
        }

    def _filter_indices(self, where: dict | None) -> list[int]:
        if not where:
            return list(range(len(self._records)))
        key, val = next(iter(where.items()))
        return [i for i, r in enumerate(self._records) if r["metadata"].get(key) == val]


_cache: dict[str, VectorCollection] = {}


def get_collection(store_dir: str = "./vector_db") -> VectorCollection:
    if store_dir not in _cache:
        _cache[store_dir] = VectorCollection(store_dir)
    return _cache[store_dir]
