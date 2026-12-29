"""Hybrid search over a small document set: BM25 + dense vectors, rank fusion, rerank, cited answers."""
from .pipeline import Pipeline, build_pipeline

__all__ = ["Pipeline", "build_pipeline"]
