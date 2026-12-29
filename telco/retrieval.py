from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.embedder import build_custom_embedder
from open_telco_rag.challenge.index import open_index
from open_telco_rag.core.retrieval import execute_retrieval
from open_telco_rag.embedders.reranker import OTelReranker
from open_telco_rag.embedders.sentense_transformers import SentenceTransformerEmbedder
from open_telco_rag.stores.chroma import ChromaStore
from open_telco_rag.types import SearchResult

COLLECTION = "otel-0.6b_text_baseline_b512_v256_full"


@dataclass(frozen=True)
class Hardware:
    retrieval: str
    generation: str

    @classmethod
    def select(cls, count: int) -> "Hardware":
        if count < 1:
            raise RuntimeError("A CUDA or ROCm GPU is required")
        return cls("cuda:0", "cuda:1" if count > 1 else "cuda:0")


@dataclass(frozen=True)
class HybridSearch:
    store: ChromaStore
    embedder: SentenceTransformerEmbedder
    reranker: OTelReranker

    def __call__(self, query: str) -> list[SearchResult]:
        hits: list[SearchResult] = execute_retrieval(
            query,
            self.store,
            self.embedder,
            top_k=10,
            search_method="hybrid",
            reranker=self.reranker,
            rerank_top_k=5,
        )
        if not hits or not all(hit.doc_id.startswith("Rel-19/") for hit in hits):
            raise ValueError("Expected Release 19 evidence")
        return hits


def build_search(
    data: Path, hardware: Hardware, *, reserve_generator: bool = False
) -> HybridSearch:
    for folder in ("embed", "rank"):
        path = data / folder / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(path)
    store = open_index(data / "db", COLLECTION, "hybrid")
    embedder = build_custom_embedder(str(data / "embed"), dimensions=1024)
    device = hardware.retrieval if reserve_generator else hardware.generation
    reranker = OTelReranker(model=str(data / "rank"), device=device, dtype="float16")
    return HybridSearch(store, embedder, reranker)
