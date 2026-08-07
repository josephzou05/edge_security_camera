from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.embedding import ClipEmbedder
from src.llm import LLMClient, create_llm_client
from src.metrics import MetricsRecorder
from src.ollama_client import OllamaResponse
from src.vectordb import EventVectorDB


def describe_hit(client: LLMClient, query: str, image_path: str, metadata: dict[str, object]) -> OllamaResponse:
    prompt = (
        "You are analyzing a retrieved security-camera crop.\n"
        f"User query: {query}\n"
        f"Event metadata: {metadata}\n"
        "Describe what is visible and explain why this result may match the query."
    )
    return client.generate(prompt, image_path=image_path)


def run(query: str, top_k: int, config_path: str, camera_id: str | None = None) -> None:
    config = load_config(config_path)
    metrics = MetricsRecorder(Path(config.paths.benchmarks) / "query.csv")
    embedder = ClipEmbedder(config.embedding.model_name, config.embedding.pretrained, config.embedding.device)
    vectordb = EventVectorDB(config.vectordb.path, config.vectordb.collection)
    llm = create_llm_client(config)

    with metrics.timer("text_embedding"):
        embedding = embedder.embed_text(query)
    with metrics.timer("chroma_query"):
        hits = vectordb.search(embedding.vector, top_k=top_k, where={"camera_id": camera_id} if camera_id else None)

    if not hits:
        print("No matching events found.")
        return

    for rank, hit in enumerate(hits, start=1):
        image_path = str(hit.metadata.get("image_path", ""))
        print(f"\n#{rank} id={hit.id} distance={hit.distance}")
        print(f"metadata={hit.metadata}")
        if not image_path or not Path(image_path).exists():
            print("image missing; skipping VLM description")
            continue
        with metrics.timer("vlm"):
            response = describe_hit(llm, query, image_path, hit.metadata)
        if response.tokens_per_second is not None:
            metrics.record("vlm_tokens_per_second", response.tokens_per_second, unit="tokens/sec")
        if response.elapsed_seconds > 0:
            metrics.record("descriptions_per_minute", 60 / response.elapsed_seconds, unit="descriptions/min")
        print(response.text)

    print("\nLatency summary")
    for name, values in metrics.summary().items():
        print(f"{name}: mean={values['mean']:.1f} {values['unit']} count={int(values['count'])}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic search over saved security-camera events.")
    parser.add_argument("query", nargs="?", help="Natural-language query, for example: 'person with a package'")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--camera-id", default=None, help="Optional stream ID filter, for example: front_door")
    parser.add_argument("--config", default="configs/default.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    query_text = args.query or input("query> ").strip()
    run(query_text, args.top_k, args.config, args.camera_id)
