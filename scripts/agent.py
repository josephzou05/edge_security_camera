from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.embedding import ClipEmbedder
from src.llm import LLMClient, create_llm_client
from src.metrics import MetricsRecorder
from src.vectordb import EventVectorDB, SearchHit


def notify(decision: dict[str, Any], event: SearchHit) -> None:
    print(f"NOTIFY: {decision.get('reason', 'no reason')} event={event.id}")


def ignore(decision: dict[str, Any], event: SearchHit) -> None:
    print(f"IGNORE: {decision.get('reason', 'no reason')} event={event.id}")


def _decision_prompt(rule: str, event: SearchHit, context: list[SearchHit]) -> str:
    context_rows = [
        {
            "id": hit.id,
            "distance": hit.distance,
            "metadata": hit.metadata,
        }
        for hit in context
    ]
    return (
        "You are an edge security-camera decision agent.\n"
        "Return only JSON with keys: risk, action, reason.\n"
        "action must be either notify or ignore.\n"
        f"User rule: {rule}\n"
        f"Current event: {json.dumps({'id': event.id, 'metadata': event.metadata}, sort_keys=True)}\n"
        f"Similar previous events: {json.dumps(context_rows, sort_keys=True)}\n"
    )


def decide(rule: str, event: SearchHit, context: list[SearchHit], client: LLMClient) -> tuple[dict[str, Any], float | None, float]:
    image_path = event.metadata.get("image_path")
    response = client.generate(
        _decision_prompt(rule, event, context),
        image_path=str(image_path) if image_path and Path(str(image_path)).exists() else None,
        format_json=True,
    )
    try:
        parsed = json.loads(response.text)
    except json.JSONDecodeError:
        parsed = {"risk": "unknown", "action": "notify", "reason": response.text}

    action = parsed.get("action")
    if action not in {"notify", "ignore"}:
        parsed["action"] = "notify"
        parsed["reason"] = f"Invalid action from model; original response: {response.text}"
    return parsed, response.tokens_per_second, response.elapsed_seconds


def run(rule: str, config_path: str, top_k: int, camera_id: str | None = None) -> None:
    config = load_config(config_path)
    metrics = MetricsRecorder(Path(config.paths.benchmarks) / "agent.csv")
    vectordb = EventVectorDB(config.vectordb.path, config.vectordb.collection)
    latest = vectordb.latest(limit=1, where={"camera_id": camera_id} if camera_id else None)
    if not latest:
        print("No events found.")
        return

    current = latest[0]
    embedder = ClipEmbedder(config.embedding.model_name, config.embedding.pretrained, config.embedding.device)
    query_text = f"{rule} {current.metadata.get('class', '')}"
    with metrics.timer("text_embedding"):
        embedding = embedder.embed_text(query_text)
    with metrics.timer("chroma_query"):
        context = [
            hit
            for hit in vectordb.search(
                embedding.vector,
                top_k=top_k,
                where={"camera_id": camera_id} if camera_id else None,
            )
            if hit.id != current.id
        ]
    client = create_llm_client(config)
    with metrics.timer("llm_decision"):
        decision, tokens_per_second, elapsed_seconds = decide(rule, current, context, client)
    if tokens_per_second is not None:
        metrics.record("llm_tokens_per_second", tokens_per_second, unit="tokens/sec")
    if elapsed_seconds > 0:
        metrics.record("decisions_per_minute", 60 / elapsed_seconds, unit="decisions/min")

    if decision["action"] == "notify":
        notify(decision, current)
    else:
        ignore(decision, current)
    print(json.dumps(decision, indent=2, sort_keys=True))
    print("\nBenchmark summary")
    for name, values in metrics.summary().items():
        print(f"{name}: mean={values['mean']:.1f} {values['unit']} count={int(values['count'])}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the latest event against a natural-language rule.")
    parser.add_argument("--rule", default="Notify me when someone delivers a package.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--camera-id", default=None, help="Optional stream ID filter, for example: front_door")
    parser.add_argument("--config", default="configs/default.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.rule, args.config, args.top_k, args.camera_id)
