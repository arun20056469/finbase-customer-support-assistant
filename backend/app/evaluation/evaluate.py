"""RAG evaluation: retrieval metrics, answer metrics and configuration comparison."""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.config import BASE_DIR, Settings, get_settings
from app.services.embeddings import get_embedding_service
from app.services.retriever import Retriever
from app.services.vector_store import VectorStore

logger = logging.getLogger("finbase.evaluation")
EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / "test_questions.json"
RESULTS_FILE = EVAL_DIR / "results.json"
ANSWER_RESULTS_FILE = EVAL_DIR / "answer_results.json"


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def make_settings(tmp_dir: Path, **overrides) -> Settings:
    data = get_settings().model_dump()
    data.update(
        {
            "vector_db_path": str(tmp_dir),
            "collection_name": "eval_collection",
            "log_level": "WARNING",
        }
    )
    data.update(overrides)
    return Settings(**data)


def evaluate_retrieval_config(questions: list[dict], label: str, **overrides) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="finbase_eval_"))
    try:
        settings = make_settings(tmp, **overrides)
        store = VectorStore(settings)
        store.index_documents(force=True)
        retriever = Retriever(store, settings)
        k = settings.top_k

        precisions, recalls, reciprocal_ranks = [], [], []
        source_hits, section_hits, abstentions = 0, 0, 0
        source_chunk_totals: dict[str, int] = {}
        per_question = []

        for q in questions:
            chunks = retriever.retrieve(q["question"], top_k=k)
            if q["unanswerable"]:
                success = len(chunks) == 0
                abstentions += int(success)
                per_question.append(
                    {"id": q["id"], "question": q["question"], "retrieved": [c.metadata["source"] for c in chunks], "abstained": success}
                )
                continue

            expected_source = q["expected_source"]
            relevant = [i for i, c in enumerate(chunks, start=1) if c.metadata.get("source") == expected_source]
            precision = len(relevant) / len(chunks) if chunks else 0.0
            # Recall@K against all indexed chunks from the expected source is only meaningful
            # with a labelled chunk-level ground truth; we use source-coverage as a proxy and
            # report it explicitly as "source_recall@k".
            if expected_source not in source_chunk_totals:
                source_chunk_totals[expected_source] = len(
                    store.collection.get(where={"source": expected_source}, include=[])["ids"]
                )
            total_source_chunks = source_chunk_totals[expected_source]
            recall = len(relevant) / total_source_chunks if total_source_chunks else 0.0
            rr = 1.0 / relevant[0] if relevant else 0.0
            precisions.append(precision)
            recalls.append(recall)
            reciprocal_ranks.append(rr)
            source_hits += int(bool(relevant))
            section_hits += int(
                any(
                    q["expected_section"].split(":")[0].strip() in str(c.metadata.get("section", ""))
                    and expected_source == c.metadata.get("source")
                    for c in chunks
                )
            )
            per_question.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "expected_source": expected_source,
                    "retrieved_sources": [c.metadata["source"] for c in chunks],
                    "precision": round(precision, 3),
                    "source_recall": round(recall, 3),
                    "rr": round(rr, 3),
                    "best_similarity": round(chunks[0].similarity, 4) if chunks else 0.0,
                }
            )

        answerable = len(questions) - sum(1 for q in questions if q["unanswerable"])
        unanswerable = len(questions) - answerable
        return {
            "label": label,
            "config": {k: v for k, v in overrides.items()},
            "chunks_indexed": store.count(),
            "precision_at_k": round(statistics.mean(precisions), 4) if precisions else 0.0,
            "source_recall_at_k": round(statistics.mean(recalls), 4) if recalls else 0.0,
            "mrr": round(statistics.mean(reciprocal_ranks), 4) if reciprocal_ranks else 0.0,
            "source_hit_rate": round(source_hits / answerable, 4) if answerable else 0.0,
            "section_hit_rate": round(section_hits / answerable, 4) if answerable else 0.0,
            "abstention_rate": round(abstentions / unanswerable, 4) if unanswerable else 0.0,
            "per_question": per_question,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_retrieval_grid() -> dict:
    questions = load_questions()
    # Cache embeddings across configurations so only chunk-size/overlap changes re-embed.
    embedder = get_embedding_service()
    original_encode = embedder.encode
    cache: dict[tuple[str, ...], list[list[float]]] = {}

    def cached_encode(texts, *args, **kwargs):
        key = tuple(texts)
        if key not in cache:
            cache[key] = original_encode(texts, *args, **kwargs)
        return cache[key]

    embedder.encode = cached_encode
    configs = [
        ("baseline (700/120, top4, hybrid)", {}),
        ("chunk 500 / overlap 100", {"chunk_size": 500, "chunk_overlap": 100}),
        ("chunk 1000 / overlap 150", {"chunk_size": 1000, "chunk_overlap": 150}),
        ("top_k=3", {"top_k": 3}),
        ("top_k=5", {"top_k": 5}),
        ("vector only (no hybrid)", {"use_hybrid_search": False}),
        ("threshold 0.45", {"relevance_threshold": 0.45}),
        ("threshold 0.25", {"relevance_threshold": 0.25}),
        ("hybrid alpha 0.85", {"hybrid_alpha": 0.85}),
    ]
    results = []
    for label, overrides in configs:
        res = evaluate_retrieval_config(questions, label, **overrides)
        results.append(res)
        logger.info(
            "%s -> P@K=%.3f MRR=%.3f source_hit=%.3f abstain=%.3f",
            label, res["precision_at_k"], res["mrr"], res["source_hit_rate"], res["abstention_rate"],
        )
    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "num_questions": len(questions),
        "answerable": sum(1 for q in questions if not q["unanswerable"]),
        "unanswerable": sum(1 for q in questions if q["unanswerable"]),
        "metrics_note": "Precision@K = fraction of retrieved chunks from the expected PDF; source_recall_at_k = fraction of all chunks of that PDF retrieved; MRR = reciprocal rank of first chunk from expected PDF.",
        "configs": results,
    }
    RESULTS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _fact_present(fact: str, answer: str) -> bool:
    """Rubric check tolerant of pluralisation, parentheticals and word order."""
    def norm(text: str) -> str:
        text = text.lower().replace("(", " ").replace(")", " ")
        text = re.sub(r"\s+of\s+", " ", text)
        return " ".join(w.rstrip("s") if len(w) > 3 else w for w in re.findall(r"[\w₹%.:,]+", text))

    fact_norm, answer_norm = norm(fact), norm(answer)
    if fact_norm in answer_norm:
        return True
    tokens = fact_norm.split()
    return len(tokens) >= 2 and all(tok in answer_norm for tok in tokens)


def run_answer_evaluation() -> dict:
    """Evaluate full pipeline answers with the same rubric used in the README."""
    from app.routes.chat import run_rag_pipeline
    from app.services.vector_store import VectorStore

    VectorStore().index_documents()
    questions = load_questions()
    rows = []
    for q in questions:
        resp = run_rag_pipeline(q["question"])
        answer_lower = resp.answer.lower()
        if q["unanswerable"]:
            correct = not resp.grounded
            citation_ok = len(resp.sources) == 0
        else:
            facts_ok = all(_fact_present(fact, resp.answer) for fact in q["required_facts"])
            correct = facts_ok and resp.grounded
            citation_ok = any(s.document == q["expected_source"] for s in resp.sources)
        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "expected_source": q["expected_source"],
                "expected_answer": q["expected_answer"],
                "actual_answer": resp.answer,
                "grounded": resp.grounded,
                "sources": [f"{s.document} §{s.section} p.{s.page}" for s in resp.sources],
                "correct": correct,
                "citation_accurate": citation_ok,
                "mode": resp.mode,
                "confidence": resp.confidence,
                "latency_ms": resp.latency_ms,
            }
        )
    total = len(rows)
    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "mode": rows[0]["mode"] if rows else get_settings().llm_provider,
        "num_questions": total,
        "answer_correctness": round(sum(r["correct"] for r in rows) / total, 4),
        "groundedness": round(sum(r["grounded"] for r in rows if r["expected_source"]) / max(1, sum(1 for r in rows if r["expected_source"])), 4),
        "citation_accuracy": round(sum(r["citation_accurate"] for r in rows) / total, 4),
        "hallucination_rate": round(sum(1 for r in rows if r["expected_source"] and not r["grounded"]) / max(1, sum(1 for r in rows if r["expected_source"])), 4),
        "average_latency_ms": int(statistics.mean(r["latency_ms"] for r in rows)),
        "rows": rows,
    }
    ANSWER_RESULTS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def write_markdown(retrieval: dict | None, answers: dict | None) -> None:
    lines = ["# Evaluation Results", ""]
    if retrieval:
        lines += [
            f"Evaluated at {retrieval['evaluated_at']} — {retrieval['num_questions']} questions "
            f"({retrieval['answerable']} answerable, {retrieval['unanswerable']} unanswerable).",
            "",
            "| Configuration | Precision@K | Source Recall@K | MRR | Source Hit | Section Hit | Abstention |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for c in retrieval["configs"]:
            lines.append(
                f"| {c['label']} | {c['precision_at_k']:.3f} | {c['source_recall_at_k']:.3f} | "
                f"{c['mrr']:.3f} | {c['source_hit_rate']:.3f} | {c['section_hit_rate']:.3f} | "
                f"{c['abstention_rate']:.3f} |"
            )
        lines.append("")
    if answers:
        lines += [
            "## Answer Evaluation",
            "",
            f"- Answer correctness: **{answers['answer_correctness']:.1%}**",
            f"- Groundedness: **{answers['groundedness']:.1%}**",
            f"- Citation accuracy: **{answers['citation_accuracy']:.1%}**",
            f"- Hallucination rate: **{answers['hallucination_rate']:.1%}**",
            f"- Average latency: **{answers['average_latency_ms']} ms**",
            "",
            "| ID | Question | Correct | Citation OK | Sources |",
            "|---|---|---|---|---|",
        ]
        for r in answers["rows"]:
            lines.append(
                f"| {r['id']} | {r['question']} | {'✅' if r['correct'] else '❌'} | "
                f"{'✅' if r['citation_accurate'] else '❌'} | {', '.join(r['sources'][:2]) or '—'} |"
            )
    (EVAL_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    public_report = BASE_DIR.parent / "frontend" / "public" / "evaluation" / "report.json"
    public_report.parent.mkdir(parents=True, exist_ok=True)
    public_report.write_text(
        json.dumps({"retrieval": retrieval, "answers": answers}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["retrieval", "answers", "both"], default="retrieval")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    retrieval = run_retrieval_grid() if args.mode in {"retrieval", "both"} else None
    answers = run_answer_evaluation() if args.mode in {"answers", "both"} else None
    write_markdown(retrieval, answers)
    print("Evaluation complete. Results written to", EVAL_DIR)


if __name__ == "__main__":
    main()
