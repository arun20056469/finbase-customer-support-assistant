"""Render the architecture diagram to architecture.png using matplotlib."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
NAVY = "#0b1f3a"
BLUE = "#1557b0"
TEAL = "#0d9488"
GOLD = "#d9a441"
LIGHT = "#eef5ff"


def box(ax, x, y, w, h, title, subtitle="", color=NAVY, fill="#ffffff"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.6, edgecolor=color, facecolor=fill,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * (0.62 if subtitle else 0.5), title,
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=color)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.3, subtitle,
                ha="center", va="center", fontsize=7.6, color="#43556e")


def arrow(ax, x1, y1, x2, y2, color=BLUE, style="-|>", lw=1.7, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=13, color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


def main() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 8.4), dpi=160)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fbff")
    ax.set_facecolor("#f8fbff")

    ax.text(7.75, 8.05, "FinBase RAG Customer Support Assistant — System Architecture",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color=NAVY)
    ax.text(7.75, 7.72, "Offline ingestion builds a persistent, hash-versioned index · Runtime queries retrieve, gate, generate and cite",
            ha="center", va="center", fontsize=9, color="#5f7188")

    # Ingestion lane
    ax.add_patch(FancyBboxPatch((0.3, 4.55), 14.9, 2.85,
                                boxstyle="round,pad=0.08,rounding_size=0.16",
                                facecolor="#eaf2fc", edgecolor="#b8d2f2", linewidth=1.2))
    ax.text(0.6, 7.08, "A · OFFLINE DOCUMENT INGESTION", fontsize=10, fontweight="bold", color=BLUE)
    box(ax, 0.6, 5.35, 1.85, 1.15, "6 FinBase PDFs", "FD · UPI · Cards\nSavings · Loans · KYC", NAVY)
    box(ax, 2.85, 5.35, 2.05, 1.15, "PyMuPDF Loader", "Pages + table-to-\nfield/value text", NAVY)
    box(ax, 5.30, 5.35, 2.15, 1.15, "Preprocessing", "₹ repair, headings,\nnumbers preserved", NAVY)
    box(ax, 7.85, 5.35, 2.15, 1.15, "Section Chunking", "700 chars / 120 overlap\n+ source metadata", NAVY)
    box(ax, 10.40, 5.35, 2.0, 1.15, "Embeddings", "all-MiniLM-L6-v2\nONNX · 384 dims", TEAL)
    box(ax, 12.80, 5.35, 2.0, 1.15, "ChromaDB", "Persistent cosine\nvector store", TEAL, "#e6f7f3")
    box(ax, 10.40, 4.72, 2.0, 0.48, "SHA-256 manifest", "incremental re-index", GOLD, "#fff8e8")
    for a, b in [(2.45, 2.85), (4.90, 5.30), (7.45, 7.85), (10.0, 10.40), (12.40, 12.80)]:
        arrow(ax, a, 5.92, b, 5.92)
    arrow(ax, 11.40, 4.72, 13.30, 5.35, color=GOLD, style="-|>", rad=-0.15)

    # Query lane
    ax.add_patch(FancyBboxPatch((0.3, 0.35), 14.9, 3.85,
                                boxstyle="round,pad=0.08,rounding_size=0.16",
                                facecolor="#eefaf7", edgecolor="#b8e2d8", linewidth=1.2))
    ax.text(0.6, 3.87, "B · CUSTOMER QUERY FLOW", fontsize=10, fontweight="bold", color=TEAL)
    box(ax, 0.6, 1.55, 1.85, 1.15, "React Support UI", "Chat, follow-ups,\nsource cards", NAVY)
    box(ax, 2.85, 1.55, 1.85, 1.15, "FastAPI", "POST /api/chat\nCORS · rate limit", NAVY)
    box(ax, 5.10, 1.55, 2.0, 1.15, "Memory + Rewrite", "Session context →\nstandalone query", NAVY)
    box(ax, 7.50, 1.55, 1.95, 1.15, "Hybrid Retriever", "Cosine + BM25\n+ category boost", BLUE)
    box(ax, 9.85, 2.60, 1.85, 0.95, "Relevance Gate", "threshold check", GOLD, "#fff8e8")
    box(ax, 9.85, 1.20, 1.85, 0.95, "Abstention", "No supporting\npolicy found", "#b45309", "#fff4e5")
    box(ax, 12.10, 2.60, 2.6, 0.95, "Grounded LLM", "Gemini · temp 0 · context only", BLUE)
    box(ax, 12.10, 1.20, 2.6, 0.95, "Backend Citations", "Answer + PDF / section / page", TEAL, "#e6f7f3")

    for a, b in [(2.45, 2.85), (4.70, 5.10), (7.10, 7.50)]:
        arrow(ax, a, 2.12, b, 2.12)
    arrow(ax, 9.45, 2.12, 9.85, 3.05, color=GOLD)
    arrow(ax, 9.45, 2.12, 9.85, 1.65, color="#b45309", rad=0.2)
    arrow(ax, 11.70, 3.05, 12.10, 3.05)
    arrow(ax, 13.40, 2.60, 13.40, 2.15)
    arrow(ax, 12.10, 1.65, 4.70, 1.65, color=TEAL, lw=1.5, rad=0.12)
    arrow(ax, 13.80, 4.55, 8.45, 2.70, color=TEAL, style="-|>", lw=1.6, rad=0.1)

    ax.text(7.75, 0.50, "Evaluation: 32-question answer key · Precision@K, Recall@K, MRR, answer correctness, groundedness, citation accuracy, abstention",
            ha="center", va="center", fontsize=8.5, color="#43556e", style="italic")

    out = ROOT / "architecture.png"
    plt.tight_layout()
    plt.savefig(out, dpi=160, bbox_inches="tight")
    print("Wrote", out)


if __name__ == "__main__":
    main()
