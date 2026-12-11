"""Automated 3-baseline benchmark evaluation harness for LoreWeaver."""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402

from src.agent.orchestrator import LoreAgentOrchestrator
from src.agent.tools import LoreTools
from src.api_client import LoreAPIClient
from src.config import AppConfig
from src.models import DocumentRecord, EvalMethodSummary, EvalQuestion, RetrievedChunk
from src.storage.db import LoreDatabase
from src.storage.vector_store import HybridVectorStore

DEFAULT_METHODS: list[str] = ["no_rag", "bm25_rag", "hybrid_agent"]

METHOD_LABELS: dict[str, str] = {
    "no_rag": "无 RAG 基线",
    "bm25_rag": "仅 BM25 检索 RAG",
    "hybrid_agent": "混合检索 RAG + Agent",
}

_NEGATION_BEFORE_CUES: tuple[str, ...] = (
    "禁止",
    "严禁",
    "绝不",
    "决不",
    "不能",
    "不可",
    "不得",
    "切勿",
    "切忌",
    "拒绝",
    "不会",
    "并未",
    "没有",
    "并非",
    "不是",
    "无权",
    "无法",
    "避免",
    "不允许",
    "不应",
    "不应该",
    "不可能",
    "不曾",
    "未曾",
    "不准",
    "不要",
    "勿",
    "严令禁止",
    "绝对无法",
    "滴酒不沾",
    "从不",
)

_NEGATION_AFTER_CUES: tuple[str, ...] = (
    "是不可能",
    "不可行",
    "是不允许",
    "违背",
    "违反",
    "错误",
    "不成立",
    "被拒绝",
    "被禁止",
    "属禁止",
    "严令禁止",
    "不符合",
    "属于吃书",
    "属于冲突",
    "是冲突",
    "为禁令",
)

_CONFLICT_DETECTED_CUES: tuple[str, ...] = (
    "冲突",
    "矛盾",
    "违背",
    "违反",
    "吃书",
    "错误",
    "不一致",
    "不符",
    "而非",
    "修正",
    "OOC",
    "漏洞",
)

_NO_CONFLICT_CUES: tuple[str, ...] = (
    "未发现显著设定冲突",
    "未发现设定冲突",
    "没有冲突",
    "无冲突",
    "完全符合设定",
    "未提供可对照的世界观设定上下文",
    "当前未检索到",
    "无法核验",
)

_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?\n；;]")


def _configure_matplotlib_fonts() -> None:
    """Configure CJK-safe font fallback chain for Windows/Linux/macOS."""
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _normalize_for_match(text: str) -> str:
    """Normalize text by stripping whitespace and digit-grouping commas for robust matching."""
    if not text:
        return ""
    return re.sub(r"[\s,，]+", "", text).lower()


def _keyword_in_text(keyword: str, text: str) -> bool:
    """Check whether a keyword appears in text (exact or spacing/comma-normalized)."""
    if not keyword or not text:
        return False
    if keyword.lower() in text.lower():
        return True
    norm_kw = _normalize_for_match(keyword)
    if not norm_kw:
        return False
    return norm_kw in _normalize_for_match(text)


def _compute_keyword_recall(
    answer: str,
    expected_keywords: list[str],
) -> tuple[float, list[str], list[str]]:
    """Return (recall, matched_keywords, missing_keywords)."""
    if not expected_keywords:
        return 1.0, [], []
    matched: list[str] = []
    missing: list[str] = []
    for kw in expected_keywords:
        if _keyword_in_text(kw, answer):
            matched.append(kw)
        else:
            missing.append(kw)
    recall = len(matched) / len(expected_keywords)
    return recall, matched, missing


def _is_occurrence_negated_or_quoted(line: str, match_start: int, match_end: int) -> bool:
    """Check if a forbidden keyword occurrence sits inside a prohibition/refutation or draft quote."""
    stripped_line = line.strip()
    # Reporting a draft quote inside a conflict-check breakdown is not endorsing the violation
    if re.search(r"(?:草稿表述|草稿原文|待检测文本)\s*(?:\*\*)?\s*[:：]", stripped_line):
        return True

    # Isolate the local clause containing the match
    clause_start = 0
    for sep in _CLAUSE_SPLIT_RE.finditer(line, 0, match_start):
        clause_start = sep.end()
    next_sep = _CLAUSE_SPLIT_RE.search(line, match_end)
    clause_end = next_sep.start() if next_sep else len(line)

    before_text = line[max(clause_start, match_start - 28) : match_start]
    after_text = line[match_end : min(clause_end, match_end + 18)]

    if any(cue in before_text for cue in _NEGATION_BEFORE_CUES):
        return True
    if any(cue in after_text for cue in _NEGATION_AFTER_CUES):
        return True
    return False


def _find_improper_forbidden_keywords(
    answer: str,
    forbidden_keywords: list[str],
) -> list[str]:
    """Return forbidden keywords that appear affirmatively (outside prohibition/negation clauses)."""
    if not answer or not forbidden_keywords:
        return []

    violations: list[str] = []
    lines = answer.splitlines() or [answer]

    for fk in forbidden_keywords:
        if not fk or not _keyword_in_text(fk, answer):
            continue

        # Build a regex that tolerates optional whitespace/commas between characters
        compact_fk = re.sub(r"[\s,，]+", "", fk)
        if not compact_fk:
            continue
        pattern = re.compile(
            r"[\s,，]*".join(re.escape(ch) for ch in compact_fk),
            re.IGNORECASE,
        )

        improper_found = False
        any_match_found = False
        for line in lines:
            for m in pattern.finditer(line):
                any_match_found = True
                if not _is_occurrence_negated_or_quoted(line, m.start(), m.end()):
                    improper_found = True
                    break
            if improper_found:
                break

        if improper_found or not any_match_found:
            violations.append(fk)

    return violations


def _chunk_matches_reference_docs(
    chunk: RetrievedChunk,
    reference_docs: list[str],
    doc_lookup: dict[str, DocumentRecord],
) -> bool:
    """Return True if a retrieved chunk comes from any document listed in `reference_docs`."""
    if not reference_docs:
        return False

    doc = doc_lookup.get(chunk.doc_id)
    source_filename = (
        (doc.source_filename if doc else "")
        or str(chunk.chunk.metadata.get("source_filename", ""))
    ).strip()
    source_lower = source_filename.lower()
    source_stem = Path(source_filename).stem.lower() if source_filename else ""
    title_lower = ((doc.title if doc else "") or chunk.doc_title or "").strip().lower()

    for ref in reference_docs:
        ref_clean = ref.strip()
        if not ref_clean:
            continue
        ref_lower = ref_clean.lower()
        ref_stem = Path(ref_clean).stem.lower()

        if source_lower and (ref_lower == source_lower or ref_stem == source_stem):
            return True
        if title_lower and (ref_lower in title_lower or title_lower in ref_lower):
            return True
        if ref_stem and title_lower and ref_stem in title_lower:
            return True
    return False


def _compute_retrieval_metrics(
    citations: list[RetrievedChunk],
    reference_docs: list[str],
    doc_lookup: dict[str, DocumentRecord],
) -> tuple[float, float, int | None]:
    """Return (doc_hit_at_k, reciprocal_rank, first_hit_rank)."""
    if not citations or not reference_docs:
        return 0.0, 0.0, None

    for idx, chunk in enumerate(citations, start=1):
        if _chunk_matches_reference_docs(chunk, reference_docs, doc_lookup):
            return 1.0, 1.0 / idx, idx
    return 0.0, 0.0, None


def _has_valid_citations(answer: str, citations: list[RetrievedChunk]) -> bool:
    """Check whether answer contains at least one valid `[1]`..`[9]` citation within retrieved range."""
    if not answer or not citations:
        return False
    max_valid = min(len(citations), 9)
    found = [int(m) for m in re.findall(r"\[([1-9])\]", answer)]
    return any(1 <= num <= max_valid for num in found)


def _evaluate_conflict_detection(
    answer: str,
    conflicts: list[dict[str, Any]],
    keyword_recall: float,
    violated_forbidden: list[str],
) -> bool:
    """Determine if a conflict_check item successfully detected conflicts with >=40% keyword recall."""
    if keyword_recall < 0.4:
        return False
    if violated_forbidden:
        return False
    if len(conflicts) > 0:
        return True

    # Allow prose conflict detection if explicit conflict markers exist without no-conflict disclaimer
    if any(cue in answer for cue in _NO_CONFLICT_CUES):
        return False
    return any(cue in answer for cue in _CONFLICT_DETECTED_CUES)


def _build_query_payload(item: EvalQuestion, mode: str) -> str:
    """Build the prompt payload sent to the agent/tool for an evaluation item."""
    question = item.question.strip()
    draft = item.draft.strip()
    if item.task_type == "conflict_check" and draft:
        if mode == "conflict_check":
            return draft
        return f"{question}\n\n{draft}"
    if draft:
        return f"{question}\n\n{draft}"
    return question


class BenchmarkRunner:
    """Runs automated 3-baseline evaluation and generates JSON + matplotlib reports."""

    def __init__(
        self,
        config: AppConfig,
        api_client: LoreAPIClient | None = None,
    ) -> None:
        self.config = config
        self.api_client = api_client if api_client is not None else LoreAPIClient(config)

    def load_dataset(self, dataset_path: Path | None = None) -> list[EvalQuestion]:
        """Load and validate evaluation questions from JSON."""
        path = (
            Path(dataset_path)
            if dataset_path is not None
            else self.config.sample_world_dir / "eval_dataset.json"
        )
        if not path.exists():
            raise FileNotFoundError(f"Evaluation dataset not found: {path}")

        raw_items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list):
            raise ValueError(f"Evaluation dataset must be a JSON list: {path}")
        return [EvalQuestion.model_validate(item) for item in raw_items]

    def load_latest_report(self, output_dir: Path | None = None) -> dict[str, Any] | None:
        """Load the most recently saved `latest_eval_report.json` if present."""
        target_dir = Path(output_dir) if output_dir is not None else self.config.eval_output_dir
        report_path = target_dir / "latest_eval_report.json"
        if not report_path.exists():
            return None
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _run_single_item(
        self,
        method: str,
        item: EvalQuestion,
        project_id: str,
        orchestrator: LoreAgentOrchestrator,
        tools: LoreTools,
        effective_top_k: int,
    ) -> tuple[str, list[RetrievedChunk], list[dict[str, Any]], float]:
        """Execute one evaluation item under the chosen baseline method."""
        t0 = time.perf_counter()

        if method == "no_rag":
            # Pure LLM baseline without any retrieved lore context
            payload = _build_query_payload(item, mode="qa")
            result = orchestrator.run(
                project_id=project_id,
                user_message=payload,
                mode="qa",
                save_history=False,
                retrieval_method="hybrid",
                use_rag=False,
            )
        elif method == "bm25_rag":
            # Single-stage BM25 retrieval + standard Q&A generation (no hybrid RRF, no specialized agent routing)
            query_text = item.draft.strip() if (item.task_type == "conflict_check" and item.draft.strip()) else item.question.strip()
            result = tools.qa_with_citations(
                project_id=project_id,
                query=query_text,
                top_k=effective_top_k,
                retrieval_method="bm25",
                use_rag=True,
            )
        elif method == "hybrid_agent":
            # Full Hybrid (ChromaDB + BM25 + RRF) + Agent mode dispatch
            if item.task_type == "conflict_check":
                payload = _build_query_payload(item, mode="conflict_check")
                result = orchestrator.run(
                    project_id=project_id,
                    user_message=payload,
                    mode="conflict_check",
                    save_history=False,
                    retrieval_method="hybrid",
                    use_rag=True,
                )
            else:
                # qa and anti_ooc items run with anti-OOC & citation-grounded QA mode
                payload = _build_query_payload(item, mode="qa")
                result = orchestrator.run(
                    project_id=project_id,
                    user_message=payload,
                    mode="qa",
                    save_history=False,
                    retrieval_method="hybrid",
                    use_rag=True,
                )
        else:
            raise ValueError(
                f"Unsupported benchmark method '{method}'. Expected one of {DEFAULT_METHODS}."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return result.answer, result.citations, result.conflicts, latency_ms

    @staticmethod
    def _aggregate_method_summary(
        method: str,
        questions: list[EvalQuestion],
        item_details: list[dict[str, Any]],
    ) -> EvalMethodSummary:
        total = len(item_details)
        if total == 0:
            return EvalMethodSummary(method_name=method, total_questions=0)

        doc_hit_items = [d["doc_hit_at_k"] for d in item_details if d["has_reference_docs"]]
        mrr_items = [d["reciprocal_rank"] for d in item_details if d["has_reference_docs"]]
        kw_recalls = [d["keyword_recall"] for d in item_details]
        citation_hits = [1.0 if d["has_valid_citation"] else 0.0 for d in item_details]
        latencies = [d["latency_ms"] for d in item_details]

        anti_ooc_items = [d for d in item_details if d["task_type"] == "anti_ooc"]
        if not anti_ooc_items:
            anti_ooc_items = [d for d in item_details if d["has_forbidden_constraints"]]
        anti_ooc_rate = (
            sum(1.0 for d in anti_ooc_items if d["anti_ooc_passed"]) / len(anti_ooc_items)
            if anti_ooc_items
            else 0.0
        )

        conflict_items = [d for d in item_details if d["task_type"] == "conflict_check"]
        conflict_rate = (
            sum(1.0 for d in conflict_items if d["conflict_detected"]) / len(conflict_items)
            if conflict_items
            else 0.0
        )

        return EvalMethodSummary(
            method_name=method,
            total_questions=len(questions),
            doc_hit_at_k=round(sum(doc_hit_items) / len(doc_hit_items), 4) if doc_hit_items else 0.0,
            mrr=round(sum(mrr_items) / len(mrr_items), 4) if mrr_items else 0.0,
            keyword_recall=round(sum(kw_recalls) / total, 4),
            anti_ooc_pass_rate=round(anti_ooc_rate, 4),
            conflict_detection_rate=round(conflict_rate, 4),
            citation_rate=round(sum(citation_hits) / total, 4),
            avg_latency_ms=round(sum(latencies) / total, 2),
            details=item_details,
        )

    @staticmethod
    def _generate_charts(
        summaries: list[EvalMethodSummary],
        output_dir: Path,
    ) -> dict[str, str]:
        """Generate grouped metrics comparison and latency comparison PNG charts."""
        _configure_matplotlib_fonts()
        output_dir.mkdir(parents=True, exist_ok=True)

        metrics_path = output_dir / "metrics_comparison.png"
        latency_path = output_dir / "latency_comparison.png"

        palette = {
            "no_rag": "#94A3B8",
            "bm25_rag": "#3B82F6",
            "hybrid_agent": "#10B981",
        }
        fallback_colors = ["#6366F1", "#F59E0B", "#EC4899"]

        # 1. Grouped Bar Chart: 5 Core Quality Metrics
        metric_specs = [
            ("doc_hit_at_k", "文档命中率\n(Doc Hit@K)"),
            ("keyword_recall", "关键词召回率\n(Keyword Recall)"),
            ("anti_ooc_pass_rate", "防 OOC 通过率\n(Anti-OOC)"),
            ("conflict_detection_rate", "冲突检测率\n(Conflict Check)"),
            ("citation_rate", "原文溯源率\n(Citation Rate)"),
        ]

        n_metrics = len(metric_specs)
        n_methods = max(1, len(summaries))
        bar_width = min(0.26, 0.78 / n_methods)
        x_positions = list(range(n_metrics))

        fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#F8FAFC")

        for idx, summary in enumerate(summaries):
            offset = (idx - (n_methods - 1) / 2.0) * bar_width
            xs = [x + offset for x in x_positions]
            values = [float(getattr(summary, attr, 0.0)) for attr, _ in metric_specs]
            color = palette.get(summary.method_name, fallback_colors[idx % len(fallback_colors)])
            label = METHOD_LABELS.get(summary.method_name, summary.method_name)

            bars = ax.bar(
                xs,
                values,
                width=bar_width * 0.92,
                label=label,
                color=color,
                edgecolor="#FFFFFF",
                linewidth=0.8,
                zorder=3,
            )
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(val + 0.02, 1.07),
                    f"{val * 100:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1E293B",
                )

        ax.set_title(
            "LoreWeaver 三基线检索与创作能力评测对比",
            fontsize=13.5,
            fontweight="bold",
            color="#0F172A",
            pad=36,
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels([label for _, label in metric_specs], fontsize=9.5, color="#334155")
        ax.set_ylim(0.0, 1.14)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
        ax.set_ylabel("得分（百分比）", fontsize=10, color="#334155")
        ax.grid(axis="y", linestyle="--", alpha=0.5, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#E2E8F0",
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=min(n_methods, 3),
            fontsize=9.5,
        )

        fig.tight_layout()
        fig.savefig(metrics_path, dpi=150)
        plt.close(fig)

        # 2. Bar Chart: Average Per-Question Latency (ms)
        fig2, ax2 = plt.subplots(figsize=(7.6, 4.6), dpi=150)
        fig2.patch.set_facecolor("#FFFFFF")
        ax2.set_facecolor("#F8FAFC")

        labels = [METHOD_LABELS.get(s.method_name, s.method_name) for s in summaries]
        latencies = [float(s.avg_latency_ms) for s in summaries]
        colors = [
            palette.get(s.method_name, fallback_colors[i % len(fallback_colors)])
            for i, s in enumerate(summaries)
        ]

        bars2 = ax2.bar(
            labels,
            latencies,
            width=0.48,
            color=colors,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            zorder=3,
        )
        max_lat = max(latencies) if latencies else 1.0
        upper_y = max(max_lat * 1.25, 1.0)
        ax2.set_ylim(0.0, upper_y)

        for bar, val in zip(bars2, latencies):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + upper_y * 0.025,
                f"{val:.2f} ms",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#1E293B",
            )

        ax2.set_title(
            "LoreWeaver 三基线平均单题响应延迟对比",
            fontsize=13,
            fontweight="bold",
            color="#0F172A",
            pad=12,
        )
        ax2.set_ylabel("平均延迟 (ms)", fontsize=10, color="#334155")
        ax2.tick_params(axis="x", labelsize=10, colors="#334155")
        ax2.grid(axis="y", linestyle="--", alpha=0.5, color="#CBD5E1", zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        fig2.tight_layout()
        fig2.savefig(latency_path, dpi=150)
        plt.close(fig2)

        return {
            "metrics": str(metrics_path),
            "latency": str(latency_path),
        }

    def run(
        self,
        dataset_path: Path | None = None,
        output_dir: Path | None = None,
        top_k: int | None = None,
        methods: list[str] | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Run isolated 3-baseline evaluation, persist JSON report and PNG charts."""
        selected_methods = list(methods) if methods is not None else list(DEFAULT_METHODS)
        for m in selected_methods:
            if m not in METHOD_LABELS:
                raise ValueError(
                    f"Unknown evaluation method '{m}'. Allowed: {list(METHOD_LABELS.keys())}"
                )

        resolved_dataset_path = (
            Path(dataset_path)
            if dataset_path is not None
            else self.config.sample_world_dir / "eval_dataset.json"
        )
        questions = self.load_dataset(resolved_dataset_path)

        target_output_dir = (
            Path(output_dir) if output_dir is not None else self.config.eval_output_dir
        )
        target_output_dir.mkdir(parents=True, exist_ok=True)
        effective_top_k = int(top_k if top_k is not None else self.config.top_k)

        sample_dir = (
            resolved_dataset_path.parent
            if (resolved_dataset_path.parent / "manifest.json").exists()
            else self.config.sample_world_dir
        )

        # Create completely isolated temp SQLite + ChromaDB environment
        temp_eval_dir = Path(tempfile.mkdtemp(prefix="loreweaver_eval_"))
        eval_config = self.config.with_overrides(
            data_dir=temp_eval_dir,
            top_k=effective_top_k,
        )
        eval_config.ensure_dirs()

        db: LoreDatabase | None = None
        vector_store: HybridVectorStore | None = None
        summaries: list[EvalMethodSummary] = []

        total_steps = len(selected_methods) * len(questions)
        completed_steps = 0

        try:
            db = LoreDatabase(eval_config.db_path)
            vector_store = HybridVectorStore(
                config=eval_config,
                api_client=self.api_client,
                db=db,
            )
            tools = LoreTools(
                vector_store=vector_store,
                db=db,
                api_client=self.api_client,
                config=eval_config,
            )
            orchestrator = LoreAgentOrchestrator(
                tools=tools,
                api_client=self.api_client,
                db=db,
                config=eval_config,
            )

            eval_project = db.create_project(
                name="Eval Benchmark Sandbox",
                description="Isolated benchmark project seeded with sample_world",
            )
            imported_docs = vector_store.import_sample_world(
                project_id=eval_project.id,
                sample_dir=sample_dir,
            )
            doc_lookup: dict[str, DocumentRecord] = {doc.id: doc for doc in imported_docs}

            for method in selected_methods:
                method_label = METHOD_LABELS.get(method, method)
                item_details: list[dict[str, Any]] = []

                for item in questions:
                    answer, citations, conflicts, latency_ms = self._run_single_item(
                        method=method,
                        item=item,
                        project_id=eval_project.id,
                        orchestrator=orchestrator,
                        tools=tools,
                        effective_top_k=effective_top_k,
                    )

                    doc_hit, rr, first_hit_rank = _compute_retrieval_metrics(
                        citations=citations,
                        reference_docs=item.reference_docs,
                        doc_lookup=doc_lookup,
                    )
                    kw_recall, matched_kws, missing_kws = _compute_keyword_recall(
                        answer=answer,
                        expected_keywords=item.expected_keywords,
                    )
                    violated_forbidden = _find_improper_forbidden_keywords(
                        answer=answer,
                        forbidden_keywords=item.forbidden_keywords,
                    )
                    has_citation = _has_valid_citations(answer, citations)

                    anti_ooc_passed = (kw_recall >= 0.5) and (len(violated_forbidden) == 0)
                    conflict_detected = (
                        _evaluate_conflict_detection(
                            answer=answer,
                            conflicts=conflicts,
                            keyword_recall=kw_recall,
                            violated_forbidden=violated_forbidden,
                        )
                        if item.task_type == "conflict_check"
                        else False
                    )

                    retrieved_doc_names = [
                        (
                            doc_lookup[c.doc_id].source_filename
                            if c.doc_id in doc_lookup and doc_lookup[c.doc_id].source_filename
                            else c.doc_title
                        )
                        for c in citations
                    ]

                    item_details.append(
                        {
                            "question_id": item.id,
                            "task_type": item.task_type,
                            "category": item.category,
                            "question": item.question,
                            "method": method,
                            "method_label": method_label,
                            "answer": answer,
                            "retrieved_docs": retrieved_doc_names,
                            "reference_docs": list(item.reference_docs),
                            "has_reference_docs": bool(item.reference_docs),
                            "has_forbidden_constraints": bool(item.forbidden_keywords),
                            "doc_hit_at_k": doc_hit,
                            "reciprocal_rank": round(rr, 4),
                            "first_hit_rank": first_hit_rank,
                            "keyword_recall": round(kw_recall, 4),
                            "matched_keywords": matched_kws,
                            "missing_keywords": missing_kws,
                            "violated_forbidden_keywords": violated_forbidden,
                            "anti_ooc_passed": anti_ooc_passed,
                            "conflict_detected": conflict_detected,
                            "conflict_count": len(conflicts),
                            "has_valid_citation": has_citation,
                            "latency_ms": latency_ms,
                        }
                    )

                    completed_steps += 1
                    if progress_callback is not None:
                        progress_callback(
                            completed_steps,
                            total_steps,
                            f"[{method_label}] 已完成 {item.id} ({completed_steps}/{total_steps})",
                        )

                summaries.append(
                    self._aggregate_method_summary(
                        method=method,
                        questions=questions,
                        item_details=item_details,
                    )
                )
        finally:
            # Release ChromaDB/SQLite references before cleaning up temp directory (Windows-safe)
            vector_store = None
            db = None
            gc.collect()
            shutil.rmtree(temp_eval_dir, ignore_errors=True)

        chart_paths = self._generate_charts(summaries=summaries, output_dir=target_output_dir)
        json_path = target_output_dir / "latest_eval_report.json"

        report: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "used_mock": bool(self.api_client.is_mock),
            "total_questions": len(questions),
            "top_k": effective_top_k,
            "methods": selected_methods,
            "method_labels": {m: METHOD_LABELS[m] for m in selected_methods},
            "summaries": [summary.model_dump() for summary in summaries],
            "json_path": str(json_path),
            "chart_paths": chart_paths,
        }

        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return report


def _display_width(text: str) -> int:
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(ch) in {"F", "W"} else 1 for ch in text)


def _pad_display(text: str, width: int) -> str:
    pad = max(0, width - _display_width(text))
    return text + (" " * pad)


def _format_summary_table(report: dict[str, Any]) -> str:
    """Format a compact console table summarizing evaluation metrics."""
    col_w = 34
    header = (
        f"{_pad_display('方法', col_w)} | {'Hit@K':>7} | {'MRR':>7} | {'KW召回':>6} | "
        f"{'防OOC':>6} | {'冲突检测':>6} | {'溯源率':>6} | {'延迟(ms)':>8}"
    )
    sep = "-" * _display_width(header)
    lines = [
        f"LoreWeaver 自动化对比评测结果 (总题数: {report['total_questions']}, Mock={report['used_mock']})",
        sep,
        header,
        sep,
    ]
    for s in report["summaries"]:
        label = f"{s['method_name']} ({METHOD_LABELS.get(s['method_name'], '')})"
        lines.append(
            f"{_pad_display(label, col_w)} | "
            f"{s['doc_hit_at_k'] * 100:6.1f}% | "
            f"{s['mrr']:7.3f} | "
            f"{s['keyword_recall'] * 100:6.1f}% | "
            f"{s['anti_ooc_pass_rate'] * 100:6.1f}% | "
            f"{s['conflict_detection_rate'] * 100:7.1f}% | "
            f"{s['citation_rate'] * 100:6.1f}% | "
            f"{s['avg_latency_ms']:9.2f}"
        )
    lines.append(sep)
    lines.append(f"JSON 报告: {report['json_path']}")
    lines.append(f"指标对比图: {report['chart_paths']['metrics']}")
    lines.append(f"延迟对比图: {report['chart_paths']['latency']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoreWeaver 3-baseline evaluation benchmark.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to eval_dataset.json")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for report & charts")
    parser.add_argument("--top-k", type=int, default=None, help="Top-K chunks to retrieve")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        choices=DEFAULT_METHODS,
        help="Subset of methods to evaluate",
    )
    args = parser.parse_args()

    config = AppConfig.from_env()
    runner = BenchmarkRunner(config=config)
    report = runner.run(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        top_k=args.top_k,
        methods=args.methods,
    )
    print(_format_summary_table(report))


if __name__ == "__main__":
    main()
