from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0, 0.5, or 1.0 depending on how many expected facts appear in answer."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0, 5] for offline mode.

    Formula:
    - 3.5 * recall_points(answer, expected)
    - +1.0 if answer is non-empty and not a generic unknown-info fallback
    - +0.5 if len(answer.strip()) is concisely between 10 and 300 characters
    """

    recall = recall_points(answer, expected)
    cleaned = (answer or "").strip()
    is_informative = bool(cleaned) and not cleaned.casefold().startswith(
        ("mình chưa có thông tin", "không biết")
    )
    completeness = 1.0 if is_informative else 0.0
    conciseness = 0.5 if 10 <= len(cleaned) <= 300 else 0.0
    return round(min(5.0, 3.5 * recall + completeness + conciseness), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using fresh recall threads."""

    initial_sizes: dict[str, int] = {}
    all_users: set[str] = set()
    all_threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        if user_id not in initial_sizes:
            initial_sizes[user_id] = int(agent.memory_file_size(user_id))
        all_users.add(user_id)

        train_thread = f"{agent_name}-{conv_id}-train-{conv_idx}"
        all_threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}-{conv_id}-recall-{conv_idx}-{q_idx}"
            all_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", ""))
            expected = [str(x) for x in item.get("expected_contains", [])]
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(int(agent.token_usage(t)) for t in all_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(t)) for t in all_threads)
    compactions = sum(int(agent.compaction_count(t)) for t in all_threads)
    memory_growth_bytes = sum(
        max(0, int(agent.memory_file_size(u)) - initial_sizes[u]) for u in all_users
    )
    avg_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
    avg_quality = round(sum(qualities) / len(qualities), 4) if qualities else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.4f}",
            f"{r.response_quality:.4f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    with tempfile.TemporaryDirectory() as base_tmp, tempfile.TemporaryDirectory() as adv_tmp:
        base_cfg = replace(config, state_dir=Path(base_tmp))
        adv_cfg = replace(config, state_dir=Path(adv_tmp))
        baseline = BaselineAgent(base_cfg, force_offline=True)
        advanced = AdvancedAgent(adv_cfg, force_offline=True)
        return [
            run_agent_benchmark("Baseline", baseline, conversations, base_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, adv_cfg),
        ]


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites."""

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print("### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)")
    print(format_rows(_run_suite(standard, config)))
    print()
    print("### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)")
    print(format_rows(_run_suite(stress, config)))


if __name__ == "__main__":
    main()
