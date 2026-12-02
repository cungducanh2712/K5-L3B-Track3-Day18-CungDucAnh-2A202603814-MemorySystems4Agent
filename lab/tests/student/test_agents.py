from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline config for student tests."""

    root = Path(__file__).resolve().parents[3]
    base_cfg = load_config(root)
    return replace(
        base_cfg,
        state_dir=tmp_path,
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("student_a") == ""
    assert store.file_size("student_a") == 0

    initial = "Tên: An\nNơi ở: Hà Nội\nGhi chú: từng học ở Hà Nội\n"
    written_path = store.write_text("student_a", initial)
    assert written_path.exists()
    assert store.read_text("student_a") == initial
    assert store.file_size("student_a") == len(initial.encode("utf-8"))

    assert store.edit_text("student_a", "Hà Nội", "Huế") is True
    assert store.read_text("student_a") == "Tên: An\nNơi ở: Huế\nGhi chú: từng học ở Hà Nội\n"
    assert store.edit_text("student_a", "Không tồn tại", "X") is False

    store.write_text("student_b", "Tên: Bình\n")
    assert "Bình" not in store.read_text("student_a")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and early facts."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Bảo Trâm.")
    for idx in range(6):
        manager.append("t1", "user", f"Đoạn hội thoại dài để kiểm tra nén bộ nhớ số {idx}. " * 8)

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") > 0
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert len(ctx["messages"]) == 2
    assert "số 5." in ctx["messages"][-1]["content"]
    assert "bảo trâm" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("t2") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across instances/sessions (and updates facts), while baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Hải Đăng. Mình đang sống ở Cần Thơ. Mình làm data engineer."
    baseline.reply("u1", "session_1", intro)
    advanced.reply("u1", "session_1", intro)

    restarted_adv = AdvancedAgent(cfg, force_offline=True)
    base_ans = _norm(baseline.reply("u1", "session_2", "Mình tên gì, ở đâu và làm nghề gì?")["response"])
    adv_ans = _norm(restarted_adv.reply("u1", "session_2", "Mình tên gì, ở đâu và làm nghề gì?")["response"])

    assert "hải đăng" not in base_ans and "cần thơ" not in base_ans
    assert baseline.memory_file_size("u1") == 0
    assert "hải đăng" in adv_ans and "cần thơ" in adv_ans and "data engineer" in adv_ans

    # Verify correction overwrites old location
    restarted_adv.reply("u1", "session_2", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Đà Lạt.")
    updated_ans = _norm(restarted_adv.reply("u1", "session_3", "Hiện tại mình đang ở đâu?")["response"])
    assert "đà lạt" in updated_ans
    assert "cần thơ" not in updated_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = f"Bối cảnh hệ thống phân tán và đo lường bộ nhớ agent lần {idx}. " * 10
        baseline.reply("bench_user", "long_thread", turn)
        advanced.reply("bench_user", "long_thread", turn)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")
