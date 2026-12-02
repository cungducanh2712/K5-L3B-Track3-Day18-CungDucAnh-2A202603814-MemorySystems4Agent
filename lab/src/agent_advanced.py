from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", reply_text)

        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary_text = str(ctx.get("summary", ""))
        recent_messages = ctx.get("messages", [])
        recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in recent_messages)  # type: ignore[union-attr]
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        fields = self.profile_store.read_fields(user_id)
        lowered = message.casefold()

        asked_fields: list[str] = []
        if any(k in lowered for k in ("tên", "là ai", "tóm tắt")):
            asked_fields.append("name")
        if any(k in lowered for k in ("ở đâu", "nơi ở", "đang sống", "còn ở")):
            asked_fields.append("location")
        if any(k in lowered for k in ("nghề", "làm nghề gì", "công việc")):
            asked_fields.append("profession")
        if any(k in lowered for k in ("style", "kiểu trả lời", "trả lời mình thích")):
            asked_fields.append("response_style")
        if any(k in lowered for k in ("mối quan tâm", "quan tâm chính", "tóm tắt")):
            asked_fields.append("interests")
        if any(k in lowered for k in ("đồ uống", "uống")):
            asked_fields.append("favorite_drink")
        if any(k in lowered for k in ("món ăn", "ăn")):
            asked_fields.append("favorite_food")
        if any(k in lowered for k in ("nuôi", "con gì", "thú cưng")):
            asked_fields.append("pet")

        if asked_fields:
            labels = {
                "name": "Tên",
                "location": "Nơi ở hiện tại",
                "profession": "Nghề nghiệp hiện tại",
                "response_style": "Style trả lời",
                "interests": "Mối quan tâm",
                "favorite_drink": "Đồ uống yêu thích",
                "favorite_food": "Món ăn yêu thích",
                "pet": "Thú cưng",
            }
            answers = [f"- {labels[k]}: {fields[k]}" for k in dict.fromkeys(asked_fields) if k in fields]
            if answers:
                return "\n".join(answers)
            return "Mình chưa có thông tin đó trong hồ sơ."

        if "?" in message:
            return "Mình chưa có thông tin cụ thể cho câu hỏi này."
        return "Đã ghi nhận và cập nhật hồ sơ."

    def _maybe_build_langchain_agent(self):
        """Optional live mode builder (unused in offline core)."""

        return build_chat_model(self.config.model)
