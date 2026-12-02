from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the deterministic offline agent response and token accounting."""

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _offline_answer_from_session(self, messages: list[dict[str, str]], message: str) -> str:
        facts: dict[str, str] = {}
        for msg in messages[:-1]:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))

        lowered = message.casefold()
        parts: list[str] = []
        if any(k in lowered for k in ("tên", "là ai")) and "name" in facts:
            parts.append(f"Tên: {facts['name']}")
        if any(k in lowered for k in ("ở đâu", "nơi ở", "sống")) and "location" in facts:
            parts.append(f"Nơi ở: {facts['location']}")
        if any(k in lowered for k in ("nghề", "làm gì", "công việc")) and "profession" in facts:
            parts.append(f"Nghề nghiệp: {facts['profession']}")
        if any(k in lowered for k in ("style", "trả lời")) and "response_style" in facts:
            parts.append(f"Style: {facts['response_style']}")
        if any(k in lowered for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
            parts.append(f"Đồ uống: {facts['favorite_drink']}")
        if any(k in lowered for k in ("món ăn", "ăn")) and "favorite_food" in facts:
            parts.append(f"Món ăn: {facts['favorite_food']}")
        if any(k in lowered for k in ("nuôi", "con gì", "thú cưng")) and "pet" in facts:
            parts.append(f"Thú cưng: {facts['pet']}")
        if any(k in lowered for k in ("quan tâm", "thích")) and "interests" in facts:
            parts.append(f"Quan tâm: {facts['interests']}")

        if parts:
            return "; ".join(parts) + "."
        if "?" in message or any(k in lowered for k in ("gì", "đâu", "nào", "nhắc lại", "có biết")):
            return "Mình chưa có thông tin đó trong phiên hội thoại hiện tại."
        return "Đã ghi nhận trong phiên hiện tại."

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in session.messages)
        reply_text = self._offline_answer_from_session(session.messages, message)

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional live mode builder (unused in offline core)."""

        return build_chat_model(self.config.model)
