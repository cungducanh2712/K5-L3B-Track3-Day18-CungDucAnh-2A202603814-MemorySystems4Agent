from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_QUESTION_CUES = (
    "?",
    "phải không",
    "là gì",
    "tên gì",
    "nghề gì",
    "ở đâu",
    "con gì",
    "như thế nào",
    "có biết",
    "có sống ở",
    "có ở ",
    "đâu mới là",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` markdown profiles."""

    root_dir: Path

    def _safe_user_dir_name(self, user_id: str) -> str:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        raw = user_id.strip()
        if raw in {".", ".."} or any(sep in raw for sep in ("/", "\\", "..", ":")):
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", raw)
        if sanitized != raw:
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            sanitized = f"{sanitized}_{digest}"
        return sanitized

    def path_for(self, user_id: str) -> Path:
        safe_name = self._safe_user_dir_name(user_id)
        root_resolved = self.root_dir.resolve()
        candidate = (root_resolved / safe_name / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Path escapes profile root: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_fields(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **key**: value` entries from `User.md`."""

        text = self.read_text(user_id)
        fields: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+\*\*([a-z_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                key, value = match.group(1), match.group(2).strip()
                if value:
                    fields[key] = value
        return fields

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Merge extracted facts into `User.md` using structured key-value lines."""

        if not updates:
            return None
        current = self.read_fields(user_id)
        for key, value in updates.items():
            cleaned = normalize_text(value)
            if not cleaned:
                continue
            if key == "interests" and key in current:
                existing_items = [x.strip() for x in current[key].split(",") if x.strip()]
                new_items = [x.strip() for x in cleaned.split(",") if x.strip()]
                merged = list(dict.fromkeys(existing_items + new_items))
                current[key] = ", ".join(merged)
            elif key == "response_style" and key in current:
                existing_items = [x.strip() for x in current[key].split(";") if x.strip()]
                new_items = [x.strip() for x in cleaned.split(";") if x.strip()]
                merged = list(dict.fromkeys(existing_items + new_items))
                current[key] = "; ".join(merged)
            else:
                current[key] = cleaned

        lines = [f"# User Profile: {user_id}", ""]
        for key in PROFILE_FIELDS:
            if key in current:
                lines.append(f"- **{key}**: {current[key]}")
        for key, value in current.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- **{key}**: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _is_question(sentence: str) -> bool:
    lowered = normalize_text(sentence).casefold()
    if not lowered:
        return True
    if lowered.endswith("?"):
        return True
    if any(cue in lowered for cue in _QUESTION_CUES):
        return True
    if lowered.startswith(("nhắc lại", "bạn thử ", "bạn có thể nhắc")):
        return True
    return False


def _clean_captured_value(raw: str) -> str:
    value = normalize_text(raw)
    value = re.split(
        r"\s*(?:,|;|\.|!|\?|\bnhé\b|\bnha\b|\bạ\b|\bchứ không\b|\bkhông đổi\b|\bcho một\b|\bnên\b|\bvà đang\b|\bvà mình\b|\bnhưng\b)",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return value.strip(" .,:;-")


def _extract_location(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if "ví dụ cũ" in lowered or "nơi đi họp" in lowered or "họp hai ngày" in lowered:
        return None
    locations = find_known_locations(sentence)
    if not locations:
        return None

    # Split into clauses around contrast/correction markers to prefer the positive clause.
    clauses = re.split(r"\b(?:chứ|nhưng|thực ra|giờ|hiện tại|dù)\b|,", sentence, flags=re.IGNORECASE)
    positive_cues = ("ở ", "sống ở", "chuyển sang", "làm việc ở", "hiện ở", "đang ở")
    negative_cues = (
        "không còn ở",
        "không sống ở",
        "không ở",
        "chỉ là nơi",
        "đi họp",
        "từ ",
        "lúc đầu",
        "trước đó",
        "có nhắc",
    )

    chosen: str | None = None
    for clause in clauses:
        clause_locs = find_known_locations(clause)
        if not clause_locs:
            continue
        c_low = clause.casefold()
        if any(neg in c_low for neg in negative_cues):
            # Handle "từ Huế sang Đà Nẵng" inside a single clause
            m_from_to = re.search(r"từ\s+(.+?)\s+sang\s+(.+)", clause, flags=re.IGNORECASE)
            if m_from_to:
                dest_locs = find_known_locations(m_from_to.group(2))
                if dest_locs:
                    chosen = dest_locs[-1][0]
            continue
        if any(pos in c_low for pos in positive_cues):
            chosen = clause_locs[0][0]

    return chosen


def _extract_profession(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if "câu đùa" in lowered or "đùa với" in lowered or "đừng nói " in lowered:
        return None

    patterns = (
        r"(?:nghề nghiệp(?:\s+hiện tại)?(?:\s+vẫn)?\s+là|nghề(?:\s+của mình)?(?:\s+vẫn)?\s+là)\s+([A-Za-zÀ-ỹ0-9_+ -]{2,50})",
        r"(?:công việc(?:\s+mới|\s+hiện tại)?(?:\s+vẫn)?\s+là)\s+([A-Za-zÀ-ỹ0-9_+ -]{2,50})",
        r"(?:chuyển sang(?:\s+làm)?)\s+([A-Za-zÀ-ỹ0-9_+ -]{2,50})",
        r"(?:đang làm|vẫn làm|mình làm)\s+([A-Za-zÀ-ỹ0-9_+ -]{2,50})",
    )
    for clause in re.split(r",|;|\bchứ\b|\bnhưng\b", sentence, flags=re.IGNORECASE):
        c_low = clause.casefold()
        if "không còn làm" in c_low or "không phải" in c_low or "từ xa" in c_low or "ở quán" in c_low:
            continue
        for pat in patterns:
            m = re.search(pat, clause, flags=re.IGNORECASE)
            if m:
                candidate = _clean_captured_value(m.group(1))
                cand_low = candidate.casefold()
                # Reject generic non-profession phrases or location moves like "chuyển sang sống ở Huế"
                if (
                    candidate
                    and cand_low not in {"việc", "sạch", "gì", "điều đó", "bên"}
                    and not cand_low.startswith(("sống ", "ở ", "đúng việc", "tốt", "sai", "được", "như"))
                    and not find_known_locations(candidate)
                ):
                    return candidate
    return None


def _extract_response_style(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if not any(cue in lowered for cue in ("trả lời", "style", "giải thích", "câu trả lời", "trình bày")):
        return None
    descriptors: list[str] = []
    if "ngắn gọn" in lowered or "trả lời ngắn" in lowered or "gọn" in lowered:
        descriptors.append("ngắn gọn")
    if "3 bullet" in lowered:
        descriptors.append("3 bullet")
    elif "bullet" in lowered:
        descriptors.append("bullet ngắn")
    if "ví dụ thực chiến" in lowered:
        descriptors.append("ví dụ thực chiến")
    elif "ví dụ thực tế" in lowered:
        descriptors.append("ví dụ thực tế")
    if "trade-off" in lowered:
        descriptors.append("nhấn mạnh trade-off")
    if "có cấu trúc" in lowered:
        descriptors.append("có cấu trúc")
    if not descriptors:
        return None
    return "; ".join(dict.fromkeys(descriptors))


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        # Name
        m_name = re.search(
            r"(?:mình tên là|tên mình là|tên là)\s+([A-Za-zÀ-ỹ0-9_ ]{2,40})",
            sentence,
            flags=re.IGNORECASE,
        )
        if m_name:
            name_val = _clean_captured_value(m_name.group(1))
            if name_val:
                updates["name"] = name_val

        # Location
        loc_val = _extract_location(sentence)
        if loc_val:
            updates["location"] = loc_val

        # Profession
        prof_val = _extract_profession(sentence)
        if prof_val:
            updates["profession"] = prof_val

        # Response style
        style_val = _extract_response_style(sentence)
        if style_val:
            if "response_style" in updates:
                merged = list(dict.fromkeys(updates["response_style"].split("; ") + style_val.split("; ")))
                updates["response_style"] = "; ".join(merged)
            else:
                updates["response_style"] = style_val

        # Favorite drink
        m_drink = re.search(
            r"(?:đồ uống yêu thích(?:\s+của mình)?\s+là|vẫn uống|thích)\s+(cà phê[^.,;!?\n]*|trà[^.,;!?\n]*)",
            sentence,
            flags=re.IGNORECASE,
        )
        if m_drink:
            drink_val = _clean_captured_value(m_drink.group(1))
            if drink_val:
                updates["favorite_drink"] = drink_val

        # Favorite food
        m_food = re.search(
            r"(?:món ăn yêu thích(?:\s+của mình)?\s+là|\băn)\s+([^.,;!?\n]+?)(?:\s+và thấy|\.|,|;|$)",
            sentence,
            flags=re.IGNORECASE,
        )
        if m_food and (
            "món ăn yêu thích" in sentence.casefold()
            or "món ruột" in sentence.casefold()
        ):
            food_val = _clean_captured_value(m_food.group(1))
            if food_val and food_val.casefold() != "yêu thích":
                updates["favorite_food"] = food_val

        # Pet
        m_pet = re.search(
            r"(?:nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?|con\s+)([A-Za-zÀ-ỹ0-9_ ]{2,30}?)(?:\s+tên\s+([A-Za-zÀ-ỹ0-9_]+))?(?:[.,;!?]|$)",
            sentence,
            flags=re.IGNORECASE,
        )
        if m_pet and ("nuôi" in sentence.casefold() or "corgi" in sentence.casefold()):
            pet_kind = _clean_captured_value(m_pet.group(1))
            pet_name = _clean_captured_value(m_pet.group(2)) if m_pet.group(2) else ""
            if pet_kind:
                updates["pet"] = f"{pet_kind} tên {pet_name}".strip() if pet_name else pet_kind

        # Technical interests
        lowered = sentence.casefold()
        if any(cue in lowered for cue in ("mình thích", "quan tâm", "dài hạn:")) and any(
            kw in lowered for kw in ("python", "ai", "mlops", "rag", "benchmark", "agent")
        ):
            found_topics: list[str] = []
            for topic in ("Python", "AI ứng dụng", "AI agent", "MLOps", "RAG", "benchmark memory"):
                if topic.casefold() in lowered:
                    found_topics.append(topic)
            if not found_topics and "ai" in lowered:
                found_topics.append("AI")
            if found_topics:
                existing = updates.get("interests", "")
                merged = list(dict.fromkeys(([x.strip() for x in existing.split(",") if x.strip()]) + found_topics))
                updates["interests"] = ", ".join(merged)

    return updates


def _condense_message(role: str, content: str, max_chars: int = 140) -> str:
    text = normalize_text(content)
    if len(text) <= max_chars:
        return f"- [{role}] {text}"
    return f"- [{role}] {text[: max_chars - 3].rstrip()}..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact, deterministic summary of older messages."""

    if not messages or max_items <= 0:
        return ""
    # Prioritize user messages and keep earliest + latest items to preserve initial facts and recent context.
    user_msgs = [m for m in messages if m.get("role") == "user"]
    source = user_msgs if user_msgs else messages
    if len(source) > max_items:
        head_count = max(1, max_items // 2)
        tail_count = max_items - head_count
        selected = source[:head_count] + source[-tail_count:]
    else:
        selected = source
    lines = [_condense_message(m.get("role", "user"), m.get("content", "")) for m in selected]
    return "\n".join(line for line in lines if line.strip())


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages in full and summarizing older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "pinned_facts": [],
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary_text = str(thread["summary"])
        total_tokens = estimate_tokens(summary_text) + sum(
            estimate_tokens(m.get("content", "")) for m in messages
        )
        if total_tokens <= self.threshold_tokens:
            return
        if len(messages) <= max(0, self.keep_messages):
            return

        if self.keep_messages > 0:
            older = messages[: -self.keep_messages]
            recent = messages[-self.keep_messages :]
        else:
            older = list(messages)
            recent = []

        pinned: list[str] = thread["pinned_facts"]  # type: ignore[assignment]
        for msg in older:
            if msg.get("role") == "user":
                facts = extract_profile_updates(msg.get("content", ""))
                for k, v in facts.items():
                    fact_line = f"- [fact] {k}: {v}"
                    if fact_line not in pinned:
                        pinned.append(fact_line)

        new_summary_part = summarize_messages(older, max_items=4)
        combined_lines: list[str] = []
        for line in pinned:
            if line not in combined_lines:
                combined_lines.append(line)
        if summary_text:
            for line in summary_text.splitlines():
                if line.strip() and line not in combined_lines:
                    combined_lines.append(line)
        for line in new_summary_part.splitlines():
            if line.strip() and line not in combined_lines:
                combined_lines.append(line)

        # Keep pinned facts at top and bound total summary lines so it stays compact.
        pinned_set = set(pinned)
        pinned_lines = [l for l in combined_lines if l in pinned_set]
        other_lines = [l for l in combined_lines if l not in pinned_set]
        bounded_lines = pinned_lines + other_lines[-6:]

        thread["messages"] = recent
        thread["summary"] = "\n".join(bounded_lines)
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[index]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
