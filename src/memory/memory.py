# src/memory/memory.py
# Quan ly 3 loai memory cho chatbot — luu tru bang SQLite
# Giu nguyen API: MemoryManager, ShortTermMemory, ProfileMemory, EpisodicMemory

import json
import logging
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    MEMORY_DIR,
    SHORT_TERM_MAX_TURNS,
    EPISODIC_MAX_ENTRIES,
    LOG_FORMAT,
    LOG_LEVEL,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# Path den file SQLite
MEMORY_DB_PATH = MEMORY_DIR / "memory.db"


# ---------------------------------------------------------------------------
# Dataclasses (giu nguyen de tuong thich voi code cu)
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class UserProfile:
    interested_fields: List[str] = field(default_factory=list)
    estimated_score: Optional[float] = None
    region: Optional[str] = None
    budget: Optional[str] = None
    certificates: List[str] = field(default_factory=list)
    preferred_campus: Optional[str] = None
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class EpisodicEntry:
    event_type: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ---------------------------------------------------------------------------
# SQLite helper
# ---------------------------------------------------------------------------

def _get_connection() -> sqlite3.Connection:
    """Tao ket noi SQLite va dam bao cac table ton tai."""
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(MEMORY_DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")

    # Tao cac tables neu chua co
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS short_term (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL DEFAULT 'default',
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS profile (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS episodic (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata TEXT DEFAULT '{}',
            timestamp TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_short_term_session
            ON short_term(session_id, id);
        CREATE INDEX IF NOT EXISTS idx_episodic_type
            ON episodic(event_type, id);
    """)
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# ShortTermMemory — luu vao SQLite thay vi RAM
# ---------------------------------------------------------------------------

class ShortTermMemory:
    def __init__(self, max_turns: int = SHORT_TERM_MAX_TURNS, session_id: str = "default"):
        self.max_turns = max_turns
        self.session_id = session_id
        self._conn = _get_connection()
        logger.info(
            "ShortTermMemory (SQLite) da khoi tao: max_turns=%d, session=%s",
            max_turns, session_id
        )

    def add_turn(self, role: str, content: str) -> None:
        """Them 1 turn vao lich su hoi thoai."""
        timestamp = datetime.now().isoformat()
        self._conn.execute(
            "INSERT INTO short_term (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (self.session_id, role, content, timestamp),
        )
        self._conn.commit()

        # Xoa cac turn cu vuot qua max_turns
        self._conn.execute("""
            DELETE FROM short_term
            WHERE session_id = ? AND id NOT IN (
                SELECT id FROM short_term
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
        """, (self.session_id, self.session_id, self.max_turns))
        self._conn.commit()

    def get_turns(self) -> List[Turn]:
        """Lay tat ca turn trong session hien tai."""
        cursor = self._conn.execute(
            "SELECT role, content, timestamp FROM short_term WHERE session_id = ? ORDER BY id ASC",
            (self.session_id,),
        )
        return [Turn(role=row[0], content=row[1], timestamp=row[2]) for row in cursor.fetchall()]

    def get_history_for_llm(self) -> List[Dict[str, str]]:
        """Tra ve lich su hoi thoai dang list dict cho LLM."""
        cursor = self._conn.execute(
            "SELECT role, content FROM short_term WHERE session_id = ? ORDER BY id ASC",
            (self.session_id,),
        )
        return [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]

    def clear(self) -> None:
        """Xoa tat ca turn trong session hien tai."""
        self._conn.execute(
            "DELETE FROM short_term WHERE session_id = ?",
            (self.session_id,),
        )
        self._conn.commit()
        logger.info("Short-term memory da duoc xoa (session=%s)", self.session_id)

    def __len__(self) -> int:
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM short_term WHERE session_id = ?",
            (self.session_id,),
        )
        return cursor.fetchone()[0]


# ---------------------------------------------------------------------------
# ProfileMemory — luu vao SQLite thay vi JSON file
# ---------------------------------------------------------------------------

class ProfileMemory:
    def __init__(self):
        self._conn = _get_connection()
        self.profile = self._load()

    def _load(self) -> UserProfile:
        """Load profile tu SQLite."""
        cursor = self._conn.execute("SELECT key, value FROM profile")
        data = {}
        for key, value in cursor.fetchall():
            try:
                data[key] = json.loads(value)
            except json.JSONDecodeError:
                data[key] = value

        if not data:
            return UserProfile()

        valid_fields = {k for k in UserProfile.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        try:
            return UserProfile(**filtered)
        except TypeError as e:
            logger.warning(f"Profile bi loi, reset lai: {e}")
            return UserProfile()

    def save(self) -> None:
        """Luu profile vao SQLite."""
        self.profile.last_updated = datetime.now().isoformat()
        profile_dict = asdict(self.profile)

        for key, value in profile_dict.items():
            json_value = json.dumps(value, ensure_ascii=False)
            self._conn.execute(
                "INSERT OR REPLACE INTO profile (key, value) VALUES (?, ?)",
                (key, json_value),
            )
        self._conn.commit()

    def update_from_message(self, message: str) -> List[str]:
        """Trich xuat thong tin ca nhan tu tin nhan nguoi dung."""
        updated = []
        msg_lower = message.lower()

        field_keywords = {
            "cong nghe thong tin": "CNTT", "ky su phan mem": "KSPM",
            "kinh te": "Kinh te", "y khoa": "Y khoa", "luat": "Luat",
            "kien truc": "Kien truc", "ngoai ngu": "Ngoai ngu",
        }
        for keyword, field_name in field_keywords.items():
            if keyword in msg_lower and field_name not in self.profile.interested_fields:
                self.profile.interested_fields.append(field_name)
                updated.append("interested_fields")

        score_match = re.search(r"(?:diem|điểm)\s*(\d+[.,]\d+)|\b(\d+[.,]\d+)\s*(?:diem|điểm)", msg_lower)
        if score_match:
            try:
                score_str = score_match.group(1) or score_match.group(2)
                score = float(score_str.replace(",", "."))
                if 0 <= score <= 10:
                    self.profile.estimated_score = score
                    updated.append("estimated_score")
            except ValueError:
                pass

        region_map = {
            "ha noi": "Bac", "hai phong": "Bac", "bac ninh": "Bac",
            "tp hcm": "Nam", "sai gon": "Nam", "ho chi minh": "Nam",
            "can tho": "Nam", "da nang": "Trung", "hue": "Trung",
        }
        for keyword, region in region_map.items():
            if keyword in msg_lower:
                self.profile.region = region
                updated.append("region")
                break

        cert_keywords = ["ielts", "toefl", "sat", "ib diploma", "a-level", "dgnl"]
        for cert in cert_keywords:
            if cert in msg_lower and cert.upper() not in self.profile.certificates:
                self.profile.certificates.append(cert.upper())
                updated.append("certificates")

        if updated:
            self.save()
            logger.info(f"Profile da cap nhat: {updated}")
        return updated

    def get_profile_summary(self) -> str:
        lines = []
        p = self.profile
        if p.interested_fields:
            lines.append(f"Nganh quan tam: {', '.join(p.interested_fields)}")
        if p.estimated_score is not None:
            lines.append(f"Hoc luc uoc tinh: {p.estimated_score}/10")
        if p.region:
            lines.append(f"Khu vuc: {p.region}")
        if p.budget:
            lines.append(f"Ngan sach hoc phi: {p.budget}")
        if p.certificates:
            lines.append(f"Chung chi: {', '.join(p.certificates)}")
        if p.preferred_campus:
            lines.append(f"Co so uu tien: {p.preferred_campus}")
        return "\n".join(lines) if lines else "Chua co thong tin ca nhan."

    def reset(self) -> None:
        self._conn.execute("DELETE FROM profile")
        self._conn.commit()
        self.profile = UserProfile()
        self.save()
        logger.info("Profile da duoc reset")


# ---------------------------------------------------------------------------
# EpisodicMemory — luu vao SQLite thay vi JSON file
# ---------------------------------------------------------------------------

class EpisodicMemory:
    def __init__(self, max_entries: int = EPISODIC_MAX_ENTRIES):
        self._conn = _get_connection()
        self.max_entries = max_entries

    def add_question(self, question: str, answer_summary: str = "") -> None:
        metadata = {"answer_summary": answer_summary[:200]}
        self._add_entry("question", question, metadata)

    def add_upload(self, file_name: str, file_type: str) -> None:
        metadata = {"file_name": file_name, "file_type": file_type}
        self._add_entry("upload", f"Da upload: {file_name}", metadata)

    def add_step(self, step_description: str) -> None:
        self._add_entry("step", step_description, {})

    def _add_entry(self, event_type: str, content: str, metadata: dict) -> None:
        timestamp = datetime.now().isoformat()
        metadata_json = json.dumps(metadata, ensure_ascii=False)
        self._conn.execute(
            "INSERT INTO episodic (event_type, content, metadata, timestamp) VALUES (?, ?, ?, ?)",
            (event_type, content, metadata_json, timestamp),
        )
        self._conn.commit()

        # Xoa entries cu vuot qua max_entries
        self._conn.execute("""
            DELETE FROM episodic
            WHERE id NOT IN (
                SELECT id FROM episodic ORDER BY id DESC LIMIT ?
            )
        """, (self.max_entries,))
        self._conn.commit()

    def get_recent_questions(self, n: int = 5) -> List[str]:
        cursor = self._conn.execute(
            "SELECT content FROM episodic WHERE event_type = 'question' ORDER BY id DESC LIMIT ?",
            (n,),
        )
        return [row[0] for row in cursor.fetchall()]

    def get_context_summary(self) -> str:
        recent_qs = self.get_recent_questions(n=3)
        if not recent_qs:
            return "Chua co lich su hoi thoai truoc do."
        qs_text = "\n".join(f"- {q}" for q in recent_qs)
        return f"Cac cau hoi gan nhat cua nguoi dung:\n{qs_text}"

    def clear(self) -> None:
        self._conn.execute("DELETE FROM episodic")
        self._conn.commit()


# ---------------------------------------------------------------------------
# MemoryManager — giu nguyen API
# ---------------------------------------------------------------------------

class MemoryManager:
    def __init__(self):
        self.short_term = ShortTermMemory()
        self.profile = ProfileMemory()
        self.episodic = EpisodicMemory()
        logger.info("MemoryManager da khoi tao (SQLite backend: %s)", MEMORY_DB_PATH)

    def add_user_message(self, message: str) -> None:
        self.short_term.add_turn("user", message)
        self.profile.update_from_message(message)

    def add_assistant_message(self, message: str, question: str = "") -> None:
        self.short_term.add_turn("assistant", message)
        if question:
            self.episodic.add_question(question, answer_summary=message)

    def get_full_context(self) -> Dict[str, str]:
        return {
            "profile_summary": self.profile.get_profile_summary(),
            "episodic_summary": self.episodic.get_context_summary(),
            "chat_history": self.short_term.get_history_for_llm(),
        }

    def clear_session(self) -> None:
        self.short_term.clear()
        logger.info("Session moi bat dau")
