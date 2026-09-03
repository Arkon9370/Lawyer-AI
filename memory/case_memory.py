"""Hierarchical memory: recent raw turns + rolling summary + structured
CaseState, persisted per session as JSON.

Summarization/state-extraction calls out to a `summarize_fn` supplied by the
caller (typically a call into the local LLM) rather than hard-coding a
provider here -- keeps this module testable without a loaded model.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

from core.schemas import CaseState

SummarizeFn = Callable[[str, CaseState], CaseState]


class ConversationMemory:
    def __init__(
        self,
        session_id: str,
        storage_dir: Path,
        recent_turns: int = 6,
        summary_interval: int = 4,
    ):
        self.session_id = session_id
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.recent_turns = recent_turns
        self.summary_interval = summary_interval

        self.turns: list[tuple[str, str]] = []  # (user, assistant)
        self.state = self._load_state()

    # ── persistence ──────────────────────────────────────────────────
    def _state_path(self) -> Path:
        return self.storage_dir / f"{self.session_id}.json"

    def _load_state(self) -> CaseState:
        p = self._state_path()
        if p.exists():
            return CaseState.model_validate_json(p.read_text())
        return CaseState(session_id=self.session_id)

    def save(self) -> None:
        self._state_path().write_text(self.state.model_dump_json(indent=2))

    # ── turn management ──────────────────────────────────────────────
    def add_turn(self, user_msg: str, assistant_msg: str, is_meaningful: bool = True) -> None:
        self.turns.append((user_msg, assistant_msg))
        if is_meaningful:
            self.state.turns_since_summary += 1

    def recent_context(self) -> str:
        recent = self.turns[-self.recent_turns :]
        return "\n".join(f"User: {u}\nAssistant: {a}" for u, a in recent)

    def needs_summary_update(self) -> bool:
        return self.state.turns_since_summary >= self.summary_interval

    def update_summary(self, summarize_fn: SummarizeFn) -> None:
        """Call the caller-provided summarizer only when enough meaningful
        turns have accumulated -- avoids re-summarizing on every message."""
        if not self.needs_summary_update():
            return
        transcript = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in self.turns)
        self.state = summarize_fn(transcript, self.state)
        self.state.turns_since_summary = 0
        self.save()

    def context_for_prompt(self) -> str:
        """What actually goes into the LLM prompt: rolling summary +
        structured facts + most recent raw turns."""
        parts = []
        if self.state.rolling_summary:
            parts.append(f"Case summary so far:\n{self.state.rolling_summary}")
        if self.state.known_facts:
            parts.append("Known facts:\n- " + "\n- ".join(self.state.known_facts))
        if self.state.relevant_laws:
            parts.append("Laws discussed so far:\n- " + "\n- ".join(self.state.relevant_laws))
        parts.append("Recent conversation:\n" + self.recent_context())
        return "\n\n".join(parts)
