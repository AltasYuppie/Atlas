"""Atlas 0.40 - Zustandsmaschine, Datenmodell, Migration und SQLite-Speicher."""
from __future__ import annotations

import copy
import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class AtlasStateError(Exception):
    """Basisfehler der Zustandsmaschine."""


class InvalidTransitionError(AtlasStateError):
    """Wird geworfen, wenn ein Zustandswechsel nicht zulässig ist."""


class RevisionConflictError(AtlasStateError):
    """Wird bei konkurrierenden Schreibzugriffen mit veralteter Revision geworfen."""


class MigrationError(AtlasStateError):
    """Wird bei nicht migrierbaren Altformaten geworfen."""


class PlanStatus(str, Enum):
    RUECKFRAGE = "Rückfrage"
    ENTWURF = "Entwurf"
    GEPLANT = "geplant"
    BLOCKIERT = "blockiert"
    BEREIT = "bereit"
    LAEUFT = "läuft"
    ZUR_PRUEFUNG = "Zur Prüfung"
    NACHBESSERN = "nachzubessern"
    ANGENOMMEN = "angenommen"
    FEHLGESCHLAGEN = "fehlgeschlagen"
    GESTOPPT = "gestoppt"
    UNTERBROCHEN = "unterbrochen"


class TaskStatus(str, Enum):
    GEPLANT = "geplant"
    BLOCKIERT = "blockiert"
    BEREIT = "bereit"
    LAEUFT = "läuft"
    ZUR_PRUEFUNG = "zur_pruefung"
    NACHBESSERN = "nachzubessern"
    ANGENOMMEN = "angenommen"
    FEHLGESCHLAGEN = "fehlgeschlagen"
    GESTOPPT = "gestoppt"
    UNTERBROCHEN = "unterbrochen"


ALLOWED_PLAN_TRANSITIONS: dict[PlanStatus, frozenset[PlanStatus]] = {
    PlanStatus.RUECKFRAGE: frozenset({PlanStatus.ENTWURF, PlanStatus.GESTOPPT}),
    PlanStatus.ENTWURF: frozenset({PlanStatus.GEPLANT, PlanStatus.BEREIT, PlanStatus.RUECKFRAGE, PlanStatus.GESTOPPT}),
    PlanStatus.GEPLANT: frozenset({PlanStatus.BLOCKIERT, PlanStatus.BEREIT, PlanStatus.GESTOPPT}),
    PlanStatus.BLOCKIERT: frozenset({PlanStatus.BEREIT, PlanStatus.GESTOPPT, PlanStatus.FEHLGESCHLAGEN}),
    PlanStatus.BEREIT: frozenset({PlanStatus.LAEUFT, PlanStatus.BLOCKIERT, PlanStatus.GESTOPPT}),
    PlanStatus.LAEUFT: frozenset({
        PlanStatus.ZUR_PRUEFUNG, PlanStatus.UNTERBROCHEN, PlanStatus.GESTOPPT, PlanStatus.FEHLGESCHLAGEN
    }),
    PlanStatus.ZUR_PRUEFUNG: frozenset({PlanStatus.ANGENOMMEN, PlanStatus.NACHBESSERN, PlanStatus.FEHLGESCHLAGEN}),
    PlanStatus.NACHBESSERN: frozenset({PlanStatus.BEREIT, PlanStatus.BLOCKIERT, PlanStatus.GESTOPPT}),
    PlanStatus.UNTERBROCHEN: frozenset({PlanStatus.BEREIT, PlanStatus.GESTOPPT, PlanStatus.FEHLGESCHLAGEN}),
    PlanStatus.FEHLGESCHLAGEN: frozenset({PlanStatus.BEREIT, PlanStatus.NACHBESSERN, PlanStatus.GESTOPPT}),
    PlanStatus.GESTOPPT: frozenset({PlanStatus.BEREIT}),
    PlanStatus.ANGENOMMEN: frozenset(),
}

ALLOWED_TASK_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.GEPLANT: frozenset({TaskStatus.BLOCKIERT, TaskStatus.BEREIT, TaskStatus.GESTOPPT}),
    TaskStatus.BLOCKIERT: frozenset({TaskStatus.BEREIT, TaskStatus.GESTOPPT, TaskStatus.FEHLGESCHLAGEN}),
    TaskStatus.BEREIT: frozenset({TaskStatus.LAEUFT, TaskStatus.BLOCKIERT, TaskStatus.GESTOPPT}),
    TaskStatus.LAEUFT: frozenset({
        TaskStatus.ZUR_PRUEFUNG, TaskStatus.FEHLGESCHLAGEN, TaskStatus.UNTERBROCHEN, TaskStatus.GESTOPPT
    }),
    TaskStatus.ZUR_PRUEFUNG: frozenset({TaskStatus.ANGENOMMEN, TaskStatus.NACHBESSERN, TaskStatus.FEHLGESCHLAGEN}),
    TaskStatus.NACHBESSERN: frozenset({TaskStatus.BEREIT, TaskStatus.BLOCKIERT, TaskStatus.GESTOPPT}),
    TaskStatus.UNTERBROCHEN: frozenset({TaskStatus.BEREIT, TaskStatus.GESTOPPT, TaskStatus.FEHLGESCHLAGEN}),
    TaskStatus.FEHLGESCHLAGEN: frozenset({TaskStatus.BEREIT, TaskStatus.NACHBESSERN, TaskStatus.GESTOPPT}),
    TaskStatus.GESTOPPT: frozenset({TaskStatus.BEREIT}),
    TaskStatus.ANGENOMMEN: frozenset(),
}

_LEGACY_PHASE_MAP: dict[str, PlanStatus] = {
    "Rückfrage": PlanStatus.RUECKFRAGE,
    "Entwurf": PlanStatus.ENTWURF,
    "läuft": PlanStatus.LAEUFT,
    "unterbrochen": PlanStatus.UNTERBROCHEN,
    "gestoppt": PlanStatus.GESTOPPT,
    "Zur Prüfung": PlanStatus.ZUR_PRUEFUNG,
}


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


@dataclass
class Scope:
    projekt: str = ""
    node: str = ""
    pfad: str = ""

    def key(self) -> tuple[str, str]:
        return (self.projekt, self.node)


@dataclass
class AuditEvent:
    ts: str
    entity: str
    entity_id: str
    from_status: str
    to_status: str
    reason: str = ""
    actor: str = "atlas"


@dataclass
class TaskItem:
    task_id: str
    owner: str
    job: str
    accept: str
    status: TaskStatus = TaskStatus.GEPLANT
    depends_on: list[str] = field(default_factory=list)
    result: str = ""
    error: str = ""
    attempts: int = 0
    role_reason: str = ""
    fallback_used: bool = False
    fallback_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskItem:
        return cls(
            task_id=str(data["task_id"]),
            owner=str(data["owner"]),
            job=str(data["job"]),
            accept=str(data["accept"]),
            status=TaskStatus(data.get("status", TaskStatus.GEPLANT.value)),
            depends_on=list(data.get("depends_on", [])),
            result=str(data.get("result", "")),
            error=str(data.get("error", "")),
            attempts=int(data.get("attempts", 0)),
            role_reason=str(data.get("role_reason", "")),
            fallback_used=bool(data.get("fallback_used", False)),
            fallback_model=str(data.get("fallback_model", "")),
        )


@dataclass
class ProjectPlan:
    id: str
    raw: str
    goal: str
    requirements: list[str]
    constraints: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    optional_improvements: list[str] = field(default_factory=list)
    place: Scope = field(default_factory=Scope)
    origin: str = "user"
    phase: PlanStatus = PlanStatus.ENTWURF
    rev: int = 1
    review: str = ""
    schema_version: int = 2
    tasks: list[TaskItem] = field(default_factory=list)
    history: list[AuditEvent] = field(default_factory=list)

    def get_task(self, task_id: str) -> TaskItem:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(f"Teilaufgabe nicht gefunden: {task_id}")

    def transition_plan(self, target: PlanStatus, reason: str = "", actor: str = "atlas") -> None:
        if target not in ALLOWED_PLAN_TRANSITIONS[self.phase]:
            raise InvalidTransitionError(
                f"Ungültiger Projekt-Übergang: {self.phase.value} -> {target.value}"
            )
        old = self.phase
        self.phase = target
        self.history.append(
            AuditEvent(now_iso(), "plan", self.id, old.value, target.value, reason, actor)
        )

    def transition_task(
        self, task_id: str, target: TaskStatus, reason: str = "", actor: str = "atlas"
    ) -> None:
        task = self.get_task(task_id)
        if target not in ALLOWED_TASK_TRANSITIONS[task.status]:
            raise InvalidTransitionError(
                f"Ungültiger Aufgaben-Übergang ({task_id}): {task.status.value} -> {target.value}"
            )
        old = task.status
        task.status = target
        self.history.append(
            AuditEvent(now_iso(), "task", task_id, old.value, target.value, reason, actor)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "origin": self.origin,
            "raw": self.raw,
            "goal": self.goal,
            "requirements": list(self.requirements),
            "constraints": list(self.constraints),
            "questions": list(self.questions),
            "optional_improvements": list(self.optional_improvements),
            "place": asdict(self.place),
            "phase": self.phase.value,
            "rev": self.rev,
            "review": self.review,
            "tasks": [t.to_dict() for t in self.tasks],
            "history": [asdict(e) for e in self.history],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectPlan:
        return migrate_legacy_plan(data)


def migrate_legacy_plan(data: dict[str, Any]) -> ProjectPlan:
    """Migriert Atlas-0.35-JSON rückwärtskompatibel auf Schema-Version 2."""
    if not isinstance(data, dict) or "id" not in data or "raw" not in data:
        raise MigrationError("Pflichtfelder 'id' oder 'raw' fehlen.")

    if data.get("schema_version") == 2:
        place_raw = data.get("place") or {}
        tasks = [TaskItem.from_dict(t) for t in data.get("tasks", [])]
        _ensure_unique_task_ids(tasks)
        return ProjectPlan(
            id=str(data["id"]),
            raw=str(data["raw"]),
            goal=str(data.get("goal", "")),
            requirements=list(data.get("requirements", [])),
            constraints=list(data.get("constraints", [])),
            questions=list(data.get("questions", [])),
            optional_improvements=list(data.get("optional_improvements", [])),
            place=Scope(
                projekt=str(place_raw.get("projekt", "")),
                node=str(place_raw.get("node", "")),
                pfad=str(place_raw.get("pfad", "")),
            ),
            origin=str(data.get("origin", "user")),
            phase=PlanStatus(data.get("phase", PlanStatus.ENTWURF.value)),
            rev=int(data.get("rev", 1)),
            review=str(data.get("review", "")),
            schema_version=2,
            tasks=tasks,
            history=[AuditEvent(**e) for e in data.get("history", [])],
        )

    raw_phase = str(data.get("phase", "Entwurf"))
    phase = _LEGACY_PHASE_MAP.get(raw_phase, PlanStatus.ENTWURF)
    place_raw = data.get("place") or {}
    reqs = data.get("requirements", "")
    req_list = [r.strip() for r in reqs.splitlines() if r.strip()] if isinstance(reqs, str) else list(reqs)
    qs = data.get("questions", "")
    q_list = [q.strip() for q in qs.splitlines() if q.strip()] if isinstance(qs, str) else list(qs)

    tasks: list[TaskItem] = []
    prev_id: str | None = None
    for idx, t in enumerate(data.get("tasks", [])):
        tid = str(t.get("task_id") or f"{data['id']}-t{idx + 1}")
        has_result = bool(t.get("result"))
        status = TaskStatus.ZUR_PRUEFUNG if has_result else (
            TaskStatus.GEPLANT if prev_id is None else TaskStatus.BLOCKIERT
        )
        tasks.append(
            TaskItem(
                task_id=tid,
                owner=str(t.get("owner", "Coder")),
                job=str(t.get("job", "")),
                accept=str(t.get("accept", "")),
                status=status,
                depends_on=[prev_id] if prev_id else [],
                result=str(t.get("result", "")),
            )
        )
        prev_id = tid
    _ensure_unique_task_ids(tasks)

    return ProjectPlan(
        id=str(data["id"]),
        raw=str(data["raw"]),
        goal=str(data.get("goal", "")),
        requirements=req_list,
        questions=q_list,
        place=Scope(
            projekt=str(place_raw.get("projekt", "")),
            node=str(place_raw.get("node", "")),
            pfad=str(place_raw.get("pfad", "")),
        ),
        origin="legacy-0.35",
        phase=phase,
        rev=max(1, int(data.get("rev", 1))),
        review=str(data.get("review", "")),
        schema_version=2,
        tasks=tasks,
    )


def _ensure_unique_task_ids(tasks: list[TaskItem]) -> None:
    seen: set[str] = set()
    for t in tasks:
        if t.task_id in seen:
            raise MigrationError(f"Doppelte Teilaufgaben-ID: {t.task_id}")
        seen.add(t.task_id)


def plan_json_schema() -> dict[str, Any]:
    """Maschinenprüfbares JSON-Schema für Atlas-0.40-Pläne."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "AtlasProjectPlanV2",
        "type": "object",
        "required": ["schema_version", "id", "origin", "raw", "goal", "requirements", "place", "phase", "rev", "tasks"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": 2},
            "id": {"type": "string", "minLength": 1},
            "origin": {"type": "string", "minLength": 1},
            "raw": {"type": "string", "minLength": 1},
            "goal": {"type": "string"},
            "requirements": {"type": "array", "items": {"type": "string"}},
            "constraints": {"type": "array", "items": {"type": "string"}},
            "questions": {"type": "array", "items": {"type": "string"}},
            "optional_improvements": {"type": "array", "items": {"type": "string"}},
            "place": {
                "type": "object",
                "required": ["projekt", "node", "pfad"],
                "properties": {
                    "projekt": {"type": "string"},
                    "node": {"type": "string"},
                    "pfad": {"type": "string"},
                },
            },
            "phase": {"type": "string", "enum": [p.value for p in PlanStatus]},
            "rev": {"type": "integer", "minimum": 1},
            "review": {"type": "string"},
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["task_id", "owner", "job", "accept", "status", "depends_on"],
                    "properties": {
                        "task_id": {"type": "string", "minLength": 1},
                        "owner": {"type": "string", "minLength": 1},
                        "job": {"type": "string"},
                        "accept": {"type": "string"},
                        "status": {"type": "string", "enum": [s.value for s in TaskStatus]},
                        "depends_on": {"type": "array", "items": {"type": "string"}},
                        "result": {"type": "string"},
                        "error": {"type": "string"},
                        "attempts": {"type": "integer", "minimum": 0},
                        "role_reason": {"type": "string"},
                        "fallback_used": {"type": "boolean"},
                        "fallback_model": {"type": "string"},
                    },
                },
            },
            "history": {"type": "array"},
        },
    }


class PlanStore:
    """SQLite-Speicher mit optimistischer Revisionsprüfung (Compare-and-Swap)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, rev INTEGER NOT NULL, data TEXT NOT NULL)")

    @contextmanager
    def _conn(self):
        with self._lock:
            c = sqlite3.connect(self.db_path, timeout=6)
            try:
                c.execute("PRAGMA secure_delete=on")
                with c:
                    yield c
            finally:
                c.close()

    def create(self, plan: ProjectPlan) -> ProjectPlan:
        saved = copy.deepcopy(plan)
        saved.rev = 1
        with self._conn() as c:
            c.execute(
                "INSERT INTO plans(id, rev, data) VALUES (?, ?, ?)",
                (saved.id, saved.rev, json.dumps(saved.to_dict(), ensure_ascii=False)),
            )
        return saved

    def read(self, plan_id: str) -> ProjectPlan:
        with self._conn() as c:
            row = c.execute("SELECT data FROM plans WHERE id=?", (plan_id,)).fetchone()
        if not row:
            raise KeyError(f"Auftrag nicht gefunden: {plan_id}")
        return migrate_legacy_plan(json.loads(row[0]))

    def save(self, plan: ProjectPlan, expected_rev: int) -> ProjectPlan:
        updated = copy.deepcopy(plan)
        updated.rev = expected_rev + 1
        with self._conn() as c:
            cur = c.execute(
                "UPDATE plans SET rev=?, data=? WHERE id=? AND rev=?",
                (updated.rev, json.dumps(updated.to_dict(), ensure_ascii=False), updated.id, expected_rev),
            )
            if cur.rowcount != 1:
                raise RevisionConflictError(
                    f"Revisionskonflikt für {updated.id}: erwartet rev={expected_rev}."
                )
        return updated

    def related(self, scope: Scope) -> list[ProjectPlan]:
        with self._conn() as c:
            rows = c.execute("SELECT data FROM plans ORDER BY rowid DESC").fetchall()
        plans = [migrate_legacy_plan(json.loads(s)) for (s,) in rows]
        return [p for p in plans if p.place.key() == scope.key()]

    def recover(self) -> int:
        count = 0
        with self._conn() as c:
            rows = c.execute("SELECT id, rev, data FROM plans").fetchall()
            for pid, rev, raw in rows:
                p = migrate_legacy_plan(json.loads(raw))
                if p.phase == PlanStatus.LAEUFT:
                    p.transition_plan(PlanStatus.UNTERBROCHEN, reason="Neustart-Recovery")
                    for t in p.tasks:
                        if t.status == TaskStatus.LAEUFT:
                            t.status = TaskStatus.UNTERBROCHEN
                    p.rev = rev + 1
                    c.execute(
                        "UPDATE plans SET rev=?, data=? WHERE id=? AND rev=?",
                        (p.rev, json.dumps(p.to_dict(), ensure_ascii=False), pid, rev),
                    )
                    count += 1
        return count

