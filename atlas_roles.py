"""Atlas 0.40 - Datenbasierte Rollenregistrierung, Abhängigkeitsgraph und Planer."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from atlas_state import ProjectPlan, TaskItem, TaskStatus


class PlanningError(Exception):
    """Basisfehler bei Rollenwahl oder Abhängigkeitsprüfung."""


class CyclicDependencyError(PlanningError):
    """Wird geworfen, wenn Teilaufgaben eine zyklische Abhängigkeit bilden."""


@dataclass(frozen=True)
class RoleSpec:
    name: str
    model: str
    capabilities: frozenset[str]
    formats: frozenset[str]
    max_parallel: int = 1
    fallback_role: str | None = None
    available: bool = True
    guide: str = ""


DEFAULT_ROLES: dict[str, RoleSpec] = {
    "Coder": RoleSpec(
        name="Coder",
        model="qwen2.5-coder:7b",
        capabilities=frozenset({"code", "debug", "refactor", "test"}),
        formats=frozenset({"python", "csharp", "js", "json", "diff"}),
        max_parallel=2,
        fallback_role="DeepSeek",
        guide="Erstellt kompakte, prüfbare Codeentwürfe.",
    ),
    "DeepSeek": RoleSpec(
        name="DeepSeek",
        model="deepseek-r1:14b",
        capabilities=frozenset({"logic", "math", "review", "architecture"}),
        formats=frozenset({"markdown", "json"}),
        max_parallel=1,
        fallback_role="Coder",
        guide="Prüft Logik, Randfälle und Widersprüche.",
    ),
    "Mistral": RoleSpec(
        name="Mistral",
        model="mistral-small3.1:24b",
        capabilities=frozenset({"text", "dialog", "translation", "docs"}),
        formats=frozenset({"markdown", "text"}),
        max_parallel=2,
        fallback_role="Llama",
        guide="Erstellt präzise deutschsprachige Texte und Dialoge.",
    ),
    "Gemma": RoleSpec(
        name="Gemma",
        model="gemma3:12b",
        capabilities=frozenset({"design", "ui", "visual"}),
        formats=frozenset({"markdown", "json"}),
        max_parallel=1,
        fallback_role="Mistral",
        guide="Entwirft visuelle Konzepte und UI-Strukturen.",
    ),
    "Llama": RoleSpec(
        name="Llama",
        model="llama3.2:3b",
        capabilities=frozenset({"summary", "extraction"}),
        formats=frozenset({"markdown", "text"}),
        max_parallel=2,
        fallback_role="Mistral",
        guide="Verdichtet Material auf belegbare Kernaussagen.",
    ),
}


@dataclass
class RoleAssignment:
    role: str
    model: str
    reason: str
    fallback_used: bool = False
    fallback_model: str = ""
    available: bool = True


def select_role(
    required_capability: str,
    registry: dict[str, RoleSpec] | None = None,
    preferred_role: str | None = None,
    excluded_roles: set[str] | None = None,
) -> RoleAssignment:
    """Wählt eine passende Rolle unter Beachtung von Nutzervorgaben, Ausschlüssen und Fallbacks."""
    roles = registry or DEFAULT_ROLES
    excluded = excluded_roles or set()

    if preferred_role:
        if preferred_role in excluded:
            raise PlanningError(f"Bevorzugte Rolle ist ausdrücklich ausgeschlossen: {preferred_role}")
        spec = roles.get(preferred_role)
        if spec and spec.available:
            return RoleAssignment(spec.name, spec.model, f"Explizite Nutzerwahl ({spec.name}).")
        if spec and spec.fallback_role and spec.fallback_role not in excluded:
            fb = roles.get(spec.fallback_role)
            if fb and fb.available:
                return RoleAssignment(
                    fb.name, fb.model,
                    f"Fallback von {spec.name} auf {fb.name}, da {spec.model} nicht verfügbar ist.",
                    fallback_used=True, fallback_model=fb.model,
                )
        return RoleAssignment(preferred_role, spec.model if spec else "", f"Rolle {preferred_role} nicht verfügbar.", available=False)

    candidates = [
        r for r in roles.values()
        if required_capability in r.capabilities and r.name not in excluded
    ]
    for c in candidates:
        if c.available:
            return RoleAssignment(c.name, c.model, f"Fähigkeit '{required_capability}' direkt abgedeckt durch {c.name}.")

    for c in candidates:
        if c.fallback_role and c.fallback_role not in excluded:
            fb = roles.get(c.fallback_role)
            if fb and fb.available:
                return RoleAssignment(
                    fb.name, fb.model,
                    f"Fallback von {c.name} auf {fb.name} für '{required_capability}'.",
                    fallback_used=True, fallback_model=fb.model,
                )

    return RoleAssignment("", "", f"Kein verfügbares Modell für '{required_capability}'.", available=False)


def validate_dag(tasks: list[TaskItem]) -> list[str]:
    """Prüft Abhängigkeiten auf fehlende IDs und Zyklen; gibt eine topologische Reihenfolge zurück."""
    by_id = {t.task_id: t for t in tasks}
    indegree = {t.task_id: 0 for t in tasks}
    dependents: dict[str, list[str]] = {t.task_id: [] for t in tasks}

    for t in tasks:
        for dep in t.depends_on:
            if dep not in by_id:
                raise PlanningError(f"Unbekannte Abhängigkeit '{dep}' in Aufgabe '{t.task_id}'.")
            indegree[t.task_id] += 1
            dependents[dep].append(t.task_id)

    queue = deque(tid for tid, deg in indegree.items() if deg == 0)
    order: list[str] = []
    while queue:
        tid = queue.popleft()
        order.append(tid)
        for nxt in dependents[tid]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(tasks):
        raise CyclicDependencyError("Zyklische Abhängigkeit zwischen Teilaufgaben erkannt.")
    return order


def ready_tasks(plan: ProjectPlan) -> list[TaskItem]:
    """Gibt nur Teilaufgaben zurück, deren Abhängigkeiten alle ANGENOMMEN sind."""
    validate_dag(plan.tasks)
    accepted = {t.task_id for t in plan.tasks if t.status == TaskStatus.ANGENOMMEN}
    result: list[TaskItem] = []
    for t in plan.tasks:
        if t.status in (TaskStatus.GEPLANT, TaskStatus.BLOCKIERT, TaskStatus.BEREIT):
            if all(dep in accepted for dep in t.depends_on):
                result.append(t)
    return result


def run_task_with_adapter(
    task: TaskItem,
    assignment: RoleAssignment,
    adapter: Callable[[str, TaskItem], str],
) -> TaskItem:
    """Führt eine bereite Teilaufgabe über einen austauschbaren Modelladapter aus."""
    if not assignment.available:
        task.status = TaskStatus.FEHLGESCHLAGEN
        task.error = assignment.reason
        return task
    task.owner = assignment.role
    task.role_reason = assignment.reason
    task.fallback_used = assignment.fallback_used
    task.fallback_model = assignment.fallback_model
    task.attempts += 1
    try:
        output = adapter(assignment.model, task)
        if not isinstance(output, str) or not output.strip():
            raise ValueError("Ungültige oder leere Modellantwort.")
        task.result = output.strip()
        task.status = TaskStatus.ZUR_PRUEFUNG
    except Exception as exc:
        task.status = TaskStatus.FEHLGESCHLAGEN
        task.error = f"{type(exc).__name__}: {exc}"
    return task

