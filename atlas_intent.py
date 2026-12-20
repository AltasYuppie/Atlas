"""Atlas 0.40 - Trennbare Absichts-, Rückfragen- und Anforderungsverwaltung."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from atlas_state import ProjectPlan, Scope


class IntentKind(str, Enum):
    DISKUSSION = "diskussion"
    AUSKUNFT = "auskunft"
    PLANUNGSWUNSCH = "planungswunsch"
    AUFTRAG = "auftrag"
    KORREKTUR = "korrektur"
    STOPP = "stopp"


@dataclass(frozen=True)
class IntentResult:
    kind: IntentKind
    confidence: float
    allows_execution: bool
    reason: str
    target_plan_id: str | None = None
    extracted_constraints: tuple[str, ...] = ()
    normalized_text: str = ""


@dataclass
class ClarificationPlan:
    required_questions: list[str] = field(default_factory=list)
    optional_improvements: list[str] = field(default_factory=list)

    @property
    def next_question(self) -> str | None:
        return self.required_questions[0] if self.required_questions else None


_STOP_RE = re.compile(
    r"(?i)(?:^|\b)(?:stopp|stop|abbrechen|abbruch|vergiss das|lass es|nicht weitermachen|halt an|sofort aufhören)\b"
)
_DISCUSS_RE = re.compile(
    r"(?i)\b(?:erstmal nur besprechen|erst mal nur besprechen|nur besprechen|nur reden|nur diskutieren|"
    r"nur eine idee|wie würdest du|was hältst du|soll ich|oder nicht|hypothetisch|nur ein beispiel|"
    r"ohne umsetzung|ohne etwas umzusetzen|nicht umsetzen|nicht starten|noch nicht|kein auftrag|keinen auftrag)\b"
)
_CAPABILITY_RE = re.compile(
    r"(?i)\b(?:kannst du das technisch|kannst du das|ist das möglich|wie funktioniert|wie weit bist du|"
    r"wie ist der stand|was ist der stand|bist du schon fertig|zeig mir das ergebnis|erklär(?:e)? mal|nur erklären)\b"
)
_PLAN_RE = re.compile(
    r"(?i)\b(?:mach(?:e)? mal einen plan|plan(?:e)? das|entwirf mal einen ablauf|strukturier(?:e)? mal|"
    r"nur planen|skizziere die schritte)\b"
)
_CORRECTION_RE = re.compile(
    r"(?i)(?:^|\b)(?:korrektur|änderung|ändere|doch lieber|stattdessen|nein,|nicht [a-zäöüß]+ sondern|"
    r"ergänzung|ergänze|wichtig dabei|zusätzlich muss|ohne [a-zäöüß]+)\b"
)
_ORDER_VERB_RE = re.compile(
    r"(?i)^(?:(?:hey|atlas|also|bitte|okay|so|äh|eh)[ ,.!]+)*"
    r"(?:projektauftrag|neuer projektauftrag|delegiere|koordiniere|implementier[e]?|programmier[e]?|"
    r"schreib[e]?|erstell[e]?|bau[e]?|entwickle|entwickel|entwirf|setz[e]? um)\b"
)
_ORDER_TARGET_RE = re.compile(
    r"(?i)(?:skript|script|funktion|klasse|code\b|python|c#|unity|kampfsystem|speichersystem|"
    r"spielmechanik|bewegungssteuerung|dialogsystem|sounddesign|warnrufe|dialoge|npc|prototyp|"
    r"schadensberechnung|gegner|modul|parser|test)"
)
_CONSTRAINT_RE = re.compile(
    r"(?i)\b(?:kein(?:e|en)?\s+[a-zäöüß0-9_-]+|ohne\s+[a-zäöüß0-9_-]+|nur\s+[a-zäöüß0-9_-]+|maximal\s+\d+\s+[a-zäöüß]+)\b"
)


def extract_constraints(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(m.group(0).strip() for m in _CONSTRAINT_RE.finditer(text)))


def classify_intent(
    raw_text: str,
    active_plans: list[ProjectPlan] | None = None,
    scope: Scope | None = None,
    llm_classifier: Callable[[str], dict] | None = None,
) -> IntentResult:
    """Klassifiziert eine Nutzeranfrage sicher; Diskussion/Auskunft starten nie eine Ausführung."""
    text = (raw_text or "").strip()
    if not text:
        return IntentResult(IntentKind.AUSKUNFT, 1.0, False, "Leere Eingabe.", normalized_text="")

    # 1. Harte Sicherheitsregel: Stopp hat immer höchste Priorität
    if _STOP_RE.search(text):
        target = _select_target_plan(active_plans, scope)
        return IntentResult(IntentKind.STOPP, 0.98, False, "Explizites Stopp-Signal erkannt.", target_plan_id=target, normalized_text=text)

    # 2. Harte Sicherheitsregel: Diskussion / Verneinung blockiert jede Umsetzung
    if _DISCUSS_RE.search(text):
        return IntentResult(
            IntentKind.DISKUSSION, 0.95, False, "Reine Besprechung oder expliziter Umsetzungs-Ausschluss.",
            extracted_constraints=extract_constraints(text), normalized_text=text,
        )

    # 3. Korrekturen dürfen nur den passenden bestehenden Auftrag adressieren
    if _CORRECTION_RE.search(text) and active_plans:
        target = _select_target_plan(active_plans, scope)
        return IntentResult(
            IntentKind.KORREKTUR, 0.88, False, "Korrektur/Ergänzung zu bestehendem Auftrag erkannt.",
            target_plan_id=target, extracted_constraints=extract_constraints(text), normalized_text=text,
        )

    # 4. Auskunft / Fähigkeitsfrage / Statusabfrage
    if _CAPABILITY_RE.search(text) or text.endswith("?"):
        if not _ORDER_VERB_RE.search(text):
            return IntentResult(IntentKind.AUSKUNFT, 0.90, False, "Frage oder Auskunftsanfrage erkannt.", normalized_text=text)

    # 5. Reiner Planungswunsch (ohne Ausführungsfreigabe)
    if _PLAN_RE.search(text):
        return IntentResult(
            IntentKind.PLANUNGSWUNSCH, 0.88, False, "Planung ohne direkte Umsetzung angefordert.",
            extracted_constraints=extract_constraints(text), normalized_text=text,
        )

    # 6. Konkreter Auftrag (regelbasiert)
    if _ORDER_VERB_RE.search(text) and _ORDER_TARGET_RE.search(text):
        return IntentResult(
            IntentKind.AUFTRAG, 0.90, True, "Konkreter Umsetzungsauftrag erkannt.",
            extracted_constraints=extract_constraints(text), normalized_text=text,
        )

    # 7. Optionale gemockte/lokale Modellklassifikation (darf Sicherheitsregeln nie aushebeln)
    if llm_classifier is not None:
        raw_out = llm_classifier(text)
        kind = IntentKind(raw_out["kind"])
        allows = kind == IntentKind.AUFTRAG and bool(raw_out.get("allows_execution", False))
        return IntentResult(
            kind=kind,
            confidence=float(raw_out.get("confidence", 0.5)),
            allows_execution=allows,
            reason=str(raw_out.get("reason", "Modellklassifikation")),
            extracted_constraints=extract_constraints(text),
            normalized_text=text,
        )

    # Standardmäßig konservativ als Diskussion einordnen
    return IntentResult(IntentKind.DISKUSSION, 0.60, False, "Unklare Absicht; konservativ ohne Ausführung.", normalized_text=text)


def _select_target_plan(active_plans: list[ProjectPlan] | None, scope: Scope | None) -> str | None:
    if not active_plans:
        return None
    if scope is not None:
        for p in active_plans:
            if p.place.key() == scope.key():
                return p.id
    return active_plans[0].id


def apply_correction(plan: ProjectPlan, correction_text: str) -> ProjectPlan:
    """Ergänzt eine Korrektur ohne bisherige Anforderungen oder Einschränkungen zu löschen."""
    new_constraints = extract_constraints(correction_text)
    if correction_text.strip() and correction_text.strip() not in plan.requirements:
        plan.requirements.append(f"Korrektur: {correction_text.strip()}")
    for c in new_constraints:
        if c not in plan.constraints:
            plan.constraints.append(c)
    return plan


def prioritize_questions(required: list[str], optional: list[str]) -> ClarificationPlan:
    """Trennt unverzichtbare Rückfragen von optionalen Verbesserungen; fragt die wichtigste zuerst."""
    return ClarificationPlan(
        required_questions=[q.strip() for q in required if q.strip()],
        optional_improvements=[o.strip() for o in optional if o.strip()],
    )

