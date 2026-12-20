"""Offline-Tests für Atlas 0.40 (A1, A2, A3)."""
import tempfile
import unittest
from pathlib import Path

from atlas_intent import IntentKind, apply_correction, classify_intent, prioritize_questions
from atlas_roles import (
    CyclicDependencyError,
    DEFAULT_ROLES,
    RoleSpec,
    ready_tasks,
    run_task_with_adapter,
    select_role,
    validate_dag,
)
from atlas_state import (
    InvalidTransitionError,
    PlanStatus,
    PlanStore,
    ProjectPlan,
    RevisionConflictError,
    Scope,
    TaskItem,
    TaskStatus,
    migrate_legacy_plan,
)


class TestA1StateMachine(unittest.TestCase):
    def test_legacy_migration_and_unique_ids(self):
        legacy = {
            "id": "abc123",
            "raw": "Baue ein Dialogsystem",
            "goal": "Dialogsystem entwerfen",
            "requirements": "Kein externes Paket\nDeutsch",
            "questions": "",
            "phase": "Entwurf",
            "rev": 2,
            "place": {"projekt": "Demo", "node": "n1", "pfad": "Dialoge"},
            "tasks": [
                {"owner": "Coder", "job": "Entwurf", "accept": "Läuft"},
                {"owner": "DeepSeek", "job": "Prüfung", "accept": "Logik ok"},
            ],
        }
        plan = migrate_legacy_plan(legacy)
        self.assertEqual(plan.schema_version, 2)
        self.assertEqual(plan.phase, PlanStatus.ENTWURF)
        self.assertEqual(len({t.task_id for t in plan.tasks}), 2)
        self.assertEqual(plan.tasks[1].depends_on, [plan.tasks[0].task_id])

    def test_invalid_transition_keeps_state(self):
        plan = ProjectPlan(id="p1", raw="x", goal="g", requirements=[])
        with self.assertRaises(InvalidTransitionError):
            plan.transition_plan(PlanStatus.ANGENOMMEN)
        self.assertEqual(plan.phase, PlanStatus.ENTWURF)

    def test_revision_conflict_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PlanStore(Path(tmp) / "test.sqlite")
            p = store.create(ProjectPlan(id="p1", raw="x", goal="g", requirements=[]))
            p.goal = "neu"
            store.save(p, expected_rev=1)
            with self.assertRaises(RevisionConflictError):
                store.save(p, expected_rev=1)


class TestA2IntentAndRequirements(unittest.TestCase):
    def test_25_german_cases(self):
        cases = [
            ("Erstmal nur besprechen, wie das Kampfsystem aussehen könnte.", IntentKind.DISKUSSION, False),
            ("Kannst du das technisch umsetzen?", IntentKind.AUSKUNFT, False),
            ("Stopp, sofort aufhören!", IntentKind.STOPP, False),
            ("Nur eine Idee: vielleicht ein dunkles Menü?", IntentKind.DISKUSSION, False),
            ("Wie würdest du das strukturieren?", IntentKind.DISKUSSION, False),
            ("Was ist der Stand beim Speichersystem?", IntentKind.AUSKUNFT, False),
            ("Wie weit bist du damit?", IntentKind.AUSKUNFT, False),
            ("Zeig mir das Ergebnis", IntentKind.AUSKUNFT, False),
            ("Mach mal einen Plan für das Dialogsystem.", IntentKind.PLANUNGSWUNSCH, False),
            ("Plane das ohne Umsetzung.", IntentKind.DISKUSSION, False),
            ("Programmiere eine Schadensberechnung in Python.", IntentKind.AUFTRAG, True),
            ("Erstelle ein Python-Skript für den Parser.", IntentKind.AUFTRAG, True),
            ("Bau ein einfaches Speichersystem als Prototyp.", IntentKind.AUFTRAG, True),
            ("Entwirf ein NPC-System in C#.", IntentKind.AUFTRAG, True),
            ("Projektauftrag: Implementiere einen Test für die Logik.", IntentKind.AUFTRAG, True),
            ("Äh also bitte programmiere eine Funktion für den Sound.", IntentKind.AUFTRAG, True),
            ("Schreibe ein Skript ohne externe Bibliotheken.", IntentKind.AUFTRAG, True),
            ("Noch nicht starten, nur darüber reden.", IntentKind.DISKUSSION, False),
            ("Abbrechen bitte.", IntentKind.STOPP, False),
            ("Vergiss das lieber.", IntentKind.STOPP, False),
            ("Erkläre mal, wie die Klasse aufgebaut ist.", IntentKind.AUSKUNFT, False),
            ("Ist das in Unity möglich?", IntentKind.AUSKUNFT, False),
            ("Kein Auftrag, nur ein Beispiel für ein Menü.", IntentKind.DISKUSSION, False),
            ("Nur planen: Bewegungssteuerung für den Spieler.", IntentKind.PLANUNGSWUNSCH, False),
            ("Implementiere eine Gegner-KI als Python-Modul.", IntentKind.AUFTRAG, True),
        ]
        for text, expected_kind, expected_exec in cases:
            with self.subTest(text=text):
                res = classify_intent(text)
                self.assertEqual(res.kind, expected_kind)
                self.assertEqual(res.allows_execution, expected_exec)

    def test_correction_preserves_requirements(self):
        plan = ProjectPlan(id="p1", raw="Baue Parser", goal="Parser", requirements=["Python 3.10"], constraints=["nur lokal"])
        res = classify_intent("Korrektur: ohne externe Pakete bitte", active_plans=[plan], scope=Scope())
        self.assertEqual(res.kind, IntentKind.KORREKTUR)
        self.assertFalse(res.allows_execution)
        apply_correction(plan, "ohne externe Pakete bitte")
        self.assertIn("Python 3.10", plan.requirements)
        self.assertIn("nur lokal", plan.constraints)

    def test_prioritize_questions(self):
        c = prioritize_questions(["Welches Zielformat?", "Welche Sprache?"], ["Schöneres Logging"])
        self.assertEqual(c.next_question, "Welches Zielformat?")
        self.assertEqual(c.optional_improvements, ["Schöneres Logging"])


class TestA3RolesAndDependencies(unittest.TestCase):
    def test_sequential_and_parallel_ready(self):
        t1 = TaskItem("t1", "Coder", "A", "ok", status=TaskStatus.GEPLANT)
        t2 = TaskItem("t2", "DeepSeek", "B", "ok", status=TaskStatus.BLOCKIERT, depends_on=["t1"])
        t3 = TaskItem("t3", "Mistral", "C", "ok", status=TaskStatus.GEPLANT)
        plan = ProjectPlan(id="p1", raw="x", goal="g", requirements=[], tasks=[t1, t2, t3])
        self.assertEqual([t.task_id for t in ready_tasks(plan)], ["t1", "t3"])

    def test_cyclic_dependency_rejected(self):
        t1 = TaskItem("t1", "Coder", "A", "ok", depends_on=["t2"])
        t2 = TaskItem("t2", "DeepSeek", "B", "ok", depends_on=["t1"])
        with self.assertRaises(CyclicDependencyError):
            validate_dag([t1, t2])

    def test_missing_model_fallback_and_invalid_output(self):
        roles = dict(DEFAULT_ROLES)
        roles["Coder"] = RoleSpec("Coder", "qwen2.5-coder:7b", frozenset({"code"}), frozenset({"python"}), fallback_role="DeepSeek", available=False)
        assignment = select_role("code", registry=roles)
        self.assertTrue(assignment.fallback_used)
        self.assertEqual(assignment.role, "DeepSeek")

        t = TaskItem("t1", "Coder", "Code schreiben", "ok", status=TaskStatus.BEREIT)
        run_task_with_adapter(t, assignment, adapter=lambda model, task: "   ")
        self.assertEqual(t.status, TaskStatus.FEHLGESCHLAGEN)
        self.assertTrue(t.fallback_used)


if __name__ == "__main__":
    unittest.main()

