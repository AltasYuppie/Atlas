"""Independent acceptance checks for the A1-A3 candidate."""
from contextlib import closing
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from atlas_state import AtlasStateError, PlanStatus, PlanStore, ProjectPlan, Scope, TaskItem, TaskStatus
from atlas_intent import classify_intent, apply_correction
from atlas_roles import RoleAssignment, PlanningError, ready_tasks, run_task_with_adapter, select_role


class IndependentAcceptanceTests(unittest.TestCase):
    def test_scope_mismatch_never_targets_another_project(self):
        plan = ProjectPlan(id="one", raw="Build A", goal="A", requirements=[],
                           place=Scope("project-a","node-a","A"))
        result = classify_intent("Stopp", active_plans=[plan], scope=Scope("project-b","node-b","B"))
        self.assertIsNone(result.target_plan_id, "A stop in another project must not target project A.")

    def test_existing_sqlite_schema_can_be_opened_and_saved(self):
        legacy={"id":"old","raw":"Plan","goal":"Plan","requirements":"Python",
                "questions":"","phase":"Entwurf","rev":2,"tasks":[]}
        with tempfile.TemporaryDirectory() as folder:
            filename=Path(folder)/"legacy.sqlite"
            with closing(sqlite3.connect(filename)) as connection, connection:
                connection.execute("CREATE TABLE plans(id TEXT PRIMARY KEY, data TEXT)")
                connection.execute("INSERT INTO plans VALUES(?,?)",("old",json.dumps(legacy)))
            store=PlanStore(filename)
            plan=store.read("old")
            previous=plan.rev
            plan.goal="Updated"
            store.save(plan,expected_rev=previous)
            self.assertEqual(store.read("old").goal,"Updated")

    def test_blocked_task_never_invokes_adapter(self):
        task=TaskItem("t1","Coder","Code","Criterion",status=TaskStatus.BLOCKIERT,depends_on=["t0"])
        assignment=RoleAssignment("Coder","local-test","Test")
        adapter=Mock(return_value="Draft")
        try:
            run_task_with_adapter(task,assignment,adapter)
        except (ValueError, PlanningError, AtlasStateError):
            pass
        adapter.assert_not_called()
        self.assertEqual(task.status,TaskStatus.BLOCKIERT)

    def test_stopped_plan_has_no_ready_tasks(self):
        task=TaskItem("t1","Coder","Code","Criterion",status=TaskStatus.BEREIT)
        plan=ProjectPlan(id="one",raw="Build",goal="Build",requirements=[],phase=PlanStatus.GESTOPPT,tasks=[task])
        self.assertEqual(ready_tasks(plan),[])

    def test_empty_registry_means_no_available_models(self):
        selected=select_role("code",registry={})
        self.assertFalse(selected.available)

    def test_repeated_correction_does_not_duplicate_requirements(self):
        plan=ProjectPlan(id="one",raw="Build",goal="Build",requirements=["Python"])
        for _ in range(2):
            apply_correction(plan,"Ohne externe Abhängigkeiten")
        self.assertEqual(plan.requirements.count("Korrektur: Ohne externe Abhängigkeiten"),1)


if __name__=="__main__":
    unittest.main()

