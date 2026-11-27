import json
from pathlib import Path
import tempfile
import unittest

from scripts import run_fixed10_comparison as fixed


class FixedTenTests(unittest.TestCase):
    def test_original_cohort_has_not_changed(self):
        cohort = fixed.load_cohort()
        self.assertEqual(cohort["task_ids"], ["24", "45", "68", "120", "3", "166",
                                             "207", "142", "5", "12"])
        self.assertEqual(cohort["task_count"], 10)

    def test_every_task_runs_once_per_variant(self):
        tasks = fixed.load_cohort()["task_ids"]
        jobs = fixed.make_jobs(tasks)
        self.assertEqual(len(jobs), 20)
        for variant in ("v6", "v7"):
            self.assertEqual([job["task_id"] for job in jobs if job["variant"] == variant], tasks)
        self.assertEqual([job["variant"] for job in jobs[:4]], ["v6", "v7", "v7", "v6"])

    def test_three_task_subset_cannot_be_the_fixed_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({"task_ids": ["24", "5", "68"], "action_budget": 100}))
            with self.assertRaises(ValueError):
                fixed.load_cohort(path)

    def test_v8_candidate_still_runs_twenty_matched_episodes(self):
        tasks = fixed.load_cohort()["task_ids"]
        jobs = fixed.make_jobs(tasks, "v8")
        self.assertEqual(len(jobs), 20)
        self.assertEqual([job["task_id"] for job in jobs if job["variant"] == "v8"], tasks)
        self.assertNotIn("v7", [job["variant"] for job in jobs])

    def test_completed_collision_is_not_an_infrastructure_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            fixed.dump(output / "completion.json", {"all_children_completed": True})
            fixed.dump(output / "cleanup.json", {"owned_server_stopped": True, "production_configs_unchanged": True})
            fixed.dump(output / "episode_5.json", {"evaluation": {"collision": True, "task_success": False}})
            self.assertTrue(fixed.completed_attempt(output, "5", 0))
            self.assertFalse(fixed.completed_attempt(output, "5", 1))

    def test_v9_candidate_uses_the_same_frozen_ten_tasks(self):
        tasks = fixed.load_cohort()["task_ids"]
        jobs = fixed.make_jobs(tasks, "v9")
        self.assertEqual(len(jobs), 20)
        self.assertEqual([job["task_id"] for job in jobs if job["variant"] == "v9"], tasks)
        self.assertEqual([job["task_id"] for job in jobs if job["variant"] == "v6"], tasks)

    def test_partial_report_does_not_claim_complete_ten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            tasks = fixed.load_cohort()["task_ids"]
            state = {"status": "running", "task_ids": tasks, "jobs": fixed.make_jobs(tasks)}
            fixed.write_report(output, state)
            report = fixed.load(output / "analysis.json")
            self.assertFalse(report["complete_fixed10_comparison"])
            self.assertFalse(report["all_pair_checks_pass"])
            self.assertEqual(report["groups"]["v7"]["selected"], 10)
            self.assertEqual(report["groups"]["v7"]["completed"], 0)
