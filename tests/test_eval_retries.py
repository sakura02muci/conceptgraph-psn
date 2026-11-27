import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_pilot_eval as pilot


class EpisodeRetryTests(unittest.TestCase):
    def run_fixture(self, root, *, interrupted=False, collision=False):
        manifest, tasks, model = (root / n for n in ('manifest.json', 'tasks.json', 'model.json'))
        manifest.write_text(json.dumps({'task_ids': ['1']}))
        tasks.write_text(json.dumps([{'episode_id': '1'}]))
        model.write_text('{}')
        output = root / 'output'
        attempts = []

        def run(command, **kwargs):
            attempts.append(command)
            if interrupted and len(attempts) == 1:
                kwargs['stdout'].write('RuntimeError: LLM connection failed: Connection refused\n')
                return subprocess.CompletedProcess(command, 1)
            kwargs['stdout'].write('completed simulator episode\n')
            (output / 'episode_1.json').write_text(json.dumps({
                'task_id': '1', 'action_count': 1, 'actions': ['forward'],
                'simulator_feedback': {'success': False, 'collision': collision,
                                       'termination_reason': 'collision' if collision else 'planner_finish'},
            }))
            return subprocess.CompletedProcess(command, 0)

        argv = ['eval', '--manifest', str(manifest), '--task-file', str(tasks),
                '--model-config', str(model), '--python', sys.executable,
                '--output-dir', str(output), '--model-outage-retries', '2']
        with patch.object(sys, 'argv', argv), patch.object(pilot, 'ROOT', root), \
                patch.object(pilot, 'collect_run_provenance', return_value={
                    'scene_config_path': str(root / 'scene.jsonc')}), \
                patch.object(pilot.subprocess, 'run', side_effect=run), \
                patch.object(pilot.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
            rc = pilot.main()
        return rc, attempts, output

    def test_interrupted_attempt_is_preserved_and_retried_once(self):
        with tempfile.TemporaryDirectory() as directory:
            rc, attempts, output = self.run_fixture(Path(directory), interrupted=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(attempts), 2)
            self.assertIn('Connection refused', (output/'episode_1.attempt_1.log').read_text())
            self.assertIn('completed', (output/'episode_1.log').read_text())
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['completed_task_count'], 1)
            self.assertEqual(summary['failed_attempt_count'], 1)
            self.assertEqual(summary['task_success_rate'], 0.)

    def test_completed_navigation_failure_or_collision_is_never_retried(self):
        for collision in (False, True):
            with self.subTest(collision=collision), tempfile.TemporaryDirectory() as directory:
                rc, attempts, output = self.run_fixture(Path(directory), collision=collision)
                self.assertEqual(rc, 0)
                self.assertEqual(len(attempts), 1)
                self.assertFalse((output/'errors.jsonl').exists())
