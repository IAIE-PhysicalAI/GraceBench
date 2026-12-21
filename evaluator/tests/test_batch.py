from __future__ import annotations
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
import concurrent.futures
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch import run_batch, BatchReviewer, ActivityCounter
from core import ArkVideoReviewer
from run_local_probe import LoggedReviewer
from behavior_rules import POLICY_VERSION, FORWARD_REENTRY_RULE


class FakeReviewer:
    def __init__(self, output, **kwargs):
        self.output = output
        self.request_count = 0
        self.cached_count = 0
        self.phase_events = []
        self.request_events = []
        self.last_mappings = []
        self.final_review = {}


def fake_snapshot(sample_id):
    return {'schema_version': 'video-trace-evaluation.v4', 'evaluation_policy_version': POLICY_VERSION,
        'agent_triples': [{'step': 0, 'behavior': 'on_path', 'match_status': 'matched',
                          'recorded_action': {'type': 'CLICK'}, 'to': sample_id}],
        'metrics': {'terminal_success': True, 'risk_violation_count': 0,
                    'required_edges': {'completed': 1, 'total': 1, 'rate': 1}, 'off_path_rate': 0},
        'reviewer': {'final_review': {'status': 'completed', 'order': ['behavior', 'loops', 'success'],
            'graph_reentry': {'status': 'completed', 'rule': FORWARD_REENTRY_RULE, 'segments': [], 'candidate_count': 0, 'accepted_count': 0, 'semantic_status': 'completed'},
            'unmatched': [], 'loops': {'loop_events': []}, 'success': {'status': 'completed', 'step': 0,
                'terminal_success': True, 'visible_state': sample_id, 'evidence': 'Visible target', 'missing_evidence': ''}}}}


class BatchTests(unittest.TestCase):
    def test_global_request_limit_bounds_independent_reviewers(self):
        configured=ArkVideoReviewer('https://example.invalid','dummy','fake')
        slots=threading.BoundedSemaphore(1)
        counter=ActivityCounter()
        lock=threading.Lock()
        active,peak=0,0
        def network(*args,**kwargs):
            nonlocal active,peak
            with lock:
                active+=1;peak=max(peak,active)
            time.sleep(.02)
            with lock: active-=1
            return {'result':'ok'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ArkVideoReviewer,'from_environment',return_value=configured):
            reviewers=[BatchReviewer(Path(tmp)/str(i),request_slots=slots,request_activity=counter,use_cache=False) for i in range(3)]
            with patch.object(ArkVideoReviewer,'_request_json',side_effect=network), concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                results=list(pool.map(lambda r:r._request_json([{'type':'text','text':'test'}],100),reviewers))
            self.assertEqual(peak,1)
            self.assertEqual(counter.peak,1)
            self.assertEqual(len(results),3)
            self.assertTrue(any(r.request_events[0]['slot_wait_seconds']>.01 for r in reviewers))

    def test_concurrent_trajectories_have_isolated_reviewers_and_include_queue_time(self):
        lock = threading.Lock()
        reviewers = []
        active, peak = 0, 0
        def evaluate(run, reviewer, **kwargs):
            nonlocal active, peak
            with lock:
                reviewers.append(reviewer)
                active += 1
                peak = max(peak, active)
            # Simulate expensive sequential work; the batch is permitted to overlap trajectories.
            time.sleep(.03)
            with lock:
                active -= 1
            return fake_snapshot(run.name)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = [{'sample_id': f'case{i}', 'run_dir': f'/case{i}'} for i in range(4)]
            result = run_batch(samples, tasks=root/'tasks', utg=root/'utg', output=root/'out', workers=2,
                               evaluate=evaluate, reviewer_factory=FakeReviewer)
            self.assertEqual(result['completed'], 4)
            self.assertEqual(peak, 2)
            self.assertEqual(len({id(r) for r in reviewers}), 4)
            self.assertEqual(result['peak_active_trajectories'], 2)
            self.assertGreater(result['results'][2]['timing']['queue_wait_seconds'], .02)
            for item in result['results']:
                self.assertGreaterEqual(item['timing']['processing_seconds'], .03)
                self.assertGreaterEqual(item['timing']['end_to_end_seconds'], item['timing']['processing_seconds'])
                snapshot=json.loads(Path(item['snapshot']).read_text())
                self.assertEqual(snapshot['agent_triples'][0]['to'], item['sample_id'])

    def test_failure_is_isolated_and_stale_success_is_removed(self):
        def evaluate(run, reviewer, **kwargs):
            if run.name == 'bad':
                raise ValueError('Synthetic invalid evidence')
            return fake_snapshot(run.name)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root/'out/samples/bad/evaluation_snapshot.json'
            old.parent.mkdir(parents=True)
            old.write_text('{}')
            result = run_batch([{'sample_id': n, 'run_dir': '/'+n} for n in ('bad','good')],
                tasks=root/'tasks', utg=root/'utg', output=root/'out', workers=2,
                evaluate=evaluate, reviewer_factory=FakeReviewer)
            self.assertEqual((result['completed'],result['failed']), (1,1))
            self.assertFalse(old.exists())
            self.assertTrue((old.parent/'failed.json').exists())
            self.assertEqual(json.loads((root/'out/aggregate_metrics.json').read_text())['task_count'],1)

    def test_duplicate_or_unsafe_job_ids_are_rejected_before_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for ids in (['same','same'], ['../escape'], ['']):
                with self.assertRaises(ValueError):
                    run_batch([{'sample_id': n,'run_dir':'/x'} for n in ids], tasks=root/'t', utg=root/'u',output=root/'o',reviewer_factory=FakeReviewer)

    def test_cold_mode_ignores_existing_request_cache_and_cache_only_never_uses_network(self):
        configured=ArkVideoReviewer('https://example.invalid','dummy','fake')
        content=[{'type':'text','text':'test prompt'}]
        fingerprint=hashlib.sha256(json.dumps(['fake',content,100],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(ArkVideoReviewer,'from_environment',return_value=configured):
            root=Path(tmp)
            source=root/'source';source.mkdir()
            (source/f'request-{fingerprint}.json').write_text(json.dumps({'result':{'answer':'cached'}}))
            cold=LoggedReviewer(root/'cold',use_cache=False,cache_source=source)
            with patch.object(ArkVideoReviewer,'_request_json',return_value={'answer':'live'}) as network:
                self.assertEqual(cold._request_json(content,100)['answer'],'live')
                network.assert_called_once()
                self.assertEqual(cold.cached_count,0)
            replay=LoggedReviewer(root/'replay',cache_source=source,cache_only=True)
            with patch.object(ArkVideoReviewer,'_request_json') as network:
                self.assertEqual(replay._request_json(content,100)['answer'],'cached')
                with self.assertRaisesRegex(ValueError,'live model requests disabled'):
                    replay._request_json([{'type':'text','text':'miss'}],100)
                network.assert_not_called()
            self.assertEqual(replay.request_count,0)


if __name__ == '__main__':
    unittest.main()
