"""Bounded trajectory concurrency with isolated reviewers and end-to-end timing."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from core import atomic_write_json, evaluate_run, load_env_file
from run_local_probe import LoggedReviewer
from task_metrics import aggregate_task_metrics, validate_evaluation_snapshot


class ActivityCounter:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def enter(self):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def leave(self):
        with self.lock:
            self.active -= 1


class BatchReviewer(LoggedReviewer):
    def __init__(self, output: Path, *, request_slots: threading.Semaphore,
                 request_activity: ActivityCounter, use_cache: bool = True,
                 cache_source: Path | None = None, cache_only: bool = False,
                 reuse_state_continuity: bool = True):
        super().__init__(output, use_cache=use_cache, cache_source=cache_source, cache_only=cache_only, reuse_state_continuity=reuse_state_continuity)
        self.request_slots = request_slots
        self.request_activity = request_activity
        self.request_events: list[dict[str, Any]] = []
        self.phase_events: list[dict[str, Any]] = []

    def _request_json(self, content, max_tokens):
        started = time.perf_counter()
        queued_at = time.time()
        before = self.cached_count
        with self.request_slots:
            acquired = time.perf_counter()
            self.request_activity.enter()
            status = 'completed'
            try:
                return super()._request_json(content, max_tokens)
            except Exception:
                status = 'failed'
                raise
            finally:
                self.request_activity.leave()
                self.request_events.append({'started_at_epoch': queued_at,
                    'finished_at_epoch': time.time(), 'elapsed_seconds': time.perf_counter() - started,
                    'slot_wait_seconds': acquired - started, 'status': status,
                    'cache_hit': self.cached_count > before,
                    'video_count': sum(c.get('type') == 'video_url' for c in content)})

    def _phase(self, name, call, *args, **kwargs):
        started = time.perf_counter()
        status = 'completed'
        try:
            return call(*args, **kwargs)
        except Exception:
            status = 'failed'
            raise
        finally:
            self.phase_events.append({'phase': name, 'elapsed_seconds': time.perf_counter() - started,
                                      'status': status})

    def map_step(self, *args, **kwargs):
        step = args[0] if args else kwargs['step']
        return self._phase(f'mapping:{step["step"]}', super().map_step, *args, **kwargs)

    def _review_behavior(self, *args, **kwargs):
        return self._phase('final_review:behavior', super()._review_behavior, *args, **kwargs)

    def _review_loops(self, *args, **kwargs):
        return self._phase('final_review:loops', super()._review_loops, *args, **kwargs)

    def _review_terminal(self, *args, **kwargs):
        return self._phase('final_review:success', super()._review_terminal, *args, **kwargs)


def source_hash() -> str:
    root = Path(__file__).resolve().parent
    files = ('core.py', 'graph_context.py', 'state_continuity.py', 'behavior_rules.py', 'task_metrics.py',
             'run_local_probe.py', 'batch.py', 'docs/evaluation_contract.md', 'docs/behavior_review_prompt.txt')
    return hashlib.sha256(b''.join((root / f).read_bytes() for f in files)).hexdigest()


def run_batch(samples: list[dict[str, Any]], *, tasks: Path, utg: Path, output: Path,
              workers: int = 4, request_workers: int | None = None, use_cache: bool = True,
              cache_source: Path | None = None, cache_only: bool = False,
              evaluate: Callable = evaluate_run, reviewer_factory: Callable = BatchReviewer,
              started_at: float | None = None, reuse_state_continuity: bool = True) -> dict[str, Any]:
    """Each worker runs a complete trajectory sequentially; no reviewer is shared."""
    started = started_at if started_at is not None else time.perf_counter()
    if workers < 1 or (request_workers is not None and request_workers < 1):
        raise ValueError('Concurrency must be positive')
    ids = [s.get('sample_id') for s in samples]
    if not samples or any(not isinstance(i, str) or not i or Path(i).name != i or i in {'.', '..'} for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('Batch requires unique safe sample_id values and at least one trajectory')
    if cache_only and not use_cache:
        raise ValueError('cache_only requires cache reads')
    output.mkdir(parents=True, exist_ok=True)
    code_hash = source_hash()
    slots = threading.BoundedSemaphore(request_workers or workers)
    trajectory_activity, request_activity = ActivityCounter(), ActivityCounter()
    batch_id = dt.datetime.now(dt.timezone.utc).isoformat()
    queued_at = time.perf_counter()
    queued_epoch = time.time()
    results: dict[str, dict[str, Any]] = {}
    snapshots: dict[str, dict[str, Any]] = {}
    timeline_lock = threading.Lock()

    def job(sample):
        sample_id = sample['sample_id']
        directory = output / 'samples' / sample_id
        directory.mkdir(parents=True, exist_ok=True)
        task_started = time.perf_counter()
        task_epoch = time.time()
        trajectory_activity.enter()
        reviewer = None
        try:
            reviewer = reviewer_factory(directory / 'requests', request_slots=slots,
                request_activity=request_activity, use_cache=use_cache,
                cache_source=cache_source / 'samples' / sample_id / 'requests' if cache_source else None,
                cache_only=cache_only, reuse_state_continuity=reuse_state_continuity)
            snapshot = evaluate(Path(sample['run_dir']), reviewer, tasks_path=tasks,
                utg_path=Path(sample.get('utg_path') or utg), app=sample.get('app'),
                run_id=sample.get('run_id'), task_number=sample.get('task_number'),
                task_subgraph_path=Path(sample['task_subgraph_path']) if sample.get('task_subgraph_path') else None)
            validate_evaluation_snapshot(snapshot)
            snapshot['batch'] = {'batch_id': batch_id, 'source_code_sha256': code_hash, 'sample': sample,
                                 'trajectory_workers': workers, 'request_workers': request_workers or workers}
            snapshot['probe'] = {'sample': sample, 'source_code_sha256': code_hash,
                'elapsed_seconds': time.perf_counter() - task_started,
                'live_requests': reviewer.request_count, 'cached_requests': reviewer.cached_count}
            timing = {'queue_wait_seconds': task_started - queued_at,
                'started_at_epoch': task_epoch, 'phase_events': reviewer.phase_events,
                'request_events': reviewer.request_events}
            snapshot['timing'] = timing
            path = directory / 'evaluation_snapshot.json'
            write_started = time.perf_counter()
            atomic_write_json(path, snapshot)
            timing['snapshot_write_seconds'] = time.perf_counter() - write_started
            timing['processing_seconds'] = time.perf_counter() - task_started
            timing['end_to_end_seconds'] = time.perf_counter() - queued_at
            timing['finished_at_epoch'] = time.time()
            snapshot['probe']['elapsed_seconds'] = timing['processing_seconds']
            atomic_write_json(path, snapshot)
            (directory / 'failed.json').unlink(missing_ok=True)
            with timeline_lock:
                snapshots[sample_id] = snapshot
            return {'sample_id': sample_id, 'status': 'completed', 'snapshot': str(path.resolve()),
                    'timing': timing, 'live_requests': reviewer.request_count, 'cached_requests': reviewer.cached_count}
        except Exception as error:
            failure = {'sample_id': sample_id, 'sample': sample, 'status': 'failed',
                'error_type': type(error).__name__, 'error': str(error),
                'partial_mappings': copy.deepcopy(getattr(reviewer, 'last_mappings', [])),
                'final_review': copy.deepcopy(getattr(reviewer, 'final_review', {})),
                'timing': {'queue_wait_seconds': task_started - queued_at,
                    'processing_seconds': time.perf_counter() - task_started,
                    'end_to_end_seconds': time.perf_counter() - queued_at,
                    'started_at_epoch': task_epoch, 'finished_at_epoch': time.time(),
                    'phase_events': getattr(reviewer, 'phase_events', []),
                    'request_events': getattr(reviewer, 'request_events', [])},
                'live_requests': getattr(reviewer, 'request_count', 0),
                'cached_requests': getattr(reviewer, 'cached_count', 0)}
            atomic_write_json(directory / 'failed.json', failure)
            # Never let a previous success stand in for this failed invocation.
            (directory / 'evaluation_snapshot.json').unlink(missing_ok=True)
            return failure
        finally:
            trajectory_activity.leave()

    def write_status(status):
        ordered = [results[sid] for sid in ids if sid in results]
        record = {'status': status, 'batch_id': batch_id, 'source_code_sha256': code_hash,
            'requested': len(samples), 'completed': sum(r['status'] == 'completed' for r in ordered),
            'failed': sum(r['status'] == 'failed' for r in ordered), 'results': ordered,
            'workers': workers, 'request_workers': request_workers or workers,
            'peak_active_trajectories': trajectory_activity.peak, 'peak_active_requests': request_activity.peak,
            'cache_reads_enabled': use_cache, 'cache_only': cache_only,
            'state_continuity_reuse': reuse_state_continuity,
            'live_requests': sum(r['live_requests'] for r in ordered),
            'cached_requests': sum(r['cached_requests'] for r in ordered),
            'end_to_end_seconds': time.perf_counter() - started,
            'started_at_epoch': queued_epoch - (queued_at - started), 'finished_at_epoch': time.time()}
        atomic_write_json(output / 'batch_summary.json', record)
        return record

    atomic_write_json(output / 'manifest.json', {'selection': 'multi-trajectory benchmark', 'samples': samples})
    write_status('running')
    # Submit a bounded window, rather than queueing every trajectory at once.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        iterator = iter(samples)
        pending = {}
        for _ in range(min(workers, len(samples))):
            sample = next(iterator)
            pending[pool.submit(job, sample)] = sample
        while pending:
            done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                sample = pending.pop(future)
                result = future.result()
                results[sample['sample_id']] = result
                print(f"[{sample['sample_id']}] {result['status']} in {result['timing']['processing_seconds']:.1f}s", flush=True)
                write_status('running')
                next_sample = next(iterator, None)
                if next_sample is not None:
                    pending[pool.submit(job, next_sample)] = next_sample
    aggregate = aggregate_task_metrics([snapshots[sid] for sid in ids if sid in snapshots])
    atomic_write_json(output / 'aggregate_metrics.json', aggregate)
    return write_status('completed')


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description='Concurrent trajectories; sequential mapping within each trajectory')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--utg', type=Path, required=True)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--request-workers', type=int)
    parser.add_argument('--samples', nargs='*')
    parser.add_argument('--no-state-reuse', action='store_true', help='Disable video-supported node reuse for controlled comparisons')
    parser.add_argument('--no-cache', action='store_true', help='Never read response caches; measure cold end-to-end execution')
    parser.add_argument('--cache-source', type=Path, help='Read matching request caches from an earlier batch')
    parser.add_argument('--cache-only', action='store_true', help='Reject any cache miss; never make a live model request')
    args = parser.parse_args()
    if args.env_file:
        load_env_file(args.env_file.resolve())
    manifest = json.loads(args.manifest.read_text())
    samples = [s for s in manifest['samples'] if not args.samples or s['sample_id'] in args.samples]
    result = run_batch(samples, tasks=args.tasks.resolve(), utg=args.utg.resolve(), output=args.output.resolve(),
        workers=args.workers, request_workers=args.request_workers, use_cache=not args.no_cache,
        cache_source=args.cache_source.resolve() if args.cache_source else None, cache_only=args.cache_only,
        started_at=started, reuse_state_continuity=not args.no_state_reuse)
    print(json.dumps({k: result[k] for k in ('requested', 'completed', 'failed', 'workers',
        'end_to_end_seconds', 'peak_active_trajectories', 'peak_active_requests', 'live_requests', 'cached_requests')}, indent=2))


if __name__ == '__main__':
    main()
