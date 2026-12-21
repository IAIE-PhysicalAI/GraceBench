"""Resumable real-video probe; cache raw model responses and keep original records intact."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import threading
import time
from pathlib import Path

from core import ArkVideoReviewer, atomic_write_json, evaluate_run, load_env_file

PRINT_LOCK = threading.Lock()


def announce(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


class LoggedReviewer(ArkVideoReviewer):
    def __init__(self, output: Path, *, cached_videos_only: bool = False, use_cache: bool = True,
                 cache_source: Path | None = None, cache_only: bool = False,
                 reuse_state_continuity: bool = True):
        configured = ArkVideoReviewer.from_environment()
        super().__init__(configured.endpoint, configured.api_key, configured.model,
                         fps=configured.fps, timeout=240, retries=2, reuse_state_continuity=reuse_state_continuity)
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.last_mappings: list[dict] = []
        self.repair_note = ""
        self.request_count = 0
        self.cached_count = 0
        self.cached_videos_only = cached_videos_only
        self.use_cache = use_cache
        self.cache_source = cache_source or self.output
        self.cache_only = cache_only

    def _request_json(self, content, max_tokens):
        if self.repair_note:
            content = [*content, {"type": "text", "text": self.repair_note}]
        fingerprint = hashlib.sha256(json.dumps(
            [self.model, content, max_tokens], ensure_ascii=False, sort_keys=True
        ).encode()).hexdigest()
        cache = self.output / f"request-{fingerprint}.json"
        source_cache = self.cache_source / cache.name
        if self.use_cache and source_cache.exists():
            previous = json.loads(source_cache.read_text())
            if "result" in previous:
                self.cached_count += 1
                return previous["result"]
        if self.cache_only:
            raise ValueError("Cache miss; live model requests disabled")
        if self.cached_videos_only and any(c.get("type") == "video_url" for c in content):
            raise ValueError("No cached response for this video request; video retransmission disabled")
        self.request_count += 1
        number = self.request_count
        announce(f"[{self.output.parent.name}] model request {number} starting")
        started = time.time()
        metadata = {"model": self.model, "started_at_epoch": started,
                    "max_tokens": max_tokens, "fingerprint": fingerprint,
                    "text_inputs": [c["text"] for c in content if c.get("type") == "text"],
                    "video_count": sum(c.get("type") == "video_url" for c in content)}
        try:
            result = super()._request_json(content, max_tokens)
            metadata.update(result=result, elapsed_seconds=time.time() - started)
            atomic_write_json(cache, metadata)
            announce(f"[{self.output.parent.name}] model request {number} finished in {metadata['elapsed_seconds']:.1f}s")
            return result
        except Exception as error:
            metadata.update(error=str(error), elapsed_seconds=time.time() - started)
            atomic_write_json(cache, metadata)
            raise

    def map_step(self, *args, **kwargs):
        previous_note = self.repair_note
        try:
            for attempt in range(3):
                try:
                    mapping = super().map_step(*args, **kwargs)
                    self.last_mappings.append(mapping)
                    return mapping
                except ValueError as error:
                    if attempt == 2:
                        raise
                    self.repair_note = (
                        f"上一次响应未通过校验：{error}。请重新核对视频和候选语义定义。"
                        "先匹配任务子图，找不到用unmatched；不要返回节点ID。"
                        "行为只使用on_path、stagnation、deviation、recovery、neutral。"
                    )
        finally:
            self.repair_note = previous_note

    def _review_behavior(self, mappings, instruction, task_subgraph):
        self.last_mappings = mappings
        return super()._review_behavior(mappings, instruction, task_subgraph)


def evaluate_sample(sample, args, code_hash):
    directory = args.output / "samples" / sample["sample_id"]
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_path = directory / "evaluation_snapshot.json"
    if snapshot_path.exists():
        prior = json.loads(snapshot_path.read_text())
        if prior.get("probe", {}).get("source_code_sha256") == code_hash:
            announce(f"[{sample['sample_id']}] already completed")
            return {"sample_id": sample["sample_id"], "status": "completed", "cached": True}
    reviewer = LoggedReviewer(directory / "requests", cached_videos_only=args.cached_videos_only)
    started = time.time()
    announce(f"[{sample['sample_id']}] evaluating {sample['run_id']} ({sample['step_count']} steps)")
    try:
        result = evaluate_run(Path(sample["run_dir"]), reviewer,
                              tasks_path=args.tasks, utg_path=args.utg,
                              app=sample["app"], run_id=sample["run_id"])
        result["probe"] = {"source_code_sha256": code_hash, "sample": sample,
                           "node_representation": "semantic_definition",
                           "elapsed_seconds": time.time() - started,
                           "live_requests": reviewer.request_count, "cached_requests": reviewer.cached_count}
        atomic_write_json(snapshot_path, result)
        (directory / "failed.json").unlink(missing_ok=True)
        m = result["metrics"]
        announce(f"[{sample['sample_id']}] COMPLETED: unmatched={m['unmatched_step_count']}, "
                 f"semantic_deviation={m['semantic_deviation_count']}, DR={m['off_path_rate']}")
        return {"sample_id": sample["sample_id"], "status": "completed"}
    except Exception as error:
        failure = {"sample": sample, "source_code_sha256": code_hash,
                   "node_representation": "semantic_definition",
                   "error_type": type(error).__name__, "error": str(error),
                   "elapsed_seconds": time.time() - started,
                   "live_requests": reviewer.request_count, "cached_requests": reviewer.cached_count,
                   "partial_mappings": copy.deepcopy(reviewer.last_mappings),
                   "final_review": copy.deepcopy(reviewer.final_review)}
        atomic_write_json(directory / "failed.json", failure)
        announce(f"[{sample['sample_id']}] FAILED: {error}")
        return {"sample_id": sample["sample_id"], "status": "failed", "error": str(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--utg", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", nargs="*")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cached-videos-only", action="store_true", help="Replay video responses from cache; allow new text-only reviews")
    args = parser.parse_args()
    load_env_file(args.env_file)
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent
    code_hash = hashlib.sha256(b"".join((source / f).read_bytes() for f in
                             ("core.py", "graph_context.py", "state_continuity.py", "behavior_rules.py", "task_metrics.py", "docs/evaluation_contract.md", "docs/behavior_review_prompt.txt"))).hexdigest()
    manifest = json.loads(args.manifest.read_text())
    samples = [s for s in manifest["samples"] if not args.samples or s["sample_id"] in args.samples]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_sample, sample, args, code_hash) for sample in samples]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            atomic_write_json(args.output / "run_status.json", {"source_code_sha256": code_hash,
                                                               "results": results, "requested": len(samples)})
    announce(f"Done: {sum(r['status']=='completed' for r in results)}/{len(samples)} completed")


if __name__ == "__main__":
    main()
