import copy
import enum
import logging
import threading
import time
from argparse import Namespace
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.output_store.dropped import record_dropped_samples, regenerated_on_restore, store_refs_of
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample

logger = logging.getLogger(__name__)
_MAX_RETAINED_OUTPUTS = 3


class _RolloutExecutorOutputSnapshotter:
    def __init__(self, *, args: Namespace) -> None:
        self._args = args
        self._snapshots: dict[_OutputSnapshotKey, _OutputSnapshotEntry] = {}
        self._lock = threading.Lock()
        self._copier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="output-snapshot")
        self._pending: dict[_OutputSnapshotKey, Future] = {}

    def capture(
        self, *, trainer_model_id: str | None, rollout_id: int, data: list[Sample], metadata: dict[str, Any]
    ) -> None:
        key = _OutputSnapshotKey(trainer_model_id=trainer_model_id, rollout_id=rollout_id)
        assert key not in self._snapshots, (
            f"rollout {rollout_id} of trainer model {trainer_model_id} was captured before; "
            "a replayed batch must not be captured again"
        )

        # A deep copy re-allocates every replay array and token list of the batch (tens of GB for a 397B SWE batch
        # with R3), on the trainer's path. Capture copies only the containers two levels down, which later
        # reassignments and in-place edits of sample fields do not reach, and deep copies those on a worker thread.
        frozen = _OutputSnapshotEntry(
            data=_freeze(data), metadata=_freeze(metadata), phase=_OutputSnapshotPhase.CAPTURED
        )
        with self._lock:
            self._snapshots[key] = frozen
            captured = [one for one, entry in self._snapshots.items() if entry.phase is _OutputSnapshotPhase.CAPTURED]
            for stale in captured[: max(len(captured) - _MAX_RETAINED_OUTPUTS, 0)]:
                del self._snapshots[stale]
        self._pending = {one: future for one, future in self._pending.items() if not future.done()}
        self._pending[key] = self._copier.submit(self._finish_capture, key, frozen)

    def _finish_capture(self, key: "_OutputSnapshotKey", frozen: "_OutputSnapshotEntry") -> None:
        start = time.perf_counter()
        copied = copy.deepcopy(frozen)
        with self._lock:
            if self._snapshots.get(key) is frozen:
                self._snapshots[key] = copied
        logger.info(f"Snapshot of rollout {key.rollout_id} deep-copied in {time.perf_counter() - start:.1f} s")

    def wait_for_captures(self) -> None:
        """Block until every captured batch is deep-copied; replay and save read only finished copies."""
        pending, self._pending = self._pending, {}
        for future in pending.values():
            future.result()

    def get(self, *, trainer_model_id: str | None, rollout_id: int) -> "_OutputSnapshotEntry | None":
        if self._args.ci_inject_missing_prefetched_batch_bug:
            assert self._args.ci_test
            logger.info(
                f"Injected CI bug: refusing to replay rollout {rollout_id} of trainer model {trainer_model_id}"
            )
            self._snapshots.pop(_OutputSnapshotKey(trainer_model_id=trainer_model_id, rollout_id=rollout_id), None)
            return None

        key = _OutputSnapshotKey(trainer_model_id=trainer_model_id, rollout_id=rollout_id)
        if (entry := self._snapshots.get(key)) is None:
            return None
        assert entry.phase is not _OutputSnapshotPhase.CAPTURED, (
            f"rollout {rollout_id} of trainer model {trainer_model_id} was captured by this process "
            "and must not be replayed"
        )
        assert (
            entry.phase is not _OutputSnapshotPhase.REPLAYED
        ), f"rollout {rollout_id} of trainer model {trainer_model_id} was already replayed"

        self._snapshots[key] = replace(entry, phase=_OutputSnapshotPhase.REPLAYED)
        return copy.deepcopy(entry)

    def discard_completed(self, *, completed_rollout_ids: dict[str | None, int]) -> None:
        with self._lock:
            self._snapshots = {
                key: entry
                for key, entry in self._snapshots.items()
                if key.trainer_model_id not in completed_rollout_ids
                or key.rollout_id > completed_rollout_ids[key.trainer_model_id]
            }

    def save(self, directory: Path) -> None:
        self.wait_for_captures()
        save_simple_checkpoint(
            directory=directory,
            data={key: (entry.data, entry.metadata) for key, entry in self._snapshots.items()},
        )

    def load(self, directory: Path) -> None:
        assert not any(
            entry.phase is _OutputSnapshotPhase.CAPTURED for entry in self._snapshots.values()
        ), "the executor restores its untrained outputs before it generates any"
        outputs = load_simple_checkpoint(directory=directory)
        for key, (data, _) in list(outputs.items()):
            if regenerated_on_restore(data, use_output_store=self._args.use_output_store):
                # The batch is neither replayed nor handed back to the data source: output store refs may not
                # outlive the run, and the executor deletes them once loading ends, if it has a store client.
                reason = "restored_output_store_refs" if store_refs_of(data) else "restored_inline_replay"
                logger.warning(
                    f"Dropping untrained rollout batch {key} ({reason}); its {len(data)} samples are not replayed"
                )
                record_dropped_samples(data)
                SampleOwnershipRecorder.log_dropped_samples(args=self._args, samples=data, reason=reason)
                del outputs[key]

        self._snapshots.update(
            {
                key: _OutputSnapshotEntry(data=data, metadata=metadata, phase=_OutputSnapshotPhase.LOADED)
                for key, (data, metadata) in outputs.items()
            }
        )
        logger.info(f"Loaded {len(outputs)} untrained rollout batches")

    def drop_loaded(self, *, reason: str) -> None:
        """Drop the restored untrained batches, e.g. because the data source they came from was reset."""
        for key in [key for key, entry in self._snapshots.items() if entry.phase is _OutputSnapshotPhase.LOADED]:
            data = self._snapshots.pop(key).data
            logger.warning(
                f"Dropping untrained rollout batch {key} ({reason}); its {len(data)} samples are not trained"
            )
            record_dropped_samples(data)
            SampleOwnershipRecorder.log_dropped_samples(args=self._args, samples=data, reason=reason)


class _OutputSnapshotKey(NamedTuple):
    trainer_model_id: str | None
    rollout_id: int


class _OutputSnapshotPhase(enum.Enum):
    CAPTURED = "captured"
    LOADED = "loaded"
    REPLAYED = "replayed"


@dataclass(frozen=True)
class _OutputSnapshotEntry:
    data: list[Sample]
    metadata: dict[str, Any]
    phase: _OutputSnapshotPhase


def _freeze(value: Any) -> Any:
    """Copy ``value``'s samples, lists and dicts two levels down, sharing everything deeper (token ids, arrays)."""
    if isinstance(value, Sample):
        frozen = copy.copy(value)
        for name, field in vars(frozen).items():
            setattr(frozen, name, _freeze_field(field))
        return frozen
    if isinstance(value, list) and value and isinstance(value[0], (Sample, list)):
        return [_freeze(one) for one in value]
    return _freeze_field(value)


def _freeze_field(value: Any) -> Any:
    if isinstance(value, list):
        return value.copy()
    if isinstance(value, dict):
        return {key: one.copy() if isinstance(one, (list, dict)) else one for key, one in value.items()}
    return value
