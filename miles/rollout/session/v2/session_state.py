"""Session state over the trajectory tree: always-branch serving.

This module is the serving policy on top. A request is never rejected for mismatching stored history and never
destroys anything: it attaches at the deepest matching node, its unmatched
suffix becomes the new branch's delta, and whatever is not a clean
extension just grows a sibling or a new root. Whether a branch was a retry
is decided later by the sample_picker, not here.

Concurrency contract: single lock on the whole tree. A commit only appends a new
node under the parent the request attached to, so concurrent generations from
the same spot become sibling nodes instead of a conflict.

The tree is the whole state. Serving a request is
``prepare_token_ids_and_request_args`` (``attach_point_for_request``, pure: which
node the request continues; the request args against that node's ``turn_args``;
the prompt rendered under that node) and then ``commit_generation`` under that
node. What ``GET /sessions`` shows as a single chain is
``SessionStateV2.latest()``, the most recently committed generation's path —
derived, never stored.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import MessageValidationError, TokenizationError, TruncatedGenerationError
from miles.rollout.session.linear_trajectory import SessionRegistry, assert_pretokenized_prefix
from miles.rollout.session.request_args import PreparedChatRequest, prepare_chat_request
from miles.rollout.session.types import SessionRecord
from miles.rollout.session.v2.tree_trajectory import AttachPoint, SessionTree, TrajectoryNode
from miles.utils.chat_template_utils.message_matcher_hub import SessionMessageMatcher
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizer, extract_template_args

logger = logging.getLogger(__name__)


@dataclass
class SessionStateV2:
    """Per-session concurrency container plus the trajectory forest.

    The forest is the whole state; ``latest()`` derives the single chain that
    ``GET /sessions`` serves. A failed first turn commits nothing, so the
    session stays fully retryable.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    closing: bool = field(default=False, repr=False, compare=False)
    tree: SessionTree = field(default_factory=SessionTree)
    evaluation: bool = False
    sampling_defaults: dict[str, Any] = field(default_factory=dict)
    sampling_support_replay: bool = False

    def latest(self) -> TrajectoryNode | None:
        """The most recently committed generation (always a leaf), or ``None``
        before the first commit. Its root->node path is the single-chain view."""
        return self.tree.nodes[-1] if self.tree.nodes else None


def attach_point_for_request(
    state: SessionStateV2,
    request_messages: list[dict[str, Any]],
    *,
    message_matcher: SessionMessageMatcher | None = None,
) -> AttachPoint:
    """Where *request_messages* attaches: the deepest node whose path is a
    prefix of the request, ``node=None`` for a new root. Pure; raises 409 when
    that node is a truncated generation, unless the request is its in-place
    continuation (``is_inplace_continuation``)."""
    attach = state.tree.find_attach_point(request_messages, message_matcher=message_matcher)

    if attach.node is not None and attach.node.truncated and not is_inplace_continuation(attach.node, request_messages):
        raise TruncatedGenerationError(
            "truncated generation cannot be extended: the matched node ended with "
            "finish_reason='length' and truncation closes that path for good; "
            "branch before the cut instead (or resend exactly its messages, ending with its "
            "assistant turn, to continue a reasoning cut in place)"
        )

    if attach.node is not state.latest():
        logger.debug(
            "Branching: request(%d msgs) attaches at node seq=%s "
            "(matched %d msgs, best overlap %d), tree has %d nodes",
            len(request_messages),
            attach.node.seq if attach.node is not None else "<new root>",
            attach.matched_messages,
            attach.best_overlap,
            len(state.tree.nodes),
        )
    return attach


def is_inplace_continuation(parent: TrajectoryNode | None, request_messages: list[dict[str, Any]]) -> bool:
    """A request that is exactly a continuable truncated node's path, ending with its assistant turn: the model
    continues that turn after the stored tokens (the cut reasoning plus the closing ``</think>``)."""
    return (
        parent is not None
        and parent.continuable
        and bool(request_messages)
        and request_messages[-1].get("role") == "assistant"
        and len(request_messages) == len(parent.path_messages())
    )


def merge_continued_message(stored: dict[str, Any], continuation: dict[str, Any]) -> dict[str, Any]:
    """The truncated assistant turn *stored* with *continuation* (generated after its closed reasoning) appended."""
    merged = dict(continuation)
    merged["role"] = "assistant"
    merged["reasoning_content"] = stored.get("reasoning_content")
    head, tail = stored.get("content"), continuation.get("content")
    if head and isinstance(head, str) and (tail is None or isinstance(tail, str)):
        merged["content"] = head + (tail or "")
    return merged


def prepare_token_ids_and_request_args(
    state: SessionStateV2,
    client_args: dict[str, Any],
    *,
    config: SessionServerConfig,
    tito_tokenizer: TITOTokenizer,
    message_matcher: SessionMessageMatcher | None = None,
) -> tuple[PreparedChatRequest, TrajectoryNode | None]:
    """Return the prepared request with `body["input_ids"]` and its parent for `commit_generation`."""
    request_messages = client_args.get("messages", [])
    parent = attach_point_for_request(state, request_messages, message_matcher=message_matcher).node
    prepared = prepare_chat_request(
        client_args,
        tito_tokenizer,
        config=config,
        turn_args=parent.turn_args if parent is not None else None,
        evaluation=state.evaluation,
        sampling_defaults=state.sampling_defaults,
        sampling_support_replay=state.sampling_support_replay,
    )
    if is_inplace_continuation(parent, request_messages):
        # The canonical render of the path with the turn still open is the parent's stored tokens: the cut reasoning
        # and the closing span. Generation continues after ``</think>``, so the reply is content, not reasoning.
        prepared.body["input_ids"] = list(parent.token_ids)
        prepared.body["separate_reasoning"] = False
        return prepared, parent
    prepared.body["input_ids"] = _render_token_ids(
        parent, request_messages, template_args=prepared.template_args, tito_tokenizer=tito_tokenizer
    )
    return prepared, parent


def _render_token_ids(
    parent: TrajectoryNode | None,
    request_messages: list[dict[str, Any]],
    *,
    template_args: dict[str, Any],
    tito_tokenizer: TITOTokenizer,
) -> list[int]:
    """Build prompt token IDs for a request extending `parent`.

    Use `template_args` for newly rendered tokens.

    - No parent (new root): render the whole request from scratch.
    - Otherwise: reuse the parent's token snapshot as-is and tokenize only
      the new suffix on top — the shared prefix is never re-rendered.
    """
    if parent is None:
        return tito_tokenizer.apply_chat_template(
            request_messages,
            add_generation_prompt=True,
            tokenize=True,
            template_args=template_args,
        )

    stored = parent.path_messages()
    _validate_suffix_roles(request_messages[len(stored) :], tito_tokenizer)
    effective_messages = stored + request_messages[len(stored) :]
    return tito_tokenizer.merge_tokens(
        old_messages=stored,
        new_messages=effective_messages,
        pretokenized_token_ids=parent.token_ids,
        template_args=template_args,
    )


def _validate_suffix_roles(
    suffix: list[dict[str, Any]],
    tito_tokenizer: TITOTokenizer,
) -> None:
    allowed = set(tito_tokenizer.allowed_append_roles)
    for message in suffix:
        role = message.get("role")
        if role not in allowed:
            raise MessageValidationError(
                f"appended message role={role!r} not allowed "
                f"(allowed={sorted(set(tito_tokenizer.allowed_append_roles))}); "
                "the selected TITO fixed template does not support appending this role"
            )


def commit_generation(
    state: SessionStateV2,
    *,
    parent: TrajectoryNode | None,
    request_messages: list[dict[str, Any]],
    assistant_message: dict[str, Any],
    prompt_token_ids: list[int],
    completion_token_ids: list[int],
    max_trim_tokens: int,
    record: SessionRecord,
    response_id: str,
    finish_reason: str,
    turn_args: dict[str, Any] | None = None,
    tito_tokenizer: TITOTokenizer | None = None,
) -> TrajectoryNode:
    """Validate and append one generation under *parent* (the request's attach
    node). Prefix validation is byte-identical to the pre-tree checkpoint check.
    ``turn_args`` is the full resolved request for this generation.

    A ``length`` stop gets the template's closing tokens appended (``closing_span``),
    so the stored tokens stay the canonical render of the path. A truncated node
    is extended only by its in-place continuation (``continues_parent``), whose
    prompt is the parent's tokens, closing span included; anywhere else the span
    is the leaf's tail."""
    all_token_ids = prompt_token_ids + completion_token_ids
    assert_pretokenized_prefix(
        parent.token_ids if parent is not None else [],
        all_token_ids,
        max_trim_tokens=max_trim_tokens,
        request_messages=request_messages,
        assistant_message=assistant_message,
    )

    closing: list[int] = []
    if finish_reason == "length" and tito_tokenizer is not None:
        closing = tito_tokenizer.close_truncated_reasoning(all_token_ids)

    parent_messages = parent.path_messages() if parent is not None else []
    continues_parent = is_inplace_continuation(parent, request_messages)
    if continues_parent:
        delta = [merge_continued_message(parent_messages[-1], assistant_message)]
    else:
        delta = list(request_messages[len(parent_messages) :]) + [assistant_message]
    node = state.tree.create_node(
        parent,
        delta_messages=delta,
        token_ids=all_token_ids + closing,
        completion_span=(len(prompt_token_ids), len(all_token_ids)),
        committed_at=record.timestamp,
        response_id=response_id,
        record=record,
        finish_reason=finish_reason,
        turn_args=turn_args,
        closing_span=(len(all_token_ids), len(all_token_ids) + len(closing)) if closing else None,
        continues_parent=continues_parent,
    )
    return node


class SessionRegistryV2(SessionRegistry):
    """Session ID -> session state mapping with shared tokenizer resources.

    The v1 registry shell (CRUD + tokenizer resources) with the session type
    swapped to ``SessionStateV2``; all session mutations go through the
    module-level serving functions, called by the route handler under
    ``SessionStateV2.lock``.
    """

    sessions: dict[str, SessionStateV2]

    def create_session(
        self,
        *,
        evaluation: bool = False,
        sampling_defaults: dict[str, Any] | None = None,
        sampling_support_replay: bool = False,
    ) -> str:
        session_id = uuid.uuid4().hex
        self.sessions[session_id] = SessionStateV2(
            evaluation=evaluation,
            sampling_defaults=dict(sampling_defaults or {}),
            sampling_support_replay=sampling_support_replay,
        )
        return session_id

    def compute_mismatch(
        self,
        messages: list[dict[str, Any]],
        token_ids: list[int],
        *,
        turn_args: dict[str, Any],
    ) -> list[dict] | None:
        """Compare accumulated token IDs against canonical chat template
        output for one path using its leaf's recorded renderer fields. Read-only."""
        if not token_ids:
            return None
        try:
            # Mismatch checks have no request args to resolve. Re-render from
            # the renderer fields in the full request recorded for this turn.
            expected_ids = self.tito_tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=False,
                tokenize=True,
                template_args=extract_template_args(turn_args),
            )
            mismatches = self.comparator.compare_sequences(expected_ids, token_ids)
            return [m.to_dict() for m in mismatches]
        except Exception as e:
            raise TokenizationError(f"failed to compute tito_session_mismatch: {e}") from e

    def compute_session_mismatch(self, state: SessionStateV2) -> list[dict] | None:
        """``compute_mismatch`` over every leaf's path, each entry tagged with its
        ``leaf_node_id``; ``None`` before the first commit."""
        if not state.tree.nodes:
            return None
        mismatches: list[dict] = []
        for leaf in state.tree.leaves():
            found = self.compute_mismatch(leaf.path_messages(), leaf.token_ids, turn_args=leaf.turn_args)
            mismatches.extend({**m, "leaf_node_id": leaf.seq} for m in found or [])
        return mismatches
