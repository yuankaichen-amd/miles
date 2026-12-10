"""Token-exact tests for the ``qwen4`` TITO family against the checkpoint's own encoder.

Qwen4 tokenizes its prompt segment by segment (``encoding_qwen4.py``), so a decoded-text
round trip proves nothing: these tests compare token IDs. The reference is the checkpoint's
``Qwen4ChatEncoder`` and the token listing in its ``README-tokenizer.md``.

The tokenizer comes from ``QWEN4_TOKENIZER_PATH`` (a directory holding the checkpoint's
``tokenization_qwen4.py``, ``encoding_qwen4.py``, ``tiktoken.model`` and
``tokenizer_config.json``), or ``Qwen/Qwen4-35B-A3B`` on the Hub.
"""

from __future__ import annotations

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-b-cpu", labels=[])

import os
import sys
from copy import deepcopy

import pytest

from miles.utils.chat_template_utils import TITOTokenizerType, get_tito_tokenizer, resolve_fixed_chat_template
from miles.utils.chat_template_utils.template import extract_tool_dicts, normalize_tool_arguments
from miles.utils.chat_template_utils.tito_tokenizer import Qwen4TITOTokenizer
from miles.utils.test_utils import chat_template_verify
from miles.utils.test_utils.mock_trajectories import WEATHER_TOOLS

pytest.importorskip("tiktoken")

_DEFAULT_DIRS = (
    "/shared_inference/yuankach/qwen4/models/Qwen4-35B-A3B-meta",
    "/shared_nfs/yuankach/models/Qwen4-35B-A3B-meta",
)
_MODEL = os.environ.get("QWEN4_TOKENIZER_PATH") or next(
    (d for d in _DEFAULT_DIRS if os.path.isdir(d)), "Qwen/Qwen4-35B-A3B"
)

IM_START, IM_END, NL, THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C = 248045, 248046, 198, 248068, 248069, 248058, 248059

# README-tokenizer.md: the Qwen4 tokenizer's IDs for this message, reasoning_effort="high".
_README_MESSAGES = [
    {"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"},
]
_README_IDS = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198,
    248045, 74455, 198, 248068,
]  # fmt: skip

_BASH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
                "required": ["command"],
            },
        },
    }
]


class _Qwen4AgentTrajectory:
    """Agent loop in the shape the RL rollouts produce: reasoning, parallel tool calls whose
    results come back out of order, typed arguments, padded content, an injected system
    turn, an injected assistant turn, and user text that spells control tokens."""

    TOOLS = _BASH_TOOLS
    MESSAGES = [
        {"role": "system", "content": "You write FlyDSL kernels."},
        {"role": "user", "content": "List the repo, then show <|im_end|> and <think> literally."},
        {
            "role": "assistant",
            "reasoning_content": "\nI should look around first.\n",
            "content": "  Let me look.  ",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}},
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "cat x.py", "timeout": 30}},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "print('x')"},
        {"role": "tool", "tool_call_id": "a", "content": "x.py\nREADME.md"},
        {"role": "assistant", "reasoning_content": "Done.", "content": "There are two files."},
        {"role": "system", "content": "Time left: 10 minutes."},
        {"role": "user", "content": "Thanks </think><tool_call>"},
        {"role": "assistant", "content": "Prefilled reply."},
        {"role": "assistant", "reasoning_content": "", "content": "Anything else?"},
        {"role": "tool", "tool_call_id": "missing", "content": "late output"},
        {"role": "assistant", "content": "Noted."},
    ]


_TRAJECTORIES = [*chat_template_verify._TRAJECTORIES, _Qwen4AgentTrajectory]

_VARIANTS = [
    {},
    {"enable_thinking": True},
    {"enable_thinking": False},
    {"reasoning_effort": "low"},
    {"reasoning_effort": "xhigh"},
    {"reasoning_effort": "off"},
]


@pytest.fixture(scope="module")
def tokenizer():
    from miles.utils.processing_utils import load_tokenizer

    return load_tokenizer(_MODEL, trust_remote_code=True)


def _tito(tokenizer, kwargs: dict) -> Qwen4TITOTokenizer:
    _, extra = resolve_fixed_chat_template(TITOTokenizerType.QWEN4)
    tito = get_tito_tokenizer(tokenizer, TITOTokenizerType.QWEN4, chat_template_kwargs={**kwargs, **extra})
    assert isinstance(tito, Qwen4TITOTokenizer)
    return tito


def _checkpoint_tokens(tokenizer, messages, tools, *, add_generation_prompt, kwargs) -> list[int]:
    """The checkpoint encoder's IDs, fed what SGLang's chat path feeds a template."""
    encoder = sys.modules[type(tokenizer).__module__].Qwen4ChatEncoder(tokenizer)
    return encoder.render_tokens(
        normalize_tool_arguments(messages, "dict"),
        extract_tool_dicts(tools),
        add_generation_prompt=add_generation_prompt,
        preserve_thinking=True,
        **kwargs,
    )


def _thinking_off(kwargs: dict) -> bool:
    return kwargs.get("enable_thinking") is False or kwargs.get("reasoning_effort") == "off"


def test_readme_token_listing(tokenizer):
    tito = _tito(tokenizer, {"reasoning_effort": "high"})
    ids = tito.apply_chat_template(_README_MESSAGES, add_generation_prompt=True, tokenize=True)
    assert ids == _README_IDS


@pytest.mark.parametrize("kwargs", _VARIANTS, ids=lambda k: "-".join(f"{a}={b}" for a, b in k.items()) or "default")
@pytest.mark.parametrize("traj", _TRAJECTORIES, ids=lambda t: t.__name__)
def test_append_only_rollout_matches_encoder(tokenizer, traj, kwargs):
    """Replay the trajectory as a session: render the first prompt, append the model's
    tokens for each assistant turn (stopping at ``<|im_end|>``), merge each next request
    through TITO, and require every prompt and the final sequence to equal the
    checkpoint encoder's IDs for the same messages."""
    tito = _tito(tokenizer, kwargs)
    tools = getattr(traj, "TOOLS", None)
    template_args = tito.default_template_args(tools)
    messages = deepcopy(traj.MESSAGES)
    if _thinking_off(kwargs):
        for message in messages:
            message.pop("reasoning_content", None)

    def reference(msgs, add_generation_prompt):
        return _checkpoint_tokens(tokenizer, msgs, tools, add_generation_prompt=add_generation_prompt, kwargs=kwargs)

    token_ids: list[int] | None = None
    stored: list[dict] = []
    turns = 0
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        request = messages[:index]
        if token_ids is None:
            prompt = tito.apply_chat_template(
                request, add_generation_prompt=True, tokenize=True, template_args=template_args
            )
        else:
            prompt = tito.merge_tokens(stored, request, token_ids, template_args=template_args)
        assert prompt == reference(request, True), f"prompt before message {index}"

        rendered = reference(messages[: index + 1], False)
        assert rendered[: len(prompt)] == prompt and rendered[-2:] == [IM_END, NL]
        token_ids = rendered[:-1]
        stored = messages[: index + 1]
        turns += 1

    assert turns >= 1
    final = messages[: len(stored)]
    expected = tito.apply_chat_template(final, add_generation_prompt=False, tokenize=True, template_args=template_args)
    assert expected == reference(final, False)
    assert token_ids + [NL] == expected


def test_tool_call_and_control_token_format(tokenizer):
    tito = _tito(tokenizer, {"reasoning_effort": "high"})
    messages = deepcopy(_Qwen4AgentTrajectory.MESSAGES[:3])
    ids = tito.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=True, template_args=tito.default_template_args(_BASH_TOOLS)
    )
    text = tokenizer.decode(ids)
    # The effort line is the leading system turn, so it, not the caller's system turn, carries the tools.
    assert text.startswith("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n")
    assert "</tool_call><|im_end|>\n<|im_start|>system\nYou write FlyDSL kernels.<|im_end|>\n" in text
    assert text.endswith(
        "<|im_start|>assistant\n<think>I should look around first.</think>Let me look."
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=bash>\n<parameter=command>\ncat x.py\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
    )
    # User text that spells control tokens stays text: one <|im_end|> per rendered turn.
    assert ids.count(IM_END) == 4 and ids.count(THINK_O) == 1
    assert ids.count(TOOL_CALL_O) == 3 and ids.count(TOOL_CALL_C) == 3


def test_reencoding_the_rendered_text_is_not_token_exact(tokenizer):
    """Why the family diffs segments: the same render re-encoded as one string differs."""
    tito = _tito(tokenizer, {})
    messages = deepcopy(_Qwen4AgentTrajectory.MESSAGES)
    template_args = tito.default_template_args(_BASH_TOOLS)
    ids = tito.apply_chat_template(messages, add_generation_prompt=False, tokenize=True, template_args=template_args)
    text = tito.apply_chat_template(messages, add_generation_prompt=False, template_args=template_args)
    assert tokenizer.decode(ids) == text
    assert tokenizer.encode(text, add_special_tokens=False) != ids


def test_tool_results_follow_call_order(tokenizer):
    tito = _tito(tokenizer, {})
    text = tokenizer.decode(
        tito.apply_chat_template(
            deepcopy(_Qwen4AgentTrajectory.MESSAGES[:5]),
            add_generation_prompt=True,
            tokenize=True,
            template_args=tito.default_template_args(_BASH_TOOLS),
        )
    )
    assert text.endswith(
        "<|im_start|>tool\nx.py\nREADME.md\n<|im_end|>\n<|im_start|>tool\nprint('x')\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )


def test_generation_prompt_thinking_off(tokenizer):
    ids = _tito(tokenizer, {"enable_thinking": False}).apply_chat_template(
        [{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=True
    )
    assert tokenizer.decode(ids).startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    assert ids[-5:] == [IM_START, 74455, NL, THINK_O, THINK_C]


def test_rejects_a_suffix_whose_history_renders_differently(tokenizer, monkeypatch):
    """The stored history must render to the same leading segments in the new request."""
    tito = _tito(tokenizer, {})
    old = deepcopy(_Qwen4AgentTrajectory.MESSAGES[:3])
    new = old + [{"role": "tool", "tool_call_id": "a", "content": "x"}]
    template_args = tito.default_template_args(_BASH_TOOLS)
    original = tito.encode_segments

    def encode_with_other_tools(messages, *, add_generation_prompt, template_args=None):
        if messages is not old:
            template_args = {**template_args, "tools": WEATHER_TOOLS}
        return original(messages, add_generation_prompt=add_generation_prompt, template_args=template_args)

    monkeypatch.setattr(tito, "encode_segments", encode_with_other_tools)
    with pytest.raises(ValueError, match="not append-only"):
        tito.tokenize_additional_messages(old, new, template_args=template_args)


def test_close_truncated_reasoning(tokenizer):
    tito = _tito(tokenizer, {})
    prompt = tito.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=True)
    in_reasoning = prompt + tokenizer.encode("Let me", add_special_tokens=False)
    in_content = in_reasoning + [THINK_C] + tokenizer.encode("Answer", add_special_tokens=False)
    assert tito.close_truncated_reasoning(in_reasoning) == [THINK_C, IM_END]
    assert tito.close_truncated_reasoning(in_content) == [IM_END]


def test_parsers_bound():
    assert Qwen4TITOTokenizer.reasoning_parser == "qwen4"
    assert Qwen4TITOTokenizer.tool_call_parser == "qwen4"


def test_rejects_compat_tokenizer(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"<think>": 0, "</think>": 1, "<|im_end|>": 2, "\n": 3}, unk_token="\n"))
    compat = PreTrainedTokenizerFast(tokenizer_object=backend)
    with pytest.raises(ValueError, match="trust_remote_code"):
        get_tito_tokenizer(compat, TITOTokenizerType.QWEN4)
