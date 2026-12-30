"""Miles agent function for the MLPerf RL SWE task: NeMo Gym ``swe_agents`` (OpenHands CodeActAgent, R2E-Gym).

Each call POSTs one R2E-Gym instance to the Gym ``swe_agents`` server's ``/run`` with ``policy_base_url`` set to the
Miles session URL, so every OpenHands model call goes through the session server (token ids, logprobs, loss masks
and R3 routing recorded on the Miles side). Needs ``policy_base_url`` in ``swe_agents``: yuankaichen-amd/Gym from
4ec4b0f9 has it; ``gym_swe_agents_policy_base_url.patch`` adds it to stock Gym 610a08ab.

The Gym verifier grades the episode; the returned dict is merged into ``sample.metadata`` for ``reward_func``.

Env vars:
  NEMO_GYM_URL           Gym ``swe_agents`` server (default http://localhost:12000).
  NEMO_GYM_RUN_TIMEOUT   wall-clock cap for one /run in seconds (default 3600).
  SWE_POLICY_MODEL_NAME  model name written into the OpenHands LLM config (default "policy").
"""

import asyncio
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def build_run_request(session_base_url: str, request_kwargs: dict[str, Any], metadata: dict[str, Any]) -> dict:
    params = dict(metadata["responses_create_params"])
    params.setdefault("input", [])
    params["model"] = os.getenv("SWE_POLICY_MODEL_NAME", "policy")
    # swe_agents reads temperature and top_p unconditionally when it writes the OpenHands LLM config.
    params["temperature"] = request_kwargs.get("temperature", 1.0)
    params["top_p"] = request_kwargs.get("top_p", 1.0)
    if request_kwargs.get("max_tokens") is not None:
        params["max_output_tokens"] = request_kwargs["max_tokens"]
    return {"responses_create_params": params, "policy_base_url": f"{session_base_url}/v1"}


async def run(
    base_url: str,
    prompt: Any,
    request_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, Any] | None:
    request = build_run_request(base_url, request_kwargs or {}, metadata or {})
    url = f"{os.getenv('NEMO_GYM_URL', 'http://localhost:12000')}/run"
    timeout_s = float(os.getenv("NEMO_GYM_RUN_TIMEOUT", "3600"))
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            response = await asyncio.wait_for(client.post(url, json=request), timeout=timeout_s)
        response.raise_for_status()
        result = response.json()
    except Exception as e:
        logger.error(f"swe_agents /run failed for {request['responses_create_params']['metadata'].get('instance_id')}: {e!r}")
        return None

    return {
        "reward": float(result.get("reward", 0.0)),
        "swe_mask_sample": bool(result.get("mask_sample", False)),
        "swe_resolved": bool(result.get("resolved", False)),
        "swe_agent_error_kind": result.get("agent_error_kind"),
    }


async def reward_func(args, samples, **kwargs):
    if isinstance(samples, list):
        return [s.metadata.get("reward", 0.0) for s in samples]
    return samples.metadata.get("reward", 0.0)
