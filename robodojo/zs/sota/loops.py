"""T044: the env-side evaluation loops of the three RoboDojo SOTA policies, copied verbatim (no import of the
upstream trees; zs rule). Each method's own loop drives zs.sota.taskenv.RealTaskEnv exactly as it drives RoboDojo's
simulator env in the official evaluation.

Sources (XPolicyLab, read 2026-11-16; md5 of the upstream files):
  go3   policy/GO_3_Nano_preview/go3_agent_preview/deploy.py           PR #214 (eval_batch: true -> *_batch)
  pyrua policy/PyRUA_Lean/deploy.py                                     PR #168 (eval_batch: false)
  prsi  policy/PhysicalRSI/runtime/PhysicalRSI_baselines/robodojo/evaluation.py   main (eval_batch: false)

Changes (client side only; what the policy receives and returns is unchanged):
  1. PyRUA's _pictures_behind() probes RoboDojo's render_sync module to learn whether the client's images lag its state
     by one observation. On the real robot the images and the state of one observation are taken together (as in
     RoboDojo >= 6e3190f), so it returns 0 here instead of importing a module that does not exist on franka (which
     would make it answer 1, wrong for this client).
  2. PyRUA's "wait" polling also calls TASK_ENV.idle_poll() (operator keys while the model thinks; the arms hold) and
     leaves the loop if the operator ended the episode meanwhile; the program's own end sets TASK_ENV.program_finished.
"""
from __future__ import annotations

import os
from typing import Any


# ============================================================================ GO-3 Nano Preview (deploy.py, verbatim)
def _positive_seconds(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not value > 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _apply_budget(model_client) -> None:
    request = _positive_seconds("XPL_REQUEST_TIMEOUT_S")
    handshake = _positive_seconds("XPL_HANDSHAKE_TIMEOUT_S")
    if request is None and handshake is None:
        return
    client = getattr(model_client, "_client", None)
    config = getattr(client, "config", None)
    if config is None:
        return
    if request is not None:
        config.request_timeout_s = request
    if handshake is not None:
        config.handshake_timeout_s = handshake


def go3_eval_one_episode(TASK_ENV, model_client):
    _apply_budget(model_client)
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())


def go3_eval_one_episode_batch(TASK_ENV, model_client):
    _apply_budget(model_client)
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_idx_list = list(TASK_ENV.get_running_env_idx_list())
        if not env_idx_list:
            break

        model_client.call(
            func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list)
        )
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)

        if len(actions) != len(env_idx_list) or not actions:
            raise ValueError(
                "go3_agent_preview returned a batch that does not match active environments"
            )
        chunk_size = len(actions[0])
        if chunk_size == 0 or any(len(chunk) != chunk_size for chunk in actions):
            raise ValueError("go3_agent_preview returned empty or unequal action chunks")

        for action_idx in range(chunk_size):
            TASK_ENV.take_action_batch(
                [chunk[action_idx] for chunk in actions], env_idx_list
            )
            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active_positions = [
                i for i, env_idx in enumerate(env_idx_list) if env_idx in running
            ]
            if not active_positions:
                break

            actions = [actions[i] for i in active_positions]
            env_idx_list = [env_idx_list[i] for i in active_positions]
            model_client.call(
                func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list)
            )


# ============================================================================ PyRUA-Lean (deploy.py, verbatim but _pictures_behind)
def _pictures_behind() -> int:
    return 0   # T044: real client, images and state of one observation are taken together (see module doc)


def _status(task_env: Any, env_idx: int = 0) -> dict[str, Any]:
    info: dict[str, Any] = {"pictures_behind": _pictures_behind()}
    taken = getattr(task_env, "take_action_cnt", None)
    try:
        info["step"] = int(taken[env_idx])
    except (TypeError, IndexError, ValueError):
        if isinstance(getattr(task_env, "episode_step", None), int):
            info["step"] = task_env.episode_step
    for name in ("step_lim", "episode_step_limit"):
        try:
            info["step_limit"] = int(getattr(task_env, name))
            break
        except (TypeError, ValueError, AttributeError):
            continue
    for name in ("task_name", "eval_seed"):
        value = getattr(task_env, name, None)
        if value is not None:
            info[name] = value
    seeds = getattr(task_env, "env_seeds", None)
    try:
        info["layout"] = int(seeds[env_idx])
    except (TypeError, IndexError, ValueError):
        pass
    return info


def _waiting(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("pyrualean") == "wait"
    )


def _judge_as_it_stands(task_env: Any) -> None:
    if task_env.is_episode_end() or not hasattr(task_env, "success"):
        return
    running = (
        task_env.get_running_env_idx_list()
        if hasattr(task_env, "get_running_env_idx_list")
        else [0]
    )
    for env_idx in running:
        task_env.success[env_idx] = False
    task_env.is_episode_end()


def pyrua_eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            info = dict(obs.get("additional_info") or {})
            info["pyrualean"] = _status(TASK_ENV)
            obs["additional_info"] = info
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            while _waiting(actions):
                TASK_ENV.idle_poll()          # T044: keys / time while the model thinks (no motion)
                if TASK_ENV.is_episode_end():
                    break
                actions = model_client.call(func_name="get_action")
            if TASK_ENV.is_episode_end() or not actions or _waiting(actions):
                break
            for action in actions:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    finally:
        TASK_ENV.program_finished = True     # T044: an empty answer = the program says it has finished
        _judge_as_it_stands(TASK_ENV)
        verdict = dict(_status(TASK_ENV))
        try:
            verdict["success"] = bool(TASK_ENV.success[0])
        except (TypeError, IndexError, AttributeError):
            verdict["success"] = False
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001
            print(f"[PyRUA_Lean] the verdict did not reach the policy server: {exc}", flush=True)


# ============================================================================ PhysicalRSI (evaluation.py, verbatim)
def _native_action(action):
    result = dict(action)
    for arm in ('left', 'right'):
        old, new = arm + '_gripper', arm + '_ee_joint_state'
        if old in result:
            if new in result:
                raise ValueError('Ambiguous gripper action: both alias and native field')
            result[new] = result.pop(old)
    return result


def prsi_eval_one_episode(TASK_ENV, model_client):
    env = TASK_ENV
    model_client.call(func_name="reset")
    while not env.is_episode_end():
        model_client.call(func_name="update_obs", obs=env.get_obs())
        actions = model_client.call(func_name="get_action")
        if not isinstance(actions, list) or not actions:
            raise ValueError("Skill returned an empty action chunk")
        for index, action in enumerate(actions):
            env.take_action(_native_action(action))
            if env.is_episode_end() or index + 1 == len(actions):
                break
            model_client.call(func_name="update_obs", obs=env.get_obs())


LOOPS = {
    "go3_batch": go3_eval_one_episode_batch,
    "go3": go3_eval_one_episode,
    "pyrua": pyrua_eval_one_episode,
    "prsi": prsi_eval_one_episode,
}
