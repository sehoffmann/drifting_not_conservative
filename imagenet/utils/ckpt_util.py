from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import jax
import json
import numpy as np
from flax import serialization
from flax.training import checkpoints
from jax.experimental import multihost_utils as mu

from utils.logging import log_for_0


def _to_python_int(x) -> int:
    x = jax.device_get(x)
    try:
        return int(x)
    except TypeError:
        return int(x.reshape(-1)[0])


def _output_root(workdir: Optional[str] = None) -> Path:
    if workdir:
        return Path(workdir).resolve()
    return Path("runs").resolve()


def _job_ckpt_dir(workdir: Optional[str] = None) -> Path:
    return _output_root(workdir) / "checkpoints"


def restore_checkpoint(step=None, state=None, workdir: Optional[str] = None):
    ckpt_dir = _job_ckpt_dir(workdir=workdir)
    if not ckpt_dir.exists():
        log_for_0("No local checkpoint dir at %s", str(ckpt_dir))
        return state

    if step is not None:
        step = int(step)

    if state is None:
        return checkpoints.restore_checkpoint(str(ckpt_dir), target=None, step=step)

    restored_cpu_dict = checkpoints.restore_checkpoint(str(ckpt_dir), target=None, step=step)
    if restored_cpu_dict is None:
        return state

    # The checkpoint may contain None for empty optax states (EmptyState / MaskedNode)
    # because msgpack serialises empty namedtuples as None.  flax's from_state_dict
    # cannot handle None where it expects a namedtuple, so we fill those holes in
    # with the corresponding "empty" structure produced by to_state_dict(state) (which
    # has {} for empty namedtuples).
    target_dict = serialization.to_state_dict(state)

    def _fill_missing(restored, reference):
        """Recursively replace None/missing entries in `restored` with `reference`."""
        if restored is None:
            return reference
        if isinstance(reference, dict) and isinstance(restored, dict):
            return {k: _fill_missing(restored.get(k), v) for k, v in reference.items()}
        return restored

    filled_dict = _fill_missing(restored_cpu_dict, target_dict)

    # Reconstruct the full pytree (namedtuples, etc.) from the filled dict.
    numpy_state = serialization.from_state_dict(state, filled_dict)

    # Reshard: use make_array_from_callback instead of device_put.
    # In multi-host setups, device_put with a global-mesh NamedSharding fails because
    # the sharding spans non-addressable (remote) devices.  make_array_from_callback
    # lets JAX call us back with only the local index slice for each local shard.
    def put_to_device(numpy_leaf, target_leaf):
        if target_leaf is None or numpy_leaf is None:
            return target_leaf
        if hasattr(target_leaf, "sharding"):
            arr = np.asarray(numpy_leaf)
            return jax.make_array_from_callback(
                arr.shape, target_leaf.sharding, lambda idx: arr[idx]
            )
        return numpy_leaf

    sharded_state = jax.tree.map(
        put_to_device,
        numpy_state,
        state,
        is_leaf=lambda x: isinstance(x, jax.Array) or (x is None),
    )
    return sharded_state


def save_checkpoint(state, keep=2, keep_every=None, workdir: Optional[str] = None):
    mu.sync_global_devices("save_checkpoint_before_allgather")
    cpu_state = mu.process_allgather(state)
    step = _to_python_int(cpu_state.step)
    cpu_state = cpu_state.replace(step=step)

    ckpt_dir = _job_ckpt_dir(workdir=workdir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_for_0("Saving checkpoint step %d to %s", step, str(ckpt_dir))
    checkpoints.save_checkpoint_multiprocess(
        str(ckpt_dir),
        cpu_state,
        step,
        keep=keep,
        keep_every_n_steps=keep_every,
    )
    mu.sync_global_devices("save_checkpoint_barrier")


def save_params_ema_artifact(
    state: Any,
    *,
    workdir: Optional[str] = None,
    kind: str,
    model_config: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save the release EMA tree as a standalone restorable artifact.

    This is separate from `checkpoints/` on purpose:
    - `checkpoints/` stores resumable TrainState snapshots.
    - `params_ema/` stores the exported EMA params + metadata used by restore/infer/HF flows.
    """
    cpu_ema = mu.process_allgather(state.ema_params)
    step = _to_python_int(state.step)
    ema_decay = float(getattr(state, "ema_decay"))

    out_dir = _output_root(workdir) / "params_ema"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ema_params.msgpack").write_bytes(serialization.msgpack_serialize(cpu_ema))

    metadata = {
        "format": "flax.msgpack",
        "kind": kind,
        "backend": "jax",
        "ema_decay": ema_decay,
        "step": step,
        "path": "params_ema/ema_params.msgpack",
        "model_config": dict(model_config or {}),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log_for_0("Saved EMA params artifact step %d to %s", step, str(out_dir))
    return out_dir
