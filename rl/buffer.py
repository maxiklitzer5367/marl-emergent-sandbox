"""Multi-agent CTDE rollout buffer with GAE(lambda), masking and turn-based credit routing."""

from __future__ import annotations

from typing import Dict, Generator, List, Optional

import numpy as np
import torch

from core.types import ActionSpec, AgentObservation, ObservationSpec, SpaceType


class MultiAgentRolloutBuffer:
    """Stores aligned [T, B] transitions for one policy group across parallel workers."""

    def __init__(
        self,
        rollout_steps: int,
        batch_streams: int,
        obs_spec: ObservationSpec,
        action_spec: ActionSpec,
        global_state_dim: int = 0,
    ) -> None:
        self.rollout_steps = int(rollout_steps)
        self.batch_streams = int(batch_streams)
        self.obs_spec = obs_spec
        self.action_spec = action_spec
        self.global_state_dim = int(global_state_dim)

        t, b = self.rollout_steps, self.batch_streams
        self.vectors = np.zeros((t, b, obs_spec.vector_dim), dtype=np.float32)

        self.spatial: Optional[np.ndarray] = None
        if obs_spec.spatial_shape is not None:
            self.spatial = np.zeros((t, b, *obs_spec.spatial_shape), dtype=np.float32)

        self.entities: Optional[np.ndarray] = None
        self.entity_masks: Optional[np.ndarray] = None
        if obs_spec.entity_shape is not None:
            self.entities = np.zeros((t, b, *obs_spec.entity_shape), dtype=np.float32)
            self.entity_masks = np.zeros((t, b, obs_spec.entity_shape[0]), dtype=np.float32)

        self.action_masks: Optional[np.ndarray] = None
        if obs_spec.action_mask_dim is not None:
            self.action_masks = np.ones((t, b, obs_spec.action_mask_dim), dtype=np.float32)

        self.global_states: Optional[np.ndarray] = None
        if self.global_state_dim > 0:
            self.global_states = np.zeros((t, b, self.global_state_dim), dtype=np.float32)

        self.cont_dim = (
            action_spec.continuous_dim
            if action_spec.space_type in (SpaceType.BOX, SpaceType.HYBRID)
            else 0
        )
        self.disc_dim = 0
        if action_spec.space_type == SpaceType.DISCRETE:
            self.disc_dim = 1
        elif action_spec.space_type == SpaceType.MULTI_DISCRETE:
            self.disc_dim = len(action_spec.nvec or ())
        elif action_spec.space_type == SpaceType.HYBRID:
            if action_spec.nvec is not None:
                self.disc_dim = len(action_spec.nvec)
            elif action_spec.n_discrete > 0:
                self.disc_dim = 1

        self.actions_cont: Optional[np.ndarray] = (
            np.zeros((t, b, self.cont_dim), dtype=np.float32) if self.cont_dim > 0 else None
        )
        self.actions_disc: Optional[np.ndarray] = (
            np.zeros((t, b, self.disc_dim), dtype=np.int64) if self.disc_dim > 0 else None
        )

        self.log_probs = np.zeros((t, b), dtype=np.float32)
        self.rewards = np.zeros((t, b), dtype=np.float32)
        self.dones = np.zeros((t, b), dtype=np.float32)
        self.values = np.zeros((t, b), dtype=np.float32)
        self.active_masks = np.ones((t, b), dtype=np.float32)

        self.advantages = np.zeros((t, b), dtype=np.float32)
        self.returns = np.zeros((t, b), dtype=np.float32)

        self.ptr = 0
        self.full = False
        self._last_active_step = np.full(b, -1, dtype=np.int32)

    def reset(self) -> None:
        self.ptr = 0
        self.full = False
        self._last_active_step.fill(-1)

    def add_step(
        self,
        obs_list: List[AgentObservation],
        global_states: Optional[np.ndarray],
        actions_cont: Optional[np.ndarray],
        actions_disc: Optional[np.ndarray],
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        active_masks: Optional[np.ndarray] = None,
    ) -> None:
        if self.ptr >= self.rollout_steps:
            raise RuntimeError("RolloutBuffer overflow: call reset() after PPO update.")
        idx = self.ptr
        if len(obs_list) == 1:
            o0 = obs_list[0]
            self.vectors[idx, 0] = o0.vector
            if self.spatial is not None and o0.spatial is not None:
                self.spatial[idx, 0] = o0.spatial
            if self.entities is not None and self.entity_masks is not None:
                if o0.entities is not None:
                    self.entities[idx, 0] = o0.entities
                if o0.entity_mask is not None:
                    self.entity_masks[idx, 0] = o0.entity_mask
            if self.action_masks is not None and o0.action_mask is not None:
                self.action_masks[idx, 0] = o0.action_mask
        else:
            self.vectors[idx] = np.stack([o.vector for o in obs_list], axis=0)
            if self.spatial is not None:
                self.spatial[idx] = np.stack([o.spatial for o in obs_list if o.spatial is not None], axis=0)
            if self.entities is not None and self.entity_masks is not None:
                self.entities[idx] = np.stack([o.entities for o in obs_list if o.entities is not None], axis=0)
                self.entity_masks[idx] = np.stack(
                    [o.entity_mask for o in obs_list if o.entity_mask is not None], axis=0
                )
            if self.action_masks is not None:
                self.action_masks[idx] = np.stack(
                    [o.action_mask for o in obs_list if o.action_mask is not None], axis=0
                )
        if self.global_states is not None and global_states is not None:
            self.global_states[idx] = global_states

        if self.actions_cont is not None and actions_cont is not None:
            self.actions_cont[idx] = actions_cont
        if self.actions_disc is not None and actions_disc is not None:
            self.actions_disc[idx] = actions_disc

        self.log_probs[idx] = log_probs
        self.rewards[idx] = rewards
        self.dones[idx] = dones
        self.values[idx] = values

        if active_masks is not None:
            am = active_masks.astype(np.float32)
        else:
            am = np.ones(self.batch_streams, dtype=np.float32)
        self.active_masks[idx] = am

        for s in range(self.batch_streams):
            if am[s] > 0.5:
                self._last_active_step[s] = idx

        self.ptr += 1
        if self.ptr >= self.rollout_steps:
            self.full = True

    def route_delayed_reward(
        self,
        stream_idx: int,
        reward_delta: float,
        mark_done: bool = False,
    ) -> None:
        """Assigns rewards arriving on opponent turns (Chess/Battleship) to the agent's last move."""
        last_t = int(self._last_active_step[stream_idx])
        if last_t < 0:
            return
        self.rewards[last_t, stream_idx] += float(reward_delta)
        if mark_done:
            self.dones[last_t, stream_idx] = 1.0

    def compute_gae(
        self,
        last_values: np.ndarray,
        last_dones: np.ndarray,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        normalize: bool = True,
    ) -> None:
        steps = self.ptr
        if steps <= 0:
            return
        last_gae = np.zeros(self.batch_streams, dtype=np.float32)
        next_values = np.asarray(last_values, dtype=np.float32)
        ext_dones = np.asarray(last_dones, dtype=np.float32)
        last_active_val = next_values.copy()

        for t in reversed(range(steps)):
            active = self.active_masks[t]
            is_active = active > 0.5
            if t < steps - 1:
                nv = last_active_val
                nnt = 1.0 - self.dones[t]
            else:
                nv = next_values
                nnt = 1.0 - np.maximum(self.dones[t], ext_dones)

            delta = self.rewards[t] + gamma * nv * nnt - self.values[t]
            gae_candidate = delta + gamma * gae_lambda * nnt * last_gae
            last_gae = np.where(is_active, gae_candidate, last_gae)
            self.advantages[t] = np.where(is_active, last_gae, 0.0)
            self.returns[t] = self.advantages[t] + self.values[t]
            last_active_val = np.where(is_active, self.values[t], last_active_val)

        if normalize:
            valid_adv = self.advantages[:steps][self.active_masks[:steps] > 0.5]
            if valid_adv.size > 1:
                mean = float(valid_adv.mean())
                std = float(valid_adv.std())
                if std > 1e-6:
                    normed = (self.advantages[:steps] - mean) / (std + 1e-8)
                    self.advantages[:steps] = np.where(self.active_masks[:steps] > 0.5, normed, 0.0)

    def valid_transition_count(self) -> int:
        if self.ptr == 0:
            return 0
        return int(np.sum(self.active_masks[: self.ptr] > 0.5))

    def iter_minibatches(
        self,
        num_minibatches: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Generator[Dict[str, Optional[torch.Tensor]], None, None]:
        steps = self.ptr
        if steps == 0:
            return
        flat_active = self.active_masks[:steps].reshape(-1)
        valid_indices = np.flatnonzero(flat_active > 0.5)
        if valid_indices.size == 0:
            return

        rng.shuffle(valid_indices)
        mb_count = max(1, min(int(num_minibatches), int(valid_indices.size)))
        splits = np.array_split(valid_indices, mb_count)

        flat_vec = self.vectors[:steps].reshape(-1, self.obs_spec.vector_dim)
        flat_sp = (
            self.spatial[:steps].reshape(-1, *self.obs_spec.spatial_shape)  # type: ignore[misc]
            if self.spatial is not None
            else None
        )
        flat_ent = (
            self.entities[:steps].reshape(-1, *self.obs_spec.entity_shape)  # type: ignore[misc]
            if self.entities is not None
            else None
        )
        flat_ent_m = (
            self.entity_masks[:steps].reshape(-1, self.obs_spec.entity_shape[0])  # type: ignore[misc]
            if self.entity_masks is not None
            else None
        )
        flat_act_m = (
            self.action_masks[:steps].reshape(-1, self.obs_spec.action_mask_dim)  # type: ignore[misc]
            if self.action_masks is not None
            else None
        )
        flat_global = (
            self.global_states[:steps].reshape(-1, self.global_state_dim)
            if self.global_states is not None
            else None
        )
        flat_cont = (
            self.actions_cont[:steps].reshape(-1, self.cont_dim)
            if self.actions_cont is not None
            else None
        )
        flat_disc = (
            self.actions_disc[:steps].reshape(-1, self.disc_dim)
            if self.actions_disc is not None
            else None
        )
        flat_lp = self.log_probs[:steps].reshape(-1)
        flat_adv = self.advantages[:steps].reshape(-1)
        flat_ret = self.returns[:steps].reshape(-1)
        flat_val = self.values[:steps].reshape(-1)

        for idx in splits:
            if idx.size == 0:
                continue
            yield {
                "vector": torch.as_tensor(flat_vec[idx], dtype=torch.float32, device=device),
                "spatial": (
                    torch.as_tensor(flat_sp[idx], dtype=torch.float32, device=device)
                    if flat_sp is not None
                    else None
                ),
                "entities": (
                    torch.as_tensor(flat_ent[idx], dtype=torch.float32, device=device)
                    if flat_ent is not None
                    else None
                ),
                "entity_mask": (
                    torch.as_tensor(flat_ent_m[idx], dtype=torch.float32, device=device)
                    if flat_ent_m is not None
                    else None
                ),
                "action_mask": (
                    torch.as_tensor(flat_act_m[idx], dtype=torch.float32, device=device)
                    if flat_act_m is not None
                    else None
                ),
                "global_state": (
                    torch.as_tensor(flat_global[idx], dtype=torch.float32, device=device)
                    if flat_global is not None
                    else None
                ),
                "actions_cont": (
                    torch.as_tensor(flat_cont[idx], dtype=torch.float32, device=device)
                    if flat_cont is not None
                    else None
                ),
                "actions_disc": (
                    torch.as_tensor(flat_disc[idx], dtype=torch.int64, device=device)
                    if flat_disc is not None
                    else None
                ),
                "old_log_probs": torch.as_tensor(flat_lp[idx], dtype=torch.float32, device=device),
                "advantages": torch.as_tensor(flat_adv[idx], dtype=torch.float32, device=device),
                "returns": torch.as_tensor(flat_ret[idx], dtype=torch.float32, device=device),
                "old_values": torch.as_tensor(flat_val[idx], dtype=torch.float32, device=device),
            }