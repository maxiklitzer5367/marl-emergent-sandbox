"""MAPPO / PPO policy group trainer with clipping, KL early stop & full serialization."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from core.config import PPOConfig
from core.types import ActionSpec, AgentObservation, ObservationSpec
from rl.buffer import MultiAgentRolloutBuffer
from rl.networks import ActorCriticNetwork, collate_obs_batch


class PolicyGroupTrainer:
    """Manages one shared or individual Actor-Critic policy group trained with PPO/MAPPO."""

    def __init__(
        self,
        group_name: str,
        obs_spec: ObservationSpec,
        action_spec: ActionSpec,
        ppo_cfg: PPOConfig,
        device: torch.device,
        global_state_spec: Optional[ObservationSpec] = None,
        generation: int = 0,
    ) -> None:
        self.group_name = group_name
        self.obs_spec = obs_spec
        self.action_spec = action_spec
        self.global_state_spec = global_state_spec
        self.ppo_cfg = ppo_cfg.model_copy(deep=True)
        self.device = device
        self.generation = int(generation)
        self.update_count = 0
        self.total_samples_seen = 0

        self.network = ActorCriticNetwork(
            obs_spec=obs_spec,
            action_spec=action_spec,
            global_state_spec=global_state_spec,
            hidden_dim=self.ppo_cfg.hidden_dim,
            entity_embed_dim=self.ppo_cfg.entity_embed_dim,
            num_attention_heads=self.ppo_cfg.num_attention_heads,
            num_attention_layers=self.ppo_cfg.num_attention_layers,
            use_entity_attention=self.ppo_cfg.use_entity_attention,
            log_std_init=self.ppo_cfg.log_std_init,
            log_std_min=self.ppo_cfg.log_std_min,
            log_std_max=self.ppo_cfg.log_std_max,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.ppo_cfg.learning_rate,
            eps=1e-5,
        )

    def spec_signature(self) -> Dict[str, Any]:
        return {
            "obs": self.obs_spec.to_dict(),
            "action": self.action_spec.to_dict(),
            "global": self.global_state_spec.to_dict() if self.global_state_spec else None,
        }

    def current_lr(self, global_step: int) -> float:
        progress = min(1.0, max(0.0, float(global_step) / max(1, self.ppo_cfg.lr_decay_total_steps)))
        factor = 1.0 - progress * (1.0 - self.ppo_cfg.lr_final_ratio)
        return float(self.ppo_cfg.learning_rate * factor)

    def current_entropy_coef(self, global_step: int) -> float:
        progress = min(1.0, max(0.0, float(global_step) / max(1, self.ppo_cfg.entropy_decay_steps)))
        return float(
            self.ppo_cfg.entropy_coef_start
            + progress * (self.ppo_cfg.entropy_coef_end - self.ppo_cfg.entropy_coef_start)
        )

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def set_learning_rate_multiplier(self, multiplier: float) -> None:
        self.ppo_cfg.learning_rate = float(np.clip(self.ppo_cfg.learning_rate * multiplier, 1e-5, 5e-3))

    def set_entropy_multiplier(self, multiplier: float) -> None:
        self.ppo_cfg.entropy_coef_start = float(
            np.clip(self.ppo_cfg.entropy_coef_start * multiplier, 1e-4, 0.2)
        )

    @torch.no_grad()
    def act(
        self,
        obs_list: List[AgentObservation],
        global_states: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> Dict[str, Any]:
        self.network.eval()
        batch = collate_obs_batch(obs_list, self.device)
        g_tensor = None
        if global_states is not None and self.network.use_centralized_critic:
            g_tensor = torch.as_tensor(global_states, dtype=torch.float32, device=self.device)
        out = self.network.act(batch, global_state=g_tensor, deterministic=deterministic)
        env_actions = self.network.format_env_actions(out["actions_cont"], out["actions_disc"])
        return {
            "env_actions": env_actions,
            "actions_cont": (
                out["actions_cont"].cpu().numpy() if out["actions_cont"] is not None else None
            ),
            "actions_disc": (
                out["actions_disc"].cpu().numpy() if out["actions_disc"] is not None else None
            ),
            "log_probs": out["log_prob"].cpu().numpy(),
            "entropies": out["entropy"].cpu().numpy(),
            "values": out["value"].cpu().numpy(),
        }

    @torch.no_grad()
    def compute_values(
        self,
        obs_list: List[AgentObservation],
        global_states: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self.network.eval()
        batch = collate_obs_batch(obs_list, self.device)
        g_tensor = None
        if global_states is not None and self.network.use_centralized_critic:
            g_tensor = torch.as_tensor(global_states, dtype=torch.float32, device=self.device)
        return self.network.get_value(batch, global_state=g_tensor).cpu().numpy()

    def update(
        self,
        buffer: MultiAgentRolloutBuffer,
        global_step: int,
        rng: np.random.Generator,
    ) -> Dict[str, float]:
        valid_count = buffer.valid_transition_count()
        if valid_count < 4:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "explained_var": 0.0,
                "grad_norm": 0.0,
                "lr": self.current_lr(global_step),
                "entropy_coef": self.current_entropy_coef(global_step),
                "early_stopped": 0.0,
                "samples": float(valid_count),
            }

        self.network.train()
        lr = self.current_lr(global_step)
        ent_coef = self.current_entropy_coef(global_step)
        self._apply_lr(lr)

        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        kl_vals: List[float] = []
        clip_fracs: List[float] = []
        grad_norms: List[float] = []

        early_stopped = False
        for _epoch in range(self.ppo_cfg.num_epochs):
            epoch_kls: List[float] = []
            for mb in buffer.iter_minibatches(self.ppo_cfg.num_minibatches, rng, self.device):
                obs_batch = {
                    "vector": mb["vector"],
                    "spatial": mb["spatial"],
                    "entities": mb["entities"],
                    "entity_mask": mb["entity_mask"],
                    "action_mask": mb["action_mask"],
                }
                new_lp, entropy, new_val = self.network.evaluate_actions(
                    obs_batch=obs_batch,
                    actions_cont=mb["actions_cont"],
                    actions_disc=mb["actions_disc"],
                    global_state=mb["global_state"],
                )
                old_lp = mb["old_log_probs"]
                adv = mb["advantages"]
                ret = mb["returns"]
                old_val = mb["old_values"]
                assert old_lp is not None and adv is not None and ret is not None and old_val is not None

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)

                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.ppo_cfg.clip_eps, 1.0 + self.ppo_cfg.clip_eps) * adv
                pg_loss = -torch.min(surr1, surr2).mean()

                if self.ppo_cfg.use_value_clipping:
                    val_clipped = old_val + (new_val - old_val).clamp(
                        -self.ppo_cfg.value_clip_eps, self.ppo_cfg.value_clip_eps
                    )
                    v_loss_unclipped = (new_val - ret).pow(2)
                    v_loss_clipped = (val_clipped - ret).pow(2)
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * (new_val - ret).pow(2).mean()

                ent_mean = entropy.mean()
                loss = pg_loss + self.ppo_cfg.value_loss_coef * v_loss - ent_coef * ent_mean

                if not torch.isfinite(loss):
                    continue

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.ppo_cfg.max_grad_norm
                )
                if torch.isfinite(grad_norm):
                    self.optimizer.step()
                    grad_norms.append(float(grad_norm.item()))

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.ppo_cfg.clip_eps).float().mean().item()

                policy_losses.append(float(pg_loss.item()))
                value_losses.append(float(v_loss.item()))
                entropies.append(float(ent_mean.item()))
                kl_vals.append(float(approx_kl))
                epoch_kls.append(float(approx_kl))
                clip_fracs.append(float(clip_frac))

                if self.ppo_cfg.target_kl > 0.0 and approx_kl > (self.ppo_cfg.target_kl * 2.5):
                    early_stopped = True
                    break

            if early_stopped or (epoch_kls and float(np.mean(epoch_kls)) > (self.ppo_cfg.target_kl * 1.5)):
                early_stopped = True
                break

        active = buffer.active_masks[: buffer.ptr] > 0.5
        y_true = buffer.returns[: buffer.ptr][active]
        y_pred = buffer.values[: buffer.ptr][active]
        if y_true.size > 1:
            var_y = float(np.var(y_true))
            explained_var = (
                1.0 - float(np.var(y_true - y_pred)) / (var_y + 1e-8) if var_y > 1e-8 else 0.0
            )
        else:
            explained_var = 0.0

        self.update_count += 1
        self.total_samples_seen += valid_count

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "explained_var": float(np.clip(explained_var, -5.0, 1.0)),
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "lr": lr,
            "entropy_coef": ent_coef,
            "early_stopped": 1.0 if early_stopped else 0.0,
            "samples": float(valid_count),
        }

    def export_weights_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()}

    def load_weights_cpu(self, weights: Dict[str, torch.Tensor]) -> None:
        self.network.load_state_dict({k: v.to(self.device) for k, v in weights.items()}, strict=True)

    def create_opponent_copy(self, weights_cpu: Dict[str, torch.Tensor]) -> ActorCriticNetwork:
        opp = ActorCriticNetwork(
            obs_spec=self.obs_spec,
            action_spec=self.action_spec,
            global_state_spec=self.global_state_spec,
            hidden_dim=self.ppo_cfg.hidden_dim,
            entity_embed_dim=self.ppo_cfg.entity_embed_dim,
            num_attention_heads=self.ppo_cfg.num_attention_heads,
            num_attention_layers=self.ppo_cfg.num_attention_layers,
            use_entity_attention=self.ppo_cfg.use_entity_attention,
            log_std_init=self.ppo_cfg.log_std_init,
            log_std_min=self.ppo_cfg.log_std_min,
            log_std_max=self.ppo_cfg.log_std_max,
        ).to(self.device)
        opp.load_state_dict({k: v.to(self.device) for k, v in weights_cpu.items()}, strict=True)
        opp.eval()
        return opp

    def state_dict(self) -> Dict[str, Any]:
        return {
            "group_name": self.group_name,
            "spec_signature": self.spec_signature(),
            "ppo_cfg": self.ppo_cfg.model_dump(),
            "generation": self.generation,
            "update_count": self.update_count,
            "total_samples_seen": self.total_samples_seen,
            "network_state": {k: v.detach().cpu() for k, v in self.network.state_dict().items()},
            "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> bool:
        """Restores weights & optimizer if architecture matches. Returns True on full resume."""
        saved_sig = state.get("spec_signature")
        if saved_sig != self.spec_signature():
            return False
        self.network.load_state_dict(
            {k: v.to(self.device) for k, v in state["network_state"].items()}, strict=True
        )
        try:
            self.optimizer.load_state_dict(state["optimizer_state"])
            for opt_state in self.optimizer.state.values():
                for sk, sv in opt_state.items():
                    if isinstance(sv, torch.Tensor):
                        opt_state[sk] = sv.to(self.device)
        except Exception:
            pass
        self.generation = int(state.get("generation", 0))
        self.update_count = int(state.get("update_count", 0))
        self.total_samples_seen = int(state.get("total_samples_seen", 0))
        return True