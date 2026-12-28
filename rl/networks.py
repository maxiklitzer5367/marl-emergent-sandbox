"""Neural architectures: Entity-Attention, Spatial ResNet, MLP & Multi-Space Heads."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from core.types import ActionSpec, AgentObservation, ObservationSpec, SpaceType


def orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


def collate_obs_batch(
    obs_list: Sequence[AgentObservation],
    device: torch.device,
) -> Dict[str, Optional[torch.Tensor]]:
    """Fast NumPy-stacked batch collation onto CPU or CUDA device."""
    vectors = torch.as_tensor(
        np.stack([o.vector for o in obs_list], axis=0),
        dtype=torch.float32,
        device=device,
    )
    spatial = None
    if obs_list[0].spatial is not None:
        spatial = torch.as_tensor(
            np.stack([o.spatial for o in obs_list if o.spatial is not None], axis=0),
            dtype=torch.float32,
            device=device,
        )
    entities = None
    entity_mask = None
    if obs_list[0].entities is not None:
        entities = torch.as_tensor(
            np.stack([o.entities for o in obs_list if o.entities is not None], axis=0),
            dtype=torch.float32,
            device=device,
        )
        if obs_list[0].entity_mask is not None:
            entity_mask = torch.as_tensor(
                np.stack([o.entity_mask for o in obs_list if o.entity_mask is not None], axis=0),
                dtype=torch.float32,
                device=device,
            )
        else:
            entity_mask = torch.ones(entities.shape[:2], dtype=torch.float32, device=device)

    action_mask = None
    if obs_list[0].action_mask is not None:
        action_mask = torch.as_tensor(
            np.stack([o.action_mask for o in obs_list if o.action_mask is not None], axis=0),
            dtype=torch.float32,
            device=device,
        )

    return {
        "vector": vectors,
        "spatial": spatial,
        "entities": entities,
        "entity_mask": entity_mask,
        "action_mask": action_mask,
    }


class ResidualSEBlock(nn.Module):
    """Lightweight Residual Conv block with Squeeze-and-Excitation for board games."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        gn = min(groups, channels)
        while channels % gn != 0 and gn > 1:
            gn -= 1
        self.conv1 = orthogonal_init(nn.Conv2d(channels, channels, 3, padding=1, bias=False))
        self.norm1 = nn.GroupNorm(gn, channels)
        self.conv2 = orthogonal_init(nn.Conv2d(channels, channels, 3, padding=1, bias=False))
        self.norm2 = nn.GroupNorm(gn, channels)
        mid = max(8, channels // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            orthogonal_init(nn.Linear(channels, mid)),
            nn.SiLU(),
            orthogonal_init(nn.Linear(mid, channels), gain=1.0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        scale = self.se(out).unsqueeze(-1).unsqueeze(-1)
        out = out * scale
        return F.silu(x + out)


class SpatialResNetEncoder(nn.Module):
    """Compact CPU-friendly residual CNN encoding board/belief grids."""

    def __init__(
        self,
        spatial_shape: Tuple[int, int, int],
        output_dim: int,
        base_channels: int = 48,
        num_blocks: int = 3,
    ) -> None:
        super().__init__()
        c, h, w = spatial_shape
        gn = 8 if base_channels % 8 == 0 else 4
        self.stem = nn.Sequential(
            orthogonal_init(nn.Conv2d(c, base_channels, 3, padding=1, bias=False)),
            nn.GroupNorm(gn, base_channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResidualSEBlock(base_channels) for _ in range(num_blocks)])
        head_ch = 16
        self.head_conv = nn.Sequential(
            orthogonal_init(nn.Conv2d(base_channels, head_ch, 1, bias=False)),
            nn.GroupNorm(4, head_ch),
            nn.SiLU(),
        )
        flat_dim = head_ch * h * w
        self.proj = nn.Sequential(
            nn.Flatten(),
            orthogonal_init(nn.Linear(flat_dim, output_dim)),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.head_conv(h)
        return self.proj(h)


class PreLNAttentionBlock(nn.Module):
    """Pre-LayerNorm Transformer block for permutation-invariant entity sets."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            orthogonal_init(nn.Linear(embed_dim, hidden)),
            nn.GELU(),
            orthogonal_init(nn.Linear(hidden, embed_dim), gain=1.0),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(
            normed, normed, normed, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class EntityAttentionEncoder(nn.Module):
    """Encodes variable counts of visible objects/agents without order assumptions."""

    def __init__(
        self,
        feat_dim: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.input_proj = nn.Sequential(
            orthogonal_init(nn.Linear(feat_dim, embed_dim)),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [PreLNAttentionBlock(embed_dim, num_heads) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(embed_dim)
        self.pool_proj = nn.Sequential(
            orthogonal_init(nn.Linear(embed_dim * 2, embed_dim)),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(self, entities: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: 1.0 = valid entity, 0.0 = padding
        valid = mask > 0.5
        all_empty = ~valid.any(dim=1)  # [B]

        # Guard PyTorch MultiheadAttention against NaN when a row is completely masked
        safe_valid = valid.clone()
        if all_empty.any():
            safe_valid[all_empty, 0] = True
        key_padding_mask = ~safe_valid  # True means ignore in nn.MultiheadAttention

        x = self.input_proj(entities)
        for blk in self.blocks:
            x = blk(x, key_padding_mask)
        x = self.final_norm(x)

        valid_f = valid.unsqueeze(-1).to(x.dtype)
        denom = valid_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (x * valid_f).sum(dim=1) / denom

        x_for_max = x.masked_fill(~valid.unsqueeze(-1), -1e9)
        max_pool = x_for_max.max(dim=1).values
        if all_empty.any():
            max_pool = torch.where(all_empty.unsqueeze(-1), torch.zeros_like(max_pool), max_pool)

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        out = self.pool_proj(pooled)
        if all_empty.any():
            out = torch.where(all_empty.unsqueeze(-1), torch.zeros_like(out), out)
        return out


class MultiModalEncoder(nn.Module):
    """Fuses raw vector sensors, optional entity attention sets and spatial grids."""

    def __init__(
        self,
        obs_spec: ObservationSpec,
        hidden_dim: int = 256,
        entity_embed_dim: int = 128,
        num_attention_heads: int = 4,
        num_attention_layers: int = 2,
        use_entity_attention: bool = True,
    ) -> None:
        super().__init__()
        self.obs_spec = obs_spec
        self.hidden_dim = hidden_dim
        self.use_entity_attention = bool(use_entity_attention and obs_spec.entity_shape is not None)

        fusion_dim = 0
        self.vec_net: Optional[nn.Module] = None
        if obs_spec.vector_dim > 0:
            vec_out = (
                hidden_dim
                if (obs_spec.spatial_shape is None and obs_spec.entity_shape is None)
                else hidden_dim // 2
            )
            self.vec_net = nn.Sequential(
                orthogonal_init(nn.Linear(obs_spec.vector_dim, hidden_dim)),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                orthogonal_init(nn.Linear(hidden_dim, vec_out)),
                nn.LayerNorm(vec_out),
                nn.SiLU(),
            )
            fusion_dim += vec_out

        self.spatial_net: Optional[SpatialResNetEncoder] = None
        if obs_spec.spatial_shape is not None:
            self.spatial_net = SpatialResNetEncoder(
                obs_spec.spatial_shape,
                output_dim=hidden_dim,
                base_channels=32,
                num_blocks=2,
            )
            fusion_dim += hidden_dim

        self.entity_net: Optional[nn.Module] = None
        if obs_spec.entity_shape is not None:
            max_ent, feat_dim = obs_spec.entity_shape
            if self.use_entity_attention:
                self.entity_net = EntityAttentionEncoder(
                    feat_dim=feat_dim,
                    embed_dim=entity_embed_dim,
                    num_heads=num_attention_heads,
                    num_layers=num_attention_layers,
                )
            else:
                flat_e = max_ent * feat_dim
                self.entity_net = nn.Sequential(
                    nn.Flatten(),
                    orthogonal_init(nn.Linear(flat_e, entity_embed_dim)),
                    nn.LayerNorm(entity_embed_dim),
                    nn.SiLU(),
                )
            fusion_dim += entity_embed_dim

        self.fusion = nn.Sequential(
            orthogonal_init(nn.Linear(max(1, fusion_dim), hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        vector: torch.Tensor,
        spatial: Optional[torch.Tensor] = None,
        entities: Optional[torch.Tensor] = None,
        entity_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if self.vec_net is not None:
            parts.append(self.vec_net(vector))
        if self.spatial_net is not None:
            if spatial is None:
                raise ValueError("Expected spatial tensor for SpatialResNetEncoder")
            parts.append(self.spatial_net(spatial))
        if self.entity_net is not None:
            if entities is None:
                raise ValueError("Expected entities tensor for EntityAttentionEncoder")
            if self.use_entity_attention:
                if entity_mask is None:
                    entity_mask = torch.ones(
                        entities.shape[:2], dtype=entities.dtype, device=entities.device
                    )
                parts.append(self.entity_net(entities, entity_mask))
            else:
                parts.append(self.entity_net(entities))
        fused = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        return self.fusion(fused)


def _masked_categorical(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> Categorical:
    if mask is None:
        return Categorical(logits=logits)
    valid = mask > 0.5
    # Guard against empty mask rows so Categorical never returns NaN
    no_valid = ~valid.any(dim=-1, keepdim=True)
    safe_valid = torch.where(no_valid, torch.ones_like(valid), valid)
    masked_logits = logits.masked_fill(~safe_valid, -1e9)
    return Categorical(logits=masked_logits)


class ActorCriticNetwork(nn.Module):
    """Decentralized Actor + CTDE Centralized Critic supporting all MARL ActionSpecs."""

    def __init__(
        self,
        obs_spec: ObservationSpec,
        action_spec: ActionSpec,
        global_state_spec: Optional[ObservationSpec] = None,
        hidden_dim: int = 256,
        entity_embed_dim: int = 128,
        num_attention_heads: int = 4,
        num_attention_layers: int = 2,
        use_entity_attention: bool = True,
        log_std_init: float = -0.5,
        log_std_min: float = -4.0,
        log_std_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.obs_spec = obs_spec
        self.action_spec = action_spec
        self.global_state_spec = global_state_spec
        self.use_centralized_critic = global_state_spec is not None
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.actor_encoder = MultiModalEncoder(
            obs_spec=obs_spec,
            hidden_dim=hidden_dim,
            entity_embed_dim=entity_embed_dim,
            num_attention_heads=num_attention_heads,
            num_attention_layers=num_attention_layers,
            use_entity_attention=use_entity_attention,
        )
        critic_spec = global_state_spec if global_state_spec is not None else obs_spec
        self.critic_encoder = MultiModalEncoder(
            obs_spec=critic_spec,
            hidden_dim=hidden_dim,
            entity_embed_dim=entity_embed_dim,
            num_attention_heads=num_attention_heads,
            num_attention_layers=num_attention_layers,
            use_entity_attention=use_entity_attention,
        )
        self.value_head = orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0)

        self.mean_head: Optional[nn.Module] = None
        self.log_std: Optional[nn.Parameter] = None
        self.disc_head: Optional[nn.Module] = None
        self.disc_heads: Optional[nn.ModuleList] = None

        if action_spec.space_type in (SpaceType.BOX, SpaceType.HYBRID) and action_spec.continuous_dim > 0:
            self.mean_head = orthogonal_init(nn.Linear(hidden_dim, action_spec.continuous_dim), gain=0.01)
            self.log_std = nn.Parameter(
                torch.full((action_spec.continuous_dim,), float(log_std_init), dtype=torch.float32)
            )
            low_arr = (
                action_spec.low
                if action_spec.low is not None
                else np.full(action_spec.continuous_dim, -1.0, dtype=np.float32)
            )
            high_arr = (
                action_spec.high
                if action_spec.high is not None
                else np.full(action_spec.continuous_dim, 1.0, dtype=np.float32)
            )
            self.register_buffer("act_low", torch.as_tensor(low_arr, dtype=torch.float32))
            self.register_buffer("act_high", torch.as_tensor(high_arr, dtype=torch.float32))

        if action_spec.space_type == SpaceType.DISCRETE:
            self.disc_head = orthogonal_init(nn.Linear(hidden_dim, action_spec.n_discrete), gain=0.01)
        elif action_spec.space_type == SpaceType.MULTI_DISCRETE:
            assert action_spec.nvec is not None
            self.disc_heads = nn.ModuleList(
                [orthogonal_init(nn.Linear(hidden_dim, int(n)), gain=0.01) for n in action_spec.nvec]
            )
        elif action_spec.space_type == SpaceType.HYBRID:
            if action_spec.nvec is not None:
                self.disc_heads = nn.ModuleList(
                    [orthogonal_init(nn.Linear(hidden_dim, int(n)), gain=0.01) for n in action_spec.nvec]
                )
            elif action_spec.n_discrete > 0:
                self.disc_head = orthogonal_init(nn.Linear(hidden_dim, action_spec.n_discrete), gain=0.01)

    def _encode_critic(
        self,
        obs_batch: Dict[str, Optional[torch.Tensor]],
        global_state: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.use_centralized_critic and global_state is not None:
            return self.critic_encoder(vector=global_state)
        return self.critic_encoder(
            vector=obs_batch["vector"],  # type: ignore[arg-type]
            spatial=obs_batch.get("spatial"),
            entities=obs_batch.get("entities"),
            entity_mask=obs_batch.get("entity_mask"),
        )

    def get_value(
        self,
        obs_batch: Dict[str, Optional[torch.Tensor]],
        global_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_c = self._encode_critic(obs_batch, global_state)
        return self.value_head(z_c).squeeze(-1)

    def _distribution_step(
        self,
        z_a: torch.Tensor,
        action_mask: Optional[torch.Tensor],
        deterministic: bool = False,
        actions_cont: Optional[torch.Tensor] = None,
        actions_disc: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        batch = z_a.shape[0]
        device = z_a.device
        total_log_prob = torch.zeros(batch, dtype=torch.float32, device=device)
        total_entropy = torch.zeros(batch, dtype=torch.float32, device=device)

        out_cont: Optional[torch.Tensor] = None
        out_disc: Optional[torch.Tensor] = None

        if self.mean_head is not None and self.log_std is not None:
            mean = torch.tanh(self.mean_head(z_a))
            low = self.act_low  # type: ignore[attr-defined]
            high = self.act_high  # type: ignore[attr-defined]
            mid = 0.5 * (high + low)
            half = 0.5 * (high - low)
            scaled_mean = mid + mean * half
            clamped_log_std = self.log_std.clamp(self.log_std_min, self.log_std_max)
            std = torch.exp(clamped_log_std).expand_as(scaled_mean)
            dist_cont = Normal(scaled_mean, std)
            if actions_cont is None:
                out_cont = scaled_mean if deterministic else dist_cont.sample()
            else:
                out_cont = actions_cont
            total_log_prob = total_log_prob + dist_cont.log_prob(out_cont).sum(dim=-1)
            total_entropy = total_entropy + dist_cont.entropy().sum(dim=-1)

        if self.disc_head is not None:
            logits = self.disc_head(z_a)
            dist_d = _masked_categorical(logits, action_mask)
            if actions_disc is None:
                choice = dist_d.probs.argmax(dim=-1) if deterministic else dist_d.sample()
                out_disc = choice.unsqueeze(-1)
            else:
                choice = actions_disc.squeeze(-1).long()
                out_disc = actions_disc.long()
            total_log_prob = total_log_prob + dist_d.log_prob(choice)
            total_entropy = total_entropy + dist_d.entropy()

        elif self.disc_heads is not None:
            sampled_cols: List[torch.Tensor] = []
            for idx, head in enumerate(self.disc_heads):
                logits = head(z_a)
                dist_h = Categorical(logits=logits)
                if actions_disc is None:
                    c_i = dist_h.probs.argmax(dim=-1) if deterministic else dist_h.sample()
                else:
                    c_i = actions_disc[:, idx].long()
                sampled_cols.append(c_i)
                total_log_prob = total_log_prob + dist_h.log_prob(c_i)
                total_entropy = total_entropy + dist_h.entropy()
            out_disc = torch.stack(sampled_cols, dim=-1)

        return out_cont, out_disc, total_log_prob, total_entropy

    def act(
        self,
        obs_batch: Dict[str, Optional[torch.Tensor]],
        global_state: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Dict[str, Any]:
        z_a = self.actor_encoder(
            vector=obs_batch["vector"],  # type: ignore[arg-type]
            spatial=obs_batch.get("spatial"),
            entities=obs_batch.get("entities"),
            entity_mask=obs_batch.get("entity_mask"),
        )
        z_c = self._encode_critic(obs_batch, global_state)
        value = self.value_head(z_c).squeeze(-1)
        out_cont, out_disc, log_prob, entropy = self._distribution_step(
            z_a=z_a,
            action_mask=obs_batch.get("action_mask"),
            deterministic=deterministic,
        )
        return {
            "actions_cont": out_cont,
            "actions_disc": out_disc,
            "log_prob": log_prob,
            "entropy": entropy,
            "value": value,
        }

    def evaluate_actions(
        self,
        obs_batch: Dict[str, Optional[torch.Tensor]],
        actions_cont: Optional[torch.Tensor],
        actions_disc: Optional[torch.Tensor],
        global_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_a = self.actor_encoder(
            vector=obs_batch["vector"],  # type: ignore[arg-type]
            spatial=obs_batch.get("spatial"),
            entities=obs_batch.get("entities"),
            entity_mask=obs_batch.get("entity_mask"),
        )
        z_c = self._encode_critic(obs_batch, global_state)
        value = self.value_head(z_c).squeeze(-1)
        _, _, log_prob, entropy = self._distribution_step(
            z_a=z_a,
            action_mask=obs_batch.get("action_mask"),
            deterministic=False,
            actions_cont=actions_cont,
            actions_disc=actions_disc,
        )
        return log_prob, entropy, value

    def format_env_actions(
        self,
        actions_cont: Optional[torch.Tensor],
        actions_disc: Optional[torch.Tensor],
    ) -> List[Any]:
        """Converts batched raw action tensors into environment-ready Python/NumPy actions."""
        st = self.action_spec.space_type
        cont_np = actions_cont.detach().cpu().numpy() if actions_cont is not None else None
        disc_np = actions_disc.detach().cpu().numpy() if actions_disc is not None else None
        batch = cont_np.shape[0] if cont_np is not None else (disc_np.shape[0] if disc_np is not None else 0)
        result: List[Any] = []
        for i in range(batch):
            if st == SpaceType.BOX:
                assert cont_np is not None
                result.append(self.action_spec.clip_continuous(cont_np[i]))
            elif st == SpaceType.DISCRETE:
                assert disc_np is not None
                result.append(int(disc_np[i, 0]))
            elif st == SpaceType.MULTI_DISCRETE:
                assert disc_np is not None
                result.append(disc_np[i].astype(np.int64))
            else:
                assert cont_np is not None and disc_np is not None
                if self.action_spec.nvec is not None:
                    d_val: Any = disc_np[i].astype(np.int64)
                else:
                    d_val = int(disc_np[i, 0])
                result.append(
                    {
                        "continuous": self.action_spec.clip_continuous(cont_np[i]),
                        "discrete": d_val,
                    }
                )
        return result