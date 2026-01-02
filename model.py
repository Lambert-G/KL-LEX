import torch
import torch.nn as nn
from torch.distributions import Categorical

# =========================================
# Trajectory Segment Discriminator (per-objective)
# 用于在线密度比/结构KL代理：输入共享特征 h_t + 动作 a_t
# 输出 logit (未过 sigmoid)，便于直接做 logit-ratio 统计
# =========================================
class TrajSegmentDiscriminator(nn.Module):
    def __init__(self, feat_dim: int = 256, num_actions: int = 4, hidden: int = 256):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, feat_dim)
        self.net = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # h: [B,feat_dim], a: [B] long
        aemb = self.act_emb(a.long())
        x = torch.cat([h, aemb], dim=-1)
        return self.net(x).squeeze(-1)  # [B] logits


# =========================================
# DeepSets：处理 token 集合 (宝箱 + 终点)
# =========================================
class DeepSets(nn.Module):
    """
    token_input: [B, T, D]   D=3
    token_mask : [B, T]      1=有效, 0=无效
    输出: [B, out_dim]
    """
    def __init__(self, in_dim=3, hidden=128, out_dim=128):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )

    def forward(self, token_input, token_mask):
        B, T, D = token_input.shape
        x = token_input.view(B * T, D)           # [B*T, 3]
        h = self.phi(x)                          # [B*T, 128]
        h = h.view(B, T, -1)                     # [B, T, 128]

        mask = token_mask.unsqueeze(-1).float()  # [B, T, 1]
        h = h * mask                             # 无效 token 置 0

        summed = h.sum(dim=1)                    # [B, 128]
        cnt = mask.sum(dim=1).clamp(min=1.0)     # [B, 1]
        pooled = summed / cnt                    # [B, 128]

        out = self.rho(pooled)                   # [B, 128]
        return out


# =========================================
# 端到端 Actor-Critic：CNN + DeepSets + MLP
# =========================================
class EndToEndActorCritic(nn.Module):
    """
    输入:
        map_input  : [B, 4, 5, 5]
        token_input: [B, T, 3]
        token_mask : [B, T]
    输出:
        logits: [B, num_actions]
        values: [B, 3]   (V_goal, V_chest, V_path)
    """
    def __init__(
        self,
        map_channels: int = 4,
        num_tokens: int = 12,
        token_dim: int = 3,
        hidden_dim: int = 256,   # 主干特征 256 维
        num_actions: int = 4,
    ):
        super().__init__()

        # 1) CNN 编码局部地图 -> 先变成 64，再映射到 128
        self.conv = nn.Sequential(
            nn.Conv2d(map_channels, 32, kernel_size=3, padding=1),  # [B,32,5,5]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),            # [B,64,5,5]
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),                           # [B,64,1,1]
        )
        self.map_proj = nn.Sequential(
            nn.Flatten(),                                           # [B,64]
            nn.Linear(64, 128),
            nn.ReLU(),
        )
        map_out_dim = 128

        # 2) DeepSets 编码 token 集合 -> 128 维
        self.deepsets = DeepSets(in_dim=token_dim, hidden=128, out_dim=128)
        token_out_dim = 128

        # 3) 融合 CNN + token → 256 维，再用 MLP 拉到 hidden_dim(256)
        fusion_in_dim = map_out_dim + token_out_dim  # 128 + 128 = 256
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, hidden_dim),   # 256 → 256
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),      # 256 → 256
            nn.ReLU(),
        )

        # 4) Actor & 3-head Critic
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.actor = nn.Linear(hidden_dim, num_actions)

        # 三个单独的 critic head，每个都是一个小 MLP
        self.value_goal = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.value_chest = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.value_path = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode_features(self, map_input, token_input, token_mask):
        """Return fused feature h (shared trunk) used by actor/critics.
        训练过程中有时会复用该特征做一些统计/诊断（例如结构 KL 代理的特征化输入）。
        """
        x = self.conv(map_input)  # [B,64,1,1]
        map_feat = self.map_proj(x)  # [B,128]
        token_feat = self.deepsets(token_input, token_mask)  # [B,128]
        fused = torch.cat([map_feat, token_feat], dim=-1)  # [B,256]
        h = self.fusion(fused)  # [B,hidden_dim]
        return h

    def forward(self, map_input, token_input, token_mask):
        """
        map_input  : [B, 4, 5, 5]
        token_input: [B, T, 3]
        token_mask : [B, T]
        return:
            logits: [B, num_actions]
            values: [B, 3]  # [V_goal, V_chest, V_path]
        """
        x = self.conv(map_input)  # [B,64,1,1]
        map_feat = self.map_proj(x)  # [B,128]
        token_feat = self.deepsets(token_input, token_mask)  # [B,128]

        fused = torch.cat([map_feat, token_feat], dim=-1)  # [B,256]
        h = self.fusion(fused)  # [B,hidden_dim]

        logits = self.actor(h)  # [B, num_actions]

        v_goal = self.value_goal(h)  # [B,1]
        v_chest = self.value_chest(h)  # [B,1]
        v_path = self.value_path(h)  # [B,1]
        values = torch.cat([v_goal, v_chest, v_path], dim=-1)  # [B,3]

        return logits, values

    def act(self, map_input, token_input, token_mask):
        """
        用于 rollout 采样
        """
        logits, values = self.forward(map_input, token_input, token_mask)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        logprobs = dist.log_prob(actions)
        return actions, logprobs, values  # values: [B,3]

