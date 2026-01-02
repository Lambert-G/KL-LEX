
"""
priority_baselines.py
=====================

实现 6 个 priority-aware baselines（与你的 KL-LEX 对比用）。

⚠️ 重要说明
- 这里提供的是“算法实现模块”（priority/gradient aggregation + TLQ-DQN agent），
  不强依赖你项目里具体的 PPO 训练框架/网络定义，便于你直接嵌入现有代码。
- PPO 侧（LEX-PG / RewardMag / AdvMag / CoMOGA / GCR-PPO）只需要你在一次 update 内
  能拿到每个 objective 的 actor loss（或 surrogate）以及对应的梯度。
- TLQ（Thresholded Lexicographic Q-learning）提供了一个可直接训练的 DQN 版本骨架。

文献对应（真实出处）：
- Lexicographic MORL policy-gradient family: Skalse et al., 2022 (IJCAI / arXiv:2212.13769)。
- Thresholded Lexicographic Ordered MORL (含 TLQ 讨论): Tercan et al., 2024 (OpenReview / arXiv:2408.13493)。
- CoMOGA: Kim et al., ICLR 2025 (Conflict-Averse Gradient Aggregation for Constrained Multi-Objective RL)。
- GCR-PPO: Munn et al., 2025 (arXiv:2509.14816) + 官方 repo。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Dict

import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Common helpers
# ------------------------------------------------------------

OBJ_NAMES = ("goal", "chest", "path")  # 0,1,2

def parse_order(order: Sequence[int] | str) -> Tuple[int, int, int]:
    """
    Parse objective order.
    - If str: "1,0,2"
    - If list/tuple: [1,0,2]
    Returns tuple (idx1, idx2, idx3)
    """
    if isinstance(order, str):
        parts = [int(x.strip()) for x in order.split(",") if x.strip() != ""]
        if len(parts) != 3:
            raise ValueError(f"order must have 3 ints, got: {order}")
        order = parts
    if len(order) != 3:
        raise ValueError(f"order must have length 3, got {order}")
    a, b, c = int(order[0]), int(order[1]), int(order[2])
    if len({a, b, c}) != 3 or not all(0 <= x <= 2 for x in (a, b, c)):
        raise ValueError(f"order must be a permutation of (0,1,2), got {order}")
    return (a, b, c)

def reorder_triplet(x: Sequence[torch.Tensor], order: Tuple[int,int,int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (x[order[0]], x[order[1]], x[order[2]])

def mean_abs(x: torch.Tensor) -> float:
    return float(x.detach().abs().mean().item())

def flatten_grads(params: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    flats = []
    for p in params:
        if p.grad is None:
            flats.append(torch.zeros_like(p).view(-1))
        else:
            flats.append(p.grad.detach().view(-1))
    return torch.cat(flats, dim=0)

def set_flatten_grads(params: Iterable[torch.nn.Parameter], g: torch.Tensor) -> None:
    """
    Write a flat gradient vector back to parameter .grad fields.
    """
    offset = 0
    for p in params:
        numel = p.numel()
        chunk = g[offset: offset + numel].view_as(p).contiguous()
        if p.grad is None:
            p.grad = chunk.clone()
        else:
            p.grad.detach().copy_(chunk)
        offset += numel

def safe_div(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return a / (b + eps)


# ------------------------------------------------------------
# Baseline-1a: Fixed Lexicographic Policy Gradient (LEX-PG)
# ------------------------------------------------------------

@dataclass
class LexPGConfig:
    """
    Fixed-priority lexicographic PG.
    This module provides a "sequential-gradient" update primitive:

    Step 1: apply objective K1 gradient
    Step 2: apply objective K2 gradient (optionally projected to not harm K1)
    Step 3: apply objective K3 gradient (optionally projected to not harm K1,K2)

    This is a practical instantiation consistent with the lexicographic PG family
    (Skalse et al., 2022): priorities are fixed and respected during updates.
    """
    order: Tuple[int,int,int] = (0,1,2)
    protect_higher: bool = True  # PCGrad-style projection to protect higher objectives


def lex_pg_apply(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    losses: Sequence[torch.Tensor],   # losses per objective in semantic order (goal,chest,path)
    cfg: LexPGConfig,
) -> Dict[str, float]:
    """
    Apply one lexicographic PG step (fixed order).
    Returns metrics: grad norms and order.
    """
    order = cfg.order
    loss_sem = list(losses)
    l1, l2, l3 = reorder_triplet(loss_sem, order)

    # compute per-objective grads (same parameters)
    params = [p for p in model.parameters() if p.requires_grad]

    # g1
    optimizer.zero_grad(set_to_none=True)
    l1.backward(retain_graph=True)
    g1 = flatten_grads(params)

    # g2
    optimizer.zero_grad(set_to_none=True)
    l2.backward(retain_graph=True)
    g2 = flatten_grads(params)

    # g3
    optimizer.zero_grad(set_to_none=True)
    l3.backward(retain_graph=False)
    g3 = flatten_grads(params)

    # protect: project lower gradients to not conflict with higher ones
    if cfg.protect_higher:
        def project(g_low: torch.Tensor, g_high: torch.Tensor) -> torch.Tensor:
            dot = torch.dot(g_low, g_high)
            if dot < 0:
                g_low = g_low - safe_div(dot, torch.dot(g_high, g_high)) * g_high
            return g_low

        g2p = project(g2, g1)
        g3p = project(project(g3, g1), g2p)
        g = g1 + g2p + g3p
    else:
        g = g1 + g2 + g3

    optimizer.zero_grad(set_to_none=True)
    set_flatten_grads(params, g)
    optimizer.step()

    return {
        "order0": float(order[0]),
        "order1": float(order[1]),
        "order2": float(order[2]),
        "g1_norm": float(torch.norm(g1).item()),
        "g2_norm": float(torch.norm(g2).item()),
        "g3_norm": float(torch.norm(g3).item()),
        "g_norm": float(torch.norm(g).item()),
    }


# ------------------------------------------------------------
# Baseline-2a: Reward-Magnitude Priority
# Baseline-2b: Advantage-Magnitude Priority
# ------------------------------------------------------------

def infer_order_by_reward_magnitude(r_batches: Sequence[torch.Tensor]) -> Tuple[int,int,int]:
    """
    r_batches: [r1_batch, r2_batch, r3_batch] in semantic order (goal,chest,path)
    Priority: larger mean(|r_i|) => higher priority.
    """
    mags = [mean_abs(r) for r in r_batches]
    order = tuple(sorted(range(3), key=lambda i: mags[i], reverse=True))
    return parse_order(order)

def infer_order_by_advantage_magnitude(advs: Sequence[torch.Tensor]) -> Tuple[int,int,int]:
    """
    advs: [adv1, adv2, adv3] in semantic order
    Priority: larger mean(|A_i|) => higher priority.
    """
    mags = [mean_abs(a) for a in advs]
    order = tuple(sorted(range(3), key=lambda i: mags[i], reverse=True))
    return parse_order(order)


# ------------------------------------------------------------
# Baseline-3a: CoMOGA (ICLR 2025) - practical gradient aggregator
# ------------------------------------------------------------

@dataclass
class CoMOGAConfig:
    """
    Practical CoMOGA-style conflict-averse aggregation.

    The ICLR 2025 CoMOGA frames multi-objective maximization as a constrained
    optimization problem (COP) and updates policy by solving it to avoid gradient conflicts.

    Here we provide a lightweight, dependency-free approximation:
    - Start from preference-weighted sum gradient d0 = Σ w_i g_i
    - Enforce "non-decrease" constraints for each objective: g_i^T d >= 0
      by iteratively projecting d onto halfspaces.

    This captures the central "conflict-averse aggregation" mechanism without QP solvers.
    """
    preference: Tuple[float,float,float] = (1.0, 1.0, 1.0)  # w_i in semantic order
    iters: int = 10
    eps: float = 1e-12


def comoga_aggregate(grads: Sequence[torch.Tensor], cfg: CoMOGAConfig) -> torch.Tensor:
    """
    grads: [g_goal, g_chest, g_path] (maximize direction; i.e., ascent).
    Returns aggregated gradient d.

    Notes:
    - In policy-gradient code, if your optimizer minimizes loss, use grads from (-loss).
    """
    if len(grads) != 3:
        raise ValueError("Expected 3 grads for 3 objectives.")
    w = torch.tensor(cfg.preference, device=grads[0].device, dtype=grads[0].dtype)
    # initial direction
    d = w[0]*grads[0] + w[1]*grads[1] + w[2]*grads[2]

    # iterative projection onto constraints g_i^T d >= 0
    for _ in range(cfg.iters):
        violated = False
        for gi in grads:
            dot = torch.dot(gi, d)
            if dot < 0:
                violated = True
                # project d onto hyperplane gi^T d = 0
                d = d - safe_div(dot, torch.dot(gi, gi), cfg.eps) * gi
        if not violated:
            break
    return d


def comoga_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    losses: Sequence[torch.Tensor],      # per objective loss to MINIMIZE (PPO surrogate negative)
    cfg: CoMOGAConfig,
) -> Dict[str,float]:
    """
    One CoMOGA update:
    - compute per-objective ascent gradients g_i = ∇( -loss_i )
    - aggregate d with comoga_aggregate
    - step optimizer with -d (since optimizer minimizes)
    """
    params = [p for p in model.parameters() if p.requires_grad]
    ascent_grads = []

    for li in losses:
        optimizer.zero_grad(set_to_none=True)
        (-li).backward(retain_graph=True)  # ascent direction for objective i
        ascent_grads.append(flatten_grads(params))

    d = comoga_aggregate(ascent_grads, cfg)

    optimizer.zero_grad(set_to_none=True)
    # optimizer minimizes: set gradient = -d
    set_flatten_grads(params, -d)
    optimizer.step()

    return {
        "comoga_g0": float(torch.norm(ascent_grads[0]).item()),
        "comoga_g1": float(torch.norm(ascent_grads[1]).item()),
        "comoga_g2": float(torch.norm(ascent_grads[2]).item()),
        "comoga_d": float(torch.norm(d).item()),
    }


# ------------------------------------------------------------
# Baseline-3b: GCR-PPO (2025) - priority-aware gradient conflict resolution
# ------------------------------------------------------------

@dataclass
class GCRPPOConfig:
    """
    Priority-aware gradient surgery (PCGrad-style) consistent with GCR-PPO (2025):
    - decompose actor update into objective-wise gradients
    - apply priority-aware gradient projection to protect higher-priority objectives
    - sum the modified gradients and apply an update

    order is a priority order over OBJECTIVES IN SEMANTIC SPACE (0,1,2).
    """
    order: Tuple[int,int,int] = (0,1,2)


def gcrppo_priority_surgery(
    grads: Sequence[torch.Tensor],
    order: Tuple[int,int,int],
    eps: float = 1e-12
) -> torch.Tensor:
    """
    grads: [g_goal, g_chest, g_path] ascent gradients.
    Returns aggregated ascent gradient after priority-aware surgery.

    Surgery rule:
    - iterate objectives in priority order
    - for each lower-priority gradient g_low, project away components that conflict with any higher gradient.
    """
    g = [grads[0].clone(), grads[1].clone(), grads[2].clone()]
    prio = list(order)

    for i in range(len(prio)):
        hi = prio[i]
        g_hi = g[hi]
        denom = torch.dot(g_hi, g_hi) + eps
        for j in range(i+1, len(prio)):
            lo = prio[j]
            dot = torch.dot(g[lo], g_hi)
            if dot < 0:
                g[lo] = g[lo] - (dot / denom) * g_hi

    # aggregate (sum) after surgery
    return g[0] + g[1] + g[2]


def gcrppo_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    losses: Sequence[torch.Tensor],   # per objective loss to MINIMIZE
    cfg: GCRPPOConfig,
) -> Dict[str,float]:
    """
    One GCR-PPO style actor update (gradient-surgery only).
    You can keep critic updates unchanged in your main code.

    - compute ascent gradients g_i = ∇(-loss_i)
    - surgery based on cfg.order
    - apply update with -g (optimizer minimizes)
    """
    params = [p for p in model.parameters() if p.requires_grad]
    ascent_grads = []
    for li in losses:
        optimizer.zero_grad(set_to_none=True)
        (-li).backward(retain_graph=True)
        ascent_grads.append(flatten_grads(params))

    g = gcrppo_priority_surgery(ascent_grads, cfg.order)

    optimizer.zero_grad(set_to_none=True)
    set_flatten_grads(params, -g)
    optimizer.step()

    return {
        "gcr_order0": float(cfg.order[0]),
        "gcr_order1": float(cfg.order[1]),
        "gcr_order2": float(cfg.order[2]),
        "gcr_g0": float(torch.norm(ascent_grads[0]).item()),
        "gcr_g1": float(torch.norm(ascent_grads[1]).item()),
        "gcr_g2": float(torch.norm(ascent_grads[2]).item()),
        "gcr_g": float(torch.norm(g).item()),
    }


# ------------------------------------------------------------
# Baseline-1b: Thresholded Lexicographic Q-learning (TLQ / Thresholded LEX-Q)
# ------------------------------------------------------------

@dataclass
class TLQConfig:
    """
    Thresholded Lexicographic Q-learning (TLQ) / Thresholded LEX-Q.

    - fixed objective order (K1,K2,K3)
    - thresholds for the first two objectives; the last objective is open-ended.
    - action selection is lexicographic with thresholds.
    """
    order: Tuple[int,int,int] = (0,1,2)
    thr1: float = 0.0
    thr2: float = 0.0
    gamma: float = 0.99
    lr: float = 3e-4
    batch_size: int = 256
    replay_size: int = 100_000
    warmup: int = 2_000
    target_sync: int = 2_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 100_000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class SimpleQNet(nn.Module):
    """
    A minimal MLP Q network for discrete action spaces.
    You should replace `encode_state` with your own encoder if your obs is (map,tokens,mask).
    """
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions * 3),  # 3 heads concatenated
        )
        self.num_actions = num_actions

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        obs: [B,obs_dim]
        returns Q: [B,3,num_actions]
        """
        out = self.net(obs)
        B = out.shape[0]
        out = out.view(B, 3, self.num_actions)
        return out


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.ptr = 0
        self.full = False
        self.obs = None
        self.act = None
        self.rew = None   # [3]
        self.next_obs = None
        self.done = None

    def add(self, obs, act, rew3, next_obs, done):
        if self.obs is None:
            obs_dim = obs.shape[-1]
            self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
            self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
            self.act = np.zeros((self.capacity,), dtype=np.int64)
            self.rew = np.zeros((self.capacity, 3), dtype=np.float32)
            self.done = np.zeros((self.capacity,), dtype=np.float32)

        self.obs[self.ptr] = obs
        self.next_obs[self.ptr] = next_obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew3
        self.done[self.ptr] = float(done)

        self.ptr += 1
        if self.ptr >= self.capacity:
            self.ptr = 0
            self.full = True

    def __len__(self):
        return self.capacity if self.full else self.ptr

    def sample(self, batch_size: int):
        n = len(self)
        idx = np.random.randint(0, n, size=batch_size)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx])


def tlq_select_action(
    Q: np.ndarray,                # shape [3, A]
    order: Tuple[int,int,int],
    thr1: float,
    thr2: float,
) -> int:
    """
    Lexicographic action selection with thresholds for first two objectives.
    Q is per-state multi-head Q.
    """
    k1, k2, k3 = order
    A = Q.shape[-1]

    # Candidate actions satisfying threshold on objective 1
    cand1 = [a for a in range(A) if Q[k1, a] >= thr1]
    if not cand1:
        # no action meets threshold: maximize first objective
        return int(np.argmax(Q[k1]))

    # Within cand1, candidate actions satisfying threshold on objective 2
    cand2 = [a for a in cand1 if Q[k2, a] >= thr2]
    if not cand2:
        # maximize second objective among cand1
        vals = np.array([Q[k2, a] for a in cand1])
        return int(cand1[int(np.argmax(vals))])

    # maximize third objective among cand2
    vals = np.array([Q[k3, a] for a in cand2])
    return int(cand2[int(np.argmax(vals))])


class TLQAgent:
    """
    Thresholded Lexicographic Deep Q-Learning agent (multi-head DQN).

    Integration notes:
    - Your env should output reward vector (r1,r2,r3).
    - You must provide an `obs_to_vec(obs)` that converts env observation to a flat float vector.
      (In your project, obs likely includes local maps + token features; just flatten/concat.)
    """
    def __init__(self, obs_dim: int, num_actions: int, cfg: TLQConfig):
        self.cfg = cfg
        self.order = cfg.order
        self.num_actions = num_actions

        self.q = SimpleQNet(obs_dim, num_actions).to(cfg.device)
        self.tgt = SimpleQNet(obs_dim, num_actions).to(cfg.device)
        self.tgt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buf = ReplayBuffer(cfg.replay_size)

        self.step_count = 0

    def epsilon(self) -> float:
        t = min(self.step_count, self.cfg.eps_decay_steps)
        frac = t / max(1, self.cfg.eps_decay_steps)
        return float(self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start))

    @torch.no_grad()
    def act(self, obs_vec: np.ndarray) -> int:
        eps = self.epsilon()
        self.step_count += 1
        if random.random() < eps:
            return random.randrange(self.num_actions)

        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=self.cfg.device).unsqueeze(0)
        Q = self.q(obs_t)[0].detach().cpu().numpy()  # [3,A]
        return tlq_select_action(Q, self.cfg.order, self.cfg.thr1, self.cfg.thr2)

    def add(self, obs_vec, act, rew3, next_obs_vec, done):
        self.buf.add(obs_vec, act, rew3, next_obs_vec, done)

    def train_step(self) -> Dict[str,float]:
        if len(self.buf) < self.cfg.warmup:
            return {"tlq_loss": 0.0}

        obs, act, rew3, next_obs, done = self.buf.sample(self.cfg.batch_size)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.cfg.device)
        act_t = torch.tensor(act, dtype=torch.int64, device=self.cfg.device)
        rew_t = torch.tensor(rew3, dtype=torch.float32, device=self.cfg.device)  # [B,3]
        nxt_t = torch.tensor(next_obs, dtype=torch.float32, device=self.cfg.device)
        done_t = torch.tensor(done, dtype=torch.float32, device=self.cfg.device).unsqueeze(-1)  # [B,1]

        Q = self.q(obs_t)  # [B,3,A]
        # gather action
        act_idx = act_t.view(-1,1,1).expand(-1,3,1)
        q_sa = torch.gather(Q, dim=2, index=act_idx).squeeze(-1)  # [B,3]

        with torch.no_grad():
            Qn = self.tgt(nxt_t)  # [B,3,A]
            q_next = Qn.max(dim=2).values  # [B,3]
            target = rew_t + self.cfg.gamma * (1.0 - done_t) * q_next

        loss = F.mse_loss(q_sa, target)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        # target sync
        if self.step_count % self.cfg.target_sync == 0:
            self.tgt.load_state_dict(self.q.state_dict())

        return {"tlq_loss": float(loss.item())}
