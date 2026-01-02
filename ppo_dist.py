# ppo_dist.py —— 多进程并行采样 + TensorBoard 监控 + 定期评估
import time, torch
import torch.nn.functional as F
from dataclasses import dataclass
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
from collections import deque

from model import EndToEndActorCritic
from ppo_core import ppo_loss_step_lex
from vec_env import SubprocVecEnv
import os, random, numpy as np
from typing import List, Optional
from priority_baselines import (
    infer_order_by_reward_magnitude,
    infer_order_by_advantage_magnitude,
    comoga_step,
    gcrppo_step,
    CoMOGAConfig,
    GCRPPOConfig,
)

@dataclass
class PPOConfig:
    num_envs: int = 8
    num_steps: int = 128
    total_timesteps: int = 2_000_000
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    update_epochs: int = 4
    minibatch_size: int = 1024
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 3e-4

    # === 新增：线性退火开关与终值（最小改动，不碰已有参数） ===
    anneal_lr: bool = True  # True=从 lr 线性退火到 lr_final
    lr_final: float = 1e-5
    ent_init: float = 0.01  # 初始熵系数
    ent_final: float = 0.001  # 终值熵系数

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = -1
    model_path: str = None
    logdir: str = "runs/ppo_dist"
    eval_every_updates: int = 50
    eval_episodes: int = 5
    save_every_updates: int = 50
    checkpoint_dir: str = "checkpoints"
    # === 新增：评估专用开关 & 可视化 ===
    eval_only: bool = False  # True 时，不训练，只评估
    render: bool = False  # 评估时逐步渲染（控制台/窗口由环境决定）

    env_random: int = 0  # 仅占位，环境随机在 env/用户配置中生效
    task_id: int = 1  # 单任务时使用
    task_list: Optional[List[int]] = None  # 例如 [1,2,3]；None/[] 表示单任务
    task_switch_every: int = 0


    # === Baseline algorithm switch ===
    baseline_algo: str = "kl_lex"  # kl_lex|fixed_lex|soft_lex|reward_lex|adv_lex|comoga|gcr

    # === Lexicographic PPO 相关参数 ===
    use_lex: bool = True  # 开关，先默认 True
    lex_tau1: float = 0.001 # 允许 K1 比历史最好值差多少（容忍度 τ）
    lambda_lr: float = 0.05  # λ1 的步长（dual ascent 学习率）
    lex_tau2: float = 0.001  # 允许 K2 比历史最好值差多少
    lambda2_lr: float = 0.05  # λ2 的步长

    # 多时间尺度：高优先级权重大，低优先级权重小
    beta1: float = 1.0  # 最高优先级：终点
    beta2: float = 1.0  # 次优先级：宝箱
    beta3: float = 1.0  # 最低优先级：路径

    # === 无判别器结构 KL 代理（基于 raw-adv 的时间差分） ===
    # Δt：相邻步差分的时间间隔（以“同一 env”的步长计）
    klproxy_dt: int = 1

    # --- 方案A：robust z-score + sigmoid（原实现）---
    # k：z-score 的门槛（越大越“只认尖峰关键步”）
    klproxy_k: float = 3.0
    # alpha：sigmoid 温度（越小越接近硬阈值）
    klproxy_alpha: float = 1.2

    # --- 方案B：基于 GAE λ 的硬阈值（你现在要的版本）---
    # 使用硬阈值：I(|ΔA| > λ^p)，从而把“稳定发生的小幅变化”（如 path 每步 -0.001）
    # 尽量判为非结构事件；只有出现明显尖峰才计入 proxy。
    klproxy_use_lam_threshold: bool = True
    # p：阈值指数，threshold = (gae_lambda ** p)。p 越大，阈值越小（更宽松）。
    # 你提出的 “>λ” 对应 p=1；“>λ^10” 对应 p=10。
    klproxy_lam_power: int = 10
    # 最少有效样本数（太少就返回 0，避免偶然尖峰）
    klproxy_min_count: int = 16
    # === TD-proxy: 绝对阈值门控（无 robust z-score）===
    # 直接使用 I(|δ_t| > thr_i) 统计“结构事件比例”，避免 median/MAD。
    # 建议：goal/chest 用相对小阈值；path 用更大阈值以抑制每步-0.001的稳定噪声。
    tdproxy_use_abs_threshold: bool = True
    tdproxy_thr_goal: float = 0.1
    tdproxy_thr_chest: float = 0.1
    tdproxy_thr_path: float = 0.1


    # === 判别器结构 KL 代理（推荐） ===
    use_discriminator_kl: bool = True
    disc_lr: float = 3e-4
    disc_steps_per_update: int = 50     # 每个 PPO update 后判别器更新步数
    disc_batch_size: int = 2048
    # 关键步打标签：用 |ΔA_i| 的分位数构造正/负样本（避免手工阈值不稳）
    disc_pos_q: float = 0.90   # top 10% 作为正样本
    disc_neg_q: float = 0.50   # bottom 50% 作为负样本
    # 从判别器 logit 构造结构证据：只统计 logit>=delta 的“显著结构片段”
    disc_logit_delta: float = 1.0
    # 数值稳定：把 sigmoid 输出裁剪到 [alpha,1-alpha]
    disc_clip_alpha: float = 1e-4

def set_global_seed(seed: int):
    """固定随机种子"""
    if seed is None or seed < 0:
        print("[Seed] Using random initialization.")
        return
    print(f"[Seed] Fixed initialization with seed={seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def maybe_save(model, update_idx, cfg: PPOConfig):
    """定期保存 checkpoint"""
    if cfg.save_every_updates <= 0:
        return
    if update_idx % cfg.save_every_updates != 0:
        return
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    path = os.path.join(cfg.checkpoint_dir, f"ppo_dist_update{update_idx}.pth")
    torch.save(model.state_dict(), path)
    print(f"[Checkpoint] Saved model: {path}")

class RolloutBuffer:
    def __init__(self, num_steps, num_envs, device):
        self.T, self.N, self.device = num_steps, num_envs, device
        self.reset()

    def reset(self):
        self.maps = None
        self.tokens = None
        self.masks = None
        self.actions   = torch.zeros(self.T, self.N, dtype=torch.long,   device=self.device)
        self.logprobs  = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)
        self.rewards   = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)  # 原总 reward（可保留）
        self.dones     = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)

        # TD error buffers (for KL proxy without discriminator)
        self.td1 = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)
        self.td2 = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)
        self.td3 = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)

        # 多头 value & 多目标 reward
        self.values    = torch.zeros(self.T, self.N, 3, dtype=torch.float32, device=self.device)  # V1,V2,V3
        self.r1 = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)
        self.r2 = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)
        self.r3 = torch.zeros(self.T, self.N, dtype=torch.float32, device=self.device)
        self.goal_mask = torch.zeros(self.T, self.N, device=self.device)
        self.chest_mask = torch.zeros(self.T, self.N, device=self.device)

    def add_obs(self, t, maps, tokens, masks):
        m  = torch.as_tensor(maps,   dtype=torch.float32, device=self.device)
        tt = torch.as_tensor(tokens, dtype=torch.float32, device=self.device)
        mk = torch.as_tensor(masks,  dtype=torch.float32, device=self.device)
        if self.maps is None:
            self.maps   = torch.zeros((self.T, *m.shape),   device=self.device)
            self.tokens = torch.zeros((self.T, *tt.shape),  device=self.device)
            self.masks  = torch.zeros((self.T, *mk.shape),  device=self.device)
        self.maps[t].copy_(m)
        self.tokens[t].copy_(tt)
        self.masks[t].copy_(mk)

    def add_step(self, t, actions, logprobs, rewards, dones, values,
                 r1, r2, r3,goal_mask=None, chest_mask=None):
        self.actions[t].copy_(actions)
        self.logprobs[t].copy_(logprobs)
        self.rewards[t].copy_(rewards)
        self.dones[t].copy_(dones)
        self.values[t].copy_(values)   # values: [N,3]
        self.r1[t].copy_(r1)
        self.r2[t].copy_(r2)
        self.r3[t].copy_(r3)
        if goal_mask is not None:
            self.goal_mask[t].copy_(goal_mask)
        if chest_mask is not None:
            self.chest_mask[t].copy_(chest_mask)

    def compute_gae_lex(self, last_values, gamma, lam):
        """
        last_values: [N,3]
        返回：
          b_maps, b_tokens, b_masks, b_actions, b_lps,
          adv1, ret1, adv2, ret2, adv3, ret3,
          b_goal, b_chest,
          b_r1, b_r2, b_r3,
          b_dones   # 展平后的 done，用于判别器关键步筛选
        """
        T, N = self.T, self.N
        adv1 = torch.zeros(T, N, device=self.device)
        adv2 = torch.zeros(T, N, device=self.device)
        adv3 = torch.zeros(T, N, device=self.device)

        adv1_off = torch.zeros(T, N, device=self.device)
        adv2_off = torch.zeros(T, N, device=self.device)
        adv3_off = torch.zeros(T, N, device=self.device)

        td1 = torch.zeros(T, N, device=self.device)
        td2 = torch.zeros(T, N, device=self.device)
        td3 = torch.zeros(T, N, device=self.device)

        lastlam1 = torch.zeros(N, device=self.device)
        lastlam2 = torch.zeros(N, device=self.device)
        lastlam3 = torch.zeros(N, device=self.device)

        lastlam1_off = torch.zeros(N, device=self.device)
        lastlam2_off = torch.zeros(N, device=self.device)
        lastlam3_off = torch.zeros(N, device=self.device)

        for t in reversed(range(T)):
            next_v = last_values if t == T - 1 else self.values[t + 1]  # [N,3]
            non_term = 1.0 - self.dones[t]  # [N]

            # 终点目标：用 r1 & V1
            delta1 = self.r1[t] + gamma * next_v[:, 0] * non_term - self.values[t, :, 0]
            td1[t] = delta1
            lastlam1 = delta1 + gamma * lam * non_term * lastlam1
            adv1[t] = lastlam1

            # 宝箱目标：用 r2 & V2
            delta2 = self.r2[t] + gamma * next_v[:, 1] * non_term - self.values[t, :, 1]
            td2[t] = delta2
            lastlam2 = delta2 + gamma * lam * non_term * lastlam2
            adv2[t] = lastlam2

            # 路径代价：用 r3 & V3（仍然是 dense 用于 value / GAE）
            delta3 = self.r3[t] + gamma * next_v[:, 2] * non_term - self.values[t, :, 2]
            td3[t] = delta3
            lastlam3 = delta3 + gamma * lam * non_term * lastlam3
            adv3[t] = lastlam3


            # -------- 反事实（关闭单目标奖励）下的 GAE：用于判别器打标签 --------
            # 关闭目标 i 的奖励：r_i = 0；仍使用对应 critic 头的 V_i（因为训练时就是这套 V_i）。
            delta1_off = 0.0 + gamma * next_v[:, 0] * non_term - self.values[t, :, 0]
            lastlam1_off = delta1_off + gamma * lam * non_term * lastlam1_off
            adv1_off[t] = lastlam1_off

            delta2_off = 0.0 + gamma * next_v[:, 1] * non_term - self.values[t, :, 1]
            lastlam2_off = delta2_off + gamma * lam * non_term * lastlam2_off
            adv2_off[t] = lastlam2_off

            delta3_off = 0.0 + gamma * next_v[:, 2] * non_term - self.values[t, :, 2]
            lastlam3_off = delta3_off + gamma * lam * non_term * lastlam3_off
            adv3_off[t] = lastlam3_off

        ret1 = adv1 + self.values[:, :, 0]
        ret2 = adv2 + self.values[:, :, 1]
        ret3 = adv3 + self.values[:, :, 2]
        # 展平
        b_maps = self.maps.reshape(T * N, *self.maps.shape[2:])
        b_tokens = self.tokens.reshape(T * N, *self.tokens.shape[2:])
        b_masks = self.masks.reshape(T * N, *self.masks.shape[2:])
        b_actions = self.actions.reshape(T * N)
        b_lps = self.logprobs.reshape(T * N)

        # raw advantage（用于：目标选择 / 判别器 / 优先级 / 关键步筛选）
        b_adv1_raw = adv1.reshape(T * N)
        b_adv2_raw = adv2.reshape(T * N)
        b_adv3_raw = adv3.reshape(T * N)

        b_adv1_off = adv1_off.reshape(T * N)
        b_adv2_off = adv2_off.reshape(T * N)
        b_adv3_off = adv3_off.reshape(T * N)

        b_dA1 = (b_adv1_raw - b_adv1_off).abs()
        b_dA2 = (b_adv2_raw - b_adv2_off).abs()
        b_dA3 = (b_adv3_raw - b_adv3_off).abs()
        b_ret1 = ret1.reshape(T * N)
        b_ret2 = ret2.reshape(T * N)
        b_ret3 = ret3.reshape(T * N)

        # norm advantage（仅用于：PPO 参数更新，稳定训练）
        b_adv1 = (b_adv1_raw - b_adv1_raw.mean()) / (b_adv1_raw.std() + 1e-8)
        b_adv2 = (b_adv2_raw - b_adv2_raw.mean()) / (b_adv2_raw.std() + 1e-8)
        b_adv3 = (b_adv3_raw - b_adv3_raw.mean()) / (b_adv3_raw.std() + 1e-8)

        b_goal = self.goal_mask.reshape(T * N)
        b_chest = self.chest_mask.reshape(T * N)

        # 展平 reward 通道（瞬时 r1,r2,r3）和总 R3_sparse
        b_r1 = self.r1.reshape(T * N)
        b_r2 = self.r2.reshape(T * N)
        b_r3 = self.r3.reshape(T * N)

        # 展平 TD error（每步 δ_t，用于无判别器 KL proxy）
        b_td1 = td1.reshape(T * N)
        b_td2 = td2.reshape(T * N)
        b_td3 = td3.reshape(T * N)

        b_dones = self.dones.reshape(T * N)
        return (b_maps, b_tokens, b_masks,
                b_actions, b_lps,
                # norm adv (PPO update only)
                b_adv1, b_ret1,
                b_adv2, b_ret2,
                b_adv3, b_ret3,
                # raw adv (objective selection / discriminator only)
                b_adv1_raw, b_adv2_raw, b_adv3_raw,
                # |ΔA| (counterfactual difference, discriminator labels)
                b_dA1, b_dA2, b_dA3,
                b_goal, b_chest,
                b_r1, b_r2, b_r3,
                b_td1, b_td2, b_td3,
                b_dones)


@torch.no_grad()
def evaluate_greedy(make_env_fn, model, n_episodes, device, render=False):
    import numpy as np
    rets=[]
    for _ in range(n_episodes):
        env = make_env_fn()
        obs = env.reset(); done=False; ep=0.0
        while not done:
            m, t, mk = env.get_obs_auto()
            logits,_ = model(m[None].to(device), t[None].to(device), mk[None].to(device))
            a = torch.argmax(logits,-1).item()
            _, r, done, _ = env.step(a)
            ep += r
        # ✅ 只在回合结束后渲染一次
        if render:
            if hasattr(env, "render_trajectory"):
                env.render_trajectory()
            elif hasattr(env, "render"):
                env.render()
        rets.append(ep)
    return float(np.mean(rets)), float(np.std(rets))

def collect_rollout(envs, model, buf, cfg, writer=None, global_step=0):
    model.eval()
    maps, tokens, masks = envs.get_obs_auto()
    epinfo = []

    for t in range(cfg.num_steps):
        # 记录当前步的 observation
        buf.add_obs(t, maps, tokens, masks)

        # ---- 1. 模型前向 ----
        with torch.no_grad():
            m = torch.as_tensor(maps, dtype=torch.float32, device=cfg.device)
            tt = torch.as_tensor(tokens, dtype=torch.float32, device=cfg.device)
            mk = torch.as_tensor(masks, dtype=torch.float32, device=cfg.device)

            (actions, logprobs, values) = model.act(m, tt, mk)

        # ---- 2. 与环境交互 ----
        (maps, tokens, masks), rewards, dones, infos = envs.step(actions.cpu().numpy())

        # ---- 3. episode 信息 ----
        for i, info in enumerate(infos):
            if not isinstance(info, dict):
                continue
            if "episode" in info:
                env_id = info.get("env_id", i)
                ep = info["episode"]
                ep_r = float(ep.get("r", 0.0))
                ep_l = int(ep.get("l", 0))
                collected = info.get("treasure_count", None)
                total_score = info.get("total_score", None)
                tid = int(info.get("task_id", -1))
                r1 = float(info.get("r1_goal", 0.0))
                r2 = float(info.get("r2_chest", 0.0))
                r3  = float(info.get("r3_path", 0.0))
                terminated = info.get("terminated", False)
                all_chests = info.get("all_chests", False)
                print(
                    f"[E{env_id}] EPISODE DONE | T{tid} | len={ep_l}"
                    + (f" | collected={collected}" if collected is not None else "")
                    + (f" | total_score={total_score:.3f}" if total_score is not None else "")
                    + (f" | r1={r1:.3f}" if r1 is not None else "")
                    + (f" | r2={r2:.3f}" if r1 is not None else "")
                    + (f" | r3={r3:.3f}" if r1 is not None else "")
                    + (f" | success_mask1={terminated:.3f}" if terminated is not None else "")
                    + (f" | success_mask2={all_chests:.3f}" if all_chests is not None else ""),
                    flush=True
                )
                if writer is not None:
                    writer.add_scalar("charts/episodic_return", total_score, global_step)
                    writer.add_scalar("charts/episodic_length", ep_l, global_step)

        for info in infos:
            if isinstance(info, dict) and "episode" in info:
                epinfo.append(info["episode"])

        # ---- 4. 读取 LexMO 的 3 个 reward 通道 ----
        r1_list = []
        r2_list = []
        r3_list = []
        goal_mask = []
        chest_mask = []
        for info in infos:
            if isinstance(info, dict):
                r1_list.append(info.get("r1_goal", 0.0))
                r2_list.append(info.get("r2_chest", 0.0))
                r3_list.append(info.get("r3_path", 0.0))
                goal_mask.append(float(info.get("terminated", False)))
                chest_mask.append(float(info.get("all_chests", False)))
            else:
                r1_list.append(0.0)
                r2_list.append(0.0)
                r3_list.append(0.0)
                goal_mask.append(0.0)
                chest_mask.append(0.0)

        r1 = torch.as_tensor(r1_list, device=cfg.device, dtype=torch.float32)
        r2 = torch.as_tensor(r2_list, device=cfg.device, dtype=torch.float32)
        r3 = torch.as_tensor(r3_list, device=cfg.device, dtype=torch.float32)
        goal_mask = torch.as_tensor(goal_mask, device=cfg.device)
        chest_mask = torch.as_tensor(chest_mask, device=cfg.device)

        # ---- 5. 把 step 数据塞入 buffer ----
        buf.add_step(
            t,
            actions.to(cfg.device),
            logprobs.to(cfg.device),
            torch.as_tensor(rewards, device=cfg.device),
            torch.as_tensor(dones, device=cfg.device, dtype=torch.float32),
            values,  # [N,3]
            r1, r2, r3,
            goal_mask, chest_mask,
        )

    # ---- 6. 最后一步的 value（用于 GAE）----
    with torch.no_grad():
        m  = torch.as_tensor(maps,   dtype=torch.float32, device=cfg.device)
        tt = torch.as_tensor(tokens, dtype=torch.float32, device=cfg.device)
        mk = torch.as_tensor(masks,  dtype=torch.float32, device=cfg.device)
        _, last_values = model(m, tt, mk)  # last_values 是 [N,3]

    return last_values, epinfo

def compute_update_priority_and_weights(
    model,
    b_maps, b_tokens, b_masks,
    b_actions,
    b_dA1, b_dA2, b_dA3,
    beta1, beta2, beta3,
    cfg,
    discs=None, disc_optimizers=None,
):
    """判别器版结构 KL 代理（update 级别）

    返回：
    - D_vec: [3]，固定语义顺序 (goal, chest, path)
    - order: 例如 (1,0,2) 表示 K1=chest,K2=goal,K3=path
    - fixed_beta_eff: 对应 (K1,K2,K3) 的权重（已按 order 排列）
    - disc_stats: [(D_i, coverage, thr_pos, thr_neg, strength, delta)] * 3
    """
    device = b_actions.device

    # ---------------------------
    # A) 无判别器：用 |ΔA| 的绝对阈值 proxy（fallback）
    # ---------------------------
    if discs is None or disc_optimizers is None or (not getattr(cfg, "use_discriminator_kl", True)):
        thr_goal = float(getattr(cfg, "tdproxy_thr_goal", 0.1))
        thr_chest = float(getattr(cfg, "tdproxy_thr_chest", 0.1))
        thr_path = float(getattr(cfg, "tdproxy_thr_path", 0.10))

        def _proxy(x, thr):
            x = x.abs()
            if x.numel() < int(getattr(cfg, "klproxy_min_count", 32)):
                return torch.tensor(0.0, device=device)
            return (x > float(thr)).float().mean()

        D_goal = _proxy(b_dA1, thr_goal)
        D_chest = _proxy(b_dA2, thr_chest)
        D_path = _proxy(b_dA3, thr_path)

        D_vec = torch.stack([D_goal, D_chest, D_path])

        # disc_stats 格式对齐 (D, coverage, thr_pos, thr_neg, strength, delta)
        disc_stats = [
            (float(D_goal.item()), 0.0, thr_goal, thr_goal, 0.0, 0.0),
            (float(D_chest.item()), 0.0, thr_chest, thr_chest, 0.0, 0.0),
            (float(D_path.item()), 0.0, thr_path, thr_path, 0.0, 0.0),
        ]

    else:
        # ---------------------------
        # B) 判别器：|ΔA| 分位数打标签 -> 训练二分类 -> logit 截断期望作为结构证据
        # ---------------------------
        model.eval()
        with torch.no_grad():
            h = model.encode_features(b_maps, b_tokens, b_masks).detach()  # [B, hidden]

        def _make_labels(dA: torch.Tensor):
            dA = dA.detach()
            x = dA.float().abs().cpu()
            q_pos = float(getattr(cfg, "disc_pos_q", 0.90))
            q_neg = float(getattr(cfg, "disc_neg_q", 0.50))
            thr_pos = float(torch.quantile(x, q_pos).item())
            thr_neg = float(torch.quantile(x, q_neg).item())
            pos = (dA.abs() >= thr_pos)
            neg = (dA.abs() <= thr_neg)
            return pos, neg, thr_pos, thr_neg

        dAs = [b_dA1, b_dA2, b_dA3]
        D_list = []
        disc_stats = []

        min_cnt = int(getattr(cfg, "klproxy_min_count", 32))
        bs = int(getattr(cfg, "disc_batch_size", 2048))
        steps = int(getattr(cfg, "disc_steps_per_update", 50))
        alpha = float(getattr(cfg, "disc_clip_alpha", 1e-4))
        delta = float(getattr(cfg, "disc_logit_delta", 1.0))

        for i in range(3):
            disc = discs[i]
            opt = disc_optimizers[i]

            pos_mask, neg_mask, thr_pos, thr_neg = _make_labels(dAs[i])
            idx_pos = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
            idx_neg = torch.nonzero(neg_mask, as_tuple=False).squeeze(-1)

            # 样本太少：返回 0，且 disc_stats 仍保持 6 元组结构
            if idx_pos.numel() < min_cnt or idx_neg.numel() < min_cnt:
                D_i = torch.tensor(0.0, device=device)
                D_list.append(D_i)
                disc_stats.append((
                    0.0,            # D_i
                    0.0,            # coverage
                    thr_pos, thr_neg,
                    0.0,            # strength
                    float(delta),
                ))
                continue

            # ---- train discriminator ----
            disc.train()
            for _ in range(steps):
                half = bs // 2
                ip = idx_pos[torch.randint(0, idx_pos.numel(), (half,), device=device)]
                ineg = idx_neg[torch.randint(0, idx_neg.numel(), (bs - half,), device=device)]
                ii = torch.cat([ip, ineg], dim=0)

                y = torch.cat([
                    torch.ones(half, device=device),
                    torch.zeros(bs - half, device=device)
                ], dim=0)

                perm = torch.randperm(ii.numel(), device=device)
                ii = ii[perm]
                y = y[perm]

                logits = disc(h[ii], b_actions[ii])
                loss = F.binary_cross_entropy_with_logits(logits, y)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            # ---- compute logit evidence ----
            disc.eval()
            with torch.no_grad():
                logits_all = disc(h, b_actions)  # raw logits
                p = torch.sigmoid(logits_all).clamp(min=alpha, max=1.0 - alpha)

                # log density ratio proxy
                logit = torch.log(p) - torch.log(1.0 - p)

                # truncation
                mask = (logit >= delta)
                ind = mask.float()

                if mask.any():
                    D_i = logit[mask].mean()
                else:
                    D_i = torch.tensor(0.0, device=device)

            D_list.append(D_i)
            # ---- 统计一些可解释的附加量，保证 disc_stats 始终是 6 元组 ----
            coverage = float(pos_mask.float().mean().item())  # 正样本比例（代表“该通道正向信号覆盖率”）
            strength = float((pos_mask | neg_mask).float().mean().item())  # 被判别器使用的“标注样本比例”（排除 neutral）

            disc_stats.append((
                float(D_i.item()),  # D_i
                coverage,  # coverage
                thr_pos, thr_neg,  # thresholds
                strength,  # strength (labeled ratio)
                float(delta),  # delta
            ))

        D_vec = torch.stack(D_list)

    # ---------------------------
    # 排序 & 权重（权重对应 K1,K2,K3 顺序）
    # ---------------------------
    order_t = torch.argsort(D_vec, descending=True)
    order = tuple(int(x.item()) for x in order_t)

    D_ordered = D_vec[list(order)]

    # ✅ 你要的：权重指数化（softmax），拉开差距
    beta_temp = float(getattr(cfg, "disc_weight_beta", 1.0))  # 建议 5/10/20 试
    x = beta_temp * D_ordered
    x = x - x.max()  # 数值稳定
    w = torch.softmax(x, dim=0)

    # 若全 0，softmax 会给均匀分布；你也可以选择回退到原 beta
    # 这里我保留 softmax 行为（更连续）
    fixed_beta_eff = (
        float(beta1 * w[0].item()),
        float(beta2 * w[1].item()),
        float(beta3 * w[2].item()),
    )

    return D_vec, order, fixed_beta_eff, disc_stats



def ppo_update(
    model, optimizer, buf, last_values, cfg,
    lambda1, k1, lambda2, k2,
    discs=None, disc_optimizers=None,
):
    model.train()
    (b_maps, b_tokens, b_masks,
     b_actions, b_lps,
     # norm adv (PPO update only)
     b_adv1, b_ret1,
     b_adv2, b_ret2,
     b_adv3, b_ret3,
     # raw adv (objective selection / discriminator only)
     b_adv1_raw, b_adv2_raw, b_adv3_raw,
     # |ΔA| for discriminator labels
     b_dA1, b_dA2, b_dA3,
     b_goal_mask, b_chest_mask,
     b_r1, b_r2, b_r3,
     b_td1, b_td2, b_td3,
     b_dones) = buf.compute_gae_lex(last_values, cfg.gamma, cfg.gae_lambda)

    # ====== 纯 KL–Lex：优先级由 KL proxy（判别器/阈值）决定，权重由 D 归一化决定 ======
    base_b1, base_b2, base_b3 = cfg.beta1, cfg.beta2, cfg.beta3

    # defaults (will be overwritten by specific baselines)
    D_vec_u = torch.zeros(3, device=cfg.device)
    order = (0,1,2)
    fixed_beta_eff = (base_b1, base_b2, base_b3)
    disc_stats = None



    # --- choose ordering / update rule by baseline_algo ---
    algo = getattr(cfg, "baseline_algo", "kl_lex")
    
    if algo == "kl_lex":
        # order & weights inferred from (discriminator/td) KL proxy
        D_vec_u, order, fixed_beta_eff, disc_stats = compute_update_priority_and_weights(
            model,
            b_maps, b_tokens, b_masks,
            b_actions,
            b_dA1, b_dA2, b_dA3,
            base_b1, base_b2, base_b3,
            cfg=cfg,
            discs=discs,
            disc_optimizers=disc_optimizers,
        )
    
    elif algo == "fixed_lex":
        # fixed semantic order: goal > chest > path
        order = (0, 1, 2)
        fixed_beta_eff = (base_b1, base_b2, base_b3)
        D_vec_u = torch.tensor([3.0, 2.0, 1.0], device=cfg.device)
    
    elif algo == "soft_lex":
        # same as fixed_lex; the "soft" part is already implemented by (lambda,k,tau)
        order = (0, 1, 2)
        fixed_beta_eff = (base_b1, base_b2, base_b3)
        D_vec_u = torch.tensor([3.0, 2.0, 1.0], device=cfg.device)
    
    elif algo == "reward_lex":
        # order by reward magnitude (update-level)
        order = infer_order_by_reward_magnitude([b_r1, b_r2, b_r3])
        fixed_beta_eff = (base_b1, base_b2, base_b3)
        D_vec_u = torch.tensor([
            float(b_r1.abs().mean().item()),
            float(b_r2.abs().mean().item()),
            float(b_r3.abs().mean().item()),
        ], device=cfg.device)
    
    elif algo == "adv_lex":
        # order by advantage magnitude (raw, update-level)
        order = infer_order_by_advantage_magnitude([b_adv1_raw, b_adv2_raw, b_adv3_raw])
        fixed_beta_eff = (base_b1, base_b2, base_b3)
        D_vec_u = torch.tensor([
            float(b_adv1_raw.abs().mean().item()),
            float(b_adv2_raw.abs().mean().item()),
            float(b_adv3_raw.abs().mean().item()),
        ], device=cfg.device)
    
    elif algo in ["comoga", "gcr"]:
        # these baselines do NOT use lex ordering
        order = None
        fixed_beta_eff = (base_b1, base_b2, base_b3)
        D_vec_u = torch.zeros(3, device=cfg.device)
    
    else:
        raise ValueError(f"Unknown cfg.baseline_algo: {algo}")
    
    
    n = b_actions.shape[0]
    inds = torch.randperm(n, device=cfg.device)

    totals = {
        "pg_loss": 0.0,
        "v_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clip_fraction": 0.0,
        "K1": 0.0,
        "K2": 0.0,
        "K3": 0.0,
        # 新增：三层的有效权重（对应 K1,K2,K3）
        "beta1_eff": 0.0,
        "beta2_eff": 0.0,
        "beta3_eff": 0.0,
        # 排序记录
        "order0": 0.0,
        "order1": 1.0,
        "order2": 2.0,
    }
    n_mb = 0

    for _ in range(cfg.update_epochs):
        for s in range(0, n, cfg.minibatch_size):
            mb = inds[s:s + cfg.minibatch_size]
            if algo in ["kl_lex","fixed_lex","soft_lex","reward_lex","adv_lex"]:
                loss, m = ppo_loss_step_lex(
                    model,
                    b_maps[mb], b_tokens[mb], b_masks[mb],
                    b_actions[mb], b_lps[mb],
                    b_adv1[mb], b_ret1[mb],
                    b_adv2[mb], b_ret2[mb],
                    b_adv3[mb], b_ret3[mb],
                    b_r1[mb], b_r2[mb], b_r3[mb],
                    b_goal_mask[mb], b_chest_mask[mb],
                    clip_coef=cfg.clip_coef,
                    vf_coef=cfg.vf_coef,
                    ent_coef=cfg.ent_coef,
                    beta1=base_b1,
                    beta2=base_b2,
                    beta3=base_b3,
                    lambda1=lambda1,
                    k1=k1,
                    tau1=cfg.lex_tau1,
                    lambda2=lambda2,
                    k2=k2,
                    tau2=cfg.lex_tau2,
                    priority_order=order,
                    fixed_beta_eff=fixed_beta_eff,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

            else:
                # CoMOGA / GCR-PPO: gradient aggregation/surgery (no lex constraints)
                logits, values = model(b_maps[mb], b_tokens[mb], b_masks[mb])
                dist = Categorical(logits=logits)
                new_logprobs = dist.log_prob(b_actions[mb])
                entropy = dist.entropy().mean()

                ratio = (new_logprobs - b_lps[mb]).exp()
                clipped_ratio = torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)

                # per-objective PPO policy losses (to MINIMIZE)
                pg_loss0 = -torch.min(ratio * b_adv1[mb], clipped_ratio * b_adv1[mb]).mean()
                pg_loss1 = -torch.min(ratio * b_adv2[mb], clipped_ratio * b_adv2[mb]).mean()
                pg_loss2 = -torch.min(ratio * b_adv3[mb], clipped_ratio * b_adv3[mb]).mean()

                # critic loss (shared) + entropy bonus (shared)
                v_loss_goal  = F.mse_loss(values[:, 0], b_ret1[mb])
                v_loss_chest = F.mse_loss(values[:, 1], b_ret2[mb])
                v_loss_path  = F.mse_loss(values[:, 2], b_ret3[mb])
                v_loss = v_loss_goal + v_loss_chest + v_loss_path

                # add shared terms to each objective loss so their gradients include value/entropy regularization
                l0 = pg_loss0 + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
                l1 = pg_loss1 + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
                l2 = pg_loss2 + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

                if algo == "comoga":
                    m = comoga_step(model, optimizer, [l0, l1, l2], CoMOGAConfig())
                elif algo == "gcr":
                    m = gcrppo_step(model, optimizer, [l0, l1, l2], GCRPPOConfig(order=(0, 1, 2)))
                else:
                    raise ValueError(algo)

                # unified logging keys
                m.update({
                    "pg_loss": float((pg_loss0 + pg_loss1 + pg_loss2).item()),
                    "v_loss": float(v_loss.item()),
                    "entropy": float(entropy.item()),
                    "approx_kl": 0.0,
                    "clip_fraction": 0.0,
                    "K1": float((-pg_loss0).item()),
                    "K2": float((-pg_loss1).item()),
                    "K3": float((-pg_loss2).item()),
                })


            n_mb += 1
            for k in totals:
                if k in m:
                    totals[k] += m[k]

    metrics = {k: totals[k] / max(1, n_mb) for k in totals}

    # 用 update 级口径（保证与 order 完全一致）
    metrics["pri_grad0"] = float(D_vec_u[0].item())  # goal
    metrics["pri_grad1"] = float(D_vec_u[1].item())  # chest
    metrics["pri_grad2"] = float(D_vec_u[2].item())  # path

    order_tuple = order if order is not None else (-1, -1, -1)
    metrics["order0"] = float(order_tuple[0])
    metrics["order1"] = float(order_tuple[1])
    metrics["order2"] = float(order_tuple[2])

    metrics["beta1_eff"] = float(fixed_beta_eff[0])
    metrics["beta2_eff"] = float(fixed_beta_eff[1])
    metrics["beta3_eff"] = float(fixed_beta_eff[2])

    # ====== Lex λ / k 更新 ======
    if cfg.use_lex:
        avg_K1 = metrics["K1"]
        avg_K2 = metrics["K2"]
        if avg_K1 > k1:
            k1 = avg_K1
        if avg_K2 > k2:
            k2 = avg_K2
        gap1 = k1 - cfg.lex_tau1 - avg_K1
        gap2 = k2 - cfg.lex_tau2 - avg_K2
        lambda1 = max(0.0, lambda1 + cfg.lambda_lr  * gap1)
        lambda2 = max(0.0, lambda2 + cfg.lambda2_lr * gap2)

    return metrics, lambda1, k1, lambda2, k2


def train_distributed(env_fns, cfg: PPOConfig, eval_env_fn=None):
    """
    分布式 PPO 训练（支持多任务轮换）。
    - 若 cfg.task_list 为空或 None，则行为与原来完全一致（单任务，使用 cfg.task_id）。
    - 若 cfg.task_list 非空，则每隔 cfg.task_switch_every 个 update 轮换一次任务，
      并通过 SubprocVecEnv.set_task(...) 对每个子环境设置 task_id（随后自动 reset 并返回首观测）。
    """
    set_global_seed(cfg.seed)

    # 创建并行环境
    envs = SubprocVecEnv(env_fns)
    device = torch.device(cfg.device)

    # 模型/优化器/缓存
    model = EndToEndActorCritic().to(device)

    # === 判别器（每个目标一个）: 仅用于结构KL代理与排序，不参与策略反传 ===
    discs = None
    disc_optimizers = None
    if getattr(cfg, "use_discriminator_kl", True):
        from model import TrajSegmentDiscriminator
        feat_dim = int(getattr(model, "hidden_dim", 256))
        num_actions = int(getattr(model, "num_actions", 4))
        discs = [TrajSegmentDiscriminator(feat_dim=feat_dim, num_actions=num_actions).to(device) for _ in range(3)]
        disc_optimizers = [torch.optim.Adam(d.parameters(), lr=float(getattr(cfg, "disc_lr", 3e-4))) for d in discs]

    buf = RolloutBuffer(cfg.num_steps, cfg.num_envs, device=device)
    if cfg.model_path:
        model.load_state_dict(torch.load(cfg.model_path, map_location=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    buf = RolloutBuffer(cfg.num_steps, cfg.num_envs, device=device)
    writer = SummaryWriter(log_dir=cfg.logdir)
    ep_win = deque(maxlen=200)
    # -------- Lexicographic PPO: 初始化两层 λ / k --------
    lambda1 = 0.0
    k1 = -1e9
    lambda2 = 0.0
    k2 = -1e9

    # 训练步数换算
    num_updates = cfg.total_timesteps // (cfg.num_envs * cfg.num_steps)
    start = time.time()
    global_step = 0

    # -------- 多任务：初始化一轮任务（若启用）--------
    multi_task = (cfg.task_list is not None) and (len(cfg.task_list) > 0) and (cfg.task_switch_every > 0)
    if multi_task:
        # 第一次分配任务（update==1 前）
        offset = 0
        task_ids = [cfg.task_list[(offset + i) % len(cfg.task_list)] for i in range(cfg.num_envs)]
        # 需要你在 vec_env.py 按我之前给的补丁加入 set_task；否则这里不会被调用
        if hasattr(envs, "set_task"):
            envs.set_task(task_ids)
        writer.add_scalar("task/current_first_env", task_ids[0], global_step)

    for update in range(1, num_updates + 1):
        buf.reset()

        # -------- 每个 update 的线性退火（与你原逻辑一致）--------
        progress = update / max(1, num_updates)  # 0→1
        # 熵系数从 ent_init -> ent_final
        cfg.ent_coef = cfg.ent_init + (cfg.ent_final - cfg.ent_init) * progress
        writer.add_scalar("loss/ent_coef", cfg.ent_coef, global_step)

        # 学习率从 lr -> lr_final
        if cfg.anneal_lr:
            cur_lr = cfg.lr + (cfg.lr_final - cfg.lr) * progress
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            writer.add_scalar("opt/lr", cur_lr, global_step)

        # -------- 多任务：按周期轮换任务并立即 reset --------
        if multi_task and ((update == 1) or (update % cfg.task_switch_every == 0)):
            # 轮询偏移（使每次 update 的起始任务前移）
            # 注意：这里用 (update-1)//... 使得 update=1 时 offset=0，与上面的初始化一致
            offset = ((update - 1) // cfg.task_switch_every) % len(cfg.task_list)
            task_ids = [cfg.task_list[(offset + i) % len(cfg.task_list)] for i in range(cfg.num_envs)]
            if hasattr(envs, "set_task"):
                envs.set_task(task_ids)  # 内部会 reset 并返回首观测
            writer.add_scalar("task/current_first_env", task_ids[0], global_step)

        # -------- 采样 & 更新（与你原逻辑保持一致）--------
        last_values, epinfo = collect_rollout(envs, model, buf, cfg, writer, global_step)
        metrics, lambda1, k1, lambda2, k2 = ppo_update(
            model, optimizer, buf, last_values, cfg,
            lambda1, k1, lambda2, k2,
            discs=discs, disc_optimizers=disc_optimizers,
        )

        # 监控与日志
        global_step += cfg.num_envs * cfg.num_steps
        for e in epinfo:
            ep_win.append(e["r"])
        fps = int(global_step / (time.time() - start))
        writer.add_scalar("charts/fps", fps, global_step)
        writer.add_scalar("loss/policy", metrics["pg_loss"], global_step)
        writer.add_scalar("loss/value", metrics["v_loss"], global_step)
        writer.add_scalar("loss/entropy", metrics["entropy"], global_step)
        writer.add_scalar("diag/approx_kl", metrics["approx_kl"], global_step)
        writer.add_scalar("diag/clip_fraction", metrics["clip_fraction"], global_step)
        if cfg.use_lex:
            writer.add_scalar("lex/K1", metrics["K1"], global_step)
            writer.add_scalar("lex/K2", metrics["K2"], global_step)
            writer.add_scalar("lex/K3", metrics["K3"], global_step)
            writer.add_scalar("lex/lambda1", lambda1, global_step)
            writer.add_scalar("lex/lambda2", lambda2, global_step)
            # === Lex thresholds & tolerances ===
            writer.add_scalar("lex/k1", k1, global_step)
            writer.add_scalar("lex/k2", k2, global_step)
            writer.add_scalar("lex/tau1", cfg.lex_tau1, global_step)
            writer.add_scalar("lex/tau2", cfg.lex_tau2, global_step)

            # KL-Lex 的优先级数值依据：每个目标的 P_i^{KL} ≈ ||∇K_i||^2
            writer.add_scalar("lex/pri_grad_goal", metrics["pri_grad0"], global_step)
            writer.add_scalar("lex/pri_grad_chest", metrics["pri_grad1"], global_step)
            writer.add_scalar("lex/pri_grad_path", metrics["pri_grad2"], global_step)

            # 实际采用的排序（0=goal,1=chest,2=path）
            writer.add_scalar("lex/order0", metrics["order0"], global_step)
            writer.add_scalar("lex/order1", metrics["order1"], global_step)
            writer.add_scalar("lex/order2", metrics["order2"], global_step)
        if "beta1_eff" in metrics:
            writer.add_scalar("lex/beta1_eff", metrics["beta1_eff"], global_step)
            writer.add_scalar("lex/beta2_eff", metrics["beta2_eff"], global_step)
            writer.add_scalar("lex/beta3_eff", metrics["beta3_eff"], global_step)
        if len(ep_win):
            writer.add_scalar("rollout/episodic_return_mean_200", sum(ep_win) / len(ep_win), global_step)

        # 定期评估（兼容你工程里有/没有 eval_every_updates 的两种情况）
        eval_every = getattr(cfg, "eval_every_updates", 0)
        if eval_env_fn and eval_every > 0 and update % eval_every == 0:
            model.eval()
            mean, std = evaluate_greedy(eval_env_fn, model, cfg.eval_episodes, device)
            writer.add_scalar("eval/return_mean", mean, global_step)
            writer.add_scalar("eval/return_std", std, global_step)

        if update % 10 == 0:
            r200 = (sum(ep_win) / len(ep_win)) if ep_win else float("nan")
            base_msg = (
                f"[DIST] upd={update}/{num_updates} step={global_step} fps={fps} "
                f"R200={r200:.1f} pg={metrics['pg_loss']:.3f} v={metrics['v_loss']:.3f} "
                f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.4f} clip={metrics['clip_fraction']:.2f}"
            )

            # 1）先取出三个 KL-priority（固定语义：0=goal,1=chest,2=path）
            P_list = [
                metrics.get("pri_grad0", 0.0),  # goal
                metrics.get("pri_grad1", 0.0),  # chest
                metrics.get("pri_grad2", 0.0),  # path
            ]
            idx2name = {0: "goal", 1: "chest", 2: "path"}

            # 2）直接用训练里用的排序：metrics["order0/1/2"]
            o0 = int(metrics["order0"])
            o1 = int(metrics["order1"])
            o2 = int(metrics["order2"])

            pri_msg = (
                " | priority (KL): "
                f"{idx2name[o0]}({P_list[o0]:.3e}) > "
                f"{idx2name[o1]}({P_list[o1]:.3e}) > "
                f"{idx2name[o2]}({P_list[o2]:.3e})"
            )

            # ===== 把权重按“语义目标”还原并打印 =====
            beta_eff_by_idx = [0.0, 0.0, 0.0]  # 0=goal,1=chest,2=path
            if "beta1_eff" in metrics:
                idx_k1 = int(metrics["order0"])  # K1 -> 哪个目标
                idx_k2 = int(metrics["order1"])  # K2 -> 哪个目标
                idx_k3 = int(metrics["order2"])  # K3 -> 哪个目标
                beta_eff_by_idx[idx_k1] = metrics["beta1_eff"]
                beta_eff_by_idx[idx_k2] = metrics["beta2_eff"]
                beta_eff_by_idx[idx_k3] = metrics["beta3_eff"]

            w_msg = (
                " | weight: "
                f"goal={beta_eff_by_idx[0]:.3f}, "
                f"chest={beta_eff_by_idx[1]:.3f}, "
                f"path={beta_eff_by_idx[2]:.3f}"
            )

            k_msg = (
                f" | lex: "
                f"k1={k1:.6f}, k2={k2:.6f}, "
                f"tau1={cfg.lex_tau1:.6f}, tau2={cfg.lex_tau2:.6f}"
            )
            print(base_msg + pri_msg + w_msg + k_msg)


        maybe_save(model, update, cfg)

    writer.close()
    envs.close()
    return model