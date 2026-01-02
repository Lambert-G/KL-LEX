# ppo_core.py
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

@torch.no_grad()
def _diagnostics(new_logprobs, old_logprobs, clip_coef):
    logratio = new_logprobs - old_logprobs
    ratio = logratio.exp()
    approx_kl = 0.5 * (logratio ** 2).mean()
    clip_fraction = ((ratio > 1 + clip_coef) | (ratio < 1 - clip_coef)).float().mean()
    return approx_kl.item(), clip_fraction.item()


def ppo_loss_step_lex(
    model,
    maps, tokens, masks,
    actions, old_logprobs,
    adv1, ret1,
    adv2, ret2,
    adv3, ret3,
    r1_batch, r2_batch, r3_batch,   # 🔴 当前 minibatch 的 reward 通道
    goal_mask, chest_mask,
    clip_coef, vf_coef, ent_coef,
    beta1, beta2, beta3,
    lambda1, k1, tau1,
    lambda2, k2, tau2,
    priority_order=None,
    fixed_beta_eff=None,   # (w1,w2,w3) for (K1,K2,K3)
):
    """
    KL-Lex PPO（三层）：
    - 先对每个目标通道分别算 PPO surrogate K_raw[0/1/2]
    - 本函数仅负责：在“给定 priority_order 的前提下”计算三层 Lex surrogate 并反传更新
    - priority_order 的推断（结构KL/奖励/优势/梯度等）在 ppo_dist.py 的 update 级逻辑中完成，
      并必须通过 priority_order 传入本函数。
    """

    # ---------- 1. 前向：logits + 3-head values ----------
    logits, values = model(maps, tokens, masks)   # logits:[B,A], values:[B,3]
    v_goal  = values[:, 0]
    v_chest = values[:, 1]
    v_path  = values[:, 2]

    dist = Categorical(logits=logits)
    new_logprobs = dist.log_prob(actions)
    entropy = dist.entropy().mean()

    # ---------- 2. 对每个目标单独算 PPO surrogate：K_raw[0/1/2] ----------
    ratio = (new_logprobs - old_logprobs).exp()
    clipped_ratio = torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)

    # 通道0：目标1（比如 goal）
    pg1_0 = ratio * adv1
    pg2_0 = clipped_ratio * adv1
    pg_loss0 = -torch.min(pg1_0, pg2_0).mean()
    K_raw0 = -pg_loss0

    # 通道1：目标2（比如 chest）
    pg1_1 = ratio * adv2
    pg2_1 = clipped_ratio * adv2
    pg_loss1 = -torch.min(pg1_1, pg2_1).mean()
    K_raw1 = -pg_loss1

    # 通道2：目标3（比如 path）
    pg1_2 = ratio * adv3
    pg2_2 = clipped_ratio * adv3
    pg_loss2 = -torch.min(pg1_2, pg2_2).mean()
    K_raw2 = -pg_loss2

    K_raw_list = [K_raw0, K_raw1, K_raw2]

    # ---------- 3. 只使用“判别器结构KL”给出的优先级（禁止 SKL/coverage/grad-norm 排序） ----------
    if priority_order is None:
        raise ValueError(
            "priority_order is None. 请在 ppo_dist.py 先计算 update 级优先级顺序（例如基于 raw-adv 差分的 KL 代理），并传入 priority_order。"
        )
    order = priority_order

    idx1, idx2, idx3 = order
    K1 = K_raw_list[idx1]
    K2 = K_raw_list[idx2]
    K3 = K_raw_list[idx3]

    # ---------- 4. 权重只使用 update 级别的 fixed_beta_eff（由判别器结构KL归一化得到） ----------
    if fixed_beta_eff is None:
        # 不允许在 minibatch 内再算任何 SKL/coverage 权重
        w1, w2, w3 = float(beta1), float(beta2), float(beta3)
    else:
        w1, w2, w3 = (float(fixed_beta_eff[0]),
                      float(fixed_beta_eff[1]),
                      float(fixed_beta_eff[2]))


    # ---------- 5. Lex 约束 ----------
    # 层 1：K2 不得破坏 K1
    K2_eff = K2 + lambda1 * (K1 - k1 + tau1)
    # 层 2：K3 不得破坏 K2
    K3_eff = K3 + lambda2 * (K2 - k2 + tau2)

    # 最终 PPO surrogate
    # 最终 PPO surrogate（权重由结构 KL 比值控制）
    L = w1 * K1 + w2 * K2_eff + w3 * K3_eff
    pg_loss = -L

    # ---------- 6. 值函数损失（按固定语义 goal/chest/path） ----------
    v_loss_goal  = F.mse_loss(v_goal,  ret1)
    v_loss_chest = F.mse_loss(v_chest, ret2)
    v_loss_path  = F.mse_loss(v_path,  ret3)
    v_loss = v_loss_goal + v_loss_chest + v_loss_path

    loss = pg_loss + vf_coef * v_loss - ent_coef * entropy

    # ---------- 7. 诊断信息 ----------
    with torch.no_grad():
        approx_kl, clip_fraction = _diagnostics(new_logprobs, old_logprobs, clip_coef)

    metrics = {
        "pg_loss": pg_loss.item(),
        "v_loss": v_loss.item(),
        "entropy": entropy.item(),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "K1": K1.item(),
        "K2": K2.item(),
        "K3": K3.item(),
        # KL priority 度量（这里是结构 KL 的代理）
        # 实际使用的层级顺序（0=goal, 1=chest, 2=path）
        "order0": float(idx1),
        "order1": float(idx2),
        "order2": float(idx3),
        # 新增：三层的有效权重
        "beta1_eff": w1,
        "beta2_eff": w2,
        "beta3_eff": w3,
    }
    return loss, metrics





