
"""
run_tlq.py
----------

最小 TLQ-DQN 训练脚本骨架（Thresholded Lexicographic Q-learning）。

你需要做的两件事：
1) 提供 env：必须支持 reset() -> obs, step(a) -> next_obs, (r1,r2,r3), done, info
   或者你当前 env 返回的结构，你在下面改一下 unpack 逻辑。
2) 实现 obs_to_vec(obs)：把你的 observation 转成 1D float32 向量。

用法示例：
    python run_tlq.py --steps 200000

"""
import argparse
import numpy as np
import torch

from priority_baselines import TLQConfig, TLQAgent

# ---- 这里替换成你的环境构造 ----
from env import DummyGorgeEnv as Env


def obs_to_vec(obs) -> np.ndarray:
    """
    TODO: 按你的 env observation 结构实现。
    - 如果 obs 是 dict：把所有数组 flatten 后 concat
    - 如果 obs 是 (map, tokens, mask)：分别 flatten concat
    """
    if isinstance(obs, dict):
        parts = []
        for k in sorted(obs.keys()):
            v = obs[k]
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            parts.append(v)
        return np.concatenate(parts, axis=0).astype(np.float32)
    if isinstance(obs, (tuple, list)):
        parts = [np.asarray(x, dtype=np.float32).reshape(-1) for x in obs]
        return np.concatenate(parts, axis=0).astype(np.float32)
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--thr1", type=float, default=0.0)
    ap.add_argument("--thr2", type=float, default=0.0)
    ap.add_argument("--order", type=str, default="1,0,2")  # example: chest>goal>path
    args = ap.parse_args()

    env = Env()
    obs = env.reset()
    obs_vec = obs_to_vec(obs)
    obs_dim = obs_vec.shape[0]

    # 获取动作维度：你可能需要改成 env.action_space.n
    num_actions = getattr(env, "n_actions", None)
    if num_actions is None and hasattr(env, "action_space"):
        num_actions = int(env.action_space.n)
    if num_actions is None:
        raise RuntimeError("Cannot infer num_actions. Please set env.n_actions or env.action_space.n")

    cfg = TLQConfig(
        order=tuple(int(x) for x in args.order.split(",")),
        thr1=args.thr1,
        thr2=args.thr2,
    )
    agent = TLQAgent(obs_dim, num_actions, cfg)

    ep_ret = np.zeros(3, dtype=np.float32)
    ep_len = 0

    for t in range(args.steps):
        a = agent.act(obs_vec)
        step_out = env.step(a)

        if len(step_out) == 4:
            next_obs, reward, done, info = step_out
            truncated = False
        elif len(step_out) == 5:
            next_obs, reward, done, truncated, info = step_out
        else:
            raise RuntimeError(f"Unexpected env.step output: {len(step_out)} items")

        done = bool(done) or bool(truncated)

        # ---- 兼容你的 DummyGorgeEnv：reward 是标量，三路分量在 info 里 ----
        if np.isscalar(reward) and isinstance(info, dict) and ("r1_goal" in info) and ("r2_chest" in info) and (
                "r3_path" in info):
            r = np.asarray([info["r1_goal"], info["r2_chest"], info["r3_path"]], dtype=np.float32)
        else:
            # 兼容其它 env：reward 直接是 (r1,r2,r3)
            r = np.asarray(reward, dtype=np.float32).reshape(3)

        next_vec = obs_to_vec(next_obs)
        agent.add(obs_vec, a, r, next_vec, done)

        logs = agent.train_step()

        ep_ret += r
        ep_len += 1
        obs_vec = next_vec

        if done:
            print(f"[TLQ] step={t} ep_len={ep_len} ep_r={ep_ret.tolist()} loss={logs.get('tlq_loss',0.0):.4f}")
            obs = env.reset()
            obs_vec = obs_to_vec(obs)
            ep_ret[:] = 0
            ep_len = 0


if __name__ == "__main__":
    main()
