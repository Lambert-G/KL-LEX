import argparse
import math
from pathlib import Path
import torch
import multiprocessing as mp
import random
from functools import partial
from env import DummyGorgeEnv
from ppo import train_ppo, evaluate_ppo
from visualize import plot_rewards
from ppo_dist import PPOConfig, train_distributed
import copy


def build_usr_conf(
    max_steps: int = 2000,
    random_start_end: bool = True,
    treasure_random: int = 0,
    treasure_num_range=(5, 6),
    fixed_start=(54, 28),
    fixed_end=(8, 10),
):
    """
    统一环境配置入口：
    - max_steps -> 通过 diy['max_step'] 传给 env.reset 覆盖回合步长
    - random_start_end=True -> 起点/终点每回合随机（需 env.py 支持，见补丁B）
    - treasure_random=1 -> 每回合按范围随机宝箱数量；=0 时用 treasure_id
    """
    diy = {
        "max_step": int(max_steps),
        # 起终点控制（由 env.reset 消费）
        "start": list(fixed_start),
        "end": list(fixed_end),
        "start_end_random": 1 if random_start_end else 0,
        # 宝箱控制
        "treasure_random": int(treasure_random),
        "treasure_num_min": int(treasure_num_range[0]),
        "treasure_num_max": int(treasure_num_range[1]),
        "treasure_id": [0,1,2,3,4,5,6,7,8,9],  # treasure_random=0 时生效
    }
    return {"diy": diy}

def make_env(usr_conf, env_id):
    return partial(DummyGorgeEnv, usr_conf=copy.deepcopy(usr_conf), env_id=env_id)

def parse_args():
    p = argparse.ArgumentParser(description="Single / Distributed PPO launcher (统一步长/学习率/日志)")
    # 并行度：1=单机；>1=分布式（同机或多进程并行）
    p.add_argument("--num-envs", type=int, default=1, help="1=单机；>1=并行环境数（分布式采样）")

    # 训练地平线（两种模式统一）
    p.add_argument("--max-steps", type=int, default=1000,
                   help="每个 episode 的最大步数（单机/分布式一致）")
    p.add_argument("--total-timesteps", type=int, default=100000000,
                   help="总交互步数（决定停止时间，单机/分布式一致）")

    # 分布式 rollout 步长（可选）。不填则默认跟随 max-steps。
    p.add_argument("--num-steps", type=int, default=512,
                   help="(可选) 分布式每个 update 的 rollout 步数；默认等于 --max-steps")
    p.add_argument("--env-random", type=int, default=0, choices=[0, 1],
                   help="1=环境每回合随机(起点/终点/宝箱)，0=固定配置")


    # 周期保存频率与目录（传给分布式PPO）
    p.add_argument("--save-every-updates", type=int, default=50,
                   help="每多少个update保存一次checkpoint")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                   help="模型保存目录")

    # 优化与日志（两种模式统一）
    p.add_argument("--lr", type=float, default=1e-4, help="学习率（Adam，单机/分布式通用）")
    p.add_argument("--logdir", type=str, default=None,
                   help="TensorBoard 日志目录（单机/分布式通用；不填则自动生成）")

    # 通用
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model-path", type=str, default=None, help="可选：加载已有权重")
    p.add_argument("--eval-only", action="store_true", help="仅评估")
    p.add_argument("--eval-episodes", type=int, default=1, help="评估回合数")
    p.add_argument("--render", action="store_true", help="评估时逐步打印/渲染")
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)

    # 环境配置：把 max_steps 透传
    usr_conf = build_usr_conf(
        max_steps=args.max_steps,
        random_start_end=bool(args.env_random),  # 0 => False（固定起终点）；1 => True（随机）
        treasure_random=int(args.env_random),  # 0 => 固定 treasure_id；1 => 每回合随机数量
    )

    # 自动生成日志目录（单机/分布式统一）
    if args.num_envs <= 1:
        logdir = args.logdir or f"runs/ppo_single_S{args.max_steps}_T{args.total_timesteps}"
    else:
        eff_num_steps = args.num_steps
        logdir = args.logdir or f"runs/ppo_dist_N{args.num_envs}_S{eff_num_steps}_T{args.total_timesteps}"

    # ========= 仅评估 =========
    if args.eval_only:
        env = DummyGorgeEnv(usr_conf=usr_conf)
        evaluate_ppo(env,
                     num_episodes=args.eval_episodes,
                     device=device,
                     render=args.render,
                     model_path=args.model_path)
        # 可选：渲染轨迹
        try:
            env.render_trajectory()
        except Exception:
            pass
        return

    # ========= 训练 =========
    if args.num_envs <= 1:
        # ---------- 单机 ----------
        print(f"[Single] device={device}, max_steps/ep={args.max_steps}, total_timesteps={args.total_timesteps}, lr={args.lr}")
        env = DummyGorgeEnv(usr_conf=usr_conf)

        # 兼容旧版 train_ppo：优先尝试新签名（total_timesteps / max_steps / lr / logdir）
        episodes_guess = math.ceil(args.total_timesteps / max(1, args.max_steps))
        rewards = None
        rewards = train_ppo(
                env,
                total_timesteps=args.total_timesteps,
                max_steps=args.max_steps,
                lr=args.lr,
                device=device,
                model_path=args.model_path,
                logdir=logdir,
            )

        print("Training completed.")
        try:
            plot_rewards(rewards, title="PPO Training Reward")
        except Exception:
            pass

        print("Evaluating ...")
        evaluate_ppo(env,
                     num_episodes=args.eval_episodes,
                     device=device,
                     render=args.render,
                     model_path=args.model_path)

        try:
            env.render_trajectory()
        except Exception:
            pass

        print(f"[TensorBoard] tensorboard --logdir {logdir}")

    else:
        # ---------- 分布式 ----------
        eff_num_steps = args.num_steps  # 默认跟随 max-steps
        print(f"[Distributed] num_envs={args.num_envs}, num_steps={eff_num_steps}, "
              f"total_timesteps={args.total_timesteps}, lr={args.lr}, device={device}")

        # 分布式分支里创建 env_fns：
        env_fns = [make_env(usr_conf, i) for i in range(args.num_envs)]

        # 评估环境也可以带个特殊 id，方便区分
        eval_env_fn = make_env(usr_conf, "EVAL")

        # 统一把 lr/logdir 等作为“通用”超参传入分布式配置
        cfg_kwargs = dict(
            num_envs=args.num_envs,
            num_steps=eff_num_steps,
            total_timesteps=args.total_timesteps,
            lr=args.lr,
            device=args.device,
            model_path=args.model_path,
            logdir=logdir,
            eval_every_updates=50,
            eval_episodes=max(1, args.eval_episodes),
            save_every_updates=args.save_every_updates,  # ← 新增
            checkpoint_dir=args.checkpoint_dir,  # ← 新增
        )
        cfg = PPOConfig(**cfg_kwargs)

        model = train_distributed(env_fns, cfg, eval_env_fn=eval_env_fn)

        save_dir = Path("checkpoints")
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / "ppo_dist_final.pth"
        torch.save(model.state_dict(), out_path)
        print(f"[Save] Distributed final model → {out_path}")
        print(f"[TensorBoard] tensorboard --logdir {logdir}")


if __name__ == '__main__':
    # Windows / 部分平台下多进程必须 spawn
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()