import argparse
import torch
from env import DummyGorgeEnv
from pathlib import Path
from ppo_dist import PPOConfig, train_distributed, evaluate_greedy
from functools import partial
from model import EndToEndActorCritic


def make_env(usr_conf, env_id, task_id):
    return partial(DummyGorgeEnv, usr_conf=usr_conf, env_id=env_id, task_id=task_id)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-random", type=int, default=1,
                   help="是否启用随机初始化（0:固定起点终点宝箱, 1:随机初始化）")
    p.add_argument("--num-envs", type=int, default=8, help="并行环境数量")
    p.add_argument("--num-steps", type=int, default=512, help="每个环境每回合采样步数")
    p.add_argument("--total-timesteps", type=int, default=100_000_000, help="训练总步数")
    p.add_argument("--lr", type=float, default=3e-4, help="学习率初始值")
    p.add_argument("--anneal-lr", type=int, default=1, help="是否启用学习率退火")
    p.add_argument("--lr-final", type=float, default=1e-5, help="学习率最终值")
    p.add_argument("--ent-init", type=float, default=0.01, help="熵系数初始值")
    p.add_argument("--ent-final", type=float, default=0.001, help="熵系数最终值")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints/fixed", help="模型保存目录")
    p.add_argument("--model-path", type=str, default="", help="加载预训练模型路径")
    p.add_argument("--device", type=str, default="cuda", help="训练设备")
    p.add_argument("--task-id", type=int, default=1, help="任务编号：1=全局观测，2=局部观测，3=动态障碍")
    p.add_argument("--tasks", type=str, default="", help="多任务列表，逗号分隔，例如: 1,2,3。留空则使用 --task-id 单任务")
    p.add_argument("--task-switch-every", type=int, default=1, help="每多少个 update 轮换一次任务（仅当 --tasks 非空时生效）")

    # ✅ 日志与保存参数
    p.add_argument("--logdir", type=str, default="runs/ppo_dist", help="TensorBoard 日志保存目录")
    p.add_argument("--save-every-updates", type=int, default=50,
                   help="每多少个 update 保存一次 checkpoint")

    # ✅ 可复现性（不影响环境随机，只影响权重初始化和采样）
    p.add_argument("--seed", type=int, default=-1,
                   help="seed<0 随机权重；seed>=0 固定权重和采样随机性")

    # ✅ 评估控制参数
    p.add_argument("--eval-only", action="store_true", help="仅评估模式，不训练")
    p.add_argument("--eval-episodes", type=int, default=3, help="评估回合数")
    p.add_argument("--render", action="store_true", help="评估时是否渲染/打印环境地图")

    # ✅ Baseline algorithm switch
    p.add_argument("--baseline-algo", type=str, default="kl_lex",
                   choices=["kl_lex","fixed_lex","soft_lex","reward_lex","adv_lex","comoga","gcr"],
                   help="选择对比算法：kl_lex=你的方法; fixed_lex/soft_lex; reward_lex/adv_lex; comoga/gcr")

    return p.parse_args()

def main():
    args = parse_args()

    # ✅ 根据 env_random 选择配置
    if args.env_random == 1:
        usr_conf = {
            "diy": {
                "start_end_random": 1,       # 起点终点随机
                "treasure_random": 1,        # 宝箱随机数量
                "treasure_num_min": 10,
                "treasure_num_max": 10,
            }
        }
        print("[Env] 使用随机初始化（起点、终点、宝箱）")
    else:
        usr_conf = {
            "diy": {
                "start_end_random": 0,
                "treasure_random": 0,
                "start": [54, 28],
                "end": [8, 10],
                "treasure_id": list(range(10)),
            }
        }
        print("[Env] 使用固定初始化（固定起点、终点、宝箱）")

    tasks = [int(x) for x in args.tasks.split(",") if x.strip().isdigit()]
    initial_task = (tasks[0] if len(tasks) > 0 else args.task_id)

    env_fns = [make_env(usr_conf, i, initial_task) for i in range(args.num_envs)]

    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        total_timesteps=args.total_timesteps,
        lr=args.lr,
        anneal_lr=bool(args.anneal_lr),
        lr_final=args.lr_final,
        ent_init=args.ent_init,
        ent_final=args.ent_final,
        device=args.device,
        model_path=args.model_path,
        logdir=args.logdir,
        save_every_updates=args.save_every_updates,
        checkpoint_dir=args.checkpoint_dir,
        eval_only=args.eval_only,
        eval_episodes=args.eval_episodes,
        render=args.render,
        seed=args.seed,
        env_random=args.env_random,
        task_id=args.task_id,
        task_list=tasks,  # [] 表示单任务
        task_switch_every=args.task_switch_every,
        baseline_algo=args.baseline_algo,
    )

    if cfg.eval_only:
        eval_env_fn = make_env(usr_conf, 0,cfg.task_id)
        model = EndToEndActorCritic().to(cfg.device)
        if cfg.model_path:
            model.load_state_dict(torch.load(cfg.model_path, map_location=cfg.device))
        mean, std = evaluate_greedy(eval_env_fn, model, cfg.eval_episodes, cfg.device, render=cfg.render)
        print(f"[EvalOnly] return_mean={mean:.2f} ± {std:.2f}")
        return

    print("=" * 60)
    print(f"[RUN CONFIG] baseline_algo = {cfg.baseline_algo}")
    print("=" * 60)

    print(
        f"[Launch] PPO | env_random={args.env_random}, seed={cfg.seed}, "
        f"save_every={cfg.save_every_updates}, ckpt_dir={cfg.checkpoint_dir}"
    )

    model = train_distributed(env_fns, cfg)

    save_dir = Path(cfg.checkpoint_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    final_path = save_dir / "ppo_dist_final.pth"
    torch.save(model.state_dict(), final_path)
    print("Saved final:", final_path)

if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()