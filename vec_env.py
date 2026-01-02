import multiprocessing as mp
import numpy as np

def _worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = env_fn()
    env.reset()
    ep_ret, ep_len = 0.0, 0
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                obs = env.reset()
                ep_ret, ep_len = 0.0, 0
                remote.send(_pack_obs(obs))
            elif cmd == "step":
                action = data
                next_obs, reward, done, info = env.step(action)
                ep_ret += float(reward); ep_len += 1
                if done:
                    # 在 info 中打包本回合统计
                    info = dict(info) if info is not None else {}
                    info["episode"] = {"r": ep_ret, "l": ep_len}
                    next_obs = env.reset()
                    ep_ret, ep_len = 0.0, 0
                remote.send((_pack_obs(next_obs), float(reward), bool(done), info))
            elif cmd == "get_obs":
                remote.send(_pack_obs(env.get_obs()))
            elif cmd == "get_obs_local":
                # 要求环境里定义了 env.get_obs_local()
                remote.send(_pack_obs(env.get_obs_local()))
            elif cmd == "close":
                remote.close()
                break
            elif cmd == "get_obs_auto":
                # 要求环境里已有 env.get_obs_auto()（你的 env.py 已经有了）
                remote.send(_pack_obs(env.get_obs_auto()))
            elif cmd == "set_task":
                # data: 新的 task_id（1,2,3...）
                env.task_id = int(data)
                # 切任务后通常需要 reset 一次，返回新的首观测
                obs = env.reset()
                remote.send(_pack_obs(obs))
            else:
                raise NotImplementedError(cmd)
    except KeyboardInterrupt:
        pass


def _pack_obs(obs_tuple):
    m, t, mask = obs_tuple
    m_np = m.detach().cpu().numpy()
    t_np = t.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy()
    return (m_np, t_np, mask_np)

class SubprocVecEnv:
    # Minimal vectorized env wrapper (synchronous) using subprocesses.
    # API: reset(), get_obs(), step(actions) -> stacked arrays
    def __init__(self, env_fns):
        self.n_envs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(self.n_envs)])
        self.ps = []
        ctx = mp.get_context("spawn")
        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=_worker, args=(work_remote, remote, env_fn), daemon=True)
            p.start()
            work_remote.close()
            self.ps.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        results = [r.recv() for r in self.remotes]
        return self._stack(results)

    def set_subgoals(self, subgoals):
        """
        subgoals: shape [n_envs] 的整型数组，每个 env 对应一个 token 索引
        """
        assert len(subgoals) == self.n_envs
        for r, sg in zip(self.remotes, subgoals):
            r.send(("set_subgoal", int(sg)))
        # 等所有子进程确认
        for r in self.remotes:
            r.recv()

    def get_obs(self):
        for r in self.remotes:
            r.send(("get_obs", None))
        results = [r.recv() for r in self.remotes]
        return self._stack(results)

    def get_obs_local(self):
        for r in self.remotes:
            r.send(("get_obs_local", None))
        results = [r.recv() for r in self.remotes]
        return self._stack(results)

    def get_obs_auto(self):
        for r in self.remotes:
            r.send(("get_obs_auto", None))
        results = [r.recv() for r in self.remotes]
        return self._stack(results)

    def set_task(self, task_ids):
        """
        设置每个子环境的 task_id，并返回切换后 reset 的首观测。
        - 如果传入的是 int，则把同一个 task_id 广播到所有 env；
        - 如果传入的是 list/tuple，则长度必须等于 n_envs，并一一对应设置。
        """
        # 统一成每个 env 一个 id
        if isinstance(task_ids, (list, tuple)):
            assert len(task_ids) == self.n_envs, f"len(task_ids)={len(task_ids)} != n_envs={self.n_envs}"
            ids = [int(t) for t in task_ids]
        else:
            # 单个 int：广播到所有 env
            tid = int(task_ids)
            ids = [tid] * self.n_envs

        # 逐个子进程发送 ("set_task", int_id)
        for r, tid in zip(self.remotes, ids):
            r.send(("set_task", tid))

        # 每个子进程返回 reset 后的首观测
        results = [r.recv() for r in self.remotes]
        return self._stack(results)

    def step(self, actions):
        assert len(actions) == self.n_envs
        for r, a in zip(self.remotes, actions):
            r.send(("step", int(a)))
        results = [r.recv() for r in self.remotes]
        next_obs, rewards, dones, infos = zip(*results)
        return self._stack(next_obs), np.asarray(rewards, dtype=np.float32), np.asarray(dones, dtype=np.bool_), list(infos)

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.ps:
            p.join(timeout=1)

    @staticmethod
    def _stack(list_of_obs):
        ms, ts, masks = zip(*list_of_obs)
        ms = np.stack(ms, axis=0)            # [N,4,5,5]
        ts = np.stack(ts, axis=0)            # [N,T,3]
        masks = np.stack(masks, axis=0)      # [N,T]
        return ms, ts, masks