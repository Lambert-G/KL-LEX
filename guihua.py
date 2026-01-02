import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HighLevelPlanner(nn.Module):
    def __init__(self, d_model=128, n_heads=8, n_layers=3):
        super().__init__()
        self.d_model = d_model

        self.coord_embed = nn.Linear(2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=512,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pointer_proj = nn.Linear(d_model, d_model)

    def forward(self, coords, dist_mat):
        B, N, _ = coords.shape
        h = self.coord_embed(coords)
        h_enc = self.encoder(h)
        q = self.pointer_proj(h_enc)
        logits = torch.bmm(q, h_enc.transpose(1, 2)) / (self.d_model ** 0.5)

        if dist_mat is not None:
            dist_bias = -dist_mat / dist_mat.max().clamp(min=1e-6)
            logits += dist_bias

        mask = torch.eye(N, device=coords.device).bool().unsqueeze(0)
        logits = logits.masked_fill(mask, float('-inf'))

        return F.log_softmax(logits, dim=-1)

def decode_sequence(log_probs):
    B, N, _ = log_probs.shape
    sequences = []
    for b in range(B):
        visited = set()
        curr = 0
        path = [curr]
        visited.add(curr)
        while len(path) < N:
            logits = log_probs[b, curr].clone()
            for v in visited:
                logits[v] = -1e9
            next_idx = torch.argmax(logits).item()
            path.append(next_idx)
            visited.add(next_idx)
            curr = next_idx
        sequences.append(path)
    return sequences

def compute_path_length(seq, dist_mat):
    return sum(dist_mat[i, j].item() for i, j in zip(seq[:-1], seq[1:]))

def train_high_level_planner(model, optimizer, env, num_episodes=1000, baseline_weight=0.9):
    baseline = None
    for ep in range(num_episodes):
        coords, dist_mat = env.sample_episode()  # 返回 [N,2], [N,N]
        coords = torch.tensor(coords, dtype=torch.float32).unsqueeze(0)
        dist_mat = torch.tensor(dist_mat, dtype=torch.float32).unsqueeze(0)

        log_probs = model(coords, dist_mat)  # [1, N, N]
        path = decode_sequence(log_probs)[0]  # [N]
        path_len = compute_path_length(path, dist_mat[0])
        reward = -path_len

        with torch.no_grad():
            baseline = reward if baseline is None else baseline_weight * baseline + (1 - baseline_weight) * reward

        logp_total = 0
        for i, j in zip(path[:-1], path[1:]):
            logp_total += log_probs[0, i, j]

        loss = -logp_total * (reward - baseline)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if ep % 100 == 0:
            print(f"Episode {ep}, reward: {reward:.2f}, baseline: {baseline:.2f}, loss: {loss.item():.4f}")

class HighLevelEnv:
    def __init__(self, dis_map_path, max_boxes=10):
        """
        dis_map: dict with keys:
            'positions': [P个(x,y)点坐标],
            'distance':  [P, P] 距离矩阵（所有点之间）
        """
        data = np.load(dis_map_path, allow_pickle=True).item()
        self.all_positions = data['positions']  # List of (x, y)
        self.full_distance = data['distance']   # 2D numpy array
        self.max_boxes = max_boxes

    def sample_episode(self):
        total = len(self.all_positions)
        assert total >= self.max_boxes + 2

        indices = np.random.choice(total, self.max_boxes + 2, replace=False).tolist()
        start_idx = indices[0]
        end_idx = indices[-1]
        middle_indices = indices[1:-1]

        episode_indices = [start_idx] + middle_indices + [end_idx]

        coords = np.array([self.all_positions[i] for i in episode_indices], dtype=np.float32)
        dist_mat = self.full_distance[np.ix_(episode_indices, episode_indices)]

        return coords, dist_mat
