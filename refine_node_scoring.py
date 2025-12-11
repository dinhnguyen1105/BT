import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import heapq
import networkx as nx
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from itertools import count

# ============================================================================
# IMPORTS & SETUP
# ============================================================================
try:
    from fast_triangle_counter import FastTriangleEstimator
    from gen_encoder import prepare_graph_data, encode_graph_condition
except ImportError:
    pass

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# 0. NODE SCORING POLICY (Giữ nguyên class bạn cung cấp)
# ============================================================================
class NodeScoringPolicy(nn.Module):
    def __init__(self, node_emb_dim=64, condition_dim=70, latent_dim=64, hidden_dim=256):
        super().__init__()
        self.node_emb_dim = node_emb_dim
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim
        
        self.state_encoder = nn.Sequential(
            nn.Linear(node_emb_dim + condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        self.policy_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, latent_dim),
            nn.Tanh()
        )
        
        self.policy_log_std = nn.Parameter(torch.ones(latent_dim) * -2.0)
        
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, graph_state):
        if torch.isnan(graph_state).any():
            graph_state = torch.nan_to_num(graph_state, nan=0.0)
        
        features = self.state_encoder(graph_state)
        action_mean = self.policy_mean(features)
        
        log_std_clamped = torch.clamp(self.policy_log_std, -4, 1)
        action_std = torch.exp(log_std_clamped).expand_as(action_mean)
        
        value = self.value(features)
        
        if torch.isnan(action_mean).any() or torch.isnan(value).any():
            action_mean = torch.nan_to_num(action_mean, nan=0.0)
            action_std = torch.ones_like(action_std) * 0.1
            value = torch.nan_to_num(value, nan=0.0)
        
        return action_mean, action_std, value
    
    def get_action(self, graph_state, deterministic=False):
        action_mean, action_std, _ = self.forward(graph_state)
        
        if deterministic:
            return action_mean, None, None
        
        normal = torch.distributions.Normal(action_mean, action_std)
        action = normal.sample()
        action = torch.clamp(action, -3.0, 3.0)
        
        log_prob = normal.log_prob(action).sum(dim=-1)
        entropy = normal.entropy().sum(dim=-1)
        
        return action, log_prob, entropy
    
    def evaluate_action(self, graph_state, action):
        action_mean, action_std, value = self.forward(graph_state)
        
        normal = torch.distributions.Normal(action_mean, action_std)
        log_prob = normal.log_prob(action).sum(dim=-1)
        entropy = normal.entropy().sum(dim=-1)
        
        return log_prob, entropy, value

# ============================================================================
# 1. HELPER: NEW SMOOTH REWARD FUNCTION
# ============================================================================
def compute_reward(rate):
    """Smooth staged reward with strong high-performance boost."""
    base = rate * 100.0
    if rate < 0.1: multiplier = 1.0
    elif rate < 0.3: multiplier = 1.0 + ((rate - 0.1) / 0.2) * 0.2  
    elif rate < 0.5: multiplier = 1.2 + ((rate - 0.3) / 0.2) * 0.3  
    elif rate < 0.7: multiplier = 1.5 + ((rate - 0.5) / 0.2) * 0.3  
    else: multiplier = 1.8 + ((rate - 0.7) / 0.3) * 0.7  
    return float(np.clip(base * multiplier, 0.0, 250.0))

# ============================================================================
# 2. PINNED MEMORY CACHE
# ============================================================================
class EmbeddingCache:
    def __init__(self, solution_dataset, mix_cvae, pretrained_gnn, att_pool, device):
        print("🔥 Building Embedding Cache (Pinned CPU Memory)...")
        self.entries = []
        encoder = mix_cvae.experts[0]
        encoder.eval()
        
        for idx, (G, K, _) in enumerate(tqdm(solution_dataset, desc="Encoding")):
            graph_data = prepare_graph_data(G).to(device)
            with torch.no_grad():
                condition = encode_graph_condition(G, K, pretrained_gnn, att_pool, precomputed_data=graph_data)
                node_emb = encoder.encode_graph(graph_data.x, graph_data.edge_index, torch.zeros(graph_data.num_nodes, dtype=torch.long, device=device))
                graph_emb = node_emb.mean(dim=0)
            
            entry = {
                'G': G, 'K': K, 'num_nodes': G.number_of_nodes(),
                'graph_emb': graph_emb.clone(), 'condition': condition.clone(), 
                'node_emb': node_emb.cpu().clone().pin_memory(),
                'total_triangles': sum(nx.triangles(G).values()) // 3,
                'triangle_counter': FastTriangleEstimator(G)
            }
            self.entries.append(entry)
            del graph_data, node_emb
        print(f"✅ Cached {len(self.entries)} graphs.")

    def get_batch(self, indices):
        return [self.entries[i] for i in indices]

# ============================================================================
# 3. FLAT BATCH DECODE UTILS
# ============================================================================
def decode_flat_batch(cvae, z_batch, cond_batch, batch_entries):
    num_nodes_list = [e['num_nodes'] for e in batch_entries]
    flat_node_embs = torch.cat([e['node_emb'].to(device, non_blocking=True) for e in batch_entries], dim=0) 
    repeats = torch.tensor(num_nodes_list, device=device)
    flat_z = torch.repeat_interleave(z_batch, repeats, dim=0)
    flat_cond = torch.repeat_interleave(cond_batch, repeats, dim=0)
    
    with autocast(enabled=False): # Force float32
        flat_scores = cvae.decode(flat_z.float(), flat_cond.float(), flat_node_embs.float()).squeeze()
    
    return flat_scores, num_nodes_list

# ============================================================================
# 4. ROBUST REFINE PHASE (V8: Metrics & Logging)
# ============================================================================
def refine_phase(mix_cvae, solution_dataset, num_episodes=3000,
                 pretrained_gnn=None, att_pool=None,
                 gamma=0.99, lr=1e-4, top_k_to_return=50,
                 policy=None, batch_size=32):
    
    print(f"\n🚀 ROBUST REFINE PHASE V8 (Metrics & Logging)")
    
    # 1. Build Cache
    cache = EmbeddingCache(solution_dataset, mix_cvae, pretrained_gnn, att_pool, device)
    
    # 2. Init Policy
    sample_entry = cache.entries[0]
    input_dim = sample_entry['graph_emb'].size(0) + \
                sample_entry['condition'].size(0) + \
                mix_cvae.experts[0].latent_dim
    latent_dim = mix_cvae.experts[0].latent_dim
    
    if policy is None:
        policy = NodeScoringPolicy(input_dim, 0, latent_dim, 256).to(device)
    
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    scaler = GradScaler()
    
    best_solutions_heap = []
    global_counter = count() 
    cvae = mix_cvae.experts[0]
    traj_length = 10
    
    # --- LOGGING VARIABLES ---
    moving_avg_reward = 0.0
    global_max_reward = -float('inf')
    
    pbar = tqdm(range(num_episodes // batch_size), desc="RL Training")
    
    for _ in pbar:
        # --- A. Sample ---
        indices = np.random.randint(0, len(cache.entries), batch_size)
        batch_entries = cache.get_batch(indices)
        
        graph_embs = torch.stack([e['graph_emb'] for e in batch_entries])
        conditions = torch.stack([e['condition'] for e in batch_entries])
        z = torch.randn(batch_size, latent_dim, device=device) * 0.5
        
        # --- B. Rollout ---
        history = {'states': [], 'actions': [], 'log_probs': [], 'values': []}
        for step in range(traj_length):
            state = torch.cat([graph_embs, conditions, z], dim=1)
            with autocast():
                action, log_prob, _ = policy.get_action(state)
                _, _, value = policy(state)
            
            history['states'].append(state)
            history['actions'].append(action)
            history['log_probs'].append(log_prob)
            history['values'].append(value.squeeze())
            z = torch.clamp(z + action * 0.05, -3, 3)
            
        # --- C. Decode ---
        with torch.no_grad():
            flat_scores, num_nodes_list = decode_flat_batch(cvae, z, conditions, batch_entries)
            flat_scores_cpu = flat_scores.detach().cpu()
            scores_list_cpu = torch.split(flat_scores_cpu, num_nodes_list)
            
        # --- D. Reward & Heap ---
        rewards = []
        batch_max_reward = -float('inf')

        for i, scores in enumerate(scores_list_cpu):
            entry = batch_entries[i]
            K, num_nodes = int(entry['K']), entry['num_nodes']
            topk = torch.topk(scores, min(K, num_nodes)).indices.tolist()
            tri_after = entry['triangle_counter'].count_after_removal(topk)
            rate = (entry['total_triangles'] - tri_after) / (entry['total_triangles'] + 1e-9)
            
            r = compute_reward(rate)
            rewards.append(r)
            
            # Tracking Max
            if r > batch_max_reward: batch_max_reward = r
            
            # Heap Logic
            if rate > 0.0:
                if len(best_solutions_heap) < top_k_to_return or rate > best_solutions_heap[0][0]:
                    item = (rate, next(global_counter), entry['G'], entry['K'], scores.clone())
                    if len(best_solutions_heap) < top_k_to_return: heapq.heappush(best_solutions_heap, item)
                    else: heapq.heapreplace(best_solutions_heap, item)
        
        del flat_scores_cpu, scores_list_cpu, flat_scores
        
        # --- E. Update Metrics ---
        rewards_tensor = torch.tensor(rewards, device=device)
        batch_avg_reward = rewards_tensor.mean().item()
        
        # Exponential Moving Average
        if moving_avg_reward == 0.0: moving_avg_reward = batch_avg_reward
        else: moving_avg_reward = 0.95 * moving_avg_reward + 0.05 * batch_avg_reward
        
        if batch_max_reward > global_max_reward: global_max_reward = batch_max_reward

        # --- F. PPO Update ---
        decay_steps = torch.arange(traj_length - 1, -1, -1, device=device)
        returns = torch.pow(gamma, decay_steps).unsqueeze(1) * rewards_tensor.unsqueeze(0)
        values = torch.stack(history['values'])
        advantages = returns - values
        
        states_flat = torch.stack(history['states']).view(-1, input_dim)
        actions_flat = torch.stack(history['actions']).view(-1, latent_dim)
        log_probs_flat = torch.stack(history['log_probs']).view(-1)
        returns_flat = returns.view(-1)
        advantages_flat = advantages.view(-1)
        
        optimizer.zero_grad()
        with autocast(enabled=False): # Force float32
            new_log_probs, _, new_values = policy.evaluate_action(states_flat.float(), actions_flat.float())
            ratio = torch.exp(new_log_probs - log_probs_flat.float().detach())
            surr1 = ratio * advantages_flat.float().detach()
            surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages_flat.float().detach()
            loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(new_values.squeeze(), returns_flat.float())
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # --- G. LOGGING HIỂN THỊ ---
        pbar.set_postfix({
            'Rew': f"{batch_avg_reward:.1f}", 
            'Avg': f"{moving_avg_reward:.1f}",
            'Max': f"{global_max_reward:.1f}"
        })

    # Final Sort
    print(f"✅ Finished. Avg Reward: {moving_avg_reward:.2f}, Max Reward: {global_max_reward:.2f}")
    best_solutions_heap.sort(key=lambda x: x[0], reverse=True)
    
    final_dataset = []
    for rate, _, G, K, scores in best_solutions_heap:
        node_list = sorted(G.nodes())
        topk_idx = torch.topk(scores[:len(node_list)], min(K, len(node_list))).indices
        binary_mask = torch.zeros(len(node_list))
        binary_mask[topk_idx] = 1.0
        final_dataset.append((G, K, binary_mask))
        
    return policy, final_dataset