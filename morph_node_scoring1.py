import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader as PyGDataLoader
from models_node_scoring import MixtureOfNodeScoringCVAE
from gen_encoder import prepare_graph_data, encode_graph_condition
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
import gc
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# 1. DATASET (GIỮ NGUYÊN)
# ============================================================================
class GraphSolutionDatasetOptimized(torch.utils.data.Dataset):
    def __init__(self, solution_dataset, pretrained_gnn, att_pool, device='cuda'):
        self.device = device
        self.data_list = []
        
        print(f"🔥 Building Optimized Dataset Cache...")
        if pretrained_gnn: 
            pretrained_gnn.eval(); pretrained_gnn.requires_grad_(False)
        if att_pool: 
            att_pool.eval(); att_pool.requires_grad_(False)
        
        batch_size = 32
        num_batches = (len(solution_dataset) + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(num_batches), desc="Caching"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(solution_dataset))
            batch_data = []
            for idx in range(start_idx, end_idx):
                G, K, perturbation_vector = solution_dataset[idx]
                try:
                    graph_data = prepare_graph_data(G)
                    with torch.no_grad():
                        condition = encode_graph_condition(G, K, pretrained_gnn, att_pool, precomputed_data=graph_data)
                    
                    node_list = sorted(G.nodes())
                    num_nodes = len(node_list)
                    if len(perturbation_vector) < num_nodes:
                        target = torch.zeros(num_nodes)
                        target[:len(perturbation_vector)] = (perturbation_vector > 0.5).float()
                    else:
                        target = (perturbation_vector[:num_nodes] > 0.5).float()
                    
                    graph_data.condition = condition; graph_data.target = target; graph_data.K = K
                    graph_data = graph_data.to('cpu') # Cache on CPU
                    batch_data.append(graph_data)
                except Exception as e: continue
            self.data_list.extend(batch_data)
            if batch_idx % 10 == 0: torch.cuda.empty_cache(); gc.collect()
        print(f"✅ Cached {len(self.data_list)} graphs on CPU")

    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx): return self.data_list[idx]

# ============================================================================
# 2. MORPH PHASE (FIXED AUTOCAST ERROR)
# ============================================================================
def morph_phase(mix_cvae, ebm, solution_dataset, num_epochs=300,
                initial_experts=1, max_experts=9,
                batch_size=4, base_lr=1e-4,
                pretrained_gnn=None, att_pool=None):
    
    print(f"\n=== Morph Phase (Fixed Expert Logic) ===")
    
    # Dataset
    dataset = GraphSolutionDatasetOptimized(solution_dataset, pretrained_gnn, att_pool)
    loader = PyGDataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # Init Model
    sample = dataset[0]
    condition_dim = sample.condition.size(0)
    node_feature_dim = sample.x.size(1)
    
    if mix_cvae is None:
        mix_cvae = MixtureOfNodeScoringCVAE(
            node_feature_dim=node_feature_dim, condition_dim=condition_dim,
            num_experts=initial_experts, latent_dim=64, hidden_dim=256
        ).to(device)
    else:
        mix_cvae = mix_cvae.to(device)
    mix_cvae.train()
    
    def get_optimizer(model):
        return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-5)

    optimizer = get_optimizer(mix_cvae)
    scaler = GradScaler()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    
    accumulation_steps = 4
    
    # ============================================================================
    # TRACKING VARIABLES (Fixed)
    # ============================================================================
    loss_history = []  # Lưu average loss mỗi epoch
    stagnation_counter = 0
    last_expert_add_epoch = -30  # Cooldown: ít nhất 30 epoch giữa mỗi lần add
    min_loss_improvement = 0.01  # Loss phải giảm ít nhất 1% mới coi là improve
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_recon = 0.0
        num_batches = 0
        beta_kl = min(1.0, (epoch / 100.0))
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        optimizer.zero_grad()
        accumulated_batches = 0
        
        # ============================================================================
        # TRAINING LOOP (Không đổi)
        # ============================================================================
        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(device, non_blocking=True)
                if hasattr(batch, 'condition'):
                    condition = batch.condition.to(device, non_blocking=True)
                    if condition.dim() == 1:
                        condition = condition.view(batch.batch.max().item() + 1, -1)
                    if condition.size(1) != mix_cvae.condition_dim:
                        condition = condition[:, :mix_cvae.condition_dim]
                
                # Forward
                with autocast():
                    scores, mus, logvars, gating_weights = mix_cvae(
                        batch.x, batch.edge_index, batch.batch, condition
                    )
                    target = batch.target.to(device)

                # Loss Calculation (Float32)
                with autocast(enabled=False):
                    scores_float = scores.float()
                    target_float = target.float()
                    mus_float = [m.float() for m in mus]
                    logvars_float = [lv.float() for lv in logvars]
                    gating_float = gating_weights.float()
                    
                    # Recon Loss
                    raw_recon_loss = F.binary_cross_entropy(
                        scores_float, target_float, reduction='none'
                    )
                    recon_loss = raw_recon_loss.mean()
                    
                    # KL Loss
                    kl_loss = 0.0
                    for i, (mu, logvar) in enumerate(zip(mus_float, logvars_float)):
                        logvar_clamped = torch.clamp(logvar, -6.0, 6.0)
                        expert_kl = -0.5 * torch.mean(
                            1 + logvar_clamped - mu.pow(2) - logvar_clamped.exp()
                        )
                        kl_loss += gating_float[:, i].mean() * expert_kl
                    
                    # Entropy Loss
                    gating_entropy = -torch.sum(
                        gating_float * torch.log(gating_float + 1e-9), dim=1
                    ).mean()
                    
                    # Total Loss
                    loss = (recon_loss + beta_kl * kl_loss - 0.01 * gating_entropy) / accumulation_steps

                # Backward
                scaler.scale(loss).backward()
                accumulated_batches += 1
                
                if accumulated_batches >= accumulation_steps:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(mix_cvae.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    accumulated_batches = 0
                
                # Accumulate stats
                epoch_loss += loss.item() * accumulation_steps
                epoch_recon += recon_loss.item()
                num_batches += 1
                pbar.set_postfix({
                    'loss': loss.item() * accumulation_steps,
                    'experts': mix_cvae.num_experts
                })
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                    optimizer.zero_grad()
                    accumulated_batches = 0
                else:
                    print(f"⚠️ Error: {e}")
                continue
        
        # ============================================================================
        # EXPERT ADDITION LOGIC (After Epoch - Fixed)
        # ============================================================================
        if num_batches > 0:
            avg_loss = epoch_loss / num_batches
            loss_history.append(avg_loss)
            scheduler.step(avg_loss)
            
            # --- Điều kiện để xem xét add expert ---
            can_add_expert = (
                epoch > 30 and  # Warmup period
                mix_cvae.num_experts < max_experts and  # Chưa đạt max
                (epoch - last_expert_add_epoch) >= 30  # Cooldown 30 epochs
            )
            
            if can_add_expert:
                # Check loss stagnation (so sánh với 10 epoch trước)
                if len(loss_history) >= 10:
                    recent_avg = np.mean(loss_history[-5:])  # 5 epoch gần nhất
                    older_avg = np.mean(loss_history[-10:-5])  # 5 epoch trước đó
                    improvement = (older_avg - recent_avg) / (older_avg + 1e-8)
                    
                    # Nếu loss không giảm đủ nhanh -> Add expert
                    if improvement < min_loss_improvement:
                        stagnation_counter += 1
                        
                        # Add expert sau 3 epoch liên tiếp stagnant
                        if stagnation_counter >= 3:
                            print(f"\n🔔 ADDING EXPERT {mix_cvae.num_experts + 1}")
                            print(f"   Reason: Loss stagnant (improvement={improvement:.4f} < {min_loss_improvement})")
                            print(f"   Recent loss: {recent_avg:.4f} vs Older: {older_avg:.4f}")
                            
                            # Add expert và update optimizer
                            new_params = mix_cvae.add_expert(freeze_old_experts=False)
                            optimizer.add_param_group({
                                'params': new_params,
                                'lr': base_lr * 0.5  # Lower LR cho expert mới
                            })
                            
                            # Reset tracking
                            last_expert_add_epoch = epoch
                            stagnation_counter = 0
                            optimizer.zero_grad()
                            
                            print(f"   ✅ Total experts: {mix_cvae.num_experts}\n")
                    else:
                        stagnation_counter = 0  # Reset nếu có improvement
            
            # Logging
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: Loss={avg_loss:.4f} | "
                      f"Recon={epoch_recon/num_batches:.4f} | "
                      f"Experts={mix_cvae.num_experts} | "
                      f"Stagnant={stagnation_counter}/3")
        
    return None, mix_cvae