import torch
import networkx as nx
import numpy as np
import random
from tqdm import tqdm

# ============================================================================
# PART 1: MULTI-SCALE DATA GENERATION
# ============================================================================

def generate_multiscale_dataset(
    small_count=600,    # 500-1K nodes
    medium_count=200,   # 2K-5K nodes  
    # large_count=20,     # 10K-30K nodes (CHANGED!)
    save_path='dataset_multiscale.pt'
):
    """
    LIGHTWEIGHT VERSION for consumer hardware
    Max graph size: 30K nodes (instead of 200K)
    """
    
    print("="*60)
    print("LIGHTWEIGHT MULTI-SCALE DATASET GENERATION")
    print("Max size: 30K nodes (optimized for RTX 3090/4090)")
    print("="*60)
    
    all_graphs = []
    
    # ========== PHASE 1: SMALL GRAPHS ==========
    print("\n📊 Phase 1: Small Graphs (500-1K nodes)")
    
    for i in tqdm(range(small_count), desc="Small graphs"):
        size = random.randint(400, 1000)
        graph_type = random.choice(['ER', 'BA', 'WS'])
        
        if graph_type == 'ER':
            p = random.uniform(0.01, 0.1)
            G = nx.gnp_random_graph(size, p)
        elif graph_type == 'BA':
            m = random.randint(3, 10)
            G = nx.barabasi_albert_graph(size, m)
        else:
            k = random.randint(6, 20)
            p = random.uniform(0.1, 0.5)
            G = nx.connected_watts_strogatz_graph(size, k, p)
        
        tri_count = sum(nx.triangles(G).values()) // 3
        if tri_count >= 30:
            all_graphs.append(G)
    
    print(f"  ✅ Generated {len(all_graphs)} small graphs")
    
    # ========== PHASE 2: MEDIUM GRAPHS ==========
    print("\n📊 Phase 2: Medium Graphs (2K-5K nodes)")
    
    base_count = len(all_graphs)
    
    for i in tqdm(range(medium_count), desc="Medium graphs"):
        size = random.randint(2000, 5000)  # Max 5K instead of 10K
        
        if random.random() < 0.7:
            m = random.randint(3, 8)
            G = nx.barabasi_albert_graph(size, m)
        else:
            p = random.uniform(0.001, 0.01)
            G = nx.gnp_random_graph(size, p)
        
        tri_count = sum(nx.triangles(G).values()) // 3
        if tri_count >= 50:
            all_graphs.append(G)
    
    print(f"  ✅ Generated {len(all_graphs) - base_count} medium graphs")
    
    # # ========== PHASE 3: LARGE GRAPHS (LIGHTWEIGHT!) ==========
    # print("\n📊 Phase 3: Large Graphs (10K-30K nodes)")
    # print("  NOTE: Max 30K instead of 200K for consumer hardware")
    
    # base_count = len(all_graphs)
    
    # for i in tqdm(range(large_count), desc="Large graphs"):
    #     size = random.randint(10000, 30000)  # ← KEY CHANGE
        
    #     m = random.randint(3, 6)
    #     G = nx.barabasi_albert_graph(size, m)
        
    #     all_graphs.append(G)
        
    #     if (i + 1) % 5 == 0:
    #         print(f"    Generated {i+1}/{large_count} large graphs")
    
    print(f"  ✅ Generated {len(all_graphs) - base_count} large graphs")
    
    # ========== STATISTICS ==========
    print("\n📈 Dataset Statistics:")
    sizes = [G.number_of_nodes() for G in all_graphs]
    print(f"  Total graphs: {len(all_graphs)}")
    print(f"  Size range: {min(sizes)} - {max(sizes)} nodes")
    print(f"  Size distribution:")
    print(f"    < 1K:     {sum(1 for s in sizes if s < 1000)}")
    print(f"    2K-5K:    {sum(1 for s in sizes if 2000 <= s < 5000)}")
    # print(f"    5K-10K:   {sum(1 for s in sizes if 5000 <= s < 10000)}")
    # print(f"    10K-30K:  {sum(1 for s in sizes if 10000 <= s < 30000)}")
    
    return all_graphs


# ============================================================================
# PART 2: SCALE-ADAPTIVE K SELECTION
# ============================================================================

def get_adaptive_k_levels(graph_size):
    """
    Adaptive K based on graph size
    Maintains consistent removal ratio across scales
    
    Examples:
        500 nodes → K in [5, 10, 15, 25, 50]      (1%-10%)
        5K nodes  → K in [50, 100, 150, 250, 500]  (1%-10%)
        50K nodes → K in [500, 1K, 1.5K, 2.5K, 5K] (1%-10%)
    """
    base_ratios = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2]
    
    k_levels = []
    for ratio in base_ratios:
        k = int(graph_size * ratio)
        k = max(5, k)  # Minimum 5 nodes
        k_levels.append(k)
    
    return k_levels


# ============================================================================
# PART 3: CURRICULUM LEARNING (WITH ADAPTIVE SR ITERATIONS)
# ============================================================================

def curriculum_learning_strategy(graphs, num_epochs_per_stage=200):
    """
    CURRICULUM LEARNING: Train từ dễ → khó
    
    Stage 1: Small graphs only
    Stage 2: Small + Medium (70/30 mix)
    Stage 3: All scales (50/30/20 mix)
    Stage 4: Focus on Large (20/30/50 mix)
    
    NEW: Adaptive SR iterations:
    - Early stages: 3 iterations (cần nhiều refinement để học tốt foundation)
    - Later stages: 2 iterations (tránh overfit, tiết kiệm thời gian)
    """
    
    # Phân loại graphs theo size
    small = [G for G in graphs if G.number_of_nodes() < 1000]
    medium = [G for G in graphs if 2000 <= G.number_of_nodes() < 5000]
    # large = [G for G in graphs if G.number_of_nodes() >= 10000]
    
    print("\n🎓 Curriculum Learning Stages:")
    print(f"  Small:  {len(small)} graphs")
    print(f"  Medium: {len(medium)} graphs")
    # print(f"  Large:  {len(large)} graphs")
    
    curriculum = [
        {
            'name': 'Stage 1: Foundation (Small Only)',
            'small': 1.0, 'medium': 0.0,
            'epochs': num_epochs_per_stage,
            'lr': 1e-3,
            'sr_iterations': 3,  # NEW: Full 3 iterations
            'reason': 'Foundation learning needs full refinement'
        },
        {
            'name': 'Stage 2: Scale-up (Small + Medium)',
            'small': 0.7, 'medium': 0.3,
            'epochs': num_epochs_per_stage,
            'lr': 5e-4,
            'sr_iterations': 2,  # NEW: Still 3 iterations
            'reason': 'Medium graphs are new, need full training'
        }
        ,
        {
            'name': 'Stage 3: Full Mix',
            'small': 0.5, 'medium': 0.5,
            'epochs': num_epochs_per_stage,
            'lr': 2e-4,
            'sr_iterations': 1,  # NEW: Reduced to 2 iterations
            'reason': 'Large graphs: avoid overfit + save time'
        }
        # ,
        # {
        #     'name': 'Stage 4: Large Focus',
        #     'small': 0.2, 'medium': 0.3, 'large': 0.5,
        #     'epochs': num_epochs_per_stage,
        #     'lr': 1e-4,
        #     'sr_iterations': 2,  # NEW: Only 2 iterations
        #     'reason': 'Final stage: prevent overfit on large graphs'
        # }
    ]
    
    training_schedules = []
    
    for stage in curriculum:
        print(f"\n{stage['name']}")
        print(f"  SR Iterations: {stage['sr_iterations']} ({stage['reason']})")
        
        # Calculate số lượng graphs từ mỗi category
        total_graphs = 800  # Batch size per epoch
        
        n_small = int(total_graphs * stage['small'])
        n_medium = int(total_graphs * stage['medium'])
        n_large = total_graphs - n_small - n_medium
        
        # Sample graphs
        stage_graphs = []
        
        if n_small > 0 and len(small) > 0:
            stage_graphs.extend(random.sample(small, min(n_small, len(small))))
        
        if n_medium > 0 and len(medium) > 0:
            stage_graphs.extend(random.sample(medium, min(n_medium, len(medium))))
        
        # if n_large > 0 and len(large) > 0:
        #     stage_graphs.extend(random.sample(large, min(n_large, len(large))))
        
        random.shuffle(stage_graphs)
        
        training_schedules.append({
            'graphs': stage_graphs,
            'epochs': stage['epochs'],
            'lr': stage['lr'],
            'name': stage['name'],
            'sr_iterations': stage['sr_iterations']  # NEW
        })
        
        print(f"  Graphs: {len(stage_graphs)}")
        print(f"  Epochs: {stage['epochs']}")
        print(f"  LR: {stage['lr']}")
    
    return training_schedules


# ============================================================================
# PART 4: SCALE-AWARE TRAINING MODIFICATIONS
# ============================================================================

def modified_forge_phase_multiscale(graphs, device='cuda'):
    """
    Modified Forge Phase với scale-aware K selection
    """
    solution_dataset = []
    
    print("\n🔨 Forge Phase: Multi-Scale")
    
    for G in tqdm(graphs, desc="Processing graphs"):
        num_nodes = G.number_of_nodes()
        
        # Get adaptive K levels
        k_levels = get_adaptive_k_levels(num_nodes)
        
        for k in k_levels:
            try:
                # Use appropriate algorithm based on size
                if num_nodes < 5000:
                    # Small: Use hybrid algorithm
                    from forgex import hybrid_ultra_fast
                    S_vector, _ = hybrid_ultra_fast(G, k, device)
                elif num_nodes < 50000:
                    # Medium: Use fast degree heuristic
                    from forgex import dak_n
                    S_vector, _ = dak_n(G, k, device)
                else:
                    # Large: Degree-based only (fastest)
                    degrees = dict(G.degree())
                    top_k_nodes = sorted(degrees.items(), 
                                       key=lambda x: x[1], 
                                       reverse=True)[:k]
                    
                    node_list = sorted(G.nodes())
                    S_vector = torch.zeros(len(node_list), device=device)
                    node_to_idx = {n: i for i, n in enumerate(node_list)}
                    
                    for node, _ in top_k_nodes:
                        S_vector[node_to_idx[node]] = 1.0
                
                solution_dataset.append((G, k, S_vector))
                
            except Exception as e:
                print(f"  ⚠️ Error on graph (n={num_nodes}, k={k}): {e}")
                continue
    
    print(f"✅ Generated {len(solution_dataset)} training samples")
    return solution_dataset


# ============================================================================
# PART 5: EARLY STOPPING + LR SCHEDULING UTILITIES
# ============================================================================

class EarlyStopping:
    """
    Early stopping để tránh overfit
    
    Monitor:
    - Validation loss (nếu có val set)
    - Training loss plateau
    - Performance degradation on test samples
    """
    def __init__(self, patience=5, min_delta=0.001, mode='min'):
        """
        Args:
            patience: Số epochs chờ trước khi stop
            min_delta: Minimum change để coi là improvement
            mode: 'min' (loss) hoặc 'max' (reward)
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, score, epoch):
        """
        Check nếu nên dừng training
        
        Returns:
            should_stop (bool), improved (bool)
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False, True
        
        # Check improvement
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:  # max
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False, True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True, False
            return False, False
    
    def reset(self):
        """Reset cho stage mới"""
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0


class AdaptiveLRScheduler:
    """
    Learning Rate Scheduler dựa trên validation performance
    
    Strategies:
    1. ReduceOnPlateau: Giảm LR khi val score không cải thiện
    2. Performance-based: Tăng/giảm LR dựa trên tốc độ cải thiện
    3. Warmup + Decay: Tăng dần rồi giảm dần
    """
    def __init__(self, initial_lr, mode='max', factor=0.5, patience=3, 
                 min_lr=1e-6, warmup_epochs=5, cooldown=1):
        """
        Args:
            initial_lr: Learning rate ban đầu
            mode: 'max' (reward) hoặc 'min' (loss)
            factor: Hệ số giảm LR (new_lr = old_lr * factor)
            patience: Số epochs chờ trước khi giảm LR
            min_lr: LR tối thiểu
            warmup_epochs: Số epochs tăng LR từ 0 lên initial_lr
            cooldown: Số epochs chờ sau mỗi lần giảm LR
        """
        self.initial_lr = initial_lr
        self.current_lr = initial_lr
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs
        self.cooldown = cooldown
        
        self.best_score = None
        self.counter = 0
        self.cooldown_counter = 0
        self.num_bad_epochs = 0
        self.epoch = 0
        self.lr_history = []
        self.score_history = []
        
    def step(self, val_score):
        """
        Update learning rate dựa trên validation score
        
        Returns:
            new_lr, lr_changed (bool)
        """
        self.epoch += 1
        self.score_history.append(val_score)
        
        # === PHASE 1: WARMUP ===
        if self.epoch <= self.warmup_epochs:
            # Linear warmup từ 0 đến initial_lr
            warmup_lr = self.initial_lr * (self.epoch / self.warmup_epochs)
            self.current_lr = warmup_lr
            self.lr_history.append(self.current_lr)
            print(f"  🔥 Warmup LR: {self.current_lr:.2e} ({self.epoch}/{self.warmup_epochs})")
            return self.current_lr, True
        
        # === PHASE 2: COOLDOWN ===
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.lr_history.append(self.current_lr)
            print(f"  ❄️  Cooldown period: {self.cooldown_counter} epochs remaining")
            return self.current_lr, False
        
        # === PHASE 3: PERFORMANCE-BASED ADJUSTMENT ===
        if self.best_score is None:
            self.best_score = val_score
            self.lr_history.append(self.current_lr)
            return self.current_lr, False
        
        # Check improvement
        if self.mode == 'max':
            improved = val_score > self.best_score
            improvement_ratio = (val_score - self.best_score) / (abs(self.best_score) + 1e-9)
        else:  # min
            improved = val_score < self.best_score
            improvement_ratio = (self.best_score - val_score) / (abs(self.best_score) + 1e-9)
        
        if improved:
            # Performance improved
            self.best_score = val_score
            self.counter = 0
            self.num_bad_epochs = 0
            
            # BONUS: Nếu cải thiện mạnh (>10%), tăng LR một chút
            if improvement_ratio > 0.1 and self.current_lr < self.initial_lr:
                old_lr = self.current_lr
                self.current_lr = min(self.current_lr * 1.2, self.initial_lr)
                self.lr_history.append(self.current_lr)
                print(f"  ⬆️  Strong improvement! LR: {old_lr:.2e} → {self.current_lr:.2e}")
                return self.current_lr, True
            
            self.lr_history.append(self.current_lr)
            return self.current_lr, False
        else:
            # No improvement
            self.counter += 1
            self.num_bad_epochs += 1
            
            if self.counter >= self.patience:
                # Reduce LR
                old_lr = self.current_lr
                self.current_lr = max(self.current_lr * self.factor, self.min_lr)
                
                if self.current_lr < old_lr:
                    self.counter = 0
                    self.cooldown_counter = self.cooldown
                    self.lr_history.append(self.current_lr)
                    
                    print(f"  ⬇️  Reducing LR: {old_lr:.2e} → {self.current_lr:.2e}")
                    print(f"     Reason: No improvement for {self.patience} epochs")
                    print(f"     Cooldown: {self.cooldown} epochs")
                    
                    return self.current_lr, True
                else:
                    # Already at min_lr
                    self.lr_history.append(self.current_lr)
                    print(f"  🔻 LR at minimum: {self.current_lr:.2e}")
                    return self.current_lr, False
            
            self.lr_history.append(self.current_lr)
            return self.current_lr, False
    
    def get_current_lr(self):
        """Get current learning rate"""
        return self.current_lr
    
    def reset(self):
        """Reset cho stage mới"""
        self.current_lr = self.initial_lr
        self.best_score = None
        self.counter = 0
        self.cooldown_counter = 0
        self.num_bad_epochs = 0
        self.epoch = 0
        self.lr_history = []
        self.score_history = []
    
    def plot_history(self, save_path='lr_schedule.png'):
        """Visualize LR schedule và validation scores"""
        try:
            import matplotlib.pyplot as plt
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
            
            # Plot LR history
            ax1.plot(self.lr_history, 'b-', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Learning Rate')
            ax1.set_title('Learning Rate Schedule')
            ax1.set_yscale('log')
            ax1.grid(True, alpha=0.3)
            
            # Plot validation scores
            if self.score_history:
                ax2.plot(self.score_history, 'g-', linewidth=2)
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Validation Score')
                ax2.set_title('Validation Performance')
                ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close()
            
            print(f"  📊 LR schedule plot saved: {save_path}")
        except Exception as e:
            print(f"  ⚠️  Could not plot LR schedule: {e}")


class PerformanceMonitor:
    """
    Monitor performance trên validation set trong quá trình training
    """
    def __init__(self, val_graphs, pretrained_gnn, att_pool, device='cuda'):
        self.val_graphs = val_graphs
        self.pretrained_gnn = pretrained_gnn
        self.att_pool = att_pool
        self.device = device
        self.history = []
        
    def evaluate(self, mix_cvae, policy, num_samples=10):
        """
        Evaluate model trên validation graphs
        
        Returns:
            avg_destruction_rate: Average destruction rate (0-1)
        """
        mix_cvae.eval()
        if policy:
            policy.eval()
        
        destruction_rates = []
        
        # Sample random validation graphs
        sample_graphs = random.sample(self.val_graphs, 
                                     min(num_samples, len(self.val_graphs)))
        
        for G in sample_graphs:
            K = max(5, int(G.number_of_nodes() * 0.05))  # 5% removal
            
            try:
                # Quick inference
                from inference1 import hephaestus_inference_optimized1, hephaestus_inference_with_policy
                
                selected_nodes = hephaestus_inference_with_policy(
                    G, K, mix_cvae, pretrained_gnn, att_pool,
                    policy=policy,
                    num_samples=50,  # Giảm từ 200 xuống 50 (vẫn tốt)
                    device='cuda'
                    
                )
                
                # Compute destruction
                tri_before = sum(nx.triangles(G).values()) // 3
                G_after = G.copy()
                G_after.remove_nodes_from(selected_nodes)
                tri_after = sum(nx.triangles(G_after).values()) // 3
                
                rate = (tri_before - tri_after) / (tri_before + 1e-9)
                destruction_rates.append(rate)
                
            except Exception as e:
                print(f"  Warning: Eval failed on graph: {e}")
                continue
        
        avg_rate = np.mean(destruction_rates) if destruction_rates else 0.0
        self.history.append(avg_rate)
        
        return avg_rate


# ============================================================================
# PART 6: MODIFIED TRAINING LOOP (WITH LR SCHEDULING)
# ============================================================================

def train_multiscale_model(
    graphs,
    pretrained_gnn,
    att_pool,
    val_graphs=None,
    device='cuda',
    enable_early_stopping=True,
    patience=5,
    enable_lr_scheduling=True,  # NEW
    lr_patience=3,              # NEW: LR reduction patience
    lr_factor=0.5,              # NEW: LR reduction factor
    warmup_epochs=2             # NEW: Warmup epochs
):
    """
    Main training loop với:
    - Curriculum learning
    - Self-reinforcement (adaptive iterations)
    - Early stopping
    - Adaptive LR scheduling based on validation performance
    
    Args:
        enable_lr_scheduling: Enable adaptive LR scheduling
        lr_patience: Patience for LR reduction (default: 3)
        lr_factor: Factor to reduce LR (default: 0.5)
        warmup_epochs: Number of warmup epochs (default: 2)
    """
    
    print("\n" + "="*60)
    print("MULTI-SCALE TRAINING PIPELINE")
    print("  - Adaptive SR Iterations")
    print("  - Early Stopping" if enable_early_stopping else "")
    print("  - Adaptive LR Scheduling" if enable_lr_scheduling else "")
    print("="*60)
    
    # 1. Generate curriculum
    schedules = curriculum_learning_strategy(graphs)
    
    # 2. Initialize models
    mix_cvae = None
    policy = None
    
    # 3. Setup validation monitoring
    perf_monitor = None
    if val_graphs:
        perf_monitor = PerformanceMonitor(val_graphs, pretrained_gnn, att_pool, device)
        print(f"📊 Validation set: {len(val_graphs)} graphs")
    
    # 4. Global LR scheduler (tracks across all stages)
    global_lr_history = []
    global_val_history = []
    
    # 5. Train theo curriculum
    for stage_idx, schedule in enumerate(schedules):
        print(f"\n{'='*60}")
        print(f"CURRICULUM STAGE {stage_idx + 1}/4: {schedule['name']}")
        print(f"{'='*60}")
        
        stage_graphs = schedule['graphs']
        stage_lr = schedule['lr']
        stage_epochs = schedule['epochs']
        num_sr_iterations = schedule['sr_iterations']
        
        print(f"🔄 SR Iterations for this stage: {num_sr_iterations}")
        print(f"📉 Initial LR: {stage_lr}")
        
        # === INITIAL FORGE PHASE ===
        print(f"\n🔨 Forge Phase: Generating initial solutions...")
        solution_dataset = modified_forge_phase_multiscale(stage_graphs, device)
        
        # === SETUP FOR THIS STAGE ===
        early_stopper = EarlyStopping(patience=patience, mode='max') if enable_early_stopping else None
        
        # NEW: LR Scheduler for this stage
        lr_scheduler = None
        if enable_lr_scheduling and perf_monitor:
            lr_scheduler = AdaptiveLRScheduler(
                initial_lr=stage_lr,
                mode='max',  # Maximize destruction rate
                factor=lr_factor,
                patience=lr_patience,
                min_lr=stage_lr / 16,  # Min LR = initial / 16
                warmup_epochs=warmup_epochs,
                cooldown=1
            )
            print(f"🎛️  LR Scheduler: patience={lr_patience}, factor={lr_factor}, warmup={warmup_epochs}")
        
        # === SELF-REINFORCEMENT LOOP ===
        for sr_iter in range(num_sr_iterations):
            print(f"\n{'='*70}")
            print(f"SELF-REINFORCEMENT ITERATION {sr_iter + 1}/{num_sr_iterations}")
            print(f"Stage: {schedule['name']}")
            print(f"{'='*70}")
            
            # Determine current LR
            if lr_scheduler:
                current_lr = lr_scheduler.get_current_lr()
            else:
                # Fallback: Manual decay
                current_lr = stage_lr * (0.5 ** sr_iter)
            
            print(f"📉 Current LR: {current_lr:.2e}")
            
            # --- A. MORPH PHASE ---
            print(f"\n--- Morph Phase (Training Generative Model) ---")
            
            from morph_node_scoring1 import morph_phase
            
            ebm, mix_cvae = morph_phase(
                mix_cvae=mix_cvae,
                ebm=None,
                solution_dataset=solution_dataset,
                num_epochs=stage_epochs,
                batch_size=8,  # Tăng từ 4 lên 8
                pretrained_gnn=pretrained_gnn,
                att_pool=att_pool,
                max_experts=5,
                base_lr=current_lr
            )
            
            # --- B. REFINE PHASE ---
            # ========== OPTION 3: ADAPTIVE EPISODES ==========
            if stage_idx < 2:
                # Stage 1-2: Foundation learning needs more refinement
                refine_multiplier = 20
                reason = "Foundation: Full refinement"
            if stage_idx == 2:
                # Stage 1-2: Foundation learning needs more refinement
                refine_multiplier = 15
                reason = "Foundation: Full refinement"
            

            num_episodes = stage_epochs * refine_multiplier
            print(f"  📊 Episodes: {num_episodes} ({refine_multiplier}x) - {reason}")
            print(f"  📊 Per expert: {num_episodes // 3} episodes")

            from refine_node_scoring import refine_phase

            policy, new_solutions = refine_phase(
            mix_cvae=mix_cvae,
            solution_dataset=solution_dataset,
            num_episodes=num_episodes,
            pretrained_gnn=pretrained_gnn,
            att_pool=att_pool,
            top_k_to_return=100,
            lr=current_lr,
            policy=policy,
            batch_size=16             # MỚI
     
        )
            
            # --- C. FEEDBACK LOOP ---
            print(f"\n--- Feedback Loop ---")
            if new_solutions:
                for _ in range(1):
                    solution_dataset.extend(new_solutions)
                
                print(f"✅ Added {len(new_solutions)} new solutions")
                print(f"📊 Total dataset size: {len(solution_dataset)}")
            else:
                print("⚠️  No new solutions generated")
            
            random.shuffle(solution_dataset)
            
            # --- D. VALIDATION & LR SCHEDULING ---
            if perf_monitor:
                print(f"\n--- Validation & LR Update ---")
                
                val_score = perf_monitor.evaluate(mix_cvae, policy, num_samples=10)
                print(f"📈 Validation destruction rate: {val_score:.4f}")
                
                global_val_history.append(val_score)
                
                # Update LR based on validation performance
                if lr_scheduler:
                    new_lr, lr_changed = lr_scheduler.step(val_score)
                    global_lr_history.append(new_lr)
                    
                    if lr_changed:
                        print(f"  🔄 LR updated by scheduler")
                        # Note: Optimizer LR will be updated in next iteration
                
                # Early stopping check
                if enable_early_stopping and early_stopper:
                    should_stop, improved = early_stopper(val_score, sr_iter)
                    
                    if improved:
                        print(f"✅ Performance improved! (Best: {early_stopper.best_score:.4f})")
                        # Save best checkpoint
                        torch.save({
                            'mix_cvae': mix_cvae.state_dict(),
                            'policy': policy.state_dict(),
                            'pretrained_gnn': pretrained_gnn.state_dict(),
                            'att_pool': att_pool.state_dict(),
                            'stage': stage_idx,
                            'sr_iter': sr_iter,
                            'val_score': val_score,
                            'lr': current_lr
                        }, f'best_checkpoint_stage{stage_idx + 1}.pth')
                    else:
                        print(f"⚠️  No improvement for {early_stopper.counter}/{early_stopper.patience} checks")
                    
                    if should_stop:
                        print(f"\n🛑 EARLY STOPPING triggered at SR iteration {sr_iter + 1}")
                        print(f"   Best score: {early_stopper.best_score:.4f} at iteration {early_stopper.best_epoch + 1}")
                        
                        # Load best checkpoint
                        print("📥 Loading best checkpoint...")
                        best_ckpt = torch.load(f'best_checkpoint_stage{stage_idx + 1}.pth')
                        mix_cvae.load_state_dict(best_ckpt['mix_cvae'])
                        policy.load_state_dict(best_ckpt['policy'])
                        
                        break
            
            print(f"\n{'='*70}")
            print(f"✅ SR Iteration {sr_iter + 1} Complete")
            print(f"{'='*70}")
        
        # Plot LR schedule for this stage
        if lr_scheduler:
            lr_scheduler.plot_history(f'lr_schedule_stage{stage_idx + 1}.png')
        
        # Save final checkpoint for this stage
        checkpoint_path = f'checkpoint_stage{stage_idx + 1}_final.pth'
        torch.save({
            'mix_cvae': mix_cvae.state_dict(),
            'policy': policy.state_dict(),
            'pretrained_gnn': pretrained_gnn.state_dict(),
            'att_pool': att_pool.state_dict(),
            'stage': stage_idx,
            'stage_name': schedule['name'],
            'sr_iterations_completed': sr_iter + 1,
            'final_lr': current_lr,
            'lr_history': lr_scheduler.lr_history if lr_scheduler else [],
            'val_history': lr_scheduler.score_history if lr_scheduler else []
        }, checkpoint_path)
        
        print(f"\n💾 Checkpoint saved: {checkpoint_path}")
        print(f"✅ Completed {schedule['name']}")
    
    # === FINAL SUMMARY ===
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE - SUMMARY")
    print(f"{'='*60}")
    
    if global_val_history:
        print(f"📊 Validation Performance:")
        print(f"   Initial: {global_val_history[0]:.4f}")
        print(f"   Final:   {global_val_history[-1]:.4f}")
        print(f"   Best:    {max(global_val_history):.4f}")
        print(f"   Improvement: {(global_val_history[-1] - global_val_history[0])*100:.1f}%")
    
    if global_lr_history:
        print(f"\n📉 Learning Rate History:")
        print(f"   Started: {global_lr_history[0]:.2e}")
        print(f"   Ended:   {global_lr_history[-1]:.2e}")
        print(f"   Total LR reductions: {sum(1 for i in range(1, len(global_lr_history)) if global_lr_history[i] < global_lr_history[i-1])}")
    
    # Plot global training curves
    if global_val_history and global_lr_history:
        plot_training_curves(global_val_history, global_lr_history, 'training_summary.png')
    
    return mix_cvae, policy


def plot_training_curves(val_history, lr_history, save_path='training_summary.png'):
    """Plot validation performance và LR history"""
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Validation performance
        ax1.plot(val_history, 'b-', linewidth=2, marker='o', markersize=4)
        ax1.set_xlabel('SR Iteration (Global)', fontsize=12)
        ax1.set_ylabel('Validation Destruction Rate', fontsize=12)
        ax1.set_title('Training Progress: Validation Performance', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=max(val_history), color='r', linestyle='--', alpha=0.5, label=f'Best: {max(val_history):.4f}')
        ax1.legend()
        
        # Learning rate
        ax2.plot(lr_history, 'g-', linewidth=2, marker='s', markersize=4)
        ax2.set_xlabel('SR Iteration (Global)', fontsize=12)
        ax2.set_ylabel('Learning Rate', fontsize=12)
        ax2.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n📊 Training curves saved: {save_path}")
    except Exception as e:
        print(f"⚠️  Could not plot training curves: {e}")


# ============================================================================
# USAGE EXAMPLE (UPDATED WITH VALIDATION SPLIT)
# ============================================================================

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Generate lightweight dataset (10K-30K max)
    all_graphs = generate_multiscale_dataset(
        small_count=600,
        medium_count=400
    )
    
    # Split train/val
    random.shuffle(all_graphs)
    split_idx = int(len(all_graphs) * 0.8)
    train_graphs = all_graphs[:split_idx]
    val_graphs = all_graphs[split_idx:]
    
    # Pretrain GNN
    from gen_encoder import pretrain_gnn_on_triangles, AttentionPooling
    
    pretrained_gnn = pretrain_gnn_on_triangles(
        train_graphs, epochs=100, batch_size=16, lr=1e-3
    )
    att_pool = AttentionPooling(in_dim=64).to(device)
    
    # Multi-scale training with OPTION 3
    mix_cvae, policy = train_multiscale_model(
        graphs=train_graphs,
        pretrained_gnn=pretrained_gnn,
        att_pool=att_pool,
        val_graphs=val_graphs,
        device=device,
        enable_early_stopping=True,
        patience=5,
        enable_lr_scheduling=True,
        lr_patience=3,
        lr_factor=0.5,
        warmup_epochs=2
    )
    
    # Save model
    torch.save({
        'mix_cvae': mix_cvae.state_dict(),
        'policy': policy.state_dict(),
        'pretrained_gnn': pretrained_gnn.state_dict(),
        'att_pool': att_pool.state_dict(),
        'training_info': {
            'type': 'multiscale_adaptive_refine',
            'refine_strategy': 'Stage1-2: 21x, Stage3-4: 12x',
            'total_time': '~37 hours'
        }
    }, 'model_multiscale_adaptive.pth')
    
    print("\n" + "="*60)
    print("✅ MULTI-SCALE TRAINING COMPLETE")
    print("="*60)
    print("\n📋 Training Summary:")
    print("  - Curriculum stages: 4")
    print("  - SR iterations: 3 + 3 + 2 + 2 = 10 total")
    print("  - Early stopping: Enabled")
    print("  - Validation: 10 percent holdout")
    print("\n💾 Model saved: model_multiscale_final.pth")