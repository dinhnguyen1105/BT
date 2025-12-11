import torch
import networkx as nx
import numpy as np
from tqdm import tqdm
import time
from gen_encoder import prepare_graph_data, encode_graph_condition
import networkx as nx
import torch
import numpy as np
from tqdm import tqdm
import random
import random
from forgex import dak_n
import torch.nn as nn
from torch_geometric.data import Data, DataLoader
import os
from gen_encoder import GraphEncoder, prepare_graph_data
from gen_encoder import AttentionPooling
import torch
import time
from models_node_scoring import MixtureOfNodeScoringCVAE
from morph_node_scoring import morph_phase
from refine_node_scoring import refine_phase, NodeScoringPolicy
from forgex import dak_n

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# TEST FUNCTION 1: WITHOUT POLICY (Pure CVAE Sampling)
# ============================================================================

def test_model_without_policy(
    test_graphs,
    K,
    mix_cvae,
    pretrained_gnn,
    att_pool,
    num_samples=100,
    device='cuda',
    verbose=True
):
    """
    Test model WITHOUT policy - chỉ dùng CVAE sampling
    
    Args:
        test_graphs: List of (G, K) tuples hoặc list of graphs
        mix_cvae: Trained MixtureOfNodeScoringCVAE model
        pretrained_gnn: Pretrained graph encoder
        att_pool: Attention pooling layer
        num_samples: Number of samples to generate per graph
        device: Device to run on
        verbose: Print detailed results
    
    Returns:
        results: Dictionary containing:
            - avg_destruction_rate: Average destruction rate
            - per_graph_results: List of results per graph
            - summary_stats: Summary statistics
    """
    
    print("\n" + "="*70)
    print("🧪 TESTING MODEL WITHOUT POLICY (Pure CVAE Sampling)")
    print("="*70)
    
    # Set models to eval mode
    mix_cvae.eval()
    pretrained_gnn.eval()
    att_pool.eval()
    
    # Prepare test data
    
    start_time = time.time()
    
    # === STEP 1: Prepare graph data ===
    graph_data = prepare_graph_data(G).to(device)
    num_nodes = G.number_of_nodes()
    
    # === STEP 2: Encode condition ===
    with torch.no_grad():
        condition = encode_graph_condition(
            G, K, pretrained_gnn, att_pool, 
            precomputed_data=graph_data
        )
    
    # === STEP 3: Sample from CVAE ===
    all_scores = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            # Sample from each expert
            expert_scores = []
            for expert_idx in range(mix_cvae.num_experts):
                scores = mix_cvae.sample(
                    condition=condition,
                    x=graph_data.x,
                    edge_index=graph_data.edge_index,
                    batch=torch.zeros(num_nodes, dtype=torch.long, device=device),
                    expert_idx=expert_idx
                )
                expert_scores.append(scores.cpu())
            
            # Average scores from all experts
            avg_scores = torch.stack(expert_scores).mean(dim=0)
            all_scores.append(avg_scores)
    
    # === STEP 4: Select best sample ===
    best_destruction = 0.0
    best_nodes = None
    
    tri_before = sum(nx.triangles(G).values()) // 3
    
    for scores in all_scores:
        # Get top-K nodes
        topk_indices = torch.topk(scores, min(K, num_nodes)).indices.tolist()
        topk_nodes = [graph_data.node_list[i] for i in topk_indices]
        
        # Compute destruction rate
        G_after = G.copy()
        G_after.remove_nodes_from(topk_nodes)
        tri_after = sum(nx.triangles(G_after).values()) // 3
        
        destruction = (tri_before - tri_after) / (tri_before + 1e-9)
        
        if destruction > best_destruction:
            best_destruction = destruction
            best_nodes = topk_nodes
    
    inference_time = time.time() - start_time

    des_dak_n= test_dak_n_baseline(
            G,K, device=device, verbose=False
        )
    tyle=100*best_destruction/des_dak_n
    print(f"Ty le AI/DAK_N la {tyle}")
            
            
    
    # === COMPUTE SUMMARY STATISTICS ===
    # if results['destruction_rates']:
    #     results['summary_stats'] = {
    #         'avg_destruction_rate': np.mean(results['destruction_rates']),
    #         'std_destruction_rate': np.std(results['destruction_rates']),
    #         'min_destruction_rate': np.min(results['destruction_rates']),
    #         'max_destruction_rate': np.max(results['destruction_rates']),
    #         'median_destruction_rate': np.median(results['destruction_rates']),
    #         'avg_inference_time': np.mean(results['inference_times']),
    #         'total_graphs_tested': len(results['destruction_rates'])
    #     }
    
   
    
    # if 'summary_stats' in results:
    #     stats = results['summary_stats']
    #     print(f"\n✅ Successfully tested {stats['total_graphs_tested']} graphs")
    #     print(f"\n🎯 Destruction Rate Statistics:")
    #     print(f"   Average:  {stats['avg_destruction_rate']:.4f}")
    #     print(f"   Std Dev:  {stats['std_destruction_rate']:.4f}")
    #     print(f"   Min:      {stats['min_destruction_rate']:.4f}")
    #     print(f"   Max:      {stats['max_destruction_rate']:.4f}")
    #     print(f"   Median:   {stats['median_destruction_rate']:.4f}")
    #     print(f"\n⏱️  Inference Time:")
    #     print(f"   Average:  {stats['avg_inference_time']:.2f}s per graph")
    
    


# ============================================================================
# TEST FUNCTION 2: WITH POLICY (Guided Sampling)
# ============================================================================

def test_model_with_policy(
    test_graphs,
    K,
    mix_cvae,
    policy,
    pretrained_gnn,
    att_pool,
    num_samples=100,
    traj_length=10,
    device='cuda',
    verbose=True
):
    """
    Test model WITH policy - dùng policy để guide sampling
    
    Args:
        test_graphs: List of (G, K) tuples hoặc list of graphs
        mix_cvae: Trained MixtureOfNodeScoringCVAE model
        policy: Trained NodeScoringPolicy
        pretrained_gnn: Pretrained graph encoder
        att_pool: Attention pooling layer
        num_samples: Number of samples to generate per graph
        traj_length: Length of policy trajectory
        device: Device to run on
        verbose: Print detailed results
    
    Returns:
        results: Dictionary containing test results
    """
    
    print("\n" + "="*70)
    print("🧪 TESTING MODEL WITH POLICY (Guided Sampling)")
    print("="*70)
    
    # Set models to eval mode
    mix_cvae.eval()
    policy.eval()
    pretrained_gnn.eval()
    att_pool.eval()
    
    # Prepare test data
    
    
    # Get expert for decoding
    cvae_expert = mix_cvae.experts[0]
    latent_dim = cvae_expert.latent_dim
    
    
    start_time = time.time()
    
    # === STEP 1: Prepare graph data ===
    graph_data = prepare_graph_data(G).to(device)
    num_nodes = G.number_of_nodes()
    
    # === STEP 2: Encode condition and graph ===
    with torch.no_grad():
        condition = encode_graph_condition(
            G, K, pretrained_gnn, att_pool,
            precomputed_data=graph_data
        )
        
        # Get node embeddings and graph embedding
        node_emb = cvae_expert.encode_graph(
            graph_data.x, 
            graph_data.edge_index,
            torch.zeros(num_nodes, dtype=torch.long, device=device)
        )
        graph_emb = node_emb.mean(dim=0)
    
    # === STEP 3: Policy-guided sampling ===
    all_scores = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            # Initialize latent with random noise
            z = torch.randn(1, latent_dim, device=device) * 0.5
            
            # Policy rollout
            for step in range(traj_length):
                # Create state
                state = torch.cat([
                    graph_emb.unsqueeze(0),
                    condition.unsqueeze(0),
                    z
                ], dim=1)
                
                # Get policy action (deterministic for testing)
                action, _, _ = policy.get_action(state, deterministic=True)
                
                # Update latent
                z = torch.clamp(z + action * 0.05, -3, 3)
            
            # Decode final latent to scores
            scores = cvae_expert.decode(
                z, 
                condition.unsqueeze(0),
                node_emb
            )
            all_scores.append(scores.cpu())
    
    # === STEP 4: Select best sample ===
    best_destruction = 0.0
    best_nodes = None
    
    tri_before = sum(nx.triangles(G).values()) // 3
    
    for scores in all_scores:
        # Get top-K nodes
        topk_indices = torch.topk(scores, min(K, num_nodes)).indices.tolist()
        topk_nodes = [graph_data.node_list[i] for i in topk_indices]
        
        # Compute destruction rate
        G_after = G.copy()
        G_after.remove_nodes_from(topk_nodes)
        tri_after = sum(nx.triangles(G_after).values()) // 3
        
        destruction = (tri_before - tri_after) / (tri_before + 1e-9)
        
        if destruction > best_destruction:
            best_destruction = destruction
            best_nodes = topk_nodes
    
    inference_time = time.time() - start_time
    des_dak_n= test_dak_n_baseline(
            G,K, device=device, verbose=False
        )
    tyle=100*best_destruction/des_dak_n
    print(f"Ty le AI/DAK_N la {tyle}")
            
            


# ============================================================================
# TEST FUNCTION 3: DAK_N BASELINE
# ============================================================================

def test_dak_n_baseline(
    test_graphs,
    K,
    device='cuda',
    verbose=True
):
    """
    Test DAK_N baseline method (degree-based heuristic)
    
    Args:
        test_graphs: List of (G, K) tuples hoặc list of graphs
        device: Device to run on
        verbose: Print detailed results
    
    Returns:
        results: Dictionary containing test results
    """
    
    
    
    
    start_time = time.time()
    
    num_nodes = G.number_of_nodes()
    
    # === DAK_N Algorithm ===
    # 1. Compute degree for all nodes
    degrees = dict(G.degree())
    
    # 2. Select top-K nodes by degree
    topk_nodes, G_after= dak_n(G,K)
    
    # 3. Compute destruction rate
    tri_before = sum(nx.triangles(G).values()) // 3
    tri_after = sum(nx.triangles(G_after).values()) // 3
    
    destruction = (tri_before - tri_after) / (tri_before + 1e-9)
    
    inference_time = time.time() - start_time
    return destruction
    
    # === Store results ===



    
    # === COMPUTE SUMMARY STATISTICS ===
    # if results['destruction_rates']:
    #     results['summary_stats'] = {
    #         'avg_destruction_rate': np.mean(results['destruction_rates']),
    #         'std_destruction_rate': np.std(results['destruction_rates']),
    #         'min_destruction_rate': np.min(results['destruction_rates']),
    #         'max_destruction_rate': np.max(results['destruction_rates']),
    #         'median_destruction_rate': np.median(results['destruction_rates']),
    #         'avg_inference_time': np.mean(results['inference_times']),
    #         'total_graphs_tested': len(results['destruction_rates'])
    #     }
    
    # === PRINT SUMMARY ===
    
    
    # if 'summary_stats' in results:
    #     stats = results['summary_stats']
    #     print(f"\n✅ Successfully tested {stats['total_graphs_tested']} graphs")
    #     print(f"\n🎯 Destruction Rate Statistics:")
    #     print(f"   Average:  {stats['avg_destruction_rate']:.4f}")
    #     print(f"   Std Dev:  {stats['std_destruction_rate']:.4f}")
    #     print(f"   Min:      {stats['min_destruction_rate']:.4f}")
    #     print(f"   Max:      {stats['max_destruction_rate']:.4f}")
    #     print(f"   Median:   {stats['median_destruction_rate']:.4f}")
    #     print(f"\n⏱️  Inference Time:")
    #     print(f"   Average:  {stats['avg_inference_time']:.2f}s per graph")
    
    


# ============================================================================
# COMPREHENSIVE COMPARISON FUNCTION
# ============================================================================

def compare_all_methods(
    test_graphs,
    K,
    mix_cvae,
    policy,
    pretrained_gnn,
    att_pool,
    num_samples=100,
    device='cuda'
):
    """
    So sánh performance của tất cả 3 phương pháp:
    1. DAK_N (baseline)
    2. CVAE without policy
    3. CVAE with policy
    """
    
    print("\n" + "="*70)
    print("🔬 COMPREHENSIVE COMPARISON: ALL METHODS")
    print("="*70)
    i=0

    for G in test_graphs:
        i=i+1
        print(f"Do thi so {i}")
        
        
    
        # Test DAK_N baseline
        
        # results_dak_n = test_dak_n_baseline(
        #     G,K, device=device, verbose=False
        # )
        
        # Test without policy
        
        test_model_without_policy(
            G,K, mix_cvae, pretrained_gnn, att_pool,
            num_samples=num_samples, device=device, verbose=False
        )
        
        # Test with policy
        
        test_model_with_policy(
            G,K, mix_cvae, policy, pretrained_gnn, att_pool,
            num_samples=num_samples, device=device, verbose=False
        )
    
    


# ============================================================================
# COMPARISON FUNCTION (LEGACY - Kept for backward compatibility)
# ============================================================================

def compare_with_and_without_policy(
    test_graphs,
    mix_cvae,
    policy,
    pretrained_gnn,
    att_pool,
    num_samples=100,
    device='cuda'
):
    """
    So sánh performance giữa có policy và không có policy
    (Legacy function - use compare_all_methods for full comparison)
    """
    
    print("\n" + "="*70)
    print("🔬 COMPARISON: WITH vs WITHOUT POLICY")
    print("="*70)
    
    # Test without policy
    results_without = test_model_without_policy(
        test_graphs, mix_cvae, pretrained_gnn, att_pool,
        num_samples=num_samples, device=device, verbose=False
    )
    
    # Test with policy
    results_with = test_model_with_policy(
        test_graphs, mix_cvae, policy, pretrained_gnn, att_pool,
        num_samples=num_samples, device=device, verbose=False
    )
    
    # Compare results
    print("\n" + "="*70)
    print("📊 COMPARISON SUMMARY")
    print("="*70)
    
    if 'summary_stats' in results_without and 'summary_stats' in results_with:
        stats_without = results_without['summary_stats']
        stats_with = results_with['summary_stats']
        
        print("\n🎯 Destruction Rate:")
        print(f"   Without Policy: {stats_without['avg_destruction_rate']:.4f} ± {stats_without['std_destruction_rate']:.4f}")
        print(f"   With Policy:    {stats_with['avg_destruction_rate']:.4f} ± {stats_with['std_destruction_rate']:.4f}")
        
        improvement = (stats_with['avg_destruction_rate'] - stats_without['avg_destruction_rate']) / (stats_without['avg_destruction_rate'] + 1e-9) * 100
        print(f"   Improvement:    {improvement:+.2f}%")
        
        print("\n⏱️  Inference Time:")
        print(f"   Without Policy: {stats_without['avg_inference_time']:.2f}s")
        print(f"   With Policy:    {stats_with['avg_inference_time']:.2f}s")
    
    return results_without, results_with

def load_snap_graph(path, directed=False):
    """
    Load đồ thị từ file SNAP edge list
    """
    if directed:
        G = nx.read_edgelist(path, nodetype=int, create_using=nx.DiGraph())
        G = G.to_undirected()
        G.remove_edges_from(nx.selfloop_edges(G))
        G = nx.convert_node_labels_to_integers(G)
    else:
        G = nx.read_edgelist(path, nodetype=int)
    print(f"Loaded graph from {path}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Load model
    model = torch.load('model_multiscale_adaptive.pth', map_location=device)
    
    NUM_EXPERTS=5
    # NODE_FEATURE_DIM= model.get('cvae_node_feature_dim',6)
    NODE_FEATURE_DIM=6
    # HIDDEN_DIM= model.get('cvae_hidden_dim',256)
    HIDDEN_DIM=256
    # CONDITION_DIM = model.get('cvae_condition_dim',70)
    CONDITION_DIM=70
    # LATENT_DIM = model.get('cvae_latent_dim',64)
    LATENT_DIM=64
    # GNN_HIDDEN_DIM = model.get('cvae_gnn_hidden_dim',128)
    GNN_HIDDEN_DIM=128
    # GNN_OUT_DIM = model.get('cvae_gnn_out_dim',64)
    GNN_OUT_DIM=64

    # Init Architecture
    mix_cvae = MixtureOfNodeScoringCVAE(node_feature_dim=NODE_FEATURE_DIM, gnn_hidden=GNN_HIDDEN_DIM, 
                                        gnn_out=GNN_OUT_DIM,
                condition_dim=CONDITION_DIM, num_experts=NUM_EXPERTS, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(device)
    policy = NodeScoringPolicy(node_emb_dim=64, condition_dim=70, latent_dim=64, hidden_dim=256).to(device)
    pretrained_gnn = GraphEncoder(in_dim=6, hidden_dim=128, out_dim=64).to(device)
    att_pool = AttentionPooling(in_dim=64).to(device)
    policy = NodeScoringPolicy(node_emb_dim=198, condition_dim=0, latent_dim=64, hidden_dim=256).to(device)


    

    # Load State Dicts
    mix_cvae.load_state_dict(model['mix_cvae'])
    policy.load_state_dict(model['policy'])
    pretrained_gnn.load_state_dict(model['pretrained_gnn'])
    att_pool.load_state_dict(model['att_pool'])
    policy.load_state_dict(model['policy'])
    
    # Generate test graphs
    import random
    test_graphs = []
    dataset_paths = {
        # 'Epinions': '/home/dinh.nguyenthi/Hephaetus-Sup/data/soc-Epinions1.txt',      # 10.9K - Tier 1
        'Email-Eu': '/home/dinh.nguyenthi/Hephaetus-Sup/data/email-Eu-core.txt',  
         'Gnutella4': '/home/dinh.nguyenthi/Hephaetus-Sup/data/p2p-Gnutella04.txt',                # 80.5K - Tier 2
        # 'Google': '/path/to/web-Google.txt',             # 876K - Tier 2
        # 'Skitter': '/path/to/as-Skitter.txt',            # 1.7M - Tier 3
        'Ca-Hep': '/home/dinh.nguyenthi/Hephaetus-Sup/data/ca-HepTh.txt',           # 2.4M - Tier 3
        'Wiki-Vote': '/home/dinh.nguyenthi/Hephaetus-Sup/data/wiki-Vote.txt',  
    }

    for name, path in dataset_paths.items():
        if not os.path.exists(path):
            print(f"⚠️ Missing file: {path}")
            continue

        G = load_snap_graph(path, directed=False)
        
        test_graphs.append(G)

    K=200

    
    # ============================================
    # OPTION 1: Test individual methods
    # ============================================
    
    # Test DAK_N
    # results_dak_n = test_dak_n_baseline(test_graphs, device='cuda')
    
    # # Test without policy
    # results_without = test_model_without_policy(
    #     test_graphs, mix_cvae, pretrained_gnn, att_pool,
    #     num_samples=100, device='cuda'
    # )
    
    # # Test with policy
    # results_with = test_model_with_policy(
    #     test_graphs, mix_cvae, policy, pretrained_gnn, att_pool,
    #     num_samples=100, device='cuda'
    # )
    
    # ============================================
    # OPTION 2: Compare all methods at once (RECOMMENDED)
    # ============================================
    
    compare_all_methods(
        test_graphs,K, mix_cvae, policy, pretrained_gnn, att_pool,
        num_samples=100, device='cuda'
    )