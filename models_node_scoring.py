import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class NodeScoringCVAE(nn.Module):
    """
    CVAE that generates PER-NODE scores using GNN
    Works for ANY graph size!
    """
    def __init__(self, node_feature_dim=6, gnn_hidden=128, gnn_out=64, 
                 condition_dim=70, latent_dim=64, hidden_dim=256):
        super().__init__()
        
        self.node_feature_dim = node_feature_dim
        self.gnn_out_dim = gnn_out
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim
        
        # ========== ENCODER ==========
        # GNN to encode graph structure
        self.encoder_gnn = nn.ModuleList([
            GCNConv(node_feature_dim, gnn_hidden),
            GCNConv(gnn_hidden, gnn_out)
        ])
        self.encoder_bn = nn.BatchNorm1d(gnn_hidden)
        
        # Graph-level encoder (aggregate to latent)
        self.graph_encoder = nn.Sequential(
            nn.Linear(gnn_out + condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        # ========== DECODER ==========
        # Latent to graph-level features
        self.latent_decoder = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, gnn_out)
        )
        
        # Node-level decoder (scores each node)
        self.node_scorer = nn.Sequential(
            nn.Linear(gnn_out * 2, hidden_dim // 2),  # *2 for concat
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # Output [0, 1] probability
        )
    
    def encode_graph(self, x, edge_index, batch):
        """Encode graph to node embeddings using GNN"""
        h = x
        for i, conv in enumerate(self.encoder_gnn):
            h = conv(h, edge_index)
            if i < len(self.encoder_gnn) - 1:
                h = self.encoder_bn(h)
                h = F.relu(h)
                h = F.dropout(h, p=0.1, training=self.training)
        return h  # (total_nodes, gnn_out)
    
    def encode(self, x, edge_index, batch, condition):
        """
        Encode to latent distribution
        x: (total_nodes, node_feature_dim)
        edge_index: (2, num_edges)
        batch: (total_nodes,) - mapping nodes to graphs
        condition: (batch_size, condition_dim)
        """
        # Get node embeddings
        node_emb = self.encode_graph(x, edge_index, batch)
        
        # Aggregate to graph-level
        graph_emb = global_mean_pool(node_emb, batch)  # (batch_size, gnn_out)
        
        # Concatenate with condition
        graph_cond = torch.cat([graph_emb, condition], dim=1)
        
        # Encode to latent
        h = self.graph_encoder(graph_cond)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, condition, node_emb):
        """
        Decode latent to node scores
        z: (batch_size, latent_dim)
        condition: (batch_size, condition_dim)
        node_emb: (total_nodes, gnn_out) - node embeddings from encoder
        batch: (total_nodes,) - mapping nodes to graphs
        """
        # Decode latent to graph-level features
        z_cond = torch.cat([z, condition], dim=1)
        graph_features = self.latent_decoder(z_cond)  # (batch_size, gnn_out)
        
        # Expand graph features to each node
        batch = node_emb.batch if hasattr(node_emb, 'batch') else torch.zeros(node_emb.size(0), dtype=torch.long, device=z.device)
        graph_features_per_node = graph_features[batch]  # (total_nodes, gnn_out)
        
        # Concatenate with node embeddings
        node_input = torch.cat([node_emb, graph_features_per_node], dim=1)
        
        # Score each node
        scores = self.node_scorer(node_input).squeeze(-1)  # (total_nodes,)
        
        return scores
    
    def forward(self, x, edge_index, batch, condition):
        """
        Full forward pass
        Returns: (scores, mu, logvar)
        """
        # Encode
        mu, logvar = self.encode(x, edge_index, batch, condition)
        z = self.reparameterize(mu, logvar)
        
        # Get node embeddings for decoder
        node_emb = self.encode_graph(x, edge_index, batch)
        
        # Decode
        scores = self.decode(z, condition, node_emb)
        
        return scores, mu, logvar
    
    def sample(self, condition, x, edge_index, batch):
        """
        Sample from prior
        """
        # Sample from N(0, I)
        z = torch.randn(condition.size(0), self.latent_dim, device=condition.device)
        
        # Get node embeddings
        node_emb = self.encode_graph(x, edge_index, batch)
        
        # Decode
        scores = self.decode(z, condition, node_emb)
        
        return scores


class MixtureOfNodeScoringCVAE(nn.Module):
    """
    FIXED: Handle batched conditions properly
    """
    def __init__(self, node_feature_dim=6, gnn_hidden=128, gnn_out=64,
                 condition_dim=70, num_experts=3, latent_dim=64, hidden_dim=256):
        super().__init__()
        
        self.num_experts = num_experts
        self.condition_dim = condition_dim
        self.node_feature_dim = node_feature_dim
        self.gnn_hidden=gnn_hidden
        self.gnn_out=gnn_out
        self.latent_dim=latent_dim
        self.hidden_dim=hidden_dim
        
        # Create experts
        self.experts = nn.ModuleList([
            NodeScoringCVAE(node_feature_dim, gnn_hidden, gnn_out, 
                          condition_dim, latent_dim, hidden_dim)
            for _ in range(num_experts)
        ])
        
        # Gating network
        self.gating = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x, edge_index, batch, condition):
        """
        FIXED: Handle condition shape properly
        
        x: (total_nodes, node_feature_dim)
        edge_index: (2, num_edges)
        batch: (total_nodes,) - mapping nodes to graph indices
        condition: Can be:
            - (batch_size, condition_dim) - already batched
            - (total_nodes, condition_dim) - per-node (need to extract per-graph)
            - (condition_dim,) - single graph (need to unsqueeze)
        """
        if not hasattr(self, '_debug_printed'):
            print(f"\n[MixtureOfNodeScoringCVAE Debug]")
            print(f"  x: {x.shape}")
            print(f"  edge_index: {edge_index.shape}")
            print(f"  batch: {batch.shape if batch is not None else None}")
            print(f"  condition (input): {condition.shape}")
            print(f"  Expected condition_dim: {self.condition_dim}")
            self._debug_printed = True
        # ========== FIX CONDITION SHAPE ==========
        if condition.dim() == 1:
            # Single graph: (condition_dim,) → (1, condition_dim)
            condition = condition.unsqueeze(0)
            batch_size = 1
        elif condition.dim() == 2:
            # Check if it's already per-graph or per-node
            if condition.size(0) == x.size(0):
                # Per-node condition: extract one per graph
                batch_size = batch.max().item() + 1
                # Extract first node's condition for each graph
                condition_list = []
                for g_idx in range(batch_size):
                    mask = (batch == g_idx)
                    if mask.any():
                        # Take condition from first node of this graph
                        first_node_idx = mask.nonzero(as_tuple=True)[0][0]
                        condition_list.append(condition[first_node_idx])
                condition = torch.stack(condition_list)  # (batch_size, condition_dim)
            else:
                # Already per-graph: (batch_size, condition_dim)
                batch_size = condition.size(0)
        else:
            raise ValueError(f"Unexpected condition shape: {condition.shape}")
        
        # Verify condition shape
        assert condition.size(1) == self.condition_dim, \
            f"Condition dim mismatch: got {condition.size(1)}, expected {self.condition_dim}"
        
        # ========== GATING ==========
        gating_weights = self.gating(condition)  # (batch_size, num_experts)
        
        # ========== EXPERT FORWARD ==========
        all_scores = []
        all_mus = []
        all_logvars = []
        
        for expert in self.experts:
            scores, mu, logvar = expert(x, edge_index, batch, condition)
            all_scores.append(scores)
            all_mus.append(mu)
            all_logvars.append(logvar)
        
        # ========== WEIGHTED COMBINATION ==========
        # Expand gating weights to match node scores
        batch_tensor = batch if isinstance(batch, torch.Tensor) else \
                      torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        gating_per_node = gating_weights[batch_tensor]  # (total_nodes, num_experts)
        
        # Stack all expert scores
        stacked_scores = torch.stack(all_scores, dim=1)  # (total_nodes, num_experts)
        
        # Weighted sum
        final_scores = (stacked_scores * gating_per_node).sum(dim=1)  # (total_nodes,)
        
        return final_scores, all_mus, all_logvars, gating_weights
    
    def sample(self, condition, x, edge_index, batch, expert_idx=None):
        """
        FIXED: Handle condition shape in sampling
        """
        # Fix condition shape
        if condition.dim() == 1:
            condition = condition.unsqueeze(0)
        elif condition.dim() == 2 and condition.size(0) == x.size(0):
            # Per-node condition: extract per-graph
            batch_size = batch.max().item() + 1
            condition_list = []
            for g_idx in range(batch_size):
                mask = (batch == g_idx)
                if mask.any():
                    first_node_idx = mask.nonzero(as_tuple=True)[0][0]
                    condition_list.append(condition[first_node_idx])
            condition = torch.stack(condition_list)
        
        if expert_idx is not None:
            return self.experts[expert_idx].sample(condition, x, edge_index, batch)
        
        # Sample from all experts and combine
        gating_weights = self.gating(condition)
        
        all_scores = []
        for expert in self.experts:
            scores = expert.sample(condition, x, edge_index, batch)
            all_scores.append(scores)
        
        # Weighted combination
        batch_tensor = batch if isinstance(batch, torch.Tensor) else \
                      torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        gating_per_node = gating_weights[batch_tensor]
        stacked_scores = torch.stack(all_scores, dim=1)
        final_scores = (stacked_scores * gating_per_node).sum(dim=1)
        
        return final_scores
    
    def add_expert(self, freeze_old_experts=False):
        """
        Thêm 1 expert mới và mở rộng Gating Network
        
        Args:
            freeze_old_experts: Nếu True, freeze parameters của experts cũ
        
        Returns:
            new_params: List of new parameters (để add vào optimizer)
        """
        device = next(self.parameters()).device
        
        # 1. Thêm Expert mới
        new_expert = NodeScoringCVAE(
            self.node_feature_dim, 
            self.gnn_hidden,
            self.gnn_out,
            self.condition_dim, 
            self.latent_dim, 
            self.hidden_dim
        ).to(device)
        
        self.experts.append(new_expert)
        old_num_experts = self.num_experts
        self.num_experts += 1
        
        print(f"✅ Added Expert #{self.num_experts}")
        
        # 2. (Optional) Freeze old experts
        if freeze_old_experts:
            for i in range(old_num_experts):
                for param in self.experts[i].parameters():
                    param.requires_grad = False
            print(f"   Frozen {old_num_experts} old experts")
        
        # 3. Rebuild Gating Network
        old_gating = self.gating
        
        # Extract old Linear layer ([-2] = layer trước Softmax)
        old_linear = old_gating[-2]
        in_features = old_linear.in_features
        
        # Create new Linear layer với output mới
        new_linear = torch.nn.Linear(in_features, self.num_experts).to(device)
        
        # Copy weights cho experts cũ (Prevent Catastrophic Forgetting)
        with torch.no_grad():
            # Copy weights & biases của experts cũ
            new_linear.weight[:old_num_experts, :] = old_linear.weight
            new_linear.bias[:old_num_experts] = old_linear.bias
            
            # Initialize weights cho expert mới (small random values)
            torch.nn.init.normal_(new_linear.weight[old_num_experts, :], mean=0, std=0.01)
            
            # Low initial bias → Expert mới ít được chọn (~1% probability)
            new_linear.bias[old_num_experts] = -3.0
        
        # Rebuild Sequential
        self.gating = torch.nn.Sequential(
            old_gating[0],  # nn.Linear(condition_dim, hidden_dim)
            old_gating[1],  # nn.LayerNorm(hidden_dim)
            old_gating[2],  # nn.LeakyReLU(0.2)
            new_linear,     # NEW: nn.Linear(hidden_dim, num_experts)
            torch.nn.Softmax(dim=1)
        )
        
        print(f"✅ Gating Network expanded: {old_num_experts} → {self.num_experts} experts")
        
        # 4. Return new parameters (để caller update optimizer)
        new_params = list(new_expert.parameters()) + list(new_linear.parameters())
        
        print(f"   New parameters: {len(new_params)} tensors")
        print(f"   ⚠️  IMPORTANT: Update optimizer with these params!")
        
        return new_params