# gnn_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import numpy as np
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.loader import DataLoader
from multiprocessing import Pool, cpu_count
from torch.cuda.amp import autocast, GradScaler

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------
# GraphEncoder (returns node embeddings)
# ---------------------------
class GraphEncoder(nn.Module):
    def __init__(self, in_dim=6, hidden_dim=128, out_dim=64, n_layers=3, dropout=0.1):
        super().__init__()
        assert n_layers >= 1
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # first conv
        self.convs.append(GCNConv(in_dim, hidden_dim))
        self.bns.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        if n_layers > 1:
            self.convs.append(GCNConv(hidden_dim, out_dim))
            # last layer no batchnorm (optional)
        else:
            # single layer maps to out_dim
            self.convs[0] = GCNConv(in_dim, out_dim)

        self.dropout = dropout
        # If hidden_dim != out_dim and n_layers>1 we can add a projection head
        if n_layers > 1 and hidden_dim != out_dim:
            self.project = None

    def encode(self, x, edge_index):
        h = x
        n_convs = len(self.convs)
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if i < n_convs - 1:
                # apply BN + nonlinearity
                h = self.bns[i](h)
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h  # (total_nodes, out_dim)

    def forward(self, x, edge_index, batch=None):
        """
        Returns per-node embeddings. If batch provided, user can call global_mean_pool outside.
        """
        return self.encode(x, edge_index)


# ---------------------------
# AttentionPooling (graph pooling)
# ---------------------------
class AttentionPooling(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.Tanh(),
            nn.Linear(in_dim // 2, 1)
        )

    def forward(self, node_emb, batch):
        """
        node_emb: (total_nodes, in_dim)
        batch: batch vector (total_nodes,) mapping nodes -> graph idx
        returns: (num_graphs, in_dim)
        """
        # compute attention logits per node
        logits = self.attn(node_emb).squeeze(-1)  # (total_nodes,)
        # numeric stability
        logits = logits - logits.max()
        # softmax per graph
        # convert to per-graph normalized weights:
        exp = torch.exp(logits)
        # sum per graph
        denom = torch.zeros(batch.max().item() + 1, device=node_emb.device).scatter_add_(
            0, batch, exp
        )
        denom_per_node = denom[batch] + 1e-9
        weights = exp / denom_per_node  # (total_nodes,)

        # weighted sum per graph
        weighted = node_emb * weights.unsqueeze(-1)
        # aggregate
        num_graphs = batch.max().item() + 1
        out = torch.zeros(num_graphs, node_emb.size(-1), device=node_emb.device).scatter_add_(
            0, batch.unsqueeze(-1).expand(-1, node_emb.size(-1)), weighted
        )
        return out  # (num_graphs, in_dim)


# ---------------------------
# Utilities: prepare graph -> PyG Data
# ---------------------------
import torch
import networkx as nx
import numpy as np
from torch_geometric.data import Data
from scipy import sparse

def prepare_graph_data(G: nx.Graph):
    """
    ULTRA-FAST prepare_graph_data (Vectorized).
    Tốc độ: < 1s cho 30k nodes.
    Logic giữ nguyên 100% so với bản gốc nhưng dùng Ma trận thay vì vòng lặp.
    """
    if G.number_of_nodes() == 0:
        raise ValueError("Empty graph")

    # 1. Setup cơ bản
    node_list = sorted(G.nodes())
    num_nodes = len(node_list)
    
    # 2. Tính toán các chỉ số cơ bản (Vectorized)
    # Lấy degree theo đúng thứ tự node_list
    d_dict = dict(G.degree(node_list))
    deg_arr = np.array([d_dict[n] for n in node_list], dtype=np.float32)
    
    # Lấy triangles
    t_dict = nx.triangles(G)
    tri_arr = np.array([t_dict[n] for n in node_list], dtype=np.float32)
    
    # 3. Tính Clustering Coefficient bằng công thức (Thay thế nx.clustering chậm chạp)
    # C_i = 2 * T_i / (k_i * (k_i - 1))
    denom = deg_arr * (deg_arr - 1)
    # Xử lý chia cho 0: Những chỗ denom != 0 thì chia, còn lại gán 0
    clustering = np.zeros_like(deg_arr)
    mask = denom > 0
    clustering[mask] = (2 * tri_arr[mask]) / denom[mask]
    
    # 4. Tính Statistics (Mean/Std)
    deg_mean = deg_arr.mean()
    deg_std = deg_arr.std() + 1e-9
    tri_mean = tri_arr.mean()
    tri_std = tri_arr.std() + 1e-9
    total_triangles = tri_arr.sum()
    avg_deg = deg_mean

    # 5. FEATURE 1: Z-score Normalization
    deg_norm = np.clip((deg_arr - deg_mean) / deg_std, -3, 3) / 3.0
    tri_norm = np.clip((tri_arr - tri_mean) / tri_std, -3, 3) / 3.0
    
    # 6. FEATURE 2: Clustering (Đã tính ở bước 3)
    cl_norm = clustering
    
    # 7. FEATURE 3: Relative Degree (Tối ưu bằng Ma trận kề)
    # Thay vì loop từng neighbor, ta dùng phép nhân ma trận: A @ D
    # A là ma trận kề, D là vector bậc. Kết quả là tổng bậc hàng xóm.
    adj_mat = nx.to_scipy_sparse_array(G, nodelist=node_list, format='csr')
    neighbor_deg_sum = adj_mat.dot(deg_arr) # Tổng bậc của hàng xóm
    
    # neighbor_mean = sum / count (count chính là degree của node đó)
    neighbor_mean = np.zeros_like(deg_arr)
    mask_nb = deg_arr > 0
    neighbor_mean[mask_nb] = neighbor_deg_sum[mask_nb] / deg_arr[mask_nb]
    
    relative_deg = np.zeros_like(deg_arr)
    mask_rel = neighbor_mean > 0
    relative_deg[mask_rel] = deg_arr[mask_rel] / (neighbor_mean[mask_rel] + 1e-9)
    relative_deg = np.clip(relative_deg, 0, 3.0) / 3.0
    core_dict = nx.core_number(G)
    core_arr = np.array([core_dict[n] for n in node_list], dtype=np.float32)
    core_norm = core_arr / (core_arr.max() + 1e-9)
    
    # 8. FEATURE 4: Global Percentile (Fix lỗi O(N^2))
    # Dùng argsort để tính rank trong O(N log N) thay vì O(N^2)
    # argsort 2 lần sẽ ra rank (thứ hạng)
    # temp_argsort = np.argsort(deg_arr)
    # ranks = np.empty_like(temp_argsort)
    # ranks[temp_argsort] = np.arange(len(deg_arr))
    # deg_percentile = ranks / (len(deg_arr) - 1 + 1e-9)
    pr_dict = nx.pagerank(G, max_iter=50)
    pr_arr = np.array([pr_dict[n] for n in node_list], dtype=np.float32)
    pr_norm = pr_arr / (pr_arr.max() + 1e-9)
    
    # 9. FEATURE 5: Importance
    # importance = (tri_arr / (total_triangles + 1e-9)) + (deg_arr / (num_nodes * avg_deg + 1e-9))
    # importance = np.clip(importance, 0, 1.0)
    # ego_density = np.zeros_like(deg_arr)
    # for idx, n in enumerate(node_list):
    #     neighbors = list(G.neighbors(n))
    #     if len(neighbors) > 1:
    #         ego_subgraph = G.subgraph(neighbors)
    #         ego_density[idx] = nx.density(ego_subgraph)

    # 10. Đóng gói thành Tensor
    # Stack các feature lại: (N, 6)
    x_np = np.stack([
        deg_norm,      # [1] Degree
        tri_norm,      # [2] Triangle count ⭐ KEY FEATURE
        cl_norm,       # [3] Clustering coefficient  
        core_norm,     # [4] K-core number
        pr_norm,       # [5] PageRank
        relative_deg    # [6] Ego density
    ], axis=1)
    
    x = torch.tensor(x_np, dtype=torch.float)
    y = torch.tensor(tri_norm.reshape(-1, 1), dtype=torch.float)
    raw_tri = torch.tensor(tri_arr, dtype=torch.float)

    # 11. Edge Index (Tối ưu việc chuyển đổi)
    # adj_mat ở định dạng COO (Coordinate) là nhanh nhất để lấy row, col
    adj_coo = adj_mat.tocoo()
    row = torch.from_numpy(adj_coo.row.astype(np.int64))
    col = torch.from_numpy(adj_coo.col.astype(np.int64))
    edge_index = torch.stack([row, col], dim=0)

    # Tạo Data object
    data = Data(x=x, edge_index=edge_index, y=y)
    data.raw_triangles = raw_tri
    data.node_list = node_list
    
    # Lưu các thông số meta để encode_graph_condition dùng lại
    data.num_nodes_val = G.number_of_nodes()
    data.num_edges_val = G.number_of_edges()
    data.total_tri_val = total_triangles
    
    return data

def _process_single_graph(G):
    """Hàm phụ trợ để chạy song song prepare_graph_data"""
    return prepare_graph_data(G)

# ---------------------------
# Pretraining helper
# ---------------------------
def pretrain_gnn_on_triangles(graphs, epochs=200, batch_size=16, lr=1e-3,
                              in_dim=6, hidden_dim=128, out_dim=64):  # ← in_dim=6 now!
    """
    Pretrain GraphEncoder on node-level triangle regression.
    """
    print(f"🚀 Pretraining on {device} (Scale-Agnostic Mode)")
    print(f"   -> Processing {len(graphs)} graphs using {cpu_count()} CPU cores...")
    
    with Pool(processes=cpu_count()) as pool:
        data_list = pool.map(_process_single_graph, graphs)

    loader = DataLoader(data_list, batch_size=batch_size, shuffle=True, 
                       num_workers=8, pin_memory=True, persistent_workers=True)

    model = GraphEncoder(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim).to(device)
    predictor = nn.Linear(out_dim, 1).to(device)
    
    try:
        model = torch.compile(model)
        print("   -> torch.compile() enabled")
    except:
        pass

    scaler = GradScaler()
    optim = torch.optim.Adam(list(model.parameters()) + list(predictor.parameters()), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    predictor.train()
    
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_nodes = 0
        
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            
            with autocast():
                node_emb = model(batch.x, batch.edge_index, batch.batch)
                preds = predictor(node_emb)
                target = batch.y
                loss = loss_fn(preds, target)

            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            total_loss += loss.item() * preds.size(0)
            total_nodes += preds.size(0)

        if epoch % max(1, epochs // 10) == 0 or epoch <= 5:
            avg = total_loss / max(1, total_nodes)
            print(f"[Pretrain] Epoch {epoch}/{epochs}  avg_node_loss={avg:.6f}")

    model.eval()
    return model


# ---------------------------
# encode_graph_condition: produce condition vector for Mix-CVAE
# ---------------------------
def encode_graph_condition(G: nx.Graph, K: int, pretrained_gnn: GraphEncoder = None, att_pool: AttentionPooling = None, precomputed_data=None):
    """
    Returns 1D torch tensor (float) - condition vector
    - If pretrained_gnn provided, we use it to get graph embedding via AttentionPooling or mean pooling.
    - We also append simple global stats used by your pipeline.
    """
    if precomputed_data is not None:
        data = precomputed_data
    else:
        data = prepare_graph_data(G)
    # compute node features already in data.x
    data = data.to(device)
    if not hasattr(data, "batch") or data.batch is None:
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)

    emb_dim = pretrained_gnn.convs[-1].out_channels if hasattr(pretrained_gnn, 'convs') else 64
    if pretrained_gnn is not None:
        pretrained_gnn.eval()
        with torch.no_grad():
            node_emb = pretrained_gnn(data.x, data.edge_index, getattr(data, "batch", None))
            # if att_pool provided -> use it; else mean_pool
            if att_pool is not None:
                batch_vec = getattr(data, "batch", torch.zeros(node_emb.size(0), dtype=torch.long, device=node_emb.device))
                graph_emb = att_pool(node_emb, batch_vec)  # (batch_size, out_dim) hoặc (out_dim,)
                
                # *** FIX: Đảm bảo chỉ lấy 1 graph embedding ***
                if graph_emb.dim() == 2:  # Nếu có batch dimension
                    graph_emb = graph_emb[0]  # Lấy graph đầu tiên
                elif graph_emb.dim() == 1:  # Đã là 1D
                    pass
                else:
                    graph_emb = graph_emb.squeeze()  # Remove extra dims
            else:
                # Mean pooling cho single graph
                if data.batch is not None and data.batch.max() > 0:
                    # Nếu có nhiều graphs, chỉ lấy graph đầu tiên
                    mask = (data.batch == 0)
                    graph_emb = node_emb[mask].mean(dim=0)
                else:
                    graph_emb = node_emb.mean(dim=0)
    else:
        # fallback: aggregate raw node features (CPU -> to device)
        graph_emb = data.x.mean(dim=0).to(device)

    # *** KIỂM TRA KÍCH THƯỚC ***
    assert graph_emb.dim() == 1, f"graph_emb should be 1D, got shape {graph_emb.shape}"
    
    # global graph stats (normalized)
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    density = nx.density(G)
    degrees = list(dict(G.degree()).values())
    avg_deg = float(np.mean(degrees)) if degrees else 0.0
    triangles = nx.triangles(G)
    total_tri = sum(triangles.values())

    global_feats = torch.tensor([
        np.log1p(n_nodes),           # log(1 + n_nodes) - flexible cho mọi kích thước
        np.log1p(n_edges),           # log(1 + n_edges)
        density,                      # đã nằm trong [0, 1]
        np.log1p(avg_deg),           # log(1 + avg_degree)
        np.log1p(total_tri),         # log(1 + triangles)
        K / (n_nodes + 1e-9) 
    ], dtype=torch.float, device=device)

    # concatenate
    cond = torch.cat([graph_emb.flatten(), global_feats], dim=0)
    
    # *** DEBUG: In ra kích thước để kiểm tra ***
    # print(f"[DEBUG] graph_emb: {graph_emb.shape}, global_feats: {global_feats.shape}, cond: {cond.shape}")
    
    return cond.detach()
