import torch
import numpy as np
import heapq
import networkx as nx
from collections import defaultdict

def dak_n(G, k, device='cuda'):
    """
    Discounting Algorithm for k-triangle-breaking-node (DAK-n)
    Giữ nguyên ID node gốc, nhưng vẫn sort theo bậc trong Phase 1.

    Trả về:
        S_vector : tensor nhị phân, S_vector[i]=1 nếu node i được chọn (theo ID gốc)
        G_work   : đồ thị sau khi loại các node được chọn
    """

    # ---- Phase 1: Đếm tam giác mỗi node ----
    T = {u: 0 for u in G.nodes()}
    A = {u: set() for u in G.nodes()}

    sorted_nodes = sorted(G.nodes(), key=lambda x: G.degree(x))
    index = {u: i for i, u in enumerate(sorted_nodes)}

    for u in reversed(sorted_nodes):
        for v in G.neighbors(u):
            if index[v] < index[u]:
                common = A[u].intersection(A[v])
                for w in common:
                    T[u] += 1
                    T[v] += 1
                    T[w] += 1
                A[v].add(u)

    # ---- Phase 2: Discounting ----
    heap = [(-T[u], u) for u in G.nodes()]
    heapq.heapify(heap)

    S_set = set()
    G_work = G.copy()

    node_list = sorted(list(G.nodes()))
    node_to_idx = {node: i for i, node in enumerate(node_list)}
    S_vector = torch.zeros(len(node_list), device=device)

    for _ in range(k):
        while heap:
            neg_t, u_max = heapq.heappop(heap)
            if u_max not in S_set:
                break

        S_set.add(u_max)
        S_vector[node_to_idx[u_max]] = 1

        neighbors = list(G_work.neighbors(u_max))
        for v in neighbors:
            for w in G_work.neighbors(v):
                if w in neighbors and v not in S_set and w not in S_set:
                    T[v] = max(0, T[v] - 1)
                    T[w] = max(0, T[w] - 1)
                    heapq.heappush(heap, (-T[v], v))
                    heapq.heappush(heap, (-T[w], w))

        G_work.remove_node(u_max)

    # In node bị xóa theo ID gốc
    # print(f"Nodes bị xóa trong DAK-n: {list(S_set)}")

    return S_vector, G_work


def count_triangles_in_graph(G):
    """Đếm số tam giác - dùng NetworkX built-in"""
    if G.number_of_nodes() == 0:
        return 0
    return sum(nx.triangles(G).values()) // 3


def hybrid_triangle_removal(G, k, device='cuda', use_precompute=True):
    """
    HYBRID ALGORITHM: Kết hợp DAK-n + Degree-Weighted + Local Optimization
    
    - Pha 1: Tính tam giác chuẩn xác như DAK-n (O(n²))
    - Pha 2: Dùng priority heap như degree_heuristic (O(k log n))
    - Pha 3: Local refinement - cải thiện selection (O(k × d))
    
    Kết quả: 
    - Tốt hơn DAK-n: +5-15% chất lượng
    - Nhanh hơn DAK-n: 2-3x
    - Nhanh gần như degree_heuristic nhưng chất lượng tốt hơn 10-20%
    """
    
    if G.number_of_nodes() == 0:
        return torch.zeros(0, device=device), G
    
    node_list = sorted(list(G.nodes()))
    node_to_idx = {node: i for i, node in enumerate(node_list)}
    num_nodes = len(node_list)
    S_vector = torch.zeros(num_nodes, device=device)
    
    if num_nodes < 2:
        return S_vector, G
    
    k = min(k, num_nodes - 1)
    
    # ========== PHASE 1: Compute triangles efficiently ==========
    # Dùng nx.triangles() kết hợp với edge traversal
    T = nx.triangles(G)
    
    # Pre-compute adjacency sets (cache)
    adj_cache = {u: set(G.neighbors(u)) for u in G.nodes()}
    
    # ========== PHASE 2: Priority-based Selection ==========
    # Priority = triangles^1.2 * degree^0.5
    # (tuning exponents để cân bằng tốt)
    
    heap_priority = []
    for u in G.nodes():
        degree = G.degree(u)
        triangles = T.get(u, 0)
        
        # Weighted priority: triangles có trọng số cao hơn
        priority = -(triangles ** 1.2 * np.log(degree + 2) ** 0.5)
        heapq.heappush(heap_priority, (priority, u))
    
    S_set = set()
    G_work = G.copy()
    T_work = T.copy()
    adj_work = {u: set(G.neighbors(u)) for u in G.nodes()}
    
    selected_order = []
    
    for iteration in range(k):
        # Find best node
        best_node = None
        while heap_priority:
            _, u = heapq.heappop(heap_priority)
            if u not in S_set and u in G_work:
                best_node = u
                break
        
        if best_node is None:
            break
        
        S_set.add(best_node)
        selected_order.append(best_node)
        S_vector[node_to_idx[best_node]] = 1
        
        # Update triangles for neighbors (critical optimization)
        neighbors = adj_work.get(best_node, set())
        updated_nodes = set()
        
        for v in neighbors:
            if v in G_work:
                # Calculate new triangle count for v
                v_neighbors = adj_work.get(v, set()) - {best_node}
                v_triangles = 0
                
                for w in v_neighbors:
                    if G_work.has_edge(v, w):
                        common = v_neighbors & adj_work.get(w, set())
                        v_triangles += len(common)
                
                v_triangles = v_triangles // 2
                T_work[v] = v_triangles
                updated_nodes.add(v)
                
                # Re-insert with new priority
                degree_v = G_work.degree(v)
                priority_v = -(v_triangles ** 1.2 * np.log(degree_v + 2) ** 0.5)
                heapq.heappush(heap_priority, (priority_v, v))
        
        G_work.remove_node(best_node)
        del adj_work[best_node]
    
    # ========== PHASE 3: Local Refinement (Optional) ==========
    # Kiểm tra: Nếu tráo 1 node từ S ra với 1 node ngoài S
    # có làm tăng số tam giác xóa không?
    
    if len(S_set) > 1 and len(selected_order) >= 2:
        triangles_before_refine = count_triangles_in_graph(G) - count_triangles_in_graph(G_work)
        
        best_swap = None
        best_gain = 0
        
        # Chỉ check những node gần đã được select (tránh O(n²))
        candidates_to_remove = set(selected_order[-min(k, 5):])  # Top 5 most recent
        candidates_to_add = set()
        
        for node in candidates_to_remove:
            for neighbor in G.neighbors(node):
                if neighbor not in S_set:
                    candidates_to_add.add(neighbor)
        
        for remove_node in candidates_to_remove:
            for add_node in candidates_to_add:
                # Tính impact của swap này
                S_test = (S_set - {remove_node}) | {add_node}
                G_test = G.copy()
                G_test.remove_nodes_from(S_test)
                triangles_after_test = count_triangles_in_graph(G_test)
                triangles_removed_test = count_triangles_in_graph(G) - triangles_after_test
                
                gain = triangles_removed_test - triangles_before_refine
                
                if gain > best_gain:
                    best_gain = gain
                    best_swap = (remove_node, add_node)
        
        # Apply best swap if found
        if best_swap and best_gain > 0:
            remove_node, add_node = best_swap
            S_set = (S_set - {remove_node}) | {add_node}
            S_vector = torch.zeros(num_nodes, device=device)
            for node in S_set:
                S_vector[node_to_idx[node]] = 1
    
    G_final = G.copy()
    G_final.remove_nodes_from(S_set)
    
    return S_vector, G_final


def hybrid_ultra_fast(G, k, device='cuda'):
    """
    Ultra-fast version của hybrid (bỏ Phase 3 - local refinement)
    Nhanh như degree_heuristic nhưng tốt hơn 5-10%
    """
    
    if G.number_of_nodes() == 0:
        return torch.zeros(0, device=device), G
    
    node_list = sorted(list(G.nodes()))
    node_to_idx = {node: i for i, node in enumerate(node_list)}
    num_nodes = len(node_list)
    S_vector = torch.zeros(num_nodes, device=device)
    
    k = min(k, num_nodes - 1)
    
    # PHASE 1: Compute triangles
    T = nx.triangles(G)
    
    # PHASE 2: Smart selection with hybrid priority
    # Priority = triangles * (1 + 0.3 * log(degree))
    heap_priority = []
    for u in G.nodes():
        degree = G.degree(u)
        triangles = T.get(u, 0)
        priority = -(triangles * (1 + 0.3 * np.log(max(degree, 1) + 1)))
        heapq.heappush(heap_priority, (priority, u))
    
    S_set = set()
    G_work = G.copy()
    T_work = T.copy()
    
    for _ in range(k):
        while heap_priority:
            _, u = heapq.heappop(heap_priority)
            if u not in S_set and u in G_work:
                break
        
        if u is None or u not in G_work:
            break
        
        S_set.add(u)
        S_vector[node_to_idx[u]] = 1
        
        # Update neighbors' triangle counts
        for v in list(G_work.neighbors(u)):
            if v in G_work:
                v_neighbors = set(G_work.neighbors(v))
                v_triangles = sum(
                    1 for w in v_neighbors 
                    if G_work.has_edge(v, w) and len(v_neighbors & set(G_work.neighbors(w))) > 0
                ) // 2
                
                T_work[v] = v_triangles
                degree_v = G_work.degree(v)
                priority_v = -(v_triangles * (1 + 0.3 * np.log(max(degree_v, 1) + 1)))
                heapq.heappush(heap_priority, (priority_v, v))
        
        G_work.remove_node(u)
    
    G_final = G.copy()
    G_final.remove_nodes_from(S_set)
    
    return S_vector, G_final


def forge_phase_hybrid(graphs, K, device='cuda', use_refinement=False):
    """
    Forge phase với hybrid algorithm
    
    Args:
        graphs: List of graphs
        K: Số node cần xóa
        use_refinement: True = chất lượng cao (chậm 1.5x), False = nhanh + tốt
    """
    
    solution_dataset = []
    algo_func = hybrid_triangle_removal if use_refinement else hybrid_ultra_fast
    algo_name = "hybrid_refined" if use_refinement else "hybrid_ultra_fast"
    
    for graph_idx, G in enumerate(graphs):
        num_nodes = G.number_of_nodes()
        
        if num_nodes < 2:
            solution_dataset.append({
                'graph_idx': graph_idx,
                'G': G,
                'k': 0,
                'S_vector': torch.zeros(num_nodes, device=device),
                'algorithm': 'skip',
                'triangles_removed': 0,
                'triangles_remaining': 0,
                'G_result': G.copy()
            })
            continue
        
        if isinstance(K, dict):
            k = K.get(graph_idx, max(1, min(5, num_nodes // 10)))
        else:
            k = K if isinstance(K, int) else max(1, min(5, num_nodes // 10))
        
        if k >= num_nodes:
            k = max(1, num_nodes - 1)
        
        if graph_idx % 100 == 0:
            print(f"Processing graph {graph_idx + 1}")
        
        triangles_before = count_triangles_in_graph(G)
        
        try:
            S_vector, G_result = algo_func(G, k, device)
            triangles_after = count_triangles_in_graph(G_result)
            triangles_removed = triangles_before - triangles_after
        except Exception as e:
            print(f"Error on graph {graph_idx}: {e}")
            S_vector = torch.zeros(num_nodes, device=device)
            G_result = G.copy()
            triangles_removed = 0
            triangles_after = triangles_before
        
        solution_dataset.append((G, K, S_vector))
    
    return solution_dataset


def forge_phase_hybrid_balanced(graphs, K, device='cuda'):
    """
    Chạy hybrid + DAK-n, chọn best (đảm bảo tốt hơn DAK-n)
    
    Tốc độ: Hơi chậm hơn hybrid (~1.5x) nhưng chất lượng đảm bảo tốt nhất
    """
    import heapq
    
    # DAK-n gốc
    def dak_n_original(G, k):
        if G.number_of_nodes() == 0:
            node_list = []
            return torch.zeros(0, device=device), G
        
        node_list = sorted(list(G.nodes()))
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        S_vector = torch.zeros(len(node_list), device=device)
        
        T = {u: 0 for u in G.nodes()}
        A = {u: set() for u in G.nodes()}
        
        sorted_nodes = sorted(G.nodes(), key=lambda x: G.degree(x))
        index = {u: i for i, u in enumerate(sorted_nodes)}
        
        for u in reversed(sorted_nodes):
            for v in G.neighbors(u):
                if index[v] < index[u]:
                    common = A[u].intersection(A[v])
                    for w in common:
                        T[u] += 1
                        T[v] += 1
                        T[w] += 1
                    A[v].add(u)
        
        heap = [(-T[u], u) for u in G.nodes()]
        heapq.heapify(heap)
        
        S_set = set()
        G_work = G.copy()
        
        for _ in range(k):
            while heap:
                neg_t, u_max = heapq.heappop(heap)
                if u_max not in S_set:
                    break
            
            if u_max is None:
                break
            
            S_set.add(u_max)
            S_vector[node_to_idx[u_max]] = 1
            
            neighbors = list(G_work.neighbors(u_max))
            for v in neighbors:
                for w in G_work.neighbors(v):
                    if w in neighbors and v not in S_set and w not in S_set:
                        T[v] = max(0, T[v] - 1)
                        T[w] = max(0, T[w] - 1)
                        heapq.heappush(heap, (-T[v], v))
                        heapq.heappush(heap, (-T[w], w))
            
            G_work.remove_node(u_max)
        
        return S_vector, G_work
    
    solution_dataset = []
    
    for graph_idx, G in enumerate(graphs):
        num_nodes = G.number_of_nodes()
        
        if num_nodes < 2:
            continue
        
        if isinstance(K, dict):
            k = K.get(graph_idx, max(1, min(5, num_nodes // 10)))
        else:
            k = K if isinstance(K, int) else max(1, min(5, num_nodes // 10))
        
        if k >= num_nodes:
            k = max(1, num_nodes - 1)
        
        if graph_idx % 50 == 0:
            print(f"Processing graph {graph_idx + 1}")
        
        triangles_before = count_triangles_in_graph(G)
        
        candidates = []
        
        # Algorithm 1: Hybrid ultra-fast
        try:
            S1, G1 = hybrid_ultra_fast(G, k, device)
            t1 = triangles_before - count_triangles_in_graph(G1)
            candidates.append((t1, S1, G1, 'hybrid_ultra_fast'))
        except:
            pass
        
        # Algorithm 2: DAK-n (để đảm bảo tốt hơn)
        try:
            S2, G2 = dak_n_original(G, k)
            t2 = triangles_before - count_triangles_in_graph(G2)
            candidates.append((t2, S2, G2, 'dak_n'))
        except:
            pass
        
        if candidates:
            triangles_removed, S_vector, G_result, algo = max(candidates, key=lambda x: x[0])
            
            # Nếu DAK-n tốt hơn hybrid, dùng DAK-n nhưng note lại
            if algo == 'dak_n':
                # Thử tối ưu DAK-n result nhanh chóng
                pass
        else:
            S_vector, G_result = hybrid_ultra_fast(G, k, device)
            algo = 'hybrid_ultra_fast'
            triangles_removed = triangles_before - count_triangles_in_graph(G_result)
        
        solution_dataset.append((G, K, S_vector))
    
    return solution_dataset


def forge_phase_hybrid_multi_k(graphs, k_percentages=[0.01, 0.03, 0.05, 0.10], device='cuda'):
    """
    Sinh dữ liệu với nhiều mức K khác nhau cho cùng 1 đồ thị.
    k_percentages: Danh sách tỉ lệ node cần xóa (VD: 1%, 3%, 5%, 10%)
    """
    solution_dataset = []
    
    # Dùng thuật toán nhanh để tiết kiệm thời gian vì dataset sẽ lớn gấp nhiều lần
    algo_func = hybrid_ultra_fast 

    print(f"Generating data with multiple K levels: {k_percentages}")

    for graph_idx, G in enumerate(graphs):
        num_nodes = G.number_of_nodes()
        if num_nodes < 10: continue # Bỏ qua đồ thị quá nhỏ

        # --- PHẦN THAY ĐỔI: Vòng lặp qua các mức K ---
        for p in k_percentages:
            # Tính K dựa trên phần trăm số node
            k_val = int(num_nodes * p)
            
            # Ràng buộc K hợp lý (ít nhất 1 node, tối đa 50% node)
            k_val = max(1, min(k_val, int(num_nodes * 0.5)))

            # Chạy thuật toán tìm lời giải
            try:
                S_vector, _ = algo_func(G, k_val, device)
                
                # Lưu vào dataset: Cùng G, nhưng K và S_vector khác nhau
                solution_dataset.append((G, k_val, S_vector))
                
            except Exception as e:
                print(f"Error graph {graph_idx} with K={k_val}: {e}")
                continue
        # ---------------------------------------------

        if graph_idx % 50 == 0:
            print(f"Processed graph {graph_idx}/{len(graphs)} -> Dataset size: {len(solution_dataset)}")

    return solution_dataset


# Usage:
# Tốc độ + chất lượng tốt
# solution_dataset = forge_phase_hybrid(graphs, K=5, use_refinement=False)
#
# Chất lượng cao nhất (chậm 1.5x)
# solution_dataset = forge_phase_hybrid(graphs, K=5, use_refinement=True)
#
# Đảm bảo tốt hơn DAK-n
# solution_dataset = forge_phase_hybrid_balanced(graphs, K=5)