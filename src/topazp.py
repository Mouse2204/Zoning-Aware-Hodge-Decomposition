"""
src/topazp.py - Topology-Aware Regionalization Heuristic (TopAZP) & Classical AZP Baseline
Implements:
1. Topological regularization & gate: soft penalty mu_top * sum_i |chi(A_i) - 1| together
   with a local non-increasing Euler-defect gate (forbidding single-vertex swaps that
   increase |chi(A_a) - 1| + |chi(A_b) - 1|).
2. Source-zone connectivity preservation via local BFS moves (worst-case O(|V_a| + |E_a|)).
3. Fast O(deg(v)) local Euler characteristic update:
   Delta chi(A_a) = -1 + deg_{E_a}(v) - adj_{F_a}(v) (+ self_loops[v] if present).
4. Objective optimization: min_Z Delta(Z)/E(f) + lambda_bal * BalancePenalty + mu_top * sum_i |chi(A_i)-1|
   with O(|V| + |E|) objective recomputation per admissible move.
5. ClassicalAZPOptimizer: controlled AZP-style nodal-potential homogeneity baseline (mu_top = 0).
"""
import numpy as np
import scipy.sparse as sp
from collections import deque
from src.complex import adjacency, components
from src.quotient import relabel, zones_contractible, quotient
from src.certificates import compute_certificates


def local_euler_delta(v, src_zone, dst_zone, lab, neighbors, node_faces, face_nodes, self_loops=None):
    """
    Computes the local change in Euler characteristic if vertex v is moved from src_zone to dst_zone.
    Delta chi(A_src) = -1 + deg_{E_src}(v) - adj_{F_src}(v) (+ self_loops[v] for u==v 1-cells)
    Delta chi(A_dst) = +1 - deg_{E_dst}(v) + adj_{F_dst}(v) (- self_loops[v] for u==v 1-cells)
    """
    # Incident edges (neighbors excludes self-loops so deg counts distinct-endpoint incident edges)
    v_nbrs = neighbors[v]
    deg_src = sum(1 for u in v_nbrs if lab[u] == src_zone)
    deg_dst = sum(1 for u in v_nbrs if lab[u] == dst_zone)
    sl_v = int(self_loops[v]) if self_loops is not None else 0

    # Incident faces
    adj_src = 0
    adj_dst = 0
    for fid in node_faces[v]:
        fnodes = face_nodes[fid]
        # Check if all other nodes in face belong to src_zone
        if all(lab[u] == src_zone for u in fnodes if u != v):
            adj_src += 1
        if all(lab[u] == dst_zone for u in fnodes if u != v):
            adj_dst += 1

    delta_chi_src = -1 + deg_src + sl_v - adj_src
    delta_chi_dst = 1 - deg_dst - sl_v + adj_dst
    return delta_chi_src, delta_chi_dst


def is_locally_connected(v, zone, lab, neighbors):
    """
    Checks whether removing v from zone leaves the remaining zone nodes locally connected.
    """
    zone_nbrs = [u for u in neighbors[v] if lab[u] == zone]
    if len(zone_nbrs) <= 1:
        return True
    
    # Simple BFS among zone neighbors through the zone
    target = zone_nbrs[0]
    visited = {target}
    queue = deque([target])
    
    # We only need to check if all zone_nbrs are mutually reachable
    # Full BFS through the zone until all zone neighbors of v are reached
    to_reach = set(zone_nbrs[1:])
    while queue and to_reach:
        curr = queue.popleft()
        for nxt in neighbors[curr]:
            if nxt != v and lab[nxt] == zone and nxt not in visited:
                visited.add(nxt)
                if nxt in to_reach:
                    to_reach.remove(nxt)
                queue.append(nxt)
                
    return len(to_reach) == 0


from src.hodge import hodge


class TopAZPOptimizer:
    """
    Topology-Aware Regionalization Heuristic (TopAZP).
    Optimizes partition Z = {V_1, ..., V_m} to minimize potential fluctuation certificate Delta(Z)
    plus size balance and Euler-defect penalty while checking source-zone contiguity and forbidding
    single-node moves that increase local Euler defect |chi(A_a)-1| + |chi(A_b)-1| (non-increasing defect gate).
    """
    def __init__(self, K, f, m_target=25, lambda_bal=0.05, mu_topo=0.05, hard_gate=True, flow_dict=None):
        self.K = K
        self.f = f
        self.m_target = m_target
        self.lambda_bal = float(lambda_bal)
        self.mu_topo = float(mu_topo)
        self.hard_gate = bool(hard_gate)
        
        # Precompute fine Hodge potentials
        if flow_dict is not None:
            self.flow_dict = flow_dict
            self.g = flow_dict["g"]
            self.phi = flow_dict["phi"]
        else:
            g, c, h, phi = hodge(K.d1, K.d2, f)
            self.flow_dict = dict(f=f, g=g, c=c, h=h, phi=phi, z=f - g)
            self.g = g
            self.phi = phi
        # Normalize Delta(Z) by gradient flow energy E(f) := ||g||^2 (Section 2.2)
        self.E_f = max(float(self.g @ self.g), 1e-12)
            
        # Precompute unique neighbor lookup (excluding self-loops, for BFS contiguity) and
        # multigraph incident neighbor list (preserving parallel edges for Euler updates)
        A = adjacency(K)
        self.neighbors = [
            [int(j) for j in A.indices[A.indptr[i]:A.indptr[i+1]] if int(j) != i]
            for i in range(K.V)
        ]
        self.incident_nbrs = [[] for _ in range(K.V)]
        self.self_loops = np.zeros(K.V, dtype=int)
        for eu, ev in K.edges:
            iu, iv = int(eu), int(ev)
            if iu == iv:
                self.self_loops[iu] += 1
            else:
                self.incident_nbrs[iu].append(iv)
                self.incident_nbrs[iv].append(iu)
        
        # Precompute face-node map
        self.node_faces = [[] for _ in range(K.V)]
        self.face_nodes = []
        if hasattr(K, 'faces') and K.faces is not None and len(K.faces) > 0:
            for fid, face in enumerate(K.faces):
                self.face_nodes.append(list(face))
                for v in face:
                    self.node_faces[v].append(fid)
        else:
            # Build from d2
            d2_csc = K.d2.tocsc()
            for fid in range(K.F):
                e_indices = d2_csc.indices[d2_csc.indptr[fid]:d2_csc.indptr[fid+1]]
                fnodes = set()
                for eid in e_indices:
                    fnodes.add(K.edges[eid, 0])
                    fnodes.add(K.edges[eid, 1])
                fnlist = list(fnodes)
                self.face_nodes.append(fnlist)
                for v in fnlist:
                    self.node_faces[v].append(fid)

    def initialize_seeds(self, rng=None):
        """
        Initializes connected seed regions using multi-source breadth-first tree growing.
        """
        if rng is None:
            rng = np.random.default_rng(42)
            
        V = self.K.V
        m = self.m_target
        # Select seeds spread across the network
        seeds = rng.choice(V, size=m, replace=False)
        lab = -np.ones(V, int)
        dq = deque()
        for i, s in enumerate(seeds):
            lab[s] = i
            dq.append(s)
            
        while dq:
            curr = dq.popleft()
            for nxt in self.neighbors[curr]:
                if lab[nxt] < 0:
                    lab[nxt] = lab[curr]
                    dq.append(nxt)
                    
        return relabel(lab)

    def evaluate_cost(self, lab):
        """
        Computes zone-mean potentials and Delta(Z) over (V, E) in O(|V| + |E|):
        Delta(Z) = sum_{e in E_cross} (g(e) - (ubar_{v2} - ubar_{v1}))^2
        """
        m = int(lab.max()) + 1
        counts = np.bincount(lab, minlength=m)
        phi_sum = np.bincount(lab, weights=self.phi, minlength=m)
        ubar = np.zeros(m)
        nonzero = counts > 0
        ubar[nonzero] = phi_sum[nonzero] / counts[nonzero]
        
        u, v = self.K.edges[:, 0], self.K.edges[:, 1]
        cross = lab[u] != lab[v]
        if not np.any(cross):
            delta_val = 0.0
        else:
            gu = ubar[lab[v[cross]]] - ubar[lab[u[cross]]]
            delta_val = float(np.sum((self.g[cross] - gu) ** 2))
            
        target_size = len(lab) / m
        delta_norm = delta_val / self.E_f
        bal_cost = self.lambda_bal * float(np.mean((counts / target_size - 1.0) ** 2))
        return delta_norm, bal_cost, delta_norm + bal_cost

    def optimize(self, initial_lab, max_iter=120, temp_init=5e-4, cooling=0.96, verbose=True):
        """
        Runs Simulated Annealing local swap search with dimensionless objective:
            J(Z) = Delta(Z) / E(f) + lambda_bal * mean((|V_i|/nbar - 1)^2) + mu_topo * sum |chi(A_i)-1|.
        When mu_topo > 0, the Local Euler Gate additionally forbids moves that increase topological defect.
        """
        lab = initial_lab.copy()
        best_lab = lab.copy()
        
        # Calculate initial score
        delta_init, bal_init, best_cost = self.evaluate_cost(lab)
        curr_cost = best_cost
        
        T = temp_init
        accepted_moves = 0
        total_proposals = 0
        
        # Precompute zone Euler characteristics
        m = int(lab.max()) + 1
        zone_chi = np.zeros(m, int)
        for i in range(m):
            v_i = (lab == i).sum()
            internal_e = (lab[self.K.edges[:, 0]] == i) & (lab[self.K.edges[:, 1]] == i)
            e_i = internal_e.sum()
            f_i = sum(1 for fnodes in self.face_nodes if all(lab[u] == i for u in fnodes))
            zone_chi[i] = v_i - e_i + f_i

        mu_topo = self.mu_topo
        enforce_hard_gate = self.hard_gate and (mu_topo > 0.0)
        topo_cost = mu_topo * float(np.sum(np.abs(zone_chi - 1)))
        best_cost = best_cost + topo_cost
        curr_cost = best_cost

        for it in range(max_iter):
            # Find boundary nodes (nodes with at least one neighbor in a different zone)
            boundary_nodes = [v for v in range(self.K.V) if any(lab[u] != lab[v] for u in self.neighbors[v])]
            np.random.shuffle(boundary_nodes)
            
            improved_in_epoch = False
            for v in boundary_nodes[:min(len(boundary_nodes), 80)]:
                src_z = lab[v]
                if (lab == src_z).sum() <= 2:
                    continue  # Do not extinguish a zone
                    
                # Candidate destination zones
                adj_zones = list({lab[u] for u in self.neighbors[v] if lab[u] != src_z})
                for dst_z in adj_zones:
                    total_proposals += 1
                    
                    # 1. Local Euler Gate (uses incident_nbrs to preserve parallel-edge multiplicity)
                    d_src, d_dst = local_euler_delta(
                        v, src_z, dst_z, lab, self.incident_nbrs, self.node_faces, self.face_nodes,
                        self_loops=self.self_loops,
                    )
                    new_src_chi = zone_chi[src_z] + d_src
                    new_dst_chi = zone_chi[dst_z] + d_dst
                    
                    curr_defect = abs(zone_chi[src_z] - 1) + abs(zone_chi[dst_z] - 1)
                    new_defect = abs(new_src_chi - 1) + abs(new_dst_chi - 1)
                    if enforce_hard_gate and new_defect > curr_defect:
                        continue
                            
                    # 2. Local Connectivity Check
                    if not is_locally_connected(v, src_z, lab, self.neighbors):
                        continue
                        
                    # Propose swap
                    lab[v] = dst_z
                    _, _, new_fluct = self.evaluate_cost(lab)
                    
                    delta_topo = mu_topo * (new_defect - curr_defect)
                    new_cost = new_fluct + topo_cost + delta_topo
                    
                    cost_diff = new_cost - curr_cost
                    if cost_diff < 0 or (T > 1e-6 and np.random.rand() < np.exp(-cost_diff / T)):
                        # Accept move
                        curr_cost = new_cost
                        topo_cost += delta_topo
                        zone_chi[src_z] = new_src_chi
                        zone_chi[dst_z] = new_dst_chi
                        accepted_moves += 1
                        improved_in_epoch = True
                        
                        if curr_cost < best_cost:
                            best_cost = curr_cost
                            best_lab = lab.copy()
                        break
                    else:
                        # Reject move
                        lab[v] = src_z

            T *= cooling
            if verbose and (it % 25 == 0 or it == max_iter - 1):
                is_contr, bad_z = zones_contractible(self.K, best_lab)
                d_val, b_val, _ = self.evaluate_cost(best_lab)
                print(f"TopAZP Iter {it:3d} | Temp: {T:.4f} | Cost: {best_cost:.4f} | Delta/Ef: {d_val:.4f} | Bad Zones: {bad_z}/{m} | Contractible: {is_contr}", flush=True)

        return relabel(best_lab)


class ClassicalAZPOptimizer(TopAZPOptimizer):
    """
    Classical contiguity-constrained Automatic Zoning Procedure (AZP) baseline.
    Shares the exact graph adjacency, multi-source BFS seed initialization, simulated
    annealing schedule, boundary sampling, zone-size floor (>2), and connectivity
    checks of TopAZPOptimizer, but optimizes standard within-zone nodal potential
    sum-of-squared errors (SSE) plus zone-size balance without the Euler gate (mu = 0).
    """
    def __init__(self, K, f, m_target=25, lambda_bal=0.05, flow_dict=None):
        super().__init__(K, f, m_target=m_target, lambda_bal=lambda_bal, mu_topo=0.0, flow_dict=flow_dict)
        self.sse_norm_scale = max(float(np.sum((self.phi - np.mean(self.phi)) ** 2)), 1e-12)

    def evaluate_cost(self, lab):
        """
        Computes normalized classical attribute homogeneity objective:
        sum_i sum_{v in V_i} (phi_v - ubar_i)^2 / SSE_total + lambda_bal * mean((|V_i|/nbar - 1)^2)
        """
        m = int(lab.max()) + 1
        counts = np.bincount(lab, minlength=m)
        phi_sum = np.bincount(lab, weights=self.phi, minlength=m)
        ubar = np.zeros(m)
        nonzero = counts > 0
        ubar[nonzero] = phi_sum[nonzero] / counts[nonzero]

        sse = float(np.sum((self.phi - ubar[lab]) ** 2))
        sse_norm = sse / self.sse_norm_scale
        target_size = len(lab) / m
        bal_cost = self.lambda_bal * float(np.mean((counts / target_size - 1.0) ** 2))
        return sse_norm, bal_cost, sse_norm + bal_cost

    def optimize(self, initial_lab, max_iter=120, temp_init=5e-4, cooling=0.96, verbose=False):
        """
        Runs Simulated Annealing local swap search with contiguity preservation only (no Euler gate).
        """
        lab = initial_lab.copy()
        best_lab = lab.copy()
        _, _, best_cost = self.evaluate_cost(lab)
        curr_cost = best_cost
        T = temp_init

        for it in range(max_iter):
            boundary_nodes = [v for v in range(self.K.V) if any(lab[u] != lab[v] for u in self.neighbors[v])]
            np.random.shuffle(boundary_nodes)

            for v in boundary_nodes[:min(len(boundary_nodes), 80)]:
                src_z = lab[v]
                if (lab == src_z).sum() <= 2:
                    continue

                adj_zones = list({lab[u] for u in self.neighbors[v] if lab[u] != src_z})
                for dst_z in adj_zones:
                    if not is_locally_connected(v, src_z, lab, self.neighbors):
                        continue

                    lab[v] = dst_z
                    _, _, new_cost = self.evaluate_cost(lab)
                    cost_diff = new_cost - curr_cost
                    if cost_diff < 0 or (T > 1e-6 and np.random.rand() < np.exp(-cost_diff / T)):
                        curr_cost = new_cost
                        if curr_cost < best_cost:
                            best_cost = curr_cost
                            best_lab = lab.copy()
                        break
                    else:
                        lab[v] = src_z

            T *= cooling
            if verbose and (it % 25 == 0 or it == max_iter - 1):
                is_contr, bad_z = zones_contractible(self.K, best_lab)
                sse_val, _, _ = self.evaluate_cost(best_lab)
                m_curr = int(best_lab.max()) + 1
                print(f"ClassicalAZP Iter {it:3d} | Temp: {T:.4f} | SSE: {sse_val:.2f} | Bad Zones: {bad_z}/{m_curr} | Contractible: {is_contr}", flush=True)

        return relabel(best_lab)
