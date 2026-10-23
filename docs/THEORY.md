# Theory & Mathematical Foundations

## 1. Cellular Quotient & Chain Map Formulation
A zoning $Z$ is modeled as a partition $V = V_1 \sqcup \dots \sqcup V_m$, where each $V_i$ induces a connected subgraph. The quotient complex $K_Z = K / (A_1, \dots, A_m)$ collapses each zone subcomplex $A_i$ into a single 0-cell (vertex).

Aggregation is modeled by the linear chain operators:
- $P_0 \in \{0, 1\}^{m \times n_0}$: maps vertices to zones.
- $P_1 \in \{0, 1\}^{n_1^Z \times n_1}$: coordinate projection keeping only cross-zone edges $E_\times$.
- $\partial_1^Z$: boundary operator on the quotient 1-cells.
- $\partial_2^Z := (P_1 \partial_2)[:, \text{kept}]$: boundary operator on retained 2-cells.

### Commutation & Conservation Law (Proposition 1)
$$\partial_1^Z P_1 = P_0 \partial_1 \quad \text{and} \quad \partial_1^Z \partial_2^Z = 0$$
This guarantees that for any flow $f$, the net divergence at each zone equals the sum of divergences of its member nodes:
$$\partial_1^Z (P_1 f) = P_0 (\partial_1 f)$$

---

## 2. Topological Preservation & Contractibility Gate (Theorem 1 & Lemma 3)

### Theorem 1 (Topological Invariance)
If every zone subcomplex $A_i$ is **contractible**, the quotient map $K \to K_Z$ is a homotopy equivalence. In particular:
$$\beta_1(K_Z) = \beta_1(K)$$
The map sending harmonic flow $h$ to the homology class $[P_1 h]$ is an isomorphism. No topological holes are created or destroyed!

### Lemma 3 (Euler Characteristic Test - Algorithm 2)
For a connected planar unit-square complex $A_i$, $A_i$ is contractible if and only if:
$$\chi(A_i) = |V_i| - |E_i| + |F_i| = 1$$
This test runs in $O(|E| + |F|)$ time using disjoint-set union (Union-Find) and cell counting.

---

## 3. Energy Sandwich & Certificates (Theorem 2)
Let $E_\times = \sum_{e \in E_\times} g_e^2$ be the gradient energy on boundary edges, and let $\tilde{u} = P_0^\top \bar{\varphi}$ be the piecewise-constant lift of zone-mean potentials $\bar{\varphi}$.

The fluctuation certificate is defined as:
$$\Delta = \sum_{e \in E_\times} \big(g_e - (\partial_1^\top \tilde{u})_e\big)^2$$

### Sandwich Bound
$$E_\times - \Delta \le E_Z \le E_\times$$
Equivalently, the energy lost by zoning satisfies:
$$E_{\text{int}} \le E(f) - E_Z \le E_{\text{int}} + \Delta$$

---

## 4. Spurious Cycle Leakage (Theorem 3)
The lost gradient flow re-appears as a cycle flow at the coarse level:
$$\ell = P_1 g - \Pi_g^Z P_1 g \in \ker \partial_1^Z$$
Bounds:
1. $\|\ell\|^2 = E_\times - E_Z \le \Delta$
2. Harmonic perturbation: $\|h_Z(P_1 f) - h_Z(P_1 z)\| \le \|\ell\| \le \sqrt{\Delta}$
3. Monotonicity: $\|h_Z(P_1 z)\| \le \|P_1 h\| \le \|h\|$
4. Contraction: $\|P_1 f\| \le \|f\|$

---

## 5. Multiscale Galerkin & Dynamic Indexing
- **Galerkin coarse Laplacian (Proposition 2):** $L_0^Z = P_0 L_0 P_0^\top$. For nested zonings: $L_0^{Z'} = R L_0^Z R^\top$.
- **Stokes–Fenwick Index (Proposition 3):** Discrete Stokes theorem allows querying regional circulation $\oint_{\partial R} f = \sum_{F \in R} \text{curl}(F)$ via a 2D Fenwick tree in $O(\log^2 n)$ time with $O(\log^2 n)$ dynamic edge updates.
