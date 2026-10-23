// Stokes-Fenwick: dynamic circulation queries on a planar grid of faces.
//   Flow f is a 1-chain on edges of an H x W face grid (int64 so results are exact).
//   curl(F) = <f, boundary(F)>.  Circulation of f around the boundary of a face
//   rectangle R equals sum_{F in R} curl(F)  (discrete Stokes).
// Three query implementations are compared:
//   area   : sum curl over all faces of R         O(|R|)
//   bound  : walk the boundary of R               O(perimeter)
//   bit    : 2-D Fenwick tree over curl values    O(log^2 n) query, O(log^2 n) update
#include <bits/stdc++.h>
using namespace std;
typedef long long ll;

struct Grid {
    int H, W;
    vector<ll> h, v;                 // h[r*(W)+c]: (H+1) x W ; v[r*(W+1)+c]: H x (W+1)
    vector<ll> curl;                 // H x W
    vector<ll> bit;                  // (H+1) x (W+1)
    Grid(int H_, int W_) : H(H_), W(W_), h((size_t)(H_ + 1) * W_, 0), v((size_t)H_ * (W_ + 1), 0),
                           curl((size_t)H_ * W_, 0), bit((size_t)(H_ + 1) * (W_ + 1), 0) {}
    ll& hh(int r, int c) { return h[(size_t)r * W + c]; }
    ll& vv(int r, int c) { return v[(size_t)r * (W + 1) + c]; }
    void bitAdd(int r, int c, ll d) {
        for (int i = r + 1; i <= H; i += i & -i)
            for (int j = c + 1; j <= W; j += j & -j) bit[(size_t)i * (W + 1) + j] += d;
    }
    ll bitPrefix(int r, int c) const {   // sum over faces [0,r) x [0,c)
        ll s = 0;
        for (int i = r; i > 0; i -= i & -i)
            for (int j = c; j > 0; j -= j & -j) s += bit[(size_t)i * (W + 1) + j];
        return s;
    }
    ll bitQuery(int r0, int r1, int c0, int c1) const {
        return bitPrefix(r1, c1) - bitPrefix(r0, c1) - bitPrefix(r1, c0) + bitPrefix(r0, c0);
    }
    void faceAdd(int r, int c, ll d) { curl[(size_t)r * W + c] += d; bitAdd(r, c, d); }
    // face (r,c) boundary: h[r][c] (+), v[r][c+1] (+), h[r+1][c] (-), v[r][c] (-)
    void addH(int r, int c, ll d) {
        hh(r, c) += d;
        if (r < H) faceAdd(r, c, +d);
        if (r > 0) faceAdd(r - 1, c, -d);
    }
    void addV(int r, int c, ll d) {
        vv(r, c) += d;
        if (c < W) faceAdd(r, c, -d);
        if (c > 0) faceAdd(r, c - 1, +d);
    }
    ll areaQuery(int r0, int r1, int c0, int c1) const {
        ll s = 0;
        for (int r = r0; r < r1; r++)
            for (int c = c0; c < c1; c++) s += curl[(size_t)r * W + c];
        return s;
    }
    ll boundaryQuery(int r0, int r1, int c0, int c1) {
        ll s = 0;
        for (int c = c0; c < c1; c++) s += hh(r0, c) - hh(r1, c);
        for (int r = r0; r < r1; r++) s += vv(r, c1) - vv(r, c0);
        return s;
    }
};

static double now() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    mt19937_64 rng(12345);
    printf("n_faces_side,query_side,t_area_us,t_boundary_us,t_bit_us,t_update_us,t_update_naive_us,mismatches\n");
    for (int N : {128, 256, 512, 1024, 2048}) {
        Grid g(N, N);
        // random initial flow in [-50,50]
        for (int r = 0; r <= N; r++) for (int c = 0; c < N; c++) g.addH(r, c, (ll)(rng() % 101) - 50);
        for (int r = 0; r < N; r++) for (int c = 0; c <= N; c++) g.addV(r, c, (ll)(rng() % 101) - 50);
        for (int s : {N / 8, N / 2}) {
            int Q = 2000;
            vector<array<int, 4>> qs(Q);
            for (auto& q : qs) {
                int r0 = rng() % (N - s + 1), c0 = rng() % (N - s + 1);
                q = {r0, r0 + s, c0, c0 + s};
            }
            int mism = 0;
            volatile ll sink = 0;
            double t = now();
            int QA = (s > N / 4) ? 50 : 500;
            for (int i = 0; i < QA; i++) sink += g.areaQuery(qs[i][0], qs[i][1], qs[i][2], qs[i][3]);
            double tarea = (now() - t) / QA * 1e6;
            t = now();
            for (int i = 0; i < Q; i++) sink += g.boundaryQuery(qs[i][0], qs[i][1], qs[i][2], qs[i][3]);
            double tbnd = (now() - t) / Q * 1e6;
            t = now();
            for (int i = 0; i < Q; i++) sink += g.bitQuery(qs[i][0], qs[i][1], qs[i][2], qs[i][3]);
            double tbit = (now() - t) / Q * 1e6;
            // updates (BIT maintained) vs naive curl-array-only update
            int U = 200000;
            t = now();
            for (int i = 0; i < U; i++) {
                int r = rng() % (N + 1), c = rng() % N;
                g.addH(r, c, (ll)(rng() % 7) - 3);
            }
            double tup = (now() - t) / U * 1e6;
            vector<ll> raw(g.h.size(), 0);
            t = now();
            for (int i = 0; i < U; i++) {
                int r = rng() % (N + 1), c = rng() % N;
                raw[(size_t)r * N + c] += (ll)(rng() % 7) - 3;   // raw store; no curl maintenance
            }
            double tupn = (now() - t) / U * 1e6;
            sink += raw[0];
            // exactness of all three query types AFTER the dynamic updates
            for (int i = 0; i < 300; i++) {
                auto q = qs[i];
                ll a = g.areaQuery(q[0], q[1], q[2], q[3]);
                ll b = g.boundaryQuery(q[0], q[1], q[2], q[3]);
                ll c = g.bitQuery(q[0], q[1], q[2], q[3]);
                if (a != b || b != c) mism++;
            }
            printf("%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n", N, s, tarea, tbnd, tbit, tup, tupn, mism);
            fflush(stdout);
        }
    }
    return 0;
}
