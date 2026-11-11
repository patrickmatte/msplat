#define ACCELERATE_NEW_LAPACK 1
#include "pose_solver.hpp"
#include "loaders.hpp"
#include "msplat_c_api.h"

#include <Accelerate/Accelerate.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace posesolver {
namespace {

using json = nlohmann::json;

// Camera: R is the world-to-camera rotation (OpenCV axes: x right, y down, z forward), row-major; C the centre.
struct Cam {
    double R[9];
    double C[3];
    double fx, fy, cx, cy;   // at the matching scale
    double fscale = 1;       // refined focal length = fx * fscale (the lens refocuses: focus breathing)
    std::string path;
};

struct Gray {
    int w = 0, h = 0;
    std::vector<uint8_t> px;
};

inline void mulMV(const double* R, const double* v, double* o) {
    o[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
    o[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
    o[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}
inline void mulMTV(const double* R, const double* v, double* o) {   // R^T v
    o[0] = R[0] * v[0] + R[3] * v[1] + R[6] * v[2];
    o[1] = R[1] * v[0] + R[4] * v[1] + R[7] * v[2];
    o[2] = R[2] * v[0] + R[5] * v[1] + R[8] * v[2];
}
inline void mulMM(const double* A, const double* B, double* o) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            o[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] + A[i * 3 + 1] * B[1 * 3 + j] + A[i * 3 + 2] * B[2 * 3 + j];
}
inline void mulMMT(const double* A, const double* B, double* o) {   // A B^T
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            o[i * 3 + j] = A[i * 3 + 0] * B[j * 3 + 0] + A[i * 3 + 1] * B[j * 3 + 1] + A[i * 3 + 2] * B[j * 3 + 2];
}

// Projects X into camera c. Returns the depth.
inline double projectPoint(const Cam& c, const double* X, double& u, double& v) {
    double d[3] = {X[0] - c.C[0], X[1] - c.C[1], X[2] - c.C[2]}, xc[3];
    mulMV(c.R, d, xc);
    const double z = std::abs(xc[2]) < 1e-9 ? 1e-9 : xc[2];
    u = c.fx * c.fscale * xc[0] / z + c.cx;
    v = c.fy * c.fscale * xc[1] / z + c.cy;
    return xc[2];
}

// Rodrigues: exp of the rotation vector w.
inline void expRot(const double* w, double* R) {
    const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    double a, b;
    if (th < 1e-12) { a = 1; b = 0.5; } else { a = std::sin(th) / th; b = (1 - std::cos(th)) / (th * th); }
    const double K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    double K2[9];
    mulMM(K, K, K2);
    for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0 ? 1.0 : 0.0) + a * K[i] + b * K2[i];
}

// Small rotation vector of a near-identity rotation.
inline void rotVec(const double* M, double* w) {
    w[0] = (M[7] - M[5]) / 2;
    w[1] = (M[2] - M[6]) / 2;
    w[2] = (M[3] - M[1]) / 2;
}

template <class F>
void parallelFor(int count, int requested, F&& body) {
    const unsigned threads = requested > 0 ? (unsigned)requested : std::max(2u, std::thread::hardware_concurrency());
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; t++)
        pool.emplace_back([&] {
            for (;;) {
                const int i = next++;
                if (i >= count) break;
                body(i);
            }
        });
    for (auto& t : pool) t.join();
}

// ── Images ──────────────────────────────────────────────────────────────────

class ImageCache {
public:
    ImageCache(const std::vector<Cam>& cams, int w, int h, size_t capacity) : cams_(cams), w_(w), h_(h), capacity_(capacity) {}

    std::shared_ptr<Gray> get(int i) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = map_.find(i);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second.second);
                return it->second.first;
            }
        }
        auto g = std::make_shared<Gray>();
        g->w = w_; g->h = h_;
        if (!imreadGray8(cams_[i].path, w_, h_, g->px)) return nullptr;
        std::lock_guard<std::mutex> lock(mutex_);
        if (map_.count(i)) return map_[i].first;
        lru_.push_front(i);
        map_[i] = {g, lru_.begin()};
        while (map_.size() > capacity_) {
            map_.erase(lru_.back());
            lru_.pop_back();
        }
        return g;
    }

private:
    const std::vector<Cam>& cams_;
    int w_, h_;
    size_t capacity_;
    std::mutex mutex_;
    std::list<int> lru_;
    std::unordered_map<int, std::pair<std::shared_ptr<Gray>, std::list<int>::iterator>> map_;
};

inline float sampleBilinear(const Gray& g, double x, double y) {
    x = std::min(std::max(x, 0.0), g.w - 1.001);
    y = std::min(std::max(y, 0.0), g.h - 1.001);
    const int x0 = (int)x, y0 = (int)y;
    const float fx = (float)(x - x0), fy = (float)(y - y0);
    const uint8_t* p = &g.px[(size_t)y0 * g.w + x0];
    const float a = p[0], b = p[1], c = p[g.w], d = p[g.w + 1];
    return ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy) * (1.0f / 255.0f);
}

// ── Corners ─────────────────────────────────────────────────────────────────

void blur(std::vector<float>& a, int w, int h, const std::vector<float>& k) {
    const int r = (int)k.size() / 2;
    std::vector<float> t(a.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float s = 0;
            for (int i = -r; i <= r; i++) {
                int xx = x + i;
                xx = xx < 0 ? -xx : (xx >= w ? 2 * w - 2 - xx : xx);
                s += a[(size_t)y * w + xx] * k[i + r];
            }
            t[(size_t)y * w + x] = s;
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float s = 0;
            for (int i = -r; i <= r; i++) {
                int yy = y + i;
                yy = yy < 0 ? -yy : (yy >= h ? 2 * h - 2 - yy : yy);
                s += t[(size_t)yy * w + x] * k[i + r];
            }
            a[(size_t)y * w + x] = s;
        }
}

// Shi-Tomasi corners spread over a grid of the frame.
void detectCorners(const Gray& g, int count, std::vector<std::array<int, 2>>& out) {
    const int w = g.w, h = g.h;
    std::vector<float> f(g.px.size());
    for (size_t i = 0; i < f.size(); i++) f[i] = g.px[i] * (1.0f / 255.0f);
    std::vector<float> axx((size_t)w * h, 0), axy((size_t)w * h, 0), ayy((size_t)w * h, 0);
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            const float* p = &f[(size_t)y * w + x];
            const float gx = ((p[-w + 1] + 2 * p[1] + p[w + 1]) - (p[-w - 1] + 2 * p[-1] + p[w - 1])) * 0.125f;
            const float gy = ((p[w - 1] + 2 * p[w] + p[w + 1]) - (p[-w - 1] + 2 * p[-w] + p[-w + 1])) * 0.125f;
            const size_t i = (size_t)y * w + x;
            axx[i] = gx * gx; axy[i] = gx * gy; ayy[i] = gy * gy;
        }
    std::vector<float> k(13);
    float ks = 0;
    for (int i = -6; i <= 6; i++) { k[i + 6] = std::exp(-i * i / 8.0f); ks += k[i + 6]; }
    for (auto& v : k) v /= ks;
    blur(axx, w, h, k); blur(axy, w, h, k); blur(ayy, w, h, k);
    std::vector<float> lam((size_t)w * h, 0);
    for (size_t i = 0; i < lam.size(); i++) {
        const float a = axx[i], b = axy[i], c = ayy[i];
        lam[i] = (a + c) / 2 - std::sqrt(((a - c) / 2) * ((a - c) / 2) + b * b);
    }
    const int border = 12;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            if (y < border || y >= h - border || x < border || x >= w - border) lam[(size_t)y * w + x] = 0;
    // 11x11 non-maximum suppression (separable maximum)
    std::vector<float> rowMax(lam.size()), box(lam.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float m = 0;
            for (int i = std::max(0, x - 5); i <= std::min(w - 1, x + 5); i++) m = std::max(m, lam[(size_t)y * w + i]);
            rowMax[(size_t)y * w + x] = m;
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float m = 0;
            for (int i = std::max(0, y - 5); i <= std::min(h - 1, y + 5); i++) m = std::max(m, rowMax[(size_t)i * w + x]);
            box[(size_t)y * w + x] = m;
        }
    struct Cand { float score; int x, y; };
    std::vector<Cand> cands;
    for (int y = border; y < h - border; y++)
        for (int x = border; x < w - border; x++) {
            const size_t i = (size_t)y * w + x;
            if (lam[i] == box[i] && lam[i] > 2e-5f) cands.push_back({lam[i], x, y});
        }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    const int gcols = 12, grows = 9;
    const int per = std::max(1, count / (gcols * grows));
    std::vector<int> used(gcols * grows, 0);
    out.clear();
    for (const auto& c : cands) {
        const int cell = (c.y * grows / h) * gcols + (c.x * gcols / w);
        if (used[cell] < per) { used[cell]++; out.push_back({c.x, c.y}); }
    }
}

// ── Rough depth from the seed cloud ─────────────────────────────────────────

struct DepthMap {
    int gw = 0, gh = 0;
    std::vector<float> z;
    std::vector<uint8_t> dist;   // grid cells to the nearest seed
};

void buildDepthMap(const Cam& cam, const std::vector<float>& seeds, int w, int h, int cell, DepthMap& dm) {
    dm.gw = w / cell; dm.gh = h / cell;
    const float inf = std::numeric_limits<float>::infinity();
    dm.z.assign((size_t)dm.gw * dm.gh, inf);
    const size_t count = seeds.size() / 3;
    for (size_t s = 0; s < count; s++) {
        const double X[3] = {seeds[s * 3], seeds[s * 3 + 1], seeds[s * 3 + 2]};
        double u, v;
        const double z = projectPoint(cam, X, u, v);
        if (z <= 0.2 || z >= 8 || u < 0 || u >= w || v < 0 || v >= h) continue;
        const int cu = std::min((int)(u / cell), dm.gw - 1), cv = std::min((int)(v / cell), dm.gh - 1);
        float& slot = dm.z[(size_t)cv * dm.gw + cu];
        if ((float)z < slot) slot = (float)z;
    }
    dm.dist.assign(dm.z.size(), 0);
    std::vector<float> next;
    for (int it = 1; it <= 12; it++) {
        bool missing = false;
        next = dm.z;
        for (int y = 0; y < dm.gh; y++)
            for (int x = 0; x < dm.gw; x++) {
                const size_t i = (size_t)y * dm.gw + x;
                if (std::isfinite(dm.z[i])) continue;
                float m = inf;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        const int yy = y + dy, xx = x + dx;
                        if (yy < 0 || yy >= dm.gh || xx < 0 || xx >= dm.gw) continue;
                        m = std::min(m, dm.z[(size_t)yy * dm.gw + xx]);
                    }
                if (std::isfinite(m)) { next[i] = m; dm.dist[i] = (uint8_t)it; } else missing = true;
            }
        dm.z.swap(next);
        if (!missing) break;
    }
}

// ── Patch matching ──────────────────────────────────────────────────────────

struct Params {
    int hw, radius, cell;
    int patch() const { return 2 * hw + 1; }
};

struct Match { int kp; int view; float u, v; };

struct ViewResult {
    std::vector<std::array<int, 2>> corner;
    std::vector<std::array<double, 3>> X;     // initial 3D position of each corner
    std::vector<Match> matches;
};

// Integer ZNCC search for template T0 (zero mean, norm tn) in a (2R+1)^2 window around (cx0, cy0) of g.
bool searchNCC(const Params& p, const float* T0, double tn, const Gray& g, int cx0, int cy0,
               int& offX, int& offY, double& best, double& second, std::vector<float>& scratch) {
    const int HW = p.hw, R = p.radius, P = p.patch(), S = 2 * R + 2 * HW + 1, N = 2 * R + 1;
    scratch.resize((size_t)S * S);
    float* reg = scratch.data();
    for (int yy = 0; yy < S; yy++) {
        const int y = std::min(std::max(cy0 - R - HW + yy, 0), g.h - 1);
        for (int xx = 0; xx < S; xx++) {
            const int x = std::min(std::max(cx0 - R - HW + xx, 0), g.w - 1);
            reg[yy * S + xx] = g.px[(size_t)y * g.w + x] * (1.0f / 255.0f);
        }
    }
    // integral images of the region and its square
    std::vector<double> I1((size_t)(S + 1) * (S + 1), 0), I2((size_t)(S + 1) * (S + 1), 0);
    for (int y = 0; y < S; y++) {
        double r1 = 0, r2 = 0;
        for (int x = 0; x < S; x++) {
            const double v = reg[y * S + x];
            r1 += v; r2 += v * v;
            I1[(size_t)(y + 1) * (S + 1) + x + 1] = I1[(size_t)y * (S + 1) + x + 1] + r1;
            I2[(size_t)(y + 1) * (S + 1) + x + 1] = I2[(size_t)y * (S + 1) + x + 1] + r2;
        }
    }
    const double cnt = (double)P * P;
    std::vector<float> ncc((size_t)N * N);
    for (int oy = 0; oy < N; oy++)
        for (int ox = 0; ox < N; ox++) {
            float num = 0;
            for (int a = 0; a < P; a++) {
                const float* r = reg + (oy + a) * S + ox;
                const float* t = T0 + a * P;
                float s = 0;
                for (int b = 0; b < P; b++) s += r[b] * t[b];
                num += s;
            }
            auto box = [&](const std::vector<double>& I) {
                return I[(size_t)(oy + P) * (S + 1) + ox + P] - I[(size_t)oy * (S + 1) + ox + P]
                     - I[(size_t)(oy + P) * (S + 1) + ox] + I[(size_t)oy * (S + 1) + ox];
            };
            const double s1 = box(I1), s2 = box(I2);
            const double var = std::max(s2 - s1 * s1 / cnt, 1e-9);
            ncc[(size_t)oy * N + ox] = (float)(num / (std::sqrt(var) * tn));
        }
    int bi = 0;
    for (int i = 1; i < N * N; i++) if (ncc[i] > ncc[bi]) bi = i;
    const int by = bi / N, bx = bi % N;
    best = ncc[bi];
    second = -1;
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
            if (std::abs(y - by) > 3 || std::abs(x - bx) > 3) second = std::max(second, (double)ncc[(size_t)y * N + x]);
    offX = bx - R; offY = by - R;
    return true;
}

// Sub-pixel translation of the template (normalised, P*P) in g, Gauss-Newton. Returns the ZNCC.
double refineLK(const Params& p, const float* t, const Gray& g, double& px, double& py) {
    const int HW = p.hw, P = p.patch(), n = P * P;
    std::vector<float> Jp(n), Jx(n), Jy(n);
    auto fill = [&]() {
        for (int a = 0; a < P; a++)
            for (int b = 0; b < P; b++) {
                const double x = px + (b - HW), y = py + (a - HW);
                const int i = a * P + b;
                Jp[i] = sampleBilinear(g, x, y);
                Jx[i] = sampleBilinear(g, x + 0.5, y) - sampleBilinear(g, x - 0.5, y);
                Jy[i] = sampleBilinear(g, x, y + 0.5) - sampleBilinear(g, x, y - 0.5);
            }
    };
    for (int iter = 0; iter < 7; iter++) {
        fill();
        double m = 0, mx = 0, my = 0;
        for (int i = 0; i < n; i++) { m += Jp[i]; mx += Jx[i]; my += Jy[i]; }
        m /= n; mx /= n; my /= n;
        double var = 0;
        for (int i = 0; i < n; i++) var += (Jp[i] - m) * (Jp[i] - m);
        const double s = std::sqrt(var / n) + 1e-9;
        double A = 0, B = 0, C = 0, bx = 0, by = 0;
        for (int i = 0; i < n; i++) {
            const double jn = (Jp[i] - m) / s, gx = (Jx[i] - mx) / s, gy = (Jy[i] - my) / s, e = jn - t[i];
            A += gx * gx; B += gx * gy; C += gy * gy; bx += gx * e; by += gy * e;
        }
        const double det = std::max(A * C - B * B, 1e-9);
        double dx = -(C * bx - B * by) / det, dy = -(-B * bx + A * by) / det;
        dx = std::min(std::max(dx, -1.5), 1.5); dy = std::min(std::max(dy, -1.5), 1.5);
        px += dx; py += dy;
    }
    fill();
    double m = 0;
    for (int i = 0; i < n; i++) m += Jp[i];
    m /= n;
    double var = 0;
    for (int i = 0; i < n; i++) var += (Jp[i] - m) * (Jp[i] - m);
    const double s = std::sqrt(var / n) + 1e-9;
    double z = 0;
    for (int i = 0; i < n; i++) z += (Jp[i] - m) / s * t[i];
    return z / n;
}

// ── Bundle adjustment ───────────────────────────────────────────────────────

struct BA {
    int n = 0, np = 0;
    std::vector<Cam> cams;                 // current poses
    std::vector<double> R0, C0;            // ARKit's poses (the prior)
    std::vector<double> P;                 // points, np*3
    std::vector<int> ov, op;               // observation: view, point
    std::vector<float> ou, ovv;            // observed pixel
    std::vector<int> ptStart, ptObs;       // observations grouped by point
    std::vector<std::vector<int>> linked;  // per camera, the later cameras that share a point with it, in order
    double huber = 1.5, sigC = 0.2, sigT = 0.05, sigF = 0.01;
    int cd = 6;                            // parameters per camera: rotation, position and, if refined, the focal scale

    void groupByPoint() {
        ptStart.assign(np + 1, 0);
        for (int p : op) ptStart[p + 1]++;
        for (int i = 0; i < np; i++) ptStart[i + 1] += ptStart[i];
        ptObs.assign(op.size(), 0);
        std::vector<int> fill(ptStart.begin(), ptStart.end() - 1);
        for (size_t o = 0; o < op.size(); o++) ptObs[fill[op[o]]++] = (int)o;

        // The reduced camera system only has blocks for cameras that share a point.
        std::vector<uint64_t> pairs;
        for (int p = 0; p < np; p++)
            for (int a = ptStart[p]; a < ptStart[p + 1]; a++)
                for (int b = ptStart[p]; b < ptStart[p + 1]; b++) {
                    const int i = ov[ptObs[a]], j = ov[ptObs[b]];
                    if (i > j) pairs.push_back((uint64_t)j << 32 | (uint32_t)i);
                }
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        linked.assign(n, {});
        for (uint64_t pair : pairs) linked[pair >> 32].push_back((int)(pair & 0xffffffffu));
    }

    // Error in pixels of every observation; the robust cost with the priors.
    double cost(const std::vector<Cam>& cs, const std::vector<double>& pts, std::vector<float>* errs) const {
        double c = 0;
        if (errs) errs->resize(ov.size());
        for (size_t o = 0; o < ov.size(); o++) {
            double u, v;
            const double z = projectPoint(cs[ov[o]], &pts[op[o] * 3], u, v);
            double e = (z <= 0.05) ? 1e3 : std::hypot(u - ou[o], v - ovv[o]);
            if (errs) (*errs)[o] = (float)e;
            c += e <= huber ? 0.5 * e * e : huber * (e - 0.5 * huber);
        }
        for (int i = 0; i < n; i++) {
            double M[9], w[3];
            mulMMT(cs[i].R, &R0[i * 9], M);
            rotVec(M, w);
            c += (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) / (2 * sigT * sigT);
            for (int k = 0; k < 3; k++) { const double d = cs[i].C[k] - C0[i * 3 + k]; c += d * d / (2 * sigC * sigC); }
            if (cd > 6) { const double d = cs[i].fscale - 1; c += d * d / (2 * sigF * sigF); }
        }
        return c;
    }

    // One Levenberg-Marquardt step from the current state; false when the linear system could not be solved.
    bool step(double lambda, std::vector<Cam>& outCams, std::vector<double>& outP) {
        const size_t M = ov.size();
        const int CD = cd;
        const int dim = CD * n;
        std::vector<double> U((size_t)n * CD * CD, 0), gc((size_t)n * CD, 0), V((size_t)np * 9, 0), gp((size_t)np * 3, 0);
        std::vector<double> Wo(M * CD * 3, 0);
        for (size_t o = 0; o < M; o++) {
            const Cam& c = cams[ov[o]];
            const double* X = &P[op[o] * 3];
            double d[3] = {X[0] - c.C[0], X[1] - c.C[1], X[2] - c.C[2]}, xc[3];
            mulMV(c.R, d, xc);
            if (xc[2] <= 0.05) continue;
            const double inv = 1.0 / xc[2];
            const double fxs = c.fx * c.fscale, fys = c.fy * c.fscale;
            const double u = fxs * xc[0] * inv + c.cx, v = fys * xc[1] * inv + c.cy;
            const double r[2] = {u - ou[o], v - ovv[o]};
            const double e = std::hypot(r[0], r[1]);
            const double w = e <= huber ? 1.0 : huber / std::max(e, 1e-12);
            // projection Jacobian (2x3), then d/dX = Jp R, d/dtheta = Jp (-[xc]x), d/dC = -d/dX, d/dfscale = f x / z
            const double Jp[6] = {fxs * inv, 0, -fxs * xc[0] * inv * inv, 0, fys * inv, -fys * xc[1] * inv * inv};
            double JX[6], Jc[14] = {0};
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    JX[i * 3 + j] = Jp[i * 3 + 0] * c.R[0 * 3 + j] + Jp[i * 3 + 1] * c.R[1 * 3 + j] + Jp[i * 3 + 2] * c.R[2 * 3 + j];
            // -[xc]x = [[0, z, -y], [-z, 0, x], [y, -x, 0]]
            const double nsk[9] = {0, xc[2], -xc[1], -xc[2], 0, xc[0], xc[1], -xc[0], 0};
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 3; j++) {
                    Jc[i * CD + j] = Jp[i * 3 + 0] * nsk[0 * 3 + j] + Jp[i * 3 + 1] * nsk[1 * 3 + j] + Jp[i * 3 + 2] * nsk[2 * 3 + j];
                    Jc[i * CD + 3 + j] = -JX[i * 3 + j];
                }
            }
            if (CD > 6) { Jc[6] = c.fx * xc[0] * inv; Jc[CD + 6] = c.fy * xc[1] * inv; }
            double* Ub = &U[(size_t)ov[o] * CD * CD];
            double* Vb = &V[(size_t)op[o] * 9];
            double* W = &Wo[o * CD * 3];
            for (int a = 0; a < CD; a++) {
                gc[(size_t)ov[o] * CD + a] += w * (Jc[a] * r[0] + Jc[CD + a] * r[1]);
                for (int b = 0; b < CD; b++) Ub[a * CD + b] += w * (Jc[a] * Jc[b] + Jc[CD + a] * Jc[CD + b]);
                for (int b = 0; b < 3; b++) W[a * 3 + b] = w * (Jc[a] * JX[b] + Jc[CD + a] * JX[3 + b]);
            }
            for (int a = 0; a < 3; a++) {
                gp[(size_t)op[o] * 3 + a] += w * (JX[a] * r[0] + JX[3 + a] * r[1]);
                for (int b = 0; b < 3; b++) Vb[a * 3 + b] += w * (JX[a] * JX[b] + JX[3 + a] * JX[3 + b]);
            }
        }
        // soft prior on every camera
        for (int i = 0; i < n; i++) {
            double Mx[9], w[3];
            mulMMT(cams[i].R, &R0[i * 9], Mx);
            rotVec(Mx, w);
            for (int k = 0; k < 3; k++) {
                U[(size_t)i * CD * CD + k * (CD + 1)] += 1 / (sigT * sigT);
                U[(size_t)i * CD * CD + (3 + k) * (CD + 1)] += 1 / (sigC * sigC);
                gc[(size_t)i * CD + k] += w[k] / (sigT * sigT);
                gc[(size_t)i * CD + 3 + k] += (cams[i].C[k] - C0[i * 3 + k]) / (sigC * sigC);
            }
            if (CD > 6) {
                U[(size_t)i * CD * CD + 6 * (CD + 1)] += 1 / (sigF * sigF);
                gc[(size_t)i * CD + 6] += (cams[i].fscale - 1) / (sigF * sigF);
            }
        }
        for (int i = 0; i < n; i++) for (int k = 0; k < CD; k++) U[(size_t)i * CD * CD + k * (CD + 1)] *= (1 + lambda);
        // invert the point blocks (with damping)
        std::vector<double> Vinv((size_t)np * 9);
        for (int p = 0; p < np; p++) {
            double a[9];
            for (int i = 0; i < 9; i++) a[i] = V[(size_t)p * 9 + i];
            for (int k = 0; k < 3; k++) a[k * 4] *= (1 + lambda);
            for (int k = 0; k < 3; k++) a[k * 4] += 1e-9;
            const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]);
            if (std::abs(det) < 1e-30) { for (int i = 0; i < 9; i++) Vinv[(size_t)p * 9 + i] = 0; continue; }
            const double id = 1.0 / det;
            double* o = &Vinv[(size_t)p * 9];
            o[0] = (a[4] * a[8] - a[5] * a[7]) * id; o[1] = (a[2] * a[7] - a[1] * a[8]) * id; o[2] = (a[1] * a[5] - a[2] * a[4]) * id;
            o[3] = (a[5] * a[6] - a[3] * a[8]) * id; o[4] = (a[0] * a[8] - a[2] * a[6]) * id; o[5] = (a[2] * a[3] - a[0] * a[5]) * id;
            o[6] = (a[3] * a[7] - a[4] * a[6]) * id; o[7] = (a[1] * a[6] - a[0] * a[7]) * id; o[8] = (a[0] * a[4] - a[1] * a[3]) * id;
        }
        // reduced camera system:  S = U - sum W V^-1 W^T,   rhs = -g_c + sum W V^-1 g_p
        // A camera only shares points with the cameras near it, so S is sparse: a dense one grows with the square of the
        // views (250 MB for 800) and its solve with the cube. Its lower triangle is stored by columns: in each, the
        // camera's own block, then the blocks of the cameras it is linked to.
        std::vector<long> colStart((size_t)dim + 1, 0);
        for (int j = 0; j < n; j++)
            for (int b = 0; b < CD; b++)
                colStart[(size_t)j * CD + b + 1] = colStart[(size_t)j * CD + b] + (CD - b) + (long)CD * (long)linked[j].size();
        std::vector<int> rowIndex((size_t)colStart[dim]);
        for (int j = 0; j < n; j++)
            for (int b = 0; b < CD; b++) {
                long e = colStart[(size_t)j * CD + b];
                for (int a = b; a < CD; a++) rowIndex[(size_t)e++] = j * CD + a;
                for (int i : linked[j]) for (int a = 0; a < CD; a++) rowIndex[(size_t)e++] = i * CD + a;
            }
        std::vector<double> S((size_t)colStart[dim], 0), rhs(dim);
        // The entry for camera i's parameter a and camera j's parameter b, with i >= j (a >= b when i == j); k is i's place
        // in linked[j].
        auto entry = [&](int i, int a, int j, int b, int k) -> double& {
            const long start = colStart[(size_t)j * CD + b];
            return S[(size_t)(i == j ? start + (a - b) : start + (CD - b) + (long)k * CD + a)];
        };
        for (int i = 0; i < n; i++)
            for (int a = 0; a < CD; a++) {
                rhs[i * CD + a] = -gc[(size_t)i * CD + a];
                for (int b = 0; b <= a; b++) entry(i, a, i, b, 0) = U[(size_t)i * CD * CD + a * CD + b];
            }
        std::vector<double> T;   // W V^-1 for the observations of one point
        for (int p = 0; p < np; p++) {
            const int m = ptStart[p + 1] - ptStart[p];
            if (m == 0) continue;
            const double* Vi = &Vinv[(size_t)p * 9];
            T.assign((size_t)m * CD * 3, 0);
            for (int k = 0; k < m; k++) {
                const int o = ptObs[ptStart[p] + k];
                const double* W = &Wo[(size_t)o * CD * 3];
                double* Tk = &T[(size_t)k * CD * 3];
                for (int a = 0; a < CD; a++)
                    for (int b = 0; b < 3; b++)
                        Tk[a * 3 + b] = W[a * 3 + 0] * Vi[0 * 3 + b] + W[a * 3 + 1] * Vi[1 * 3 + b] + W[a * 3 + 2] * Vi[2 * 3 + b];
                for (int a = 0; a < CD; a++)
                    rhs[ov[o] * CD + a] += Tk[a * 3 + 0] * gp[(size_t)p * 3 + 0] + Tk[a * 3 + 1] * gp[(size_t)p * 3 + 1] + Tk[a * 3 + 2] * gp[(size_t)p * 3 + 2];
            }
            for (int ka = 0; ka < m; ka++) {
                const int oa = ptObs[ptStart[p] + ka];
                const int ia = ov[oa];
                const double* Ta = &T[(size_t)ka * CD * 3];
                for (int kb = 0; kb < m; kb++) {
                    const int ob = ptObs[ptStart[p] + kb];
                    const int ib = ov[ob];
                    if (ia < ib) continue;      // upper triangle: the mirror pair adds the same block below
                    const int k = ia == ib ? 0 : (int)(std::lower_bound(linked[ib].begin(), linked[ib].end(), ia) - linked[ib].begin());
                    const double* Wb = &Wo[(size_t)ob * CD * 3];
                    for (int a = 0; a < CD; a++)
                        for (int b = 0; b < (ia == ib ? a + 1 : CD); b++)
                            entry(ia, a, ib, b, k) -=
                                Ta[a * 3 + 0] * Wb[b * 3 + 0] + Ta[a * 3 + 1] * Wb[b * 3 + 1] + Ta[a * 3 + 2] * Wb[b * 3 + 2];
                }
            }
        }
        // Sparse Cholesky solve (S is symmetric positive definite)
        SparseMatrix_Double A;
        A.structure.rowCount = dim;
        A.structure.columnCount = dim;
        A.structure.columnStarts = colStart.data();
        A.structure.rowIndices = rowIndex.data();
        A.structure.attributes = SparseAttributes_t();
        A.structure.attributes.kind = SparseSymmetric;
        A.structure.attributes.triangle = SparseLowerTriangle;
        A.structure.blockSize = 1;
        A.data = S.data();
        SparseOpaqueFactorization_Double factor = SparseFactor(SparseFactorizationCholesky, A);
        if (factor.status != SparseStatusOK) { SparseCleanup(factor); return false; }
        std::vector<double> dc = rhs;
        DenseVector_Double x;
        x.count = dim;
        x.data = dc.data();
        SparseSolve(factor, x);
        SparseCleanup(factor);
        // back-substitute the points:  dp = -V^-1 (g_p + sum W^T dc)
        std::vector<double> acc((size_t)np * 3, 0);
        for (size_t o = 0; o < M; o++) {
            const double* W = &Wo[o * CD * 3];
            const double* d = &dc[(size_t)ov[o] * CD];
            for (int b = 0; b < 3; b++) {
                double s = 0;
                for (int a = 0; a < CD; a++) s += W[a * 3 + b] * d[a];
                acc[(size_t)op[o] * 3 + b] += s;
            }
        }
        outCams = cams;
        outP = P;
        for (int i = 0; i < n; i++) {
            double E[9], Rn[9];
            expRot(&dc[(size_t)i * CD], E);
            mulMM(E, cams[i].R, Rn);
            for (int k = 0; k < 9; k++) outCams[i].R[k] = Rn[k];
            for (int k = 0; k < 3; k++) outCams[i].C[k] = cams[i].C[k] + dc[(size_t)i * CD + 3 + k];
            if (CD > 6) outCams[i].fscale = cams[i].fscale + dc[(size_t)i * CD + 6];
        }
        for (int p = 0; p < np; p++) {
            const double* Vi = &Vinv[(size_t)p * 9];
            for (int a = 0; a < 3; a++) {
                double s = 0;
                for (int b = 0; b < 3; b++) s += Vi[a * 3 + b] * (gp[(size_t)p * 3 + b] + acc[(size_t)p * 3 + b]);
                outP[(size_t)p * 3 + a] = P[(size_t)p * 3 + a] - s;
            }
        }
        return true;
    }

    // Midpoint triangulation of every point from its rays under the current poses.
    void triangulate() {
        std::vector<double> A((size_t)np * 9, 0), b((size_t)np * 3, 0);
        for (size_t o = 0; o < ov.size(); o++) {
            const Cam& c = cams[ov[o]];
            const double dc[3] = {(ou[o] - c.cx) / (c.fx * c.fscale), (ovv[o] - c.cy) / (c.fy * c.fscale), 1.0};
            double d[3];
            mulMTV(c.R, dc, d);
            const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            for (int k = 0; k < 3; k++) d[k] /= l;
            double* Ap = &A[(size_t)op[o] * 9];
            double* bp = &b[(size_t)op[o] * 3];
            for (int i = 0; i < 3; i++) {
                double Cb = 0;
                for (int j = 0; j < 3; j++) {
                    const double a = (i == j ? 1.0 : 0.0) - d[i] * d[j];
                    Ap[i * 3 + j] += a;
                    Cb += a * c.C[j];
                }
                bp[i] += Cb;
            }
        }
        P.assign((size_t)np * 3, 0);
        for (int p = 0; p < np; p++) {
            double a[9];
            for (int i = 0; i < 9; i++) a[i] = A[(size_t)p * 9 + i];
            for (int k = 0; k < 3; k++) a[k * 4] += 1e-9;
            const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]);
            if (std::abs(det) < 1e-30) continue;
            const double id = 1.0 / det;
            const double inv[9] = {(a[4] * a[8] - a[5] * a[7]) * id, (a[2] * a[7] - a[1] * a[8]) * id, (a[1] * a[5] - a[2] * a[4]) * id,
                                   (a[5] * a[6] - a[3] * a[8]) * id, (a[0] * a[8] - a[2] * a[6]) * id, (a[2] * a[3] - a[0] * a[5]) * id,
                                   (a[3] * a[7] - a[4] * a[6]) * id, (a[1] * a[6] - a[0] * a[7]) * id, (a[0] * a[4] - a[1] * a[3]) * id};
            for (int i = 0; i < 3; i++)
                P[(size_t)p * 3 + i] = inv[i * 3 + 0] * b[(size_t)p * 3 + 0] + inv[i * 3 + 1] * b[(size_t)p * 3 + 1] + inv[i * 3 + 2] * b[(size_t)p * 3 + 2];
        }
    }

    // Keeps the observations flagged in `keep` and the points that still have two.
    void filter(const std::vector<char>& keep) {
        std::vector<int> count(np, 0);
        for (size_t o = 0; o < ov.size(); o++) if (keep[o]) count[op[o]]++;
        std::vector<int> remap(np, -1);
        int m = 0;
        for (int p = 0; p < np; p++) if (count[p] >= 2) remap[p] = m++;
        std::vector<int> nov, nop; std::vector<float> nou, novv;
        for (size_t o = 0; o < ov.size(); o++)
            if (keep[o] && remap[op[o]] >= 0) { nov.push_back(ov[o]); nop.push_back(remap[op[o]]); nou.push_back(ou[o]); novv.push_back(ovv[o]); }
        std::vector<double> nP((size_t)m * 3);
        for (int p = 0; p < np; p++)
            if (remap[p] >= 0) for (int k = 0; k < 3; k++) nP[(size_t)remap[p] * 3 + k] = P.empty() ? 0 : P[(size_t)p * 3 + k];
        ov.swap(nov); op.swap(nop); ou.swap(nou); ovv.swap(novv); P.swap(nP);
        np = m;
        groupByPoint();
    }
};

double median(std::vector<float> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}


}  // namespace

bool solve(const std::string& datasetDir, const std::string& outTransforms, const Options& options,
           const std::function<bool(const char*, float)>& progress, Result& result, std::string& error) {
    auto report = [&](const char* stage, float fraction) { return !progress || progress(stage, fraction); };
    try {
        // ── dataset ──
        std::ifstream in(datasetDir + "/transforms.json");
        if (!in) { error = "transforms.json not found"; return false; }
        json root = json::parse(in);
        auto& frames = root["frames"];
        const int n = (int)frames.size();
        if (n < 8) { error = "too few views"; return false; }
        if (n > MSPLAT_SOLVER_MAX_VIEWS) { error = "more than " + std::to_string(MSPLAT_SOLVER_MAX_VIEWS) + " views"; return false; }
        const float scale = options.scale;
        const int fullW = root.value("w", 1920), fullH = root.value("h", 1440);
        const int W = (int)(fullW * scale), H = (int)(fullH * scale);
        const double pxs = W / 960.0;     // the thresholds below are in pixels of a 960-wide image

        std::vector<Cam> cams(n);
        std::vector<double> R0((size_t)n * 9), C0((size_t)n * 3);
        for (int i = 0; i < n; i++) {
            const auto& f = frames[i];
            double g[16];
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) g[r * 4 + c] = f["transform_matrix"][r][c].get<double>();
            // OpenGL camera-to-world; R_wc = D R_gl^T with D = diag(1,-1,-1)
            const double D[3] = {1, -1, -1};
            for (int i2 = 0; i2 < 3; i2++) for (int j = 0; j < 3; j++) cams[i].R[i2 * 3 + j] = D[i2] * g[j * 4 + i2];
            for (int k = 0; k < 3; k++) cams[i].C[k] = g[k * 4 + 3];
            cams[i].fx = f.value("fl_x", root.value("fl_x", 1000.0)) * scale;
            cams[i].fy = f.value("fl_y", root.value("fl_y", 1000.0)) * scale;
            cams[i].cx = f.value("cx", root.value("cx", fullW / 2.0)) * scale;
            cams[i].cy = f.value("cy", root.value("cy", fullH / 2.0)) * scale;
            std::string path = f["file_path"].get<std::string>();
            cams[i].path = (!path.empty() && path[0] == '/') ? path : datasetDir + "/" + path;
            for (int k = 0; k < 9; k++) R0[(size_t)i * 9 + k] = cams[i].R[k];
            for (int k = 0; k < 3; k++) C0[(size_t)i * 3 + k] = cams[i].C[k];
        }
        std::vector<float> seeds;
        Points seedCloud;
        {
            std::string plyName = root.value("ply_file_path", std::string("points3D.ply"));
            seedCloud = readPly(plyName[0] == '/' ? plyName : datasetDir + "/" + plyName);
            seeds = seedCloud.xyz;
        }
        if (seeds.size() < 300) { error = "no seed points"; return false; }

        // ── neighbours ──
        std::vector<std::vector<int>> neigh(n);
        std::vector<std::vector<char>> otherPass(n);   // per neighbour: from another pass
        for (int i = 0; i < n; i++) {
            std::vector<std::pair<double, int>> cost;
            double fi[3]; { const double z[3] = {0, 0, 1}; mulMTV(cams[i].R, z, fi); }
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                const double bl = std::sqrt(std::pow(cams[i].C[0] - cams[j].C[0], 2) + std::pow(cams[i].C[1] - cams[j].C[1], 2) + std::pow(cams[i].C[2] - cams[j].C[2], 2));
                double fj[3]; { const double z[3] = {0, 0, 1}; mulMTV(cams[j].R, z, fj); }
                const double dot = std::min(1.0, std::max(-1.0, fi[0] * fj[0] + fi[1] * fj[1] + fi[2] * fj[2]));
                double c = bl / 0.25 + std::acos(dot) / 0.4;
                if (bl < 0.02) c += 5;
                cost.push_back({c, j});
            }
            std::sort(cost.begin(), cost.end());
            const int far = std::max(0, std::min(options.otherPasses, options.neighbours));
            const int near = options.neighbours - far;
            for (int q = 0; q < (int)cost.size() && (int)neigh[i].size() < near; q++) neigh[i].push_back(cost[q].second);
            // Views from other passes that see about the same place (the same cost, capped: no wild pairs).
            std::vector<int> other;
            for (const auto& cj : cost) {
                if ((int)other.size() >= far || cj.first > 3.0) break;
                if (std::abs(cj.second - i) < options.passGap) continue;
                if (std::find(neigh[i].begin(), neigh[i].end(), cj.second) != neigh[i].end()) continue;
                other.push_back(cj.second);
            }
            otherPass[i].assign(neigh[i].size(), 0);
            for (int j : other) { neigh[i].push_back(j); otherPass[i].push_back(1); }
            // A capture with no other pass near this view keeps the usual number of neighbours.
            for (int q = 0; q < (int)cost.size() && (int)neigh[i].size() < options.neighbours; q++)
                if (std::find(neigh[i].begin(), neigh[i].end(), cost[q].second) == neigh[i].end()) { neigh[i].push_back(cost[q].second); otherPass[i].push_back(0); }
        }

        // ── matching, in parallel over the views ──
        Params prm;
        const bool small = W <= 1280;          // about 960 wide: the size these were tuned at
        prm.hw = small ? 7 : 9;
        // Pose errors are a few pixels, so a +-10 px search is enough: 1.6x faster than +-14 for -0.07 dB (inside the
        // run-to-run noise); +-8 loses 0.2 dB.
        prm.radius = options.radius > 0 ? options.radius : (small ? 10 : 14);
        prm.cell = small ? 6 : 12;
        Params prmFar = prm;
        prmFar.radius = options.otherPassRadius > 0 ? options.otherPassRadius : prm.radius;
        const size_t imageBytes = (size_t)W * H;
        ImageCache cache(cams, W, H, std::max<size_t>(24, (size_t)(120u << 20) / imageBytes));
        std::vector<ViewResult> results(n);
        std::atomic<int> done{0};
        std::atomic<bool> cancelled{false};
        std::mutex progressMutex;
        if (!report("Finding matches between photos…", 0)) return false;

        parallelFor(n, options.threads, [&](int i) {
            if (cancelled) return;
            ViewResult& out = results[i];
            auto Ii = cache.get(i);
            if (!Ii) return;
            DepthMap dm;
            buildDepthMap(cams[i], seeds, W, H, prm.cell, dm);
            std::vector<std::array<int, 2>> corners;
            detectCorners(*Ii, options.keypoints, corners);
            const int P = prm.patch();
            std::vector<float> templates;      // zero-mean patches
            std::vector<float> normalised;     // unit-variance patches for the sub-pixel fit
            std::vector<double> tnorm;
            for (const auto& c : corners) {
                const int cu = std::min(c[0] / prm.cell, dm.gw - 1), cv = std::min(c[1] / prm.cell, dm.gh - 1);
                const float z = dm.z[(size_t)cv * dm.gw + cu];
                if (!std::isfinite(z) || dm.dist[(size_t)cv * dm.gw + cu] > 5) continue;
                const double ray[3] = {(c[0] - cams[i].cx) / cams[i].fx * z, (c[1] - cams[i].cy) / cams[i].fy * z, (double)z};
                double Xw[3];
                mulMTV(cams[i].R, ray, Xw);
                for (int k = 0; k < 3; k++) Xw[k] += cams[i].C[k];
                out.corner.push_back(c);
                out.X.push_back({Xw[0], Xw[1], Xw[2]});
                size_t base = templates.size();
                templates.resize(base + (size_t)P * P);
                double mean = 0;
                for (int a = 0; a < P; a++)
                    for (int b = 0; b < P; b++) {
                        const float v = Ii->px[(size_t)(c[1] - prm.hw + a) * W + c[0] - prm.hw + b] * (1.0f / 255.0f);
                        templates[base + a * P + b] = v;
                        mean += v;
                    }
                mean /= P * P;
                double ss = 0;
                for (int q = 0; q < P * P; q++) { templates[base + q] -= (float)mean; ss += templates[base + q] * templates[base + q]; }
                tnorm.push_back(std::sqrt(ss) + 1e-9);
                const double sd = std::sqrt(ss / (P * P)) + 1e-9;
                normalised.resize(normalised.size() + (size_t)P * P);
                for (int q = 0; q < P * P; q++) normalised[base + q] = (float)(templates[base + q] / sd);
            }
            std::vector<float> scratch;
            for (size_t q = 0; q < neigh[i].size(); q++) {
                const int j = neigh[i][q];
                auto Ij = cache.get(j);
                if (!Ij) continue;
                const Params& pp = otherPass[i][q] ? prmFar : prm;
                for (size_t k = 0; k < out.corner.size(); k++) {
                    double u, v;
                    const double zc = projectPoint(cams[j], out.X[k].data(), u, v);
                    const int margin = pp.radius + pp.hw;
                    if (zc <= 0.1 || u <= margin + 2 || u >= W - margin - 3 || v <= margin + 2 || v >= H - margin - 3) continue;
                    int ox, oy; double best, second;
                    const int cx0 = (int)std::nearbyint(u), cy0 = (int)std::nearbyint(v);
                    searchNCC(pp, &templates[k * P * P], tnorm[k], *Ij, cx0, cy0, ox, oy, best, second, scratch);
                    if (!(best > 0.8 && second < 0.92 * best)) continue;
                    double px = cx0 + ox, py = cy0 + oy;
                    const double startX = px, startY = py;
                    const double zn = refineLK(prm, &normalised[k * P * P], *Ij, px, py);
                    if (!(zn > 0.88 && std::hypot(px - startX, py - startY) < 2.5)) continue;
                    out.matches.push_back({(int)k, j, (float)px, (float)py});
                }
            }
            const int d = ++done;
            if (d % 8 == 0 || d == n) {
                std::lock_guard<std::mutex> lock(progressMutex);
                if (!report("Finding matches between photos…", 0.6f * d / n)) cancelled = true;
            }
        });
        if (cancelled) { error = "cancelled"; return false; }

        // ── assemble the problem ──
        BA ba;
        ba.n = n;
        ba.cams = cams;
        ba.R0 = R0; ba.C0 = C0;
        ba.huber = 1.5 * pxs;
        ba.cd = options.refineFocal ? 7 : 6;
        std::vector<int> firstPoint(n + 1, 0);
        for (int i = 0; i < n; i++) firstPoint[i + 1] = firstPoint[i] + (int)results[i].corner.size();
        ba.np = firstPoint[n];
        for (int i = 0; i < n; i++) {
            const auto& r = results[i];
            for (size_t k = 0; k < r.corner.size(); k++) {
                ba.ov.push_back(i); ba.op.push_back(firstPoint[i] + (int)k);
                ba.ou.push_back((float)r.corner[k][0]); ba.ovv.push_back((float)r.corner[k][1]);
            }
            for (const auto& m : r.matches) {
                ba.ov.push_back(m.view); ba.op.push_back(firstPoint[i] + m.kp);
                ba.ou.push_back(m.u); ba.ovv.push_back(m.v);
            }
        }
        results.clear(); results.shrink_to_fit();
        // keep points with two observations, triangulate with ARKit's poses, drop the wild ones
        {
            std::vector<char> keep(ba.ov.size(), 1);
            ba.groupByPoint();
            ba.filter(keep);
            ba.triangulate();
            std::vector<float> errs;
            ba.cost(ba.cams, ba.P, &errs);
            result.errorBefore = (float)median(errs);
            std::vector<char> good(errs.size());
            for (size_t o = 0; o < errs.size(); o++) good[o] = errs[o] < 8 * pxs;
            ba.filter(good);
            ba.triangulate();
        }
        result.views = n; result.points = ba.np; result.observations = (int)ba.ov.size();
        if (ba.np < 200) { error = "too few matches to solve the poses"; return false; }
        if (!report("Solving camera poses…", 0.62f)) return false;

        // ── Levenberg-Marquardt ──
        double lambda = 1e-3;
        std::vector<float> errs;
        double cost = ba.cost(ba.cams, ba.P, &errs);
        const int rounds[2] = {options.iterations, std::max(4, options.iterations / 3)};
        for (int round = 0; round < 2; round++) {
            for (int it = 0; it < rounds[round]; it++) {
                std::vector<Cam> nc; std::vector<double> nP;
                bool ok = ba.step(lambda, nc, nP);
                double nCost = 0;
                std::vector<float> nErrs;
                if (ok) nCost = ba.cost(nc, nP, &nErrs);
                if (ok && nCost < cost) {
                    ba.cams = nc; ba.P = nP; cost = nCost; errs = nErrs;
                    lambda = std::max(lambda / 3, 1e-7);
                } else {
                    lambda *= 5;
                }
                if (!report("Solving camera poses…", 0.62f + 0.3f * ((round ? 0.75f : 0.0f) + (round ? 0.25f : 0.75f) * (it + 1) / rounds[round]))) return false;
            }
            if (round == 0) {
                std::vector<char> keep(errs.size());
                for (size_t o = 0; o < errs.size(); o++) keep[o] = errs[o] < 3.0 * pxs;
                ba.filter(keep);
                cost = ba.cost(ba.cams, ba.P, &errs);
            }
        }
        result.errorAfter = (float)median(errs);
        if (const char *dump = getenv("POSE_RESID")) {    // diagnostics: every observation with its residual (view, observed u v, residual du dv)
            if (FILE* f = fopen(dump, "w")) {
                for (size_t o = 0; o < ba.ov.size(); o++) {
                    double u, v;
                    const double z = projectPoint(ba.cams[ba.ov[o]], &ba.P[ba.op[o] * 3], u, v);
                    if (z > 0.05) fprintf(f, "%d %.2f %.2f %.3f %.3f\n", ba.ov[o], ba.ou[o], ba.ovv[o], u - ba.ou[o], v - ba.ovv[o]);
                }
                fclose(f);
            }
        }
        if (const char *dump = getenv("POSE_DUMP")) {     // diagnostics: reprojection error of each view's observations
            std::vector<double> sum(n, 0.0); std::vector<int> cnt(n, 0);
            for (size_t o = 0; o < errs.size(); o++) { sum[ba.ov[o]] += (double)errs[o] * errs[o]; cnt[ba.ov[o]]++; }
            if (FILE* f = fopen(dump, "w")) {
                for (int i = 0; i < n; i++) fprintf(f, "%d %.4f %d %.5f\n", i, cnt[i] ? std::sqrt(sum[i] / cnt[i]) : 0.0, cnt[i], ba.cams[i].fscale);
                fclose(f);
            }
        }
        result.points = ba.np; result.observations = (int)ba.ov.size();

        // ── bring the free origin, orientation and scale back to ARKit's frame ──
        double mu1[3] = {0, 0, 0}, mu0[3] = {0, 0, 0};
        for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) { mu1[k] += ba.cams[i].C[k] / n; mu0[k] += C0[i * 3 + k] / n; }
        double H3[9] = {0}, var1 = 0;
        for (int i = 0; i < n; i++) {
            double a[3], b[3];
            for (int k = 0; k < 3; k++) { a[k] = ba.cams[i].C[k] - mu1[k]; b[k] = C0[i * 3 + k] - mu0[k]; }
            var1 += a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) H3[r * 3 + c] += a[r] * b[c];
        }
        double Hc[9], s[3], Uc[9], Vtc[9], work[64];
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Hc[c * 3 + r] = H3[r * 3 + c];   // column-major
        __LAPACK_int three = 3, lwork = 64, info = 0;
        dgesvd_("A", "A", &three, &three, Hc, &three, s, Uc, &three, Vtc, &three, work, &lwork, &info);
        double Rg[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, sc = 1;
        if (info == 0 && var1 > 0) {
            // U(i,k) = Uc[k*3+i], Vt(k,i) = Vtc[i*3+k];  det(V U^T) = det(V) det(U)
            auto det3 = [](const double m[9]) { return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]); };
            double Um[9], Vm[9];
            for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { Um[i * 3 + k] = Uc[k * 3 + i]; Vm[i * 3 + k] = Vtc[i * 3 + k]; }
            const double dd = det3(Um) * det3(Vm) < 0 ? -1 : 1;
            const double dv[3] = {1, 1, dd};
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                double v = 0;
                for (int k = 0; k < 3; k++) v += Vm[i * 3 + k] * dv[k] * Um[j * 3 + k];
                Rg[i * 3 + j] = v;
            }
            sc = (s[0] + s[1] + dd * s[2]) / var1;
        }
        std::vector<double> Cal((size_t)n * 3), Ral((size_t)n * 9);
        double sumShift = 0, sumTurn = 0;
        for (int i = 0; i < n; i++) {
            double a[3], rot[3];
            for (int k = 0; k < 3; k++) a[k] = ba.cams[i].C[k] - mu1[k];
            mulMV(Rg, a, rot);
            for (int k = 0; k < 3; k++) Cal[i * 3 + k] = sc * rot[k] + mu0[k];
            mulMMT(ba.cams[i].R, Rg, &Ral[(size_t)i * 9]);          // R Rg^T
            sumShift += std::sqrt(std::pow(Cal[i * 3] - C0[i * 3], 2) + std::pow(Cal[i * 3 + 1] - C0[i * 3 + 1], 2) + std::pow(Cal[i * 3 + 2] - C0[i * 3 + 2], 2));
            double M[9], w[3];
            mulMMT(&Ral[(size_t)i * 9], &R0[(size_t)i * 9], M);
            rotVec(M, w);
            sumTurn += std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        }
        result.meanShiftCm = (float)(sumShift / n * 100);
        result.meanTurnDeg = (float)(sumTurn / n * 180 / M_PI);

        // ── seed cloud: the capture's points plus the triangulated corners far from all of them ──
        if (!options.pointsOut.empty()) {
            const double gap = std::max(1e-3, (double)options.pointGap);
            auto cell = [&](double v) { return (int64_t)std::floor(v / gap) + (1 << 20); };
            auto key = [](int64_t x, int64_t y, int64_t z) { return (int64_t)(((uint64_t)x << 42) ^ ((uint64_t)y << 21) ^ (uint64_t)z); };
            std::unordered_set<int64_t> occupied;
            for (size_t s = 0; s < seeds.size() / 3; s++) occupied.insert(key(cell(seeds[s * 3]), cell(seeds[s * 3 + 1]), cell(seeds[s * 3 + 2])));
            struct Fresh { float x, y, z; int view; float u, v; };
            std::vector<Fresh> fresh;
            std::unordered_set<int64_t> taken;
            ba.groupByPoint();
            const int minTrack = 3;           // photos that must see the corner
            const double minAngle = 3.0;      // degrees between the widest two rays: depth is only known from a baseline
            const double maxErr = 1.5;        // mean reprojection error, in pixels of a 960-wide photo
            int dbgTrack = 0, dbgErr = 0, dbgAngle = 0, dbgNear = 0, dbgOk = 0;
            for (int p = 0; p < ba.np; p++) {
                const int first = ba.ptStart[p], last = ba.ptStart[p + 1];
                if (last - first < minTrack) continue;
                dbgTrack++;
                // rays to the cameras: the corner needs a wide enough angle to be placed in depth, and a small error
                double rays[16][3]; int m = 0; double errSum = 0;
                for (int k = first; k < last && m < 16; k++, m++) {
                    const int o = ba.ptObs[k];
                    double d[3], len = 0;
                    for (int a = 0; a < 3; a++) { d[a] = ba.cams[ba.ov[o]].C[a] - ba.P[(size_t)p * 3 + a]; len += d[a] * d[a]; }
                    len = std::sqrt(len) + 1e-12;
                    for (int a = 0; a < 3; a++) rays[m][a] = d[a] / len;
                    errSum += errs[o];
                }
                if (errSum / m > maxErr * pxs) continue;
                dbgErr++;
                double widest = 1;
                for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++)
                    widest = std::min(widest, rays[a][0] * rays[b][0] + rays[a][1] * rays[b][1] + rays[a][2] * rays[b][2]);
                if (widest > std::cos(minAngle * M_PI / 180)) continue;
                dbgAngle++;
                double a3[3] = {ba.P[(size_t)p * 3] - mu1[0], ba.P[(size_t)p * 3 + 1] - mu1[1], ba.P[(size_t)p * 3 + 2] - mu1[2]}, rot3[3];
                mulMV(Rg, a3, rot3);
                const double X[3] = {sc * rot3[0] + mu0[0], sc * rot3[1] + mu0[1], sc * rot3[2] + mu0[2]};
                const int64_t cx = cell(X[0]), cy = cell(X[1]), cz = cell(X[2]);
                bool near = false;
                for (int dx = -1; dx <= 1 && !near; dx++) for (int dy = -1; dy <= 1 && !near; dy++) for (int dz = -1; dz <= 1 && !near; dz++)
                    near = occupied.count(key(cx + dx, cy + dy, cz + dz)) > 0;
                if (near) { dbgNear++; continue; }
                if (!taken.insert(key(cx, cy, cz)).second) continue;
                dbgOk++;
                const int o0 = ba.ptObs[first];
                fresh.push_back({(float)X[0], (float)X[1], (float)X[2], ba.ov[o0], ba.ou[o0], ba.ovv[o0]});
            }
            if (getenv("POSE_POINTS_DEBUG")) fprintf(stderr, "[points] %d points, %d with 3+ views, %d small error, %d wide angle, %d near a seed, %d kept\n", ba.np, dbgTrack, dbgErr, dbgAngle, dbgNear, dbgOk);
            if ((int)fresh.size() > options.maxNewPoints) {
                std::vector<Fresh> thinned;
                const double stride = (double)fresh.size() / options.maxNewPoints;
                for (double k = 0; (size_t)k < fresh.size(); k += stride) thinned.push_back(fresh[(size_t)k]);
                fresh.swap(thinned);
            }
            // the colour is the gray the corner was found on, like the capture's own points
            std::vector<uint8_t> gray(fresh.size(), 128);
            std::vector<std::vector<int>> byView(n);
            for (size_t f = 0; f < fresh.size(); f++) byView[fresh[f].view].push_back((int)f);
            parallelFor(n, options.threads, [&](int v) {
                if (byView[v].empty()) return;
                auto img = cache.get(v);
                if (!img) return;
                for (int f : byView[v]) {
                    const int x = std::min(W - 1, std::max(0, (int)fresh[f].u)), y = std::min(H - 1, std::max(0, (int)fresh[f].v));
                    gray[f] = img->px[(size_t)y * W + x];
                }
            });
            if (FILE* f = fopen(options.pointsOut.c_str(), "w")) {
                fprintf(f, "ply\nformat ascii 1.0\nelement vertex %zu\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
                        seeds.size() / 3 + fresh.size());
                for (size_t s = 0; s < seeds.size() / 3; s++) {
                    const int r = seedCloud.rgb.size() >= (s + 1) * 3 ? seedCloud.rgb[s * 3] : 128, g = seedCloud.rgb.size() >= (s + 1) * 3 ? seedCloud.rgb[s * 3 + 1] : 128, b = seedCloud.rgb.size() >= (s + 1) * 3 ? seedCloud.rgb[s * 3 + 2] : 128;
                    fprintf(f, "%.6g %.6g %.6g %d %d %d\n", seeds[s * 3], seeds[s * 3 + 1], seeds[s * 3 + 2], r, g, b);
                }
                for (size_t k = 0; k < fresh.size(); k++)
                    fprintf(f, "%.6g %.6g %.6g %d %d %d\n", fresh[k].x, fresh[k].y, fresh[k].z, gray[k], gray[k], gray[k]);
                fclose(f);
                result.newPoints = (int)fresh.size();
            }
        }

        // ── write the poses ──
        for (int i = 0; i < n; i++) {
            // R_gl = R_wc^T D, translation = centre
            const double D[3] = {1, -1, -1};
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) frames[i]["transform_matrix"][r][c] = Ral[(size_t)i * 9 + c * 3 + r] * D[c];
            for (int r = 0; r < 3; r++) frames[i]["transform_matrix"][r][3] = Cal[i * 3 + r];
            frames[i]["file_path"] = cams[i].path;
            if (ba.cd > 6) {      // the refined focal length of this view, at the photo's full size
                for (const char* key : {"fl_x", "fl_y"}) {
                    const double base = frames[i].value(key, root.value(key, 0.0));
                    if (base > 0) frames[i][key] = base * ba.cams[i].fscale;
                }
            }
        }
        std::ofstream out(outTransforms);
        if (!out) { error = "cannot write " + outTransforms; return false; }
        out << root.dump();
        report("Camera poses solved", 1);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

}  // namespace posesolver
