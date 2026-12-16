// Block Packing (BP) and the three BP matrix multiplications of BlockFormer
// (PCBMM / SSBMM / SRBMM, Algorithms 1-3 of the paper), batched.
//
// Slot layout: a ciphertext holds B = S / (m * alpha) samples; sample b owns
// slots [b*m*alpha, (b+1)*m*alpha), element (r, c) of its m x alpha block sits
// at b*m*alpha + r*alpha + c. An m x n matrix is T = n / alpha ciphertexts,
// ciphertext i holding columns [i*alpha, (i+1)*alpha).
#pragma once
#include "../examples/backend.hpp"
#include <atomic>
#include <cmath>
#include <functional>
#include <omp.h>
#include <vector>

namespace bf {

using HEaaN::Ciphertext;
using HEaaN::Message;
using CtVec = std::vector<Ciphertext>;
// Value generator for a slot: (sample b, row r, column-in-block c) -> value
using SlotFn = std::function<double(int b, int r, int c)>;
// Per-output-column value: (sample b, row r, global column j) -> value
using ColFn = std::function<double(int b, int r, int j)>;

struct OpCount {
    std::atomic<long> mult_pt{0}, mult_ct{0}, rot{0}, boot{0};
    void reset() { mult_pt = mult_ct = rot = boot = 0; }
};

inline int ilog2(int x) {
    int l = 0;
    while ((1 << l) < x) ++l;
    return l;
}

class BP {
public:
    BP(const HEaaN::Context &ctx, const HEaaN::HomEvaluator &eval,
       const Bootstrapper &boot, int log_slots, int m, int alpha)
        : ctx_(ctx), eval_(eval), boot_(boot), log_slots_(log_slots),
          S(1 << log_slots), m(m), alpha(alpha), B((1 << log_slots) / (m * alpha)),
          la(ilog2(alpha)), lm(ilog2(m)) {}

    const HEaaN::Context &ctx_;
    const HEaaN::HomEvaluator &eval_;
    const Bootstrapper &boot_;
    int log_slots_;
    const int S, m, alpha, B, la, lm;
    mutable OpCount ops;

    int slot(int b, int r, int c) const { return (b * m + r) * alpha + c; }

    // Message in CPU memory, for client-side encryption
    Message make_host(const SlotFn &f) const {
        Message msg(log_slots_);
#pragma omp parallel for collapse(2) if(kUseGpu)
        for (int b = 0; b < B; ++b)
            for (int r = 0; r < m; ++r)
                for (int c = 0; c < alpha; ++c) {
                    int s = slot(b, r, c);
                    msg[s].real(f(b, r, c));
                    msg[s].imag(0.0);
                }
        return msg;
    }
    // Message for homomorphic operations (in GPU memory in the GPU build)
    Message make(const SlotFn &f) const {
        Message msg = make_host(f);
        toGpu(msg);
        return msg;
    }
    // Same value in every sample block (row/col pattern only)
    Message make_rc(const std::function<double(int, int)> &f) const {
        return make([&](int, int r, int c) { return f(r, c); });
    }

    Ciphertext ct() const { return Ciphertext(ctx_); }

    // ---- primitive wrappers (with op counting) ------------------------------
    void mult(const Ciphertext &a, const Message &p, Ciphertext &o) const {
        eval_.mult(a, p, o);
        ++ops.mult_pt;
    }
    void mult(const Ciphertext &a, const Ciphertext &b, Ciphertext &o) const {
        if (a.getLevel() == b.getLevel()) {
            eval_.mult(a, b, o);
        } else {
            Ciphertext a2(ctx_), b2(ctx_);
            uint64_t lv = std::min(a.getLevel(), b.getLevel());
            eval_.levelDown(a, lv, a2);
            eval_.levelDown(b, lv, b2);
            eval_.mult(a2, b2, o);
        }
        ++ops.mult_ct;
    }
    void rotl(const Ciphertext &a, int k, Ciphertext &o) const {
        k %= S;
        if (k == 0) { o = a; return; }
        eval_.leftRotate(a, k, o);
        ops.rot += __builtin_popcount(k);
    }
    void rotr(const Ciphertext &a, int k, Ciphertext &o) const {
        k %= S;
        if (k == 0) { o = a; return; }
        eval_.rightRotate(a, k, o);
        ops.rot += __builtin_popcount(k);
    }
    void add_into(Ciphertext &acc, bool &init, const Ciphertext &x) const {
        if (!init) { acc = x; init = true; }
        else eval_.add(acc, x, acc);
    }
    // (count, step)-RSL: x <- x + RotL(x, 2^i * step), i = count-1 .. 0
    void rsl(Ciphertext &x, int count, int step) const {
        Ciphertext t(ctx_);
        for (int i = count - 1; i >= 0; --i) {
            rotl(x, (1 << i) * step, t);
            eval_.add(x, t, x);
        }
    }
    // (count, step)-RSR: x <- x + RotR(x, 2^i * step), i = 0 .. count-1
    void rsr(Ciphertext &x, int count, int step) const {
        Ciphertext t(ctx_);
        for (int i = 0; i < count; ++i) {
            rotr(x, (1 << i) * step, t);
            eval_.add(x, t, x);
        }
    }
    void bootstrap(Ciphertext &x) const {
        boot_.bootstrap(x, x);
        ++ops.boot;
    }

    // ---- PCBMM (Algorithm 1) ------------------------------------------------
    // Y[r, j] = rowscale(b, r, j) * (sum_i X[r, i] W[i, j]  -  mu[r] * u[j]) + bias(b, r, j)
    // X: T = n/alpha ciphertexts at level L. W given as accessor w(i, j), n x k.
    // mu (optional): broadcast row-mean ciphertext at level >= L-1 (fused LayerNorm).
    // Output: ceil(k/alpha) ciphertexts at level L-2.
    CtVec pcbmm(const CtVec &X, int n, int k,
                const std::function<double(int, int)> &w, const ColFn &rowscale,
                const ColFn &bias, const Ciphertext *mu = nullptr,
                const std::vector<double> *u = nullptr) const {
        const int T = n / alpha, U = (k + alpha - 1) / alpha;
        CtVec out(U, ct());
        std::vector<char> init(U, 0);
#pragma omp parallel for schedule(dynamic) if(!kUseGpu)
        for (int j = 0; j < k; ++j) {
            Ciphertext t(ctx_), p(ctx_);
            bool ti = false;
            for (int i = 0; i < T; ++i) {
                Message d = make_rc([&](int, int c) { return w(i * alpha + c, j); });
                mult(X[i], d, p);
                add_into(t, ti, p);
            }
            rsl(t, la, 1);
            Message fa = make([&](int b, int r, int c) { return c == 0 ? rowscale(b, r, j) : 0.0; });
            mult(t, fa, t);
            rotr(t, j % alpha, t);
#pragma omp critical(pcbmm_acc)
            {
                bool f = init[j / alpha];
                add_into(out[j / alpha], f, t);
                init[j / alpha] = f;
            }
        }
#pragma omp parallel for if(!kUseGpu)
        for (int q = 0; q < U; ++q) {
            auto col = [&](int c) { return q * alpha + c; };
            if (mu) {
                Message mm = make([&](int b, int r, int c) {
                    return col(c) < k ? rowscale(b, r, col(c)) * (*u)[col(c)] : 0.0;
                });
                Ciphertext t(ctx_);
                mult(*mu, mm, t);
                eval_.sub(out[q], t, out[q]);
            }
            Message bm = make([&](int b, int r, int c) { return col(c) < k ? bias(b, r, col(c)) : 0.0; });
            eval_.add(out[q], bm, out[q]);
        }
        return out;
    }

    // Row mean over n columns, broadcast to every slot of the row (level L-1).
    Ciphertext row_mean(const CtVec &X, int n) const {
        Ciphertext s = X[0];
        for (size_t i = 1; i < X.size(); ++i) eval_.add(s, X[i], s);
        rsl(s, la, 1);
        Message f = make_rc([&](int, int c) { return c == 0 ? 1.0 / n : 0.0; });
        mult(s, f, s);
        rsr(s, la, 1);
        return s;
    }

    // ---- SSBMM (Algorithm 2): X = A * B^T for one head -----------------------
    // Qh, Kh: delta = d/alpha ciphertexts each (m x d). Output: V = m/alpha
    // ciphertexts (m x m). out[r, j] = scale(b, r, j) * (q_r . k_j) + shift(b, r, j)
    CtVec ssbmm(const CtVec &Qh, const CtVec &Kh, const ColFn &scale, const ColFn &shift) const {
        const int delta = Qh.size(), V = m / alpha;
        CtVec out(V, ct());
        std::vector<char> init(V, 0);
#pragma omp parallel for schedule(dynamic) if(!kUseGpu)
        for (int j = 0; j < m; ++j) {
            Message fb = make_rc([&](int r, int) { return r == j ? 1.0 : 0.0; });
            Ciphertext e(ctx_), c(ctx_), p(ctx_);
            bool ei = false;
            for (int i = 0; i < delta; ++i) {
                mult(Kh[i], fb, c);           // extract row j of K (= column j of K^T)
                rotl(c, j * alpha, c);        // move it to row 0
                rsr(c, lm, alpha);            // replicate to all m rows
                mult(Qh[i], c, p);
                add_into(e, ei, p);
            }
            rsl(e, la, 1);
            Message fa = make([&](int b, int r, int cc) { return cc == 0 ? scale(b, r, j) : 0.0; });
            mult(e, fa, e);
            rotr(e, j % alpha, e);
#pragma omp critical(ssbmm_acc)
            {
                bool f = init[j / alpha];
                add_into(out[j / alpha], f, e);
                init[j / alpha] = f;
            }
        }
        for (int v = 0; v < V; ++v) {
            Message sm = make([&](int b, int r, int c) { return shift(b, r, v * alpha + c); });
            eval_.add(out[v], sm, out[v]);
        }
        return out;
    }

    // Blockwise transpose of every alpha x alpha square (Alg. 3, lines 4-8)
    Ciphertext square_transpose(const Ciphertext &x) const {
        Ciphertext t(ctx_);
        Message fd = make_rc([&](int r, int c) { return (r % alpha) == c ? 1.0 : 0.0; });
        mult(x, fd, t);
#pragma omp parallel for schedule(dynamic) if(!kUseGpu)
        for (int h = 1; h < alpha; ++h) {
            // below the diagonal (row - col = h) moves up-right: RotL(alpha*h - h)
            Message fl = make_rc([&](int r, int c) { return (r % alpha) - c == h ? 1.0 : 0.0; });
            Message fu = make_rc([&](int r, int c) { return c - (r % alpha) == h ? 1.0 : 0.0; });
            Ciphertext lo(ctx_), up(ctx_);
            mult(x, fl, lo);
            rotl(lo, alpha * h - h, lo);
            mult(x, fu, up);
            rotr(up, alpha * h - h, up);
            eval_.add(lo, up, lo);
#pragma omp critical(transpose_acc)
            eval_.add(t, lo, t);
        }
        return t;
    }

    // ---- SRBMM (Algorithm 3): X = A * Vm for one head ------------------------
    // A: V = m/alpha ciphertexts (m x m), Vm: delta ciphertexts (m x d).
    // out[r, j] = scale(b, r, j) * (A V)[r, j]
    CtVec srbmm(const CtVec &A, const CtVec &Vm, int d, const ColFn &scale) const {
        const int delta = Vm.size(), V = A.size();
        CtVec Vt(delta, ct());
        for (int i = 0; i < delta; ++i) Vt[i] = square_transpose(Vm[i]);
        CtVec out(delta, ct());
        std::vector<char> init(delta, 0);
#pragma omp parallel for schedule(dynamic) if(!kUseGpu)
        for (int j = 0; j < d; ++j) {
            const int jm = j % alpha;
            Ciphertext f(ctx_), e(ctx_), p(ctx_);
            bool fi = false;
            for (int i = 0; i < V; ++i) {
                Message fb = make_rc([&](int r, int) { return r == i * alpha + jm ? 1.0 : 0.0; });
                mult(Vt[j / alpha], fb, e);              // column j segment i
                rotl(e, i * alpha * alpha + jm * alpha, e);
                rsr(e, lm, alpha);                      // replicate to all rows
                mult(A[i], e, p);
                add_into(f, fi, p);
            }
            rsl(f, la, 1);
            Message fa = make([&](int b, int r, int c) { return c == 0 ? scale(b, r, j) : 0.0; });
            mult(f, fa, f);
            rotr(f, jm, f);
#pragma omp critical(srbmm_acc)
            {
                bool fl = init[j / alpha];
                add_into(out[j / alpha], fl, f);
                init[j / alpha] = fl;
            }
        }
        return out;
    }
};

} // namespace bf
