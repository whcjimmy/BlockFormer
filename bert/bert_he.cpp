// BlockFormer: batched private BERT-base inference with HEaaN (CKKS, FGb).
//
//   bert_he --model data/model.bin --inputs data/inputs.bin [--alpha 64]
//           [--layers 12] [--boot-par 4] [--debug] [--head-only]
//
// The process plays both roles of the paper's workflow: the client packs and
// encrypts embeddings; the server runs the 12 encrypted encoder layers, the
// pooler dense layer and the polynomial Tanh (Fig. 2); the client decrypts the
// Tanh output and applies the classifier in plaintext. With --debug the secret
// key is also used to decrypt every layer output and compare it with the
// plaintext reference. --head-only encrypts the plaintext layer-11 output
// (ref.x11) and runs only the pooler + Tanh stage.
#include "bp.hpp"
#include "tensor_io.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace bf;

static const int M_LEN = 128, HID = 768, FF = 3072, NH = 12, HD = 64, NL = 12;
// The softmax / LayerNorm denominators of the model are stored per position for length 128.
static_assert(M_LEN == 128, "bert_he only supports input length 128");

struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double lap() {
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        t0 = t1;
        return s;
    }
};

struct Args {
    std::string model = "/app/data/model.bin", inputs = "/app/data/inputs.bin";
    int alpha = 64, layers = NL, boot_par = 4;
    bool debug = false, head_only = false;
};

static Args parse(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (s == "--model") a.model = next();
        else if (s == "--inputs") a.inputs = next();
        else if (s == "--alpha") a.alpha = std::stoi(next());
        else if (s == "--layers") a.layers = std::stoi(next());
        else if (s == "--debug") a.debug = true;
        else if (s == "--head-only") a.head_only = true;
        else if (s == "--boot-par") a.boot_par = std::stoi(next());
        else { std::cerr << "unknown arg " << s << "\n"; std::exit(1); }
    }
    return a;
}

class BlockFormer {
public:
    // Tanh input range: |x| must stay below TANH_R (keep in sync with python/student.py)
    static constexpr double TANH_R = 45.0;

    BlockFormer(const BP &bp, const TensorFile &W, const TensorFile &in, int boot_par)
        : boot_par_(boot_par), bp(bp), W(W), in(in), alpha(bp.alpha), T(HID / bp.alpha),
          delta(HD / bp.alpha) {
        c_ = W.scalar("meta.c");
        p_ = (int)W.scalar("meta.p");
        use_mask_ = W.scalar("meta.mask") > 0.5;
        const Tensor &mk = in("mask");
        nin_ = mk.shape[0];
        mask_.assign(bp.B, std::vector<double>(M_LEN, 0.0));
        for (int b = 0; b < bp.B; ++b)
            for (int j = 0; j < M_LEN; ++j)
                mask_[b][j] = use_mask_ ? mk.at(b % nin_, j) : 1.0;
    }

    // Client: pack (B samples) and encrypt the embeddings into T ciphertexts.
    CtVec encrypt_input(const HEaaN::Encryptor &enc, HEaaN::KeyPack &pack) const {
        const Tensor &e = in("emb");
        CtVec X(T, bp.ct());
#pragma omp parallel for
        for (int i = 0; i < T; ++i) {
            Message msg = bp.make_host([&](int b, int r, int c) { return e.at(b % nin_, r, i * alpha + c); });
            enc.encrypt(msg, pack, X[i]);
        }
        toGpu(X);
        return X;
    }

    // Client (test only): encrypt a plaintext [B][128][768] reference scaled by 1/K.
    CtVec encrypt_ref(const std::string &name, double K, const HEaaN::Encryptor &enc,
                      HEaaN::KeyPack &pack) const {
        const Tensor &e = in(name);
        int n = e.shape[0];
        CtVec X(T, bp.ct());
#pragma omp parallel for
        for (int i = 0; i < T; ++i) {
            Message msg = bp.make_host([&](int b, int r, int c) { return e.at(b % n, r, i * alpha + c) / K; });
            enc.encrypt(msg, pack, X[i]);
        }
        toGpu(X);
        return X;
    }

    // One encoder layer. Input Y encrypts y / K_in at level 12; output likewise.
    // Intermediate results are released as soon as they are no longer needed, to cap the peak (GPU) memory.
    CtVec layer(int l, CtVec Y, double K_in, double &K_out, Timer &tm) {
        auto release = [](auto &...v) { (CtVec().swap(v), ...); };
        const std::string o = "l" + std::to_string(l) + ".";
        auto one = [](int, int, int) { return 1.0; };
        auto vec = [&](const std::string &n) { return &W(o + n); };

        // --- Q, K, V (PCBMM) ---------------------------------------------------
        CtVec Q, K, V;
        for (auto [dst, nm] : {std::pair<CtVec *, const char *>{&Q, "q"}, {&K, "k"}, {&V, "v"}}) {
            const Tensor *w = vec(std::string("w") + nm), *bb = vec(std::string("b") + nm);
            *dst = bp.pcbmm(Y, HID, HID, [&](int i, int j) { return K_in * w->at(i, j); }, one,
                            [&](int, int, int j) { return (*bb)[j]; });
        }
        report(l, "QKV (PCBMM x3)", tm, Q[0]);

        // --- attention per head: SSBMM -> softmax -> SRBMM ------------------------
        const Tensor &Ma = W(o + "m_attn");
        const double K_h = W.scalar(o + "K_h");
        CtVec Hc(T, bp.ct());
        for (int h = 0; h < NH; ++h) {
            CtVec Qh(Q.begin() + h * delta, Q.begin() + (h + 1) * delta);
            CtVec Kh(K.begin() + h * delta, K.begin() + (h + 1) * delta);
            CtVec Vh(V.begin() + h * delta, V.begin() + (h + 1) * delta);
            // ((s/sqrt(d) + c) * M^{-1/p})^p = (s/sqrt(d) + c)^p / M ; masked keys -> 0
            auto root = [&](int r) { return std::pow(Ma.at(h, r), -1.0 / p_); };
            CtVec S = bp.ssbmm(
                Qh, Kh,
                [&](int b, int r, int j) { return mask_[b][j] * root(r) / std::sqrt((double)HD); },
                [&](int b, int r, int j) { return mask_[b][j] * c_ * root(r); });
            for (auto &s : S) softmax_power(s);
            CtVec Hh = bp.srbmm(S, Vh, HD, [&](int, int, int) { return 1.0 / K_h; });
            for (int i = 0; i < delta; ++i) Hc[h * delta + i] = Hh[i];
        }
        release(Q, K, V);
        report(l, "attention (SSBMM+softmax+SRBMM)", tm, Hc[0]);

        bootstrap_all(Hc);
        report(l, "bootstrap #1", tm, Hc[0]);

        // --- output projection + residual ---------------------------------------
        const Tensor &wo = W(o + "wo"), &bo = W(o + "bo");
        CtVec X1 = bp.pcbmm(Hc, HID, HID, [&](int i, int j) { return K_h * wo.at(i, j); }, one,
                            [&](int, int, int j) { return bo[j]; });
        release(Hc);
        for (int i = 0; i < T; ++i) {
            Ciphertext y(bp.ctx_);
            restore_scale(Y[i], K_in, y);
            bp.eval_.add(X1[i], y, X1[i]);
        }
        release(Y);
        report(l, "attn output (PCBMM)", tm, X1[0]);

        // --- LN1 fused into FFN1, GELU (AESPA quadratic) ------------------------
        const Tensor &g1 = W(o + "ln1.g"), &be1 = W(o + "ln1.b"), &M1 = W(o + "ln1.m");
        const Tensor &w1 = W(o + "w1"), &b1 = W(o + "b1"), &ge = W(o + "gelu");
        const double A = ge[0], Bg = ge[1], Cg = ge[2], sa = std::sqrt(A);
        Ciphertext mu1 = bp.row_mean(X1, HID);
        std::vector<double> u(FF, 0.0), bfull(FF, 0.0);
        for (int i = 0; i < HID; ++i)
            for (int j = 0; j < FF; ++j) {
                u[j] += g1[i] * w1.at(i, j);
                bfull[j] += be1[i] * w1.at(i, j);
            }
        CtVec Z = bp.pcbmm(
            X1, HID, FF, [&](int i, int j) { return g1[i] * w1.at(i, j); },
            [&](int, int r, int) { return sa / M1[r]; },
            [&](int, int, int j) { return sa * (bfull[j] + b1[j]) + Bg / (2 * sa); }, &mu1, &u);
        // A x^2 + B x + C = (sqrt(A) x + B/(2 sqrt(A)))^2 + C - B^2/(4A)
        const double gc = Cg - Bg * Bg / (4 * A);
#pragma omp parallel for if(!kUseGpu)
        for (size_t i = 0; i < Z.size(); ++i) {
            bp.mult(Z[i], Z[i], Z[i]);
            bp.eval_.add(Z[i], HEaaN::Complex(gc, 0.0), Z[i]);
        }
        // explicit LN1 output for the residual branch
        CtVec Y1 = layer_norm(X1, mu1, g1, be1, M1, 1.0);
        release(X1);
        report(l, "LN1 + FFN1 (PCBMM) + GELU", tm, Z[0]);

        // --- FFN2 + residual + LN2 ----------------------------------------------
        const Tensor &w2 = W(o + "w2"), &b2 = W(o + "b2");
        CtVec X2 = bp.pcbmm(Z, FF, HID, [&](int i, int j) { return w2.at(i, j); }, one,
                            [&](int, int, int j) { return b2[j]; });
        release(Z);
        for (int i = 0; i < T; ++i) bp.eval_.add(X2[i], Y1[i], X2[i]);
        release(Y1);
        report(l, "FFN2 (PCBMM)", tm, X2[0]);

        K_out = W.scalar(o + "K_y");
        Ciphertext mu2 = bp.row_mean(X2, HID);
        CtVec Y2 = layer_norm(X2, mu2, W(o + "ln2.g"), W(o + "ln2.b"), W(o + "ln2.m"), 1.0 / K_out);
        release(X2);
        report(l, "LN2", tm, Y2[0]);
        bootstrap_all(Y2);
        report(l, "bootstrap #2", tm, Y2[0]);
        return Y2;
    }

    // Pooler (Fig. 2): select the [CLS] row and apply the dense layer with one
    // PCBMM (level 12 -> 10). Every other row is zeroed through the PCBMM row
    // scale so the Tanh polynomials only see in-range values, and the Tanh
    // input scaling 1/TANH_R is folded into the weights and bias (no level).
    CtVec pooler(const CtVec &Y, double K_in, Timer &tm) {
        const Tensor &pw = W("pool.w"), &pb = W("pool.b");
        CtVec P = bp.pcbmm(Y, HID, HID, [&](int i, int j) { return K_in * pw.at(i, j); },
                           [](int, int r, int) { return r == 0 ? 1.0 / TANH_R : 0.0; },
                           [&](int, int r, int j) { return r == 0 ? pb[j] / TANH_R : 0.0; });
        report(-1, "pooler: CLS + dense (PCBMM)", tm, P[0]);
        return P;
    }

    // Tanh (Sec. IV-C.4, same as Powerformer's tanh_he): composition of four odd
    // polynomials of degree 5, 5, 5, 9 applied to x / TANH_R (depth 3+3+3+4 = 13),
    // with one bootstrapping after the second polynomial:
    //   level 10 -> p1 -> 7 -> p2 -> 4 -> BS -> 12 -> p3 -> 9 -> p4 -> 5
    void tanh_he(CtVec &P, Timer &tm) const {
        auto stage = [&](int k) {
#pragma omp parallel for if(!kUseGpu)
            for (size_t i = 0; i < P.size(); ++i) odd_poly(P[i], TANH_C[k]);
        };
        stage(0);
        stage(1);
        report(-1, "tanh p1, p2 (deg 5, 5)", tm, P[0]);
        bootstrap_all(P);
        report(-1, "tanh bootstrap", tm, P[0]);
        stage(2);
        stage(3);
        report(-1, "tanh p3, p4 (deg 5, 9)", tm, P[0]);
    }

    // Plaintext evaluation of the same polynomial composition (error breakdown).
    double tanh_plain(double x) const {
        double y = x / TANH_R;
        for (int k = 0; k < 4; ++k) {
            const double *c = TANH_C[k];
            double y2 = y * y;
            y = y * (c[0] + y2 * (c[1] + y2 * (c[2] + y2 * (c[3] + y2 * c[4]))));
        }
        return y;
    }

    static void decrypt(const Ciphertext &x, const HEaaN::Decryptor &dec, const HEaaN::SecretKey &sk, Message &msg) {
        Ciphertext t = x;
        toCpu(t);
        dec.decrypt(t, sk, msg);
    }

    // Client: decrypt the [CLS] row of a pooler-stage output -> [B][768]
    std::vector<std::vector<double>> decrypt_cls(const CtVec &P, const HEaaN::Decryptor &dec,
                                                 const HEaaN::SecretKey &sk) const {
        std::vector<std::vector<double>> out(bp.B, std::vector<double>(HID));
        for (int i = 0; i < T; ++i) {
            Message msg;
            decrypt(P[i], dec, sk, msg);
            for (int b = 0; b < bp.B; ++b)
                for (int c = 0; c < alpha; ++c) out[b][i * alpha + c] = msg[bp.slot(b, 0, c)].real();
        }
        return out;
    }

    // Client: decrypt a BP matrix (scaled by K) and compare with a plaintext reference
    void compare(const CtVec &Y, double K, const std::string &ref, const HEaaN::Decryptor &dec,
                 const HEaaN::SecretKey &sk) const {
        if (!in.has(ref)) return;
        const Tensor &R = in(ref);
        int nref = std::min<int>(R.shape[0], bp.B);
        double maxerr = 0, maxref = 0, sumerr = 0, sumsq = 0, sumref = 0;
        long cnt = 0;
        for (int i = 0; i < T; ++i) {
            Message msg;
            decrypt(Y[i], dec, sk, msg);
            for (int b = 0; b < nref; ++b)
                for (int r = 0; r < M_LEN; ++r)
                    for (int c = 0; c < alpha; ++c) {
                        double v = msg[bp.slot(b, r, c)].real() * K;
                        double t = R.at(b, r, i * alpha + c);
                        double e = std::fabs(v - t);
                        maxerr = std::max(maxerr, e);
                        maxref = std::max(maxref, std::fabs(t));
                        sumerr += e;
                        sumsq += e * e;
                        sumref += t * t;
                        ++cnt;
                    }
        }
        std::printf("    [pt vs ct] %-9s max abs err %.3e | mean abs err %.3e | rel L2 err %.3e | max|pt| %.2f\n",
                    ref.c_str(), maxerr, sumerr / cnt, std::sqrt(sumsq / sumref), maxref);
        std::fflush(stdout);
    }

private:
    int boot_par_;
    const BP &bp;
    const TensorFile &W, &in;
    const int alpha, T, delta;
    double c_;
    int p_, nin_;
    bool use_mask_;
    std::vector<std::vector<double>> mask_;

    // Powerformer poly_eval/tanh_poly.pkl: odd coefficients c1, c3, c5, c7, c9
    static constexpr double TANH_C[4][5] = {
        {3.840951345006833, -9.451032844637748, 6.610081499630914, 0, 0},
        {2.882244686024931, -4.236217269799818, 2.353972583774886, 0, 0},
        {1.9855107283034723, -1.482094543250944, 0.496202684582134, 0, 0},
        {1.8186175034119008, -1.5453267839233433, 1.2525148971544984, -0.7270009730985733,
         0.20053364378607594}};

    void cmult(const Ciphertext &a, double c, Ciphertext &o) const {
        bp.eval_.mult(a, c, o);  // constant multiply + rescale (one level)
        ++bp.ops.mult_pt;
    }
    void add_aligned(Ciphertext &acc, const Ciphertext &x) const {
        if (acc.getLevel() == x.getLevel()) { bp.eval_.add(acc, x, acc); return; }
        Ciphertext a(bp.ctx_), b(bp.ctx_);
        uint64_t lv = std::min(acc.getLevel(), x.getLevel());
        bp.eval_.levelDown(acc, lv, a);
        bp.eval_.levelDown(x, lv, b);
        bp.eval_.add(a, b, acc);
    }
    // x <- c1 x + c3 x^3 + c5 x^5 [+ c7 x^7 + c9 x^9]  (depth 3, or 4 for degree 9)
    void odd_poly(Ciphertext &x, const double *c) const {
        bool deg9 = c[3] != 0 || c[4] != 0;
        Ciphertext x2(bp.ctx_), x4(bp.ctx_), t(bp.ctx_), u(bp.ctx_), ret(bp.ctx_);
        bp.mult(x, x, x2);                    // L-1
        cmult(x, c[0], ret);                  // L-1
        cmult(x, c[1], t);
        bp.mult(x2, t, u);                    // c3 x^3 : L-2
        add_aligned(ret, u);
        bp.mult(x2, x2, x4);                  // L-2
        cmult(x, c[2], t);
        bp.mult(x4, t, u);                    // c5 x^5 : L-3
        add_aligned(ret, u);
        if (deg9) {
            Ciphertext x8(bp.ctx_), v(bp.ctx_);
            cmult(x, c[3], t);
            bp.mult(x2, t, v);                // c7 x^3 : L-2
            bp.mult(x4, v, u);                // c7 x^7 : L-3
            add_aligned(ret, u);
            bp.mult(x4, x4, x8);              // L-3
            cmult(x, c[4], t);
            bp.mult(x8, t, u);                // c9 x^9 : L-4
            add_aligned(ret, u);
        }
        x = ret;
    }

    void softmax_power(Ciphertext &s) const {
        if (p_ == 4) {
            bp.mult(s, s, s);
            bp.mult(s, s, s);
        } else if (p_ == 2) {
            bp.mult(s, s, s);
        } else {
            throw std::runtime_error("HE softmax supports p = 2 or 4");
        }
    }

    void restore_scale(const Ciphertext &x, double K, Ciphertext &out) const {
        if (K == 1.0) { out = x; return; }
        bp.eval_.multInteger(x, (uint64_t)K, out);  // power of two: no level consumed
    }

    // y = (x - mu) * gamma / (M_row) * s + beta * s
    CtVec layer_norm(const CtVec &X, const Ciphertext &mu, const Tensor &g, const Tensor &be,
                     const Tensor &M, double s) const {
        CtVec Yo(X.size(), bp.ct());
#pragma omp parallel for if(!kUseGpu)
        for (size_t i = 0; i < X.size(); ++i) {
            Ciphertext d(bp.ctx_);
            bp.eval_.sub(X[i], mu, d);
            Message gm = bp.make([&](int, int r, int c) { return s * g[i * alpha + c] / M[r]; });
            Message bm = bp.make([&](int, int, int c) { return s * be[i * alpha + c]; });
            bp.mult(d, gm, Yo[i]);
            bp.eval_.add(Yo[i], bm, Yo[i]);
        }
        return Yo;
    }

    // Bootstrapping needs several GB of scratch memory per call: limit concurrency.
    void bootstrap_all(CtVec &X) const {
#pragma omp parallel for schedule(dynamic) num_threads(boot_par_) if(!kUseGpu)
        for (size_t i = 0; i < X.size(); ++i) bp.bootstrap(X[i]);
    }

    void report(int l, const char *what, Timer &tm, const Ciphertext &x) const {
        syncDevice();
        double s = tm.lap();
        if (l >= 0) std::printf("  layer %2d | %-34s %8.1f s  (level %lu)\n", l, what, s, (unsigned long)x.getLevel());
        else std::printf("  head     | %-34s %8.1f s  (level %lu)\n", what, s, (unsigned long)x.getLevel());
        std::fflush(stdout);
    }
};

int main(int argc, char **argv) {
    Args args = parse(argc, argv);
    printMode();
    Timer total, tm;

    TensorFile W(args.model), in(args.inputs);
    if (in("emb").shape[1] != (uint32_t)M_LEN || W("l0.ln1.m").size() != (size_t)M_LEN) {
        std::cerr << "bert_he only supports input length " << M_LEN << "\n";
        return 1;
    }
    std::printf("Loaded model/inputs in %.1f s\n", tm.lap());

    HEaaN::ParameterPreset preset = HEaaN::ParameterPreset::FGb;
    HEaaN::Context context = HEaaN::makeContext(preset);
    const auto log_slots = HEaaN::getLogFullSlots(context);
    HEaaN::SecretKey sk(context);
    HEaaN::KeyPack pack(context);
    HEaaN::KeyGenerator keygen(context, sk, pack);
    prepareBootstrap(context, keygen, log_slots);
    keygen.genCommonKeys();
    HEaaN::Encryptor enc(context);
    HEaaN::Decryptor dec(context);
    HEaaN::HomEvaluator eval(context, pack);
    Bootstrapper boot(eval, log_slots);
    std::printf("HEaaN FGb: slots = %d; keygen+setup %.1f s\n", 1 << (int)log_slots, tm.lap());

    BP bp(context, eval, boot, log_slots, M_LEN, args.alpha);
    if (HD % args.alpha || M_LEN % args.alpha || bp.B < 1) {
        std::cerr << "alpha must divide 64 and 128\n";
        return 1;
    }
    std::printf("Block packing: m = %d, alpha = %d -> batch B = %d samples per ciphertext, "
                "%d ciphertexts per 128x768 matrix\n", M_LEN, args.alpha, bp.B, HID / args.alpha);

    BlockFormer model(bp, W, in, args.boot_par);
    CtVec Y = model.encrypt_input(enc, pack);
    std::printf("Client: encrypted input batch in %.1f s (level %lu)\n", tm.lap(), (unsigned long)Y[0].getLevel());

    double K = 1.0;
    int run_layers = args.head_only ? 0 : args.layers;
    if (args.head_only) {
        K = W.scalar("l11.K_y");
        Y = model.encrypt_ref("ref.x11", K, enc, pack);
        std::printf("Head-only test: encrypted plaintext layer-11 output (ref.x11 / %.0f)\n", K);
        tm.lap();
    }
    for (int l = 0; l < run_layers; ++l) {
        Timer lt;
        double K_next;
        bp.ops.reset();
        Y = model.layer(l, std::move(Y), K, K_next, tm);
        K = K_next;
        std::printf("  layer %2d done in %.1f s | ops: pt-mult %ld, ct-mult %ld, key-switch rot %ld, bootstrap %ld\n",
                    l, lt.lap(), bp.ops.mult_pt.load(), bp.ops.mult_ct.load(), bp.ops.rot.load(), bp.ops.boot.load());
        if (args.debug) model.compare(Y, K, "ref.x" + std::to_string(l), dec, sk);
    }

    if (args.head_only || args.layers == NL) {
        Timer ht;
        bp.ops.reset();
        CtVec P = model.pooler(Y, K, tm);
        std::vector<std::vector<double>> pre;
        if (args.debug) pre = model.decrypt_cls(P, dec, sk);  // x / TANH_R before Tanh
        model.tanh_he(P, tm);
        std::printf("  head done in %.1f s | ops: pt-mult %ld, ct-mult %ld, key-switch rot %ld, bootstrap %ld\n",
                    ht.lap(), bp.ops.mult_pt.load(), bp.ops.mult_ct.load(), bp.ops.rot.load(), bp.ops.boot.load());
        auto pooled = model.decrypt_cls(P, dec, sk);  // client decrypts the Tanh output
        const Tensor &ref = in("ref.pool_pre"), &rl = in("ref.logits"), &labels = in("labels");
        const Tensor &cw = W("cls.w"), &cb = W("cls.b");
        int n = std::min<int>(bp.B, ref.shape[0]), agree = 0, correct = 0;
        double maxerr = 0, maxpre = 0, maxpoly = 0, sumsq = 0, sumref = 0;
        std::printf("\nClient (plaintext): classifier on the decrypted Tanh output\n");
        std::printf("sample | max|ct-tanh(pt)| | ct logits           | pt logits           | ct pred | pt pred | label\n");
        for (int b = 0; b < n; ++b) {
            double e = 0, lg[2] = {cb[0], cb[1]};
            for (int j = 0; j < HID; ++j) {
                double t = std::tanh(ref.at(b, j)), d = pooled[b][j] - t;
                e = std::max(e, std::fabs(d));
                sumsq += d * d;
                sumref += t * t;
                if (!pre.empty()) maxpre = std::max(maxpre, std::fabs(pre[b][j] * BlockFormer::TANH_R - ref.at(b, j)));
                maxpoly = std::max(maxpoly, std::fabs(model.tanh_plain(ref.at(b, j)) - t));
                lg[0] += pooled[b][j] * cw.at(j, 0);
                lg[1] += pooled[b][j] * cw.at(j, 1);
            }
            maxerr = std::max(maxerr, e);
            int pred = lg[1] > lg[0], ppred = rl.at(b, 1) > rl.at(b, 0);
            agree += pred == ppred;
            correct += pred == (int)labels[b];
            std::printf("%6d | %16.3e | %8.4f %8.4f | %8.4f %8.4f | %7d | %7d | %5d\n", b, e, lg[0], lg[1],
                        rl.at(b, 0), rl.at(b, 1), pred, ppred, (int)labels[b]);
        }
        if (!pre.empty()) std::printf("pre-tanh pooler (ct vs pt): max abs err %.3e\n", maxpre);
        std::printf("Tanh output (ct vs exact tanh of pt): max abs err %.3e, rel L2 err %.3e\n",
                    maxerr, std::sqrt(sumsq / sumref));
        std::printf("  of which polynomial approximation error (plaintext): max %.3e\n", maxpoly);
        std::printf("ct vs pt prediction agreement: %d/%d, ct accuracy on batch: %d/%d\n", agree, n, correct, n);
    }
    double tot = total.lap();
    std::printf("Total wall time %.1f s (amortized %.1f s per sample, B = %d)\n", tot, tot / bp.B, bp.B);
    return 0;
}
