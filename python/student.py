"""Plaintext reference of the HE-friendly BlockFormer student (BERT-base).

Non-linear replacements follow the paper (IEEE Access 2026, Sec. IV-C) and the
training code it builds on (Powerformer powerformer_plain/models/*.py):
  * GELU      -> AESPA: gamma * sum_{i=1,2} f_i * (h_i(x) - mu_i) / sqrt(var_i + eps) + beta
                 with Hermite h1=x, h2=(x^2-1)/sqrt(2), f=[0, 1/2, 1/sqrt(4pi)]
  * Softmax   -> (x + c)^p / M * mask   (M = attention.self.batch_method.running_denominator)
  * LayerNorm -> gamma * (x - mu) / M + beta   (M = *.LayerNorm.batch_method.running_denominator)
  * Tanh      -> composition of four odd polynomials applied to x / TANH_R, same as bert_he.cpp
                 (tanh="exact" uses the real Tanh instead)
The embedding LayerNorm is a real LayerNorm: it runs on the client before encryption.
"""
import math
import torch

# f0 = 0 as in the training code (Powerformer HERMITE_GELU)
F_HERMITE = (0.0, 0.5, 1.0 / math.sqrt(4 * math.pi))
H, D, L = 12, 64, 12

# Keep in sync with TANH_R and TANH_C in bert/bert_he.cpp. Coefficients c1, c3, c5, c7, c9
# from Powerformer poly_eval/tanh_poly.pkl; |x| must stay below TANH_R.
TANH_R = 45.0
TANH_C = (
    (3.840951345006833, -9.451032844637748, 6.610081499630914, 0.0, 0.0),
    (2.882244686024931, -4.236217269799818, 2.353972583774886, 0.0, 0.0),
    (1.9855107283034723, -1.482094543250944, 0.496202684582134, 0.0, 0.0),
    (1.8186175034119008, -1.5453267839233433, 1.2525148971544984, -0.7270009730985733,
     0.20053364378607594),
)


def tanh_poly(x):
    y = x / TANH_R
    for c in TANH_C:
        y2 = y * y
        y = y * (c[0] + y2 * (c[1] + y2 * (c[2] + y2 * (c[3] + y2 * c[4]))))
    return y


def load_state(path):
    sd = torch.load(path, map_location="cpu")
    return {k: v.double() for k, v in sd.items() if not k.startswith("teacher.")}


def aespa_coeffs(sd, i, eps=1e-5, stats=None):
    """Return (A, B, C) with GELU_approx(x) = A x^2 + B x + C.

    stats: optional (mean, var) pairs overriding the stored ones (used to
    mimic the original code, which normalized with the current batch)."""
    p = f"bert.encoder.layer.{i}.intermediate.act_gelu."
    g, b = sd[p + "scale"].item(), sd[p + "shift"].item()
    mu, var = stats if stats is not None else (sd[p + "mean"].tolist(), sd[p + "var"].tolist())
    f0, f1, f2 = F_HERMITE
    s1, s2 = math.sqrt(var[0] + eps), math.sqrt(var[1] + eps)
    r2 = math.sqrt(2.0)
    A = g * f2 / (s2 * r2)
    B = g * f1 / s1
    C = g * (f0 - f1 * mu[0] / s1 + f2 * (-1.0 / r2 - mu[1]) / s2) + b
    return A, B, C


class Student:
    def __init__(self, sd, c=5.0, p=4, mask_mode="mult", relu=False, gelu_stats="fixed",
                 tanh="poly"):
        """gelu_stats: 'fixed' = stored Hermite-GELU statistics (HE-compatible);
        'batch' = statistics of the current batch (original Powerformer eval).
        tanh: 'poly' = polynomial Tanh of the HE pipeline; 'exact' = torch.tanh."""
        self.sd, self.c, self.p, self.mask_mode, self.relu = sd, c, p, mask_mode, relu
        self.gelu_stats = gelu_stats
        self.tanh = torch.tanh if tanh == "exact" else tanh_poly

    def embed(self, ids, tt):
        sd = self.sd
        m = ids.shape[1]
        x = (sd["bert.embeddings.word_embeddings.weight"][ids]
             + sd["bert.embeddings.position_embeddings.weight"][:m][None]
             + sd["bert.embeddings.token_type_embeddings.weight"][tt])
        return torch.nn.functional.layer_norm(
            x, (768,), sd["bert.embeddings.LayerNorm.weight"],
            sd["bert.embeddings.LayerNorm.bias"], eps=1e-12)

    def lin(self, x, name):
        return x @ self.sd[name + ".weight"].T + self.sd[name + ".bias"]

    def ln(self, x, name):
        M = self.sd[name + ".batch_method.running_denominator"][0]  # (m,1)
        mu = x.mean(-1, keepdim=True)
        return self.sd[name + ".weight"] * (x - mu) / M + self.sd[name + ".bias"]

    def layer(self, x, i, mask=None, trace=None):
        pre = f"bert.encoder.layer.{i}."
        Bn, m, _ = x.shape
        q = self.lin(x, pre + "attention.self.query").view(Bn, m, H, D).transpose(1, 2)
        k = self.lin(x, pre + "attention.self.key").view(Bn, m, H, D).transpose(1, 2)
        v = self.lin(x, pre + "attention.self.value").view(Bn, m, H, D).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(D)
        M = self.sd[pre + "attention.self.batch_method.running_denominator"]  # (1,H,m,1)
        a = (torch.relu(s + self.c) if self.relu else (s + self.c)) ** self.p
        if mask is not None and self.mask_mode == "mult":
            a = a * mask[:, None, None, :]
        if trace is not None:
            trace.setdefault("rowsum", []).append((a.sum(-1, keepdim=True), M))
        a = a / M
        h = (a @ v).transpose(1, 2).reshape(Bn, m, H * D)
        o = self.lin(h, pre + "attention.output.dense")
        x1 = self.ln(o + x, pre + "attention.output.LayerNorm")
        t = self.lin(x1, pre + "intermediate.dense")
        stats = None
        if self.gelu_stats == "batch":
            h2 = (t * t - 1) / math.sqrt(2)
            stats = ([t.mean().item(), h2.mean().item()], [t.var().item(), h2.var().item()])
        A, B, C = aespa_coeffs(self.sd, i, stats=stats)
        g = A * t * t + B * t + C
        o2 = self.lin(g, pre + "output.dense")
        x2 = self.ln(o2 + x1, pre + "output.LayerNorm")
        if trace is not None:
            for key, val in (("qkv", torch.stack([q, k, v]).abs().max()), ("s", s),
                             ("h", h), ("x1_pre", o + x), ("t", t), ("g", g),
                             ("x2_pre", o2 + x1), ("x", x2)):
                trace.setdefault(key, []).append(val if key == "qkv" else val.abs().max())
        return x2

    def head(self, x):
        pooled = self.tanh(self.lin(x[:, 0], "bert.pooler.dense"))
        return self.lin(pooled, "classifier")

    def forward(self, ids, tt, mask=None, layers=L, trace=None):
        x = self.embed(ids, tt)
        for i in range(layers):
            x = self.layer(x, i, mask, trace)
        return x
