"""Export the HE-friendly student and a batch of client inputs for bert_he.

model.bin   : weights (x @ W orientation), approximation constants and
              bootstrap scaling factors.
inputs.bin  : client-side embeddings (after the real embedding LayerNorm),
              attention masks, labels and plaintext reference outputs
              (every layer output and the pooler dense output before tanh).
"""
import argparse
import math
import os
import struct

import numpy as np
import torch

from eval_plain import load_data
from student import Student, aespa_coeffs, load_state, L


def write_tensors(path, tensors):
    with open(path, "wb") as f:
        f.write(b"BFT1")
        f.write(struct.pack("<I", len(tensors)))
        for name, arr in tensors.items():
            arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
            if arr.ndim == 0:
                arr = arr.reshape(1)
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", arr.ndim))
            f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
            f.write(arr.tobytes())


def pow2_ceil(x):
    return float(2 ** math.ceil(math.log2(max(x, 1e-6))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/app/model/rte_707.pt")
    ap.add_argument("--task", default="rte")
    ap.add_argument("--c", type=float, default=5.0)
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--mask", default="mult", choices=["mult", "none"])
    ap.add_argument("--calib", type=int, default=128, help="samples used to size bootstrap scaling")
    ap.add_argument("--offset", type=int, default=0, help="first validation sample to export")
    ap.add_argument("--alpha", type=int, default=64, choices=[64, 32, 16, 8, 4, 2, 1],
                    help="BP parameter, same as bert_he; exports one batch of B = 256 / alpha samples")
    ap.add_argument("--ref-samples", type=int, default=8, help="samples with per-layer references")
    ap.add_argument("--out", default="/app/data")
    args = ap.parse_args()
    torch.set_num_threads(16)
    os.makedirs(args.out, exist_ok=True)

    sd = load_state(args.model)
    st = Student(sd, c=args.c, p=args.p, mask_mode=args.mask)
    ids, tt, mask, labels = load_data(args.task, 128, None)
    use_mask = args.mask == "mult"

    # ---- calibration: value ranges at the two bootstrapping points ----------
    tr = {}
    with torch.no_grad():
        n = min(args.calib, len(ids))
        st.forward(ids[:n], tt[:n], mask[:n] if use_mask else None, trace=tr)
    margin = 1.5
    K_h = [pow2_ceil(margin * v.item()) for v in tr["h"]]
    K_y = [pow2_ceil(margin * v.item()) for v in tr["x"]]
    print("max|h| per layer :", [round(v.item(), 2) for v in tr["h"]])
    print("max|y| per layer :", [round(v.item(), 2) for v in tr["x"]])
    print("K_h:", K_h, "\nK_y:", K_y)

    # ---- model.bin ----------------------------------------------------------
    T = {"meta.c": args.c, "meta.p": args.p, "meta.mask": 1.0 if use_mask else 0.0}
    for i in range(L):
        p = f"bert.encoder.layer.{i}."
        o = f"l{i}."
        for nm, key in (("wq", "attention.self.query"), ("wk", "attention.self.key"),
                        ("wv", "attention.self.value"), ("wo", "attention.output.dense"),
                        ("w1", "intermediate.dense"), ("w2", "output.dense")):
            T[o + nm] = sd[p + key + ".weight"].T.numpy()
            T[o + "b" + nm[1:]] = sd[p + key + ".bias"].numpy()
        T[o + "m_attn"] = sd[p + "attention.self.batch_method.running_denominator"][0, :, :, 0].numpy()
        for nm, key in (("ln1", "attention.output.LayerNorm"), ("ln2", "output.LayerNorm")):
            T[o + nm + ".g"] = sd[p + key + ".weight"].numpy()
            T[o + nm + ".b"] = sd[p + key + ".bias"].numpy()
            T[o + nm + ".m"] = sd[p + key + ".batch_method.running_denominator"][0, :, 0].numpy()
        T[o + "gelu"] = np.array(aespa_coeffs(sd, i))
        T[o + "K_h"] = K_h[i]
        T[o + "K_y"] = K_y[i]
    T["pool.w"] = sd["bert.pooler.dense.weight"].T.numpy()
    T["pool.b"] = sd["bert.pooler.dense.bias"].numpy()
    # the classifier runs on the client in plaintext after decryption
    T["cls.w"] = sd["classifier.weight"].T.numpy()
    T["cls.b"] = sd["classifier.bias"].numpy()
    write_tensors(f"{args.out}/model.bin", T)

    # ---- inputs.bin ---------------------------------------------------------
    sl = slice(args.offset, args.offset + 256 // args.alpha)  # B = 32768 slots / (128 * alpha)
    ids, tt, mask, labels = ids[sl], tt[sl], mask[sl], labels[sl]
    I = {"emb": None, "mask": mask.numpy(), "labels": labels.numpy()}
    nref = min(args.ref_samples, len(ids))
    with torch.no_grad():
        I["emb"] = st.embed(ids, tt).numpy()
        x = I["emb"]
        xt = torch.from_numpy(x)
        for i in range(L):
            xt = st.layer(xt, i, mask if use_mask else None)
            I[f"ref.x{i}"] = xt[:nref].numpy()
        # pooler dense output (input of tanh) for the [CLS] row
        I["ref.pool_pre"] = st.lin(xt[:, 0], "bert.pooler.dense").numpy()
        I["ref.logits"] = st.head(xt).numpy()
    write_tensors(f"{args.out}/inputs.bin", I)
    print(f"exported {len(ids)} samples (offset {args.offset}) to {args.out}; plaintext preds "
          f"{I['ref.logits'].argmax(-1).tolist()} labels {labels.tolist()}")


if __name__ == "__main__":
    main()
