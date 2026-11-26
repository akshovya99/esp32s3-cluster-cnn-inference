#!/usr/bin/env python3
"""
Accuracy of the deployed INT8 models on the FULL PlantVillage test split, with 95% Wilson intervals.

Why this equals the cluster's accuracy: int_forward() mirrors cnn_int8.h bit for bit, and the boards
reproduce the header's golden logits exactly (0 mismatches). So host accuracy == on-board accuracy.

Usage (Colab or PC with tensorflow + tensorflow_datasets, plant_cnn.py in the same folder):
  python eval_accuracy.py model_A.h model_B.h
"""
import math
import re
import sys

import numpy as np

import plant_cnn as pc


def parse_header(path, name):
    txt = open(path).read()
    defs = {k: int(v) for k, v in re.findall(r"#define\s+(M%s_\w+)\s+(-?\d+)" % name, txt)}
    arrs = {}
    for ctype, an, body in re.findall(r"static const (int8_t|int32_t)\s+(M%s_\w+)\[\d+\]\s*=\s*\{(.*?)\};" % name,
                                      txt, re.S):
        arrs[an] = np.array([int(v) for v in body.replace("\n", " ").split(",") if v.strip()],
                            dtype=np.int8 if ctype == "int8_t" else np.int32)
    ch = [defs["M%s_COUT%d" % (name, l)] for l in (1, 2, 3)]
    cin = [3, ch[0], ch[1]]
    P = {"W": [], "B": [], "mult": [], "shift": []}
    for l in range(3):
        P["W"].append(arrs["M%s_W%d" % (name, l + 1)].reshape(ch[l], cin[l], 3, 3))
        P["B"].append(arrs["M%s_B%d" % (name, l + 1)])
        P["mult"].append(defs["M%s_MULT%d" % (name, l + 1)])
        P["shift"].append(defs["M%s_SHIFT%d" % (name, l + 1)])
    P["fcw"] = arrs["M%s_FCW" % name].reshape(pc.NCLASS, ch[2])
    P["fcb"] = arrs["M%s_FCB" % name]
    ng = defs["M%s_NGOLD" % name]
    gold = {"img": arrs["M%s_GOLD_IMG" % name].reshape(ng, 3, 64, 64),
            "logits": arrs["M%s_GOLD_LOGITS" % name].reshape(ng, pc.NCLASS),
            "label": arrs["M%s_GOLD_LABEL" % name]}
    return P, gold


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def mcnemar_p(b, c):
    """Exact two-sided binomial test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    ha, hb = sys.argv[1], sys.argv[2]
    models = {"A": parse_header(ha, "A"), "B": parse_header(hb, "B")}

    # sanity: header self-check (Python int_forward must reproduce the stored golden logits)
    for n, (P, g) in models.items():
        ok = all(np.array_equal(pc.int_forward(P, g["img"][i]).astype(np.int32), g["logits"][i])
                 for i in range(len(g["img"])))
        print("Model %s: int_forward reproduces header golden logits: %s" % (n, ok))
        assert ok

    print("Loading PlantVillage test split ...")
    _, _, (Xte, Yte) = pc.load_plantvillage()
    print("test images:", len(Xte))

    # sanity: split must match the one used for export (first golden labels = first test labels)
    for n, (P, g) in models.items():
        same = np.array_equal(Yte[:len(g["label"])], g["label"])
        print("Model %s: test split matches export (golden labels equal first test labels): %s" % (n, same))
        assert same, "different split; accuracy would not describe the deployed model"

    correct = {}
    for n, (P, g) in models.items():
        c = np.zeros(len(Xte), dtype=bool)
        for i in range(len(Xte)):
            im = pc.to_int8_image(Xte[i].transpose(2, 0, 1).astype(np.float64) / 255.0)
            c[i] = int(np.argmax(pc.int_forward(P, im))) == int(Yte[i])
            if (i + 1) % 1000 == 0:
                print("  model %s: %d/%d" % (n, i + 1, len(Xte)), flush=True)
        correct[n] = c
        p, lo, hi = wilson(int(c.sum()), len(c))
        print("Model %s: INT8 accuracy %.2f%%  (95%% CI %.2f to %.2f)  n=%d" % (n, 100 * p, 100 * lo, 100 * hi, len(c)))

    b = int((correct["A"] & ~correct["B"]).sum())
    c = int((~correct["A"] & correct["B"]).sum())
    print("A right & B wrong: %d | A wrong & B right: %d | McNemar exact p = %.3g" % (b, c, mcnemar_p(b, c)))


if __name__ == "__main__":
    main()
