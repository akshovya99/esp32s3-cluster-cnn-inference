#!/usr/bin/env python3
"""
Plant-disease CNN (models A and B): train, quantize to INT8, export C headers.

  python plant_cnn.py train      # Colab or PC with TensorFlow; writes export/ and export.zip
  python plant_cnn.py selftest   # numpy-only check against the C kernels (needs gcc + cnn_int8.h)

Network (both models): input 3x64x64 INT8, then 3 x [conv3x3 same + ReLU + maxpool2],
global average pool, fully connected to 38 classes.
  Model A channels: 12, 24, 48      Model B channels: 24, 48, 96
Integer scheme (must match cnn_int8.h exactly):
  input  = round(x*127), x in [0,1]
  conv   : acc(int32) = bias + sum(w_int8 * a_int8);  a_out = clamp((acc*mult + 2^(shift-1)) >> shift, 0, 127)
  pool   : 2x2 max;  GAP: (sum + n/2) / n;  FC: int32 logits (no requantization needed for argmax)
"""
import math
import os
import struct
import subprocess
import sys
import zipfile

import numpy as np

NCLASS = 38
MODELS = {"A": (12, 24, 48), "B": (24, 48, 96)}
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- numpy kernels
def im2col(x):
    """x (cin,h,w) -> (cin*9, h*w), zero padding 1, column order ci*9 + ky*3 + kx."""
    cin, h, w = x.shape
    xp = np.zeros((cin, h + 2, w + 2), dtype=x.dtype)
    xp[:, 1:-1, 1:-1] = x
    cols = np.stack([xp[:, ky:ky + h, kx:kx + w] for ky in range(3) for kx in range(3)], axis=1)
    return cols.reshape(cin * 9, h * w)


def pool2(a):
    c, h, w = a.shape
    return a.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))


def conv_f(x, W, b):
    """Float conv (no ReLU): x (cin,h,w), W (cout,cin,3,3) -> (cout,h,w)."""
    cin, h, w = x.shape
    acc = W.reshape(W.shape[0], -1).astype(np.float64) @ im2col(x.astype(np.float64)) + b.astype(np.float64)[:, None]
    return acc.reshape(-1, h, w)


def float_forward(F, x):
    a = x.astype(np.float64)
    for l in range(3):
        a = pool2(np.maximum(conv_f(a, F["W"][l], F["b"][l]), 0))
    feat = a.reshape(a.shape[0], -1).mean(axis=1)
    return F["fcw"].astype(np.float64) @ feat + F["fcb"].astype(np.float64)


def conv_q(x, W, b, mult, shift):
    cin, h, w = x.shape
    # float64 matmul is exact for these integer magnitudes (< 2^53), regardless of summation order
    acc = W.reshape(W.shape[0], -1).astype(np.float64) @ im2col(x.astype(np.float64))
    acc = np.rint(acc).astype(np.int64) + b.astype(np.int64)[:, None]
    v = (acc * np.int64(mult) + (np.int64(1) << (shift - 1))) >> shift
    return np.clip(v, 0, 127).reshape(-1, h, w)


def int_forward(P, x):
    """x: int8 CHW (3,64,64). Returns int64 logits (38,). Mirrors cnn_int8.h bit for bit."""
    a = x.astype(np.int64)
    for l in range(3):
        a = pool2(conv_q(a, P["W"][l], P["B"][l], P["mult"][l], P["shift"][l]))
    c = a.shape[0]
    n = a.shape[1] * a.shape[2]
    feat = (a.reshape(c, n).sum(axis=1) + n // 2) // n
    return P["fcw"].astype(np.int64) @ feat + P["fcb"].astype(np.int64)


# ----------------------------------------------------------------------------- quantization
def pick_mult_shift(r):
    shift = int(math.floor(math.log2((2 ** 30) / r)))
    shift = min(max(shift, 1), 62)
    mult = int(round(r * (2 ** shift)))
    assert 0 < mult < 2 ** 31, (r, mult, shift)
    return mult, shift


def quantize(F, calib):
    """F: float weights {W[3] (cout,cin,3,3), b[3], fcw (38,c3), fcb (38,)}; calib: float images (N,3,64,64) in [0,1]."""
    s_in = 1.0 / 127.0
    samples = [[], [], []]
    for img in calib:
        a = img.astype(np.float64)
        for l in range(3):
            c = np.maximum(conv_f(a, F["W"][l], F["b"][l]), 0)
            samples[l].append(c.ravel()[::5])
            a = pool2(c)
    s_out = [max(float(np.percentile(np.concatenate(s), 99.9)), 1e-6) / 127.0 for s in samples]

    P = {"W": [], "B": [], "mult": [], "shift": [], "scales": {"s_in": s_in, "s_out": s_out}}
    s_prev = s_in
    for l in range(3):
        sw = float(np.abs(F["W"][l]).max()) / 127.0
        Wq = np.clip(np.rint(F["W"][l] / sw), -127, 127).astype(np.int8)
        bq = np.rint(F["b"][l] / (s_prev * sw))
        assert np.abs(bq).max() < 2 ** 31
        mult, shift = pick_mult_shift(s_prev * sw / s_out[l])
        P["W"].append(Wq)
        P["B"].append(bq.astype(np.int32))
        P["mult"].append(mult)
        P["shift"].append(shift)
        s_prev = s_out[l]
    swf = float(np.abs(F["fcw"]).max()) / 127.0
    P["fcw"] = np.clip(np.rint(F["fcw"] / swf), -127, 127).astype(np.int8)
    P["fcb"] = np.rint(F["fcb"] / (s_prev * swf)).astype(np.int32)
    P["scales"]["fc_logit_scale"] = s_prev * swf
    return P


def to_int8_image(x01):
    return np.clip(np.rint(x01 * 127.0), 0, 127).astype(np.int8)


# ----------------------------------------------------------------------------- C export
def c_array(ctype, name, arr, per_line=16):
    flat = np.asarray(arr).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append("    " + ", ".join(str(int(v)) for v in flat[i:i + per_line]) + ",")
    return "static const %s %s[%d] = {\n%s\n};\n" % (ctype, name, len(flat), "\n".join(lines))


def export_c(P, name, gold_imgs, gold_labels, outdir):
    """Writes <outdir>/model_<name>.h. Weight layout: conv W[cout][cin][3][3], FC W[38][c3]."""
    c = MODELS[name]
    cin = (3, c[0], c[1])
    s = ["// Generated by plant_cnn.py. Model %s. Do not edit." % name,
         "#pragma once", "#include <stdint.h>", ""]
    for l in range(3):
        s.append("#define M%s_CIN%d %d" % (name, l + 1, cin[l]))
        s.append("#define M%s_COUT%d %d" % (name, l + 1, c[l]))
        s.append("#define M%s_MULT%d %d" % (name, l + 1, P["mult"][l]))
        s.append("#define M%s_SHIFT%d %d" % (name, l + 1, P["shift"][l]))
    s += ["#define M%s_NCLASS %d" % (name, NCLASS), "#define M%s_NGOLD %d" % (name, len(gold_imgs)), ""]
    for l in range(3):
        s.append(c_array("int8_t", "M%s_W%d" % (name, l + 1), P["W"][l]))
        s.append(c_array("int32_t", "M%s_B%d" % (name, l + 1), P["B"][l]))
    s.append(c_array("int8_t", "M%s_FCW" % name, P["fcw"]))
    s.append(c_array("int32_t", "M%s_FCB" % name, P["fcb"]))
    logits = np.stack([int_forward(P, g) for g in gold_imgs]).astype(np.int32)
    s.append(c_array("int8_t", "M%s_GOLD_IMG" % name, np.stack(gold_imgs), per_line=32))
    s.append(c_array("int32_t", "M%s_GOLD_LOGITS" % name, logits))
    s.append(c_array("int32_t", "M%s_GOLD_LABEL" % name, np.asarray(gold_labels, dtype=np.int32)))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "model_%s.h" % name)
    with open(path, "w") as f:
        f.write("\n".join(s))
    return path


# ----------------------------------------------------------------------------- training (needs TensorFlow)
def load_plantvillage(seed=0):
    import tensorflow as tf
    import tensorflow_datasets as tfds
    ds = tfds.load("plant_village", split="train", as_supervised=True)
    ds = ds.map(lambda im, lb: (tf.cast(tf.image.resize(im, (64, 64), antialias=True), tf.uint8), lb),
                num_parallel_calls=tf.data.AUTOTUNE).batch(512)
    xs, ys = [], []
    for xb, yb in tfds.as_numpy(ds):
        xs.append(xb)
        ys.append(yb)
    X = np.concatenate(xs)
    Y = np.concatenate(ys).astype(np.int64)
    idx = np.random.RandomState(seed).permutation(len(X))
    X, Y = X[idx], Y[idx]
    n = len(X)
    a, b = int(n * 0.8), int(n * 0.9)
    return (X[:a], Y[:a]), (X[a:b], Y[a:b]), (X[b:], Y[b:])


def build_keras(ch):
    from tensorflow import keras
    from tensorflow.keras import layers
    m = keras.Sequential([layers.Input((64, 64, 3))])
    for c in ch:
        m.add(layers.Conv2D(c, 3, padding="same", activation="relu"))
        m.add(layers.MaxPooling2D(2))
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dense(NCLASS))
    return m


def keras_to_float_params(m):
    convs = [l for l in m.layers if l.__class__.__name__ == "Conv2D"]
    dense = [l for l in m.layers if l.__class__.__name__ == "Dense"][0]
    F = {"W": [], "b": []}
    for l in convs:
        k, b = l.get_weights()                      # k: (3,3,cin,cout)
        F["W"].append(np.ascontiguousarray(k.transpose(3, 2, 0, 1)))
        F["b"].append(b)
    k, b = dense.get_weights()                       # k: (c3, 38)
    F["fcw"] = np.ascontiguousarray(k.T)
    F["fcb"] = b
    return F


def train_all(epochs=15):
    import tensorflow as tf
    from tensorflow import keras
    print("Loading PlantVillage ...")
    (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = load_plantvillage()
    print("train %d  val %d  test %d" % (len(Xtr), len(Xva), len(Xte)))
    outdir = os.path.join(os.getcwd(), "export")
    os.makedirs(outdir, exist_ok=True)
    report = []
    for name, ch in MODELS.items():
        print("=== Model %s %s ===" % (name, ch))
        m = build_keras(ch)
        m.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
        aug = keras.Sequential([keras.layers.RandomFlip("horizontal_and_vertical")])
        tr = tf.data.Dataset.from_tensor_slices((Xtr, Ytr)).shuffle(10000, seed=1).batch(128)
        tr = tr.map(lambda x, y: (aug(tf.cast(x, tf.float32) / 255.0, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)
        va = tf.data.Dataset.from_tensor_slices((Xva, Yva)).batch(256).map(
            lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
        m.fit(tr, validation_data=va, epochs=epochs, verbose=2)
        te_x = Xte.astype(np.float32) / 255.0
        float_acc = float((m.predict(te_x, batch_size=256, verbose=0).argmax(1) == Yte).mean())

        F = keras_to_float_params(m)
        calib = [np.ascontiguousarray(Xtr[i].transpose(2, 0, 1)).astype(np.float64) / 255.0 for i in range(200)]
        P = quantize(F, calib)
        nq = min(1000, len(Xte))
        imgs = [to_int8_image(Xte[i].transpose(2, 0, 1).astype(np.float64) / 255.0) for i in range(nq)]
        preds = np.array([int(np.argmax(int_forward(P, im))) for im in imgs])
        int_acc = float((preds == Yte[:nq]).mean())
        kp = m.predict(te_x[:nq], batch_size=256, verbose=0).argmax(1)
        agree = float((preds == kp).mean())
        print("Model %s: float acc %.4f | INT8 acc (first %d test imgs) %.4f | INT8 vs float agreement %.4f"
              % (name, float_acc, nq, int_acc, agree))
        report.append((name, float_acc, nq, int_acc, agree,
                       sum(w.size for w in P["W"]) + P["fcw"].size))
        export_c(P, name, imgs[:8], Yte[:8], outdir)
    with open(os.path.join(outdir, "report.txt"), "w") as f:
        for r in report:
            f.write("Model %s: float acc %.4f | INT8 acc (%d test imgs) %.4f | agreement %.4f | weight bytes %d\n" % r)
    zp = os.path.join(os.getcwd(), "export.zip")
    with zipfile.ZipFile(zp, "w") as z:
        for fn in os.listdir(outdir):
            z.write(os.path.join(outdir, fn), fn)
    print("Wrote", zp)
    try:
        from google.colab import files
        files.download(zp)
    except Exception:
        pass


# ----------------------------------------------------------------------------- self test (numpy only)
def selftest():
    rs = np.random.RandomState(7)
    ok = True
    ref_c = os.path.join(HERE, "ref_run.c")
    ref_bin = os.path.join(HERE, "ref_run")
    subprocess.check_call(["gcc", "-O2", "-Wall", "-o", ref_bin, ref_c])
    for name, ch in MODELS.items():
        cin = (3, ch[0], ch[1])
        F = {"W": [], "b": []}
        for l in range(3):
            F["W"].append((rs.randn(ch[l], cin[l], 3, 3) * math.sqrt(2.0 / (cin[l] * 9))).astype(np.float32))
            F["b"].append((rs.randn(ch[l]) * 0.05).astype(np.float32))
        F["fcw"] = (rs.randn(NCLASS, ch[2]) * 0.3).astype(np.float32)
        F["fcb"] = (rs.randn(NCLASS) * 0.1).astype(np.float32)
        calib = [rs.rand(3, 64, 64) for _ in range(20)]
        P = quantize(F, calib)
        cors, mism = [], 0
        for t in range(6):
            x01 = rs.rand(3, 64, 64)
            xi = to_int8_image(x01)
            lg = int_forward(P, xi)
            fl = float_forward(F, xi.astype(np.float64) / 127.0)
            cors.append(np.corrcoef(lg.astype(np.float64), fl)[0, 1])
            # C reference
            blob = struct.pack("<4i", 3, ch[0], ch[1], ch[2])
            for l in range(3):
                blob += struct.pack("<2i", P["mult"][l], P["shift"][l]) + P["W"][l].tobytes() + P["B"][l].tobytes()
            blob += P["fcw"].tobytes() + P["fcb"].tobytes() + xi.tobytes()
            out = subprocess.run([ref_bin], input=blob, capture_output=True, check=True).stdout.decode().split()
            cl = np.array([int(v) for v in out], dtype=np.int64)
            if not np.array_equal(cl, lg):
                mism += 1
        feat_nonzero = int(np.count_nonzero(lg))
        print("Model %s: C vs numpy integer logits mismatches %d/6 | int8-vs-float logit correlation min %.4f"
              % (name, mism, min(cors)))
        print("   mult/shift per layer:", list(zip(P["mult"], P["shift"])), "| nonzero logits", feat_nonzero)
        ok = ok and mism == 0 and min(cors) > 0.98
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train_all(int(sys.argv[2]) if len(sys.argv) > 2 else 15)
    elif len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    else:
        print(__doc__)
