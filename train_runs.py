"""
train_runs.py -- audit the split, then train MobileNetV2 on N random STRATIFIED 70/15/15 splits
and save softmax outputs for analyze_reliability.py.

Usage : python train_runs.py --data dataset/ --out runs/ --seeds 5
        dataset/ must contain one sub-folder per class:
        "Disease Free leaves", "Leaf Rust", "Leaf spot"  (sorted order = label 0,1,2)

!! MATCH THESE SETTINGS TO YOUR V2 NOTEBOOK before using the results in the paper !!
   (the paper has a highlighted [CONFIRM] sentence for them). Not run here: no TensorFlow/data in the
   authoring sandbox -- run it on your machine and read the audit printout first.
"""
import argparse, os, glob, csv
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# ---- settings to confirm against V2 ----
IMG = 224; BATCH = 32; DROPOUT = 0.2
EPOCHS_HEAD = 10; EPOCHS_FT = 10; LR_HEAD = 1e-3; LR_FT = 1e-5; UNFREEZE_LAST = 30
USE_CLASS_WEIGHTS = False
# ----------------------------------------

def list_files(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    paths, labels = [], []
    for i, c in enumerate(classes):
        fs = sorted(f for f in glob.glob(os.path.join(root, c, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        paths += fs; labels += [i] * len(fs)
    return classes, np.array(paths), np.array(labels)

def split(paths, labels, seed):
    p_tr, p_tmp, y_tr, y_tmp = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=seed)
    p_va, p_te, y_va, y_te = train_test_split(p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return (p_tr, y_tr), (p_va, y_va), (p_te, y_te)

def dhash(path, s=8):
    with Image.open(path) as im:
        im = im.convert("L").resize((s + 1, s))
        a = np.asarray(im, dtype=np.int16)
        return (a[:, 1:] > a[:, :-1]).flatten()

def audit(parts, classes, max_hamming=4):
    names = ["train", "val", "test"]
    print("\n== SPLIT AUDIT ==")
    for n, (_, y) in zip(names, parts):
        print(f"{n:5s}", {classes[k]: int((y == k).sum()) for k in range(len(classes))}, "total", len(y))
    hashes = [[dhash(p) for p in part[0]] for part in parts]
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        hits = sum(1 for ha in hashes[a] for hb in hashes[b] if (ha != hb).sum() <= max_hamming)
        print(f"near-duplicate pairs {names[a]}-{names[b]} (dHash Hamming<={max_hamming}): {hits}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="runs")
    ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    import tensorflow as tf
    os.makedirs(a.out, exist_ok=True)
    classes, paths, labels = list_files(a.data)
    print("classes:", classes, "images:", len(paths))

    def load(p, y):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG, IMG))
        return tf.keras.applications.mobilenet_v2.preprocess_input(img), y
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                               tf.keras.layers.RandomRotation(0.1), tf.keras.layers.RandomZoom(0.1)])
    def ds(part, train):
        d = tf.data.Dataset.from_tensor_slices((part[0], part[1])).map(load, num_parallel_calls=tf.data.AUTOTUNE)
        d = d.cache()
        if train: d = d.shuffle(1000, seed=0).map(lambda x, y: (aug(x, training=True), y))
        return d.batch(BATCH).prefetch(tf.data.AUTOTUNE)

    for seed in range(a.seeds):
        tf.keras.utils.set_random_seed(seed)
        tr, va, te = split(paths, labels, seed)
        if seed == 0: audit((tr, va, te), classes)
        with open(os.path.join(a.out, f"split_seed{seed}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["partition", "path", "label"])
            for n, part in zip(["train", "val", "test"], (tr, va, te)):
                w.writerows([(n, p, int(y)) for p, y in zip(*part)])
        base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
        base.trainable = False
        model = tf.keras.Sequential([base, tf.keras.layers.GlobalAveragePooling2D(),
                                     tf.keras.layers.Dropout(DROPOUT), tf.keras.layers.Dense(len(classes), activation="softmax")])
        cw = None
        if USE_CLASS_WEIGHTS:
            cnt = np.bincount(tr[1]); cw = {i: len(tr[1]) / (len(cnt) * c) for i, c in enumerate(cnt)}
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        model.compile(optimizer=tf.keras.optimizers.Adam(LR_HEAD), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(ds(tr, True), validation_data=ds(va, False), epochs=EPOCHS_HEAD, callbacks=[es], class_weight=cw, verbose=2)
        base.trainable = True
        for layer in base.layers[:-UNFREEZE_LAST]: layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(LR_FT), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(ds(tr, True), validation_data=ds(va, False), epochs=EPOCHS_FT, callbacks=[es], class_weight=cw, verbose=2)
        vp = model.predict(ds(va, False)); tp = model.predict(ds(te, False))
        np.savez(os.path.join(a.out, f"run_seed{seed}.npz"), val_probs=vp, val_y=va[1], test_probs=tp, test_y=te[1])
        print(f"seed {seed}: test acc = {(tp.argmax(1) == te[1]).mean():.4f}")
        import gc; gc.collect(); tf.keras.backend.clear_session()

if __name__ == "__main__":
    main()
