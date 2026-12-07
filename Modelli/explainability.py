import argparse
import os
import re
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
IMG = 224
KEYS = {"mimic": "dicom_id", "chexpert": "path_to_image"}
PATHOLOGY_ALIASES = {"pleural effusion": "effusion"}

PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
    "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
]

DEMO_CONTRASTS = {
    "sex": {"col": "sex", "a": "Female", "b": "Male", "strata_col": "age_macro"},
    "age": {"col": "age_macro", "a": "80+", "b": "18-39", "strata_col": "sex"},
}


def safe_id(val):
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(val))


def resolve_npy_path(p, cache_dir=None):
    if pd.isna(p):
        return None
    s = str(p).strip()
    if not s:
        return None
    if os.path.exists(s):
        return s
    alt = os.path.join("..", s.lstrip("./\\"))
    if os.path.exists(alt):
        return alt
    if cache_dir:
        cand = os.path.join(cache_dir, os.path.basename(s))
        if os.path.exists(cand):
            return cand
    return None


# Dati: split, etichette e predizioni

def load_split(split_csv, master_csv, dataset, key=None, cache_dir=None, u_zeros_cols=None):
    key = key or KEYS[dataset]
    df = pd.read_csv(split_csv, keep_default_na=False, na_values=[""])

    if key not in df.columns:
        alt_key = "path_to_image" if key == "dicom_id" else "dicom_id"
        if alt_key in df.columns:
            key = alt_key
        else:
            raise KeyError(f"Chiave '{key}' non trovata in {split_csv}. Colonne: {list(df.columns)}")
    df["image_id"] = df[key].astype(str)

    if "subject_id" not in df.columns:
        if "patient_id" in df.columns:
            df["subject_id"] = df["patient_id"]
        else:
            df["subject_id"] = df["image_id"]

    if "path_cache_npy" in df.columns:
        df["path_cache_npy"] = df["path_cache_npy"].apply(lambda p: resolve_npy_path(p, cache_dir))
        df = df[df["path_cache_npy"].notna()].reset_index(drop=True)

    def _binarize_col(series, u_zeros=False):
        vals = pd.to_numeric(series, errors="coerce")
        if u_zeros:
            # U-Zeros: NaN (non menzionato) e -1.0 (incerto) diventano 0.0
            return vals.where(vals == 1.0, 0.0)
        return vals.where(vals.isin([0.0, 1.0]))

    u_zeros_set = set(u_zeros_cols or [])

    if master_csv and os.path.exists(master_csv):
        cols = lambda c: c == key or c in PATHOLOGIES
        raw = pd.read_csv(master_csv, usecols=cols, keep_default_na=False, na_values=[""]).drop_duplicates(key)
        raw[key] = raw[key].astype(str)
        raw = raw.rename(columns={p: f"raw_{p}" for p in PATHOLOGIES if p in raw.columns}).rename(columns={key: "image_id"})
        df = df.merge(raw, on="image_id", how="left")
        for p in PATHOLOGIES:
            src_col = f"raw_{p}" if f"raw_{p}" in df.columns else (p if p in df.columns else None)
            if src_col is not None:
                df[f"y_{p}"] = _binarize_col(df[src_col], u_zeros=(p in u_zeros_set))
            else:
                df[f"y_{p}"] = np.nan
    else:
        if master_csv:
            print(f"Master-csv non trovato ({master_csv}), si utilizzano le etichette dello split.")
        for p in PATHOLOGIES:
            if p in df.columns:
                df[f"y_{p}"] = _binarize_col(df[p], u_zeros=(p in u_zeros_set))
            else:
                df[f"y_{p}"] = np.nan

    return df


def load_image(path):
    img_array = np.load(path)
    if img_array.ndim == 3 and img_array.shape[0] == 1:
        img_array = img_array.squeeze(0)
    elif img_array.ndim == 3 and img_array.shape[2] == 1:
        img_array = img_array.squeeze(2)
    return img_array


def _to_input(arr, arch="efficientnet"):
    # Normalizzazione coerente con il training di ciascuna architettura
    arr_f = arr.astype(np.float32)
    if arch == "efficientnet":
        img_norm = ((arr_f / 255.0) - 0.5) / 0.5
    else:
        img_norm = (2.0 * (arr_f / 255.0) - 1.0) * 1024.0
    img_tensor = torch.from_numpy(img_norm).float()
    if img_tensor.ndim == 2:
        img_tensor = img_tensor.unsqueeze(0)
    return img_tensor


def load_model(arch="densenet-rsna", checkpoint=None, device="cpu"):
    if arch == "efficientnet":
        import timm
        model = timm.create_model("tf_efficientnet_b4.ap_in1k", pretrained=False, in_chans=1, num_classes=len(PATHOLOGIES))
        if checkpoint and os.path.exists(checkpoint):
            state = torch.load(checkpoint, map_location=device)
            model.load_state_dict(state)
        else:
            raise ValueError(f"Per EfficientNet occorre fornire un file --checkpoint valido (ricevuto: {checkpoint}).")
        col_idx = {p: i for i, p in enumerate(PATHOLOGIES)}
        already_prob = False
        default_layer = "bn2"

    elif arch.startswith("densenet"):
        import torchxrayvision as xrv
        weight_map = {
            "densenet-rsna": "densenet121-res224-rsna",
            "densenet-pc": "densenet121-res224-pc",
            "densenet-chex": "densenet121-res224-chex",
            "densenet-nih": "densenet121-res224-nih",
            "densenet-mimic": "densenet121-res224-mimic_ch",
            "densenet-all": "densenet121-res224-all",
        }
        xrv_weight = weight_map.get(arch, arch)
        model = xrv.models.DenseNet(weights=xrv_weight)
        if checkpoint and os.path.exists(checkpoint):
            model.load_state_dict(torch.load(checkpoint, map_location=device))

        xrv_paths = [p.lower() for p in model.pathologies]
        col_idx = {}
        for target in PATHOLOGIES:
            t_lookup = PATHOLOGY_ALIASES.get(target.lower(), target.lower())
            col_idx[target] = xrv_paths.index(t_lookup) if t_lookup in xrv_paths else None

        already_prob = bool(getattr(model, "apply_sigmoid", False)) or (getattr(model, "op_threshs", None) is not None)
        default_layer = "features.norm5"
    else:
        raise ValueError(f"Architettura '{arch}' non supportata.")

    return model.to(device).eval(), col_idx, already_prob, default_layer


def predict(model, col_idx, already_prob, arch, paths, device, batch_size=32):
    # Probabilita (N x 14) allineate a pathologies per ogni immagine
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch_size):
            batch_paths = paths[s:s + batch_size]
            x = torch.stack([_to_input(load_image(p), arch) for p in batch_paths]).to(device)
            raw_out = model(x)
            probs = (raw_out if already_prob else torch.sigmoid(raw_out)).cpu().numpy()
            mapped = np.full((len(batch_paths), len(PATHOLOGIES)), np.nan, dtype=np.float32)
            for j, p in enumerate(PATHOLOGIES):
                idx = col_idx.get(p)
                if idx is not None:
                    mapped[:, j] = probs[:, idx]
            out.append(mapped)
    return np.vstack(out)


def get_scores(df, split, model_bundle_fn, cache_dir, tag, arch, batch_size, device):
    # Punteggi del modello per uno split con cache su disco
    path = os.path.join(cache_dir, f"scores_{tag}_{split}.pkl")
    if os.path.exists(path):
        s = pd.read_pickle(path)
        if set(df["image_id"]) <= set(s["image_id"]):
            return df.merge(s.drop_duplicates("image_id"), on="image_id", how="left")
    model, col_idx, already_prob, _ = model_bundle_fn()
    t0 = time.time()
    P = predict(model, col_idx, already_prob, arch, df["path_cache_npy"].tolist(), device, batch_size)
    s = pd.DataFrame(P, columns=[f"score_{p}" for p in PATHOLOGIES]).assign(image_id=df["image_id"].values)
    os.makedirs(cache_dir, exist_ok=True)
    s.to_pickle(path)
    print(f"  predizioni {split}: {len(df)} immagini in {time.time() - t0:.1f} s")
    return df.merge(s.drop_duplicates("image_id"), on="image_id", how="left")


def youden_threshold(y, s):
    # Soglie di Youden su val set
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return np.nan
    fpr, tpr, th = roc_curve(y, s)
    return float(th[np.argmax(tpr - fpr)])


# Grad-CAM + cache

class GradCAM:
    def __init__(self, model, layer_name):
        self.model = model
        self.act, self.grad = None, None
        target_layer = model
        for name in layer_name.split("."):
            target_layer = getattr(target_layer, name)
        self._h = target_layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.act = out.detach().clone()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grad", g.detach()))

    def close(self):
        self._h.remove()

    def __call__(self, x, class_idx, already_prob=False):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = self.model(x)
            out[:, class_idx].sum().backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(dim=1))
        score = out[:, class_idx].detach()
        prob = score if already_prob else torch.sigmoid(score)
        return cam.cpu().numpy(), prob.cpu().numpy()


class CamStore:
    # Cache su disco
    def __init__(self, out_dir, tag, disease):
        os.makedirs(os.path.join(out_dir, "cams"), exist_ok=True)
        self.path = os.path.join(out_dir, "cams", f"{safe_id(tag)}__{safe_id(disease)}.npz")
        self.maps, self.probs = {}, {}
        if os.path.exists(self.path):
            z = np.load(self.path, allow_pickle=False)
            for i, m_, p_ in zip(z["ids"], z["cams"], z["probs"]):
                self.maps[str(i)], self.probs[str(i)] = m_, float(p_)

    def get_or_compute(self, df_subset, model_bundle_fn, disease, arch, layer_override, device, batch_size):
        ids = df_subset["image_id"].astype(str).tolist()
        missing_df = df_subset[~df_subset["image_id"].astype(str).isin(self.maps)].drop_duplicates("image_id")
        if not missing_df.empty:
            model, col_idx, already_prob, default_layer = model_bundle_fn()
            c_idx = col_idx.get(disease)
            if c_idx is None:
                return {}
            layer_name = layer_override or default_layer
            cam = GradCAM(model, layer_name)
            paths = missing_df["path_cache_npy"].tolist()
            m_ids = missing_df["image_id"].astype(str).tolist()
            new_maps, new_probs = [], []
            try:
                for s in range(0, len(paths), batch_size):
                    x = torch.stack([_to_input(load_image(p), arch) for p in paths[s:s + batch_size]]).to(device)
                    m, p = cam(x, c_idx, already_prob)
                    new_maps.append(m)
                    new_probs.append(p)
            finally:
                cam.close()
            for i, m_, p_ in zip(m_ids, np.concatenate(new_maps), np.concatenate(new_probs)):
                self.maps[i] = m_
                self.probs[i] = float(p_)
            all_ids = np.array(list(self.maps.keys()))
            np.savez_compressed(
                self.path,
                ids=all_ids,
                cams=np.stack([self.maps[i] for i in all_ids]),
                probs=np.array([self.probs[i] for i in all_ids]),
            )
        return {i: self.maps[i] for i in ids if i in self.maps}

# Aree cerchiate

def cam_up(cam, size=IMG):
    c = np.maximum(cam, 0)
    h, w = c.shape
    ys = np.clip((np.arange(size) + 0.5) * h / size - 0.5, 0, h - 1)
    xs = np.clip((np.arange(size) + 0.5) * w / size - 0.5, 0, w - 1)
    return ndi.map_coordinates(c, np.stack(np.meshgrid(ys, xs, indexing="ij")), order=1, mode="nearest")


def cam_to_boxes(up, thr=0.6, mode="largest"):
    c = np.maximum(up, 0)
    mx = c.max()
    if mx <= 0:
        return []
    lab, _ = ndi.label(c >= thr * mx)
    boxes = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = lab[sl] == k
        boxes.append({
            "x0": sl[1].start, "x1": sl[1].stop, "y0": sl[0].start, "y1": sl[0].stop,
            "mass": float(c[sl][comp].sum()), "area_frac": float(comp.sum() / c.size),
        })
    boxes.sort(key=lambda b: -b["mass"])
    return boxes[:1] if mode == "largest" else boxes


def draw_box(ax, box, shape="ellipse", color="lime"):
    w, h = box["x1"] - box["x0"], box["y1"] - box["y0"]
    if shape == "rect":
        ax.add_patch(Rectangle((box["x0"], box["y0"]), w, h, fill=False, ec=color, lw=2))
    else:
        ax.add_patch(Ellipse((box["x0"] + w / 2, box["y0"] + h / 2), w, h, fill=False, ec=color, lw=2))


def plot_case_grid(rows, path, thr, shape, title):
    if not rows:
        return
    n = len(rows)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.8 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows):
        up = cam_up(r["cam"])
        ax.imshow(r["image"], cmap="gray")
        ax.imshow(up, cmap="jet", alpha=0.35)
        for b in cam_to_boxes(up, thr):
            draw_box(ax, b, shape)
        ax.set_title(r["title"], fontsize=7)
    fig.suptitle(f"{title}  (area cerchiata: attivazione >= {int(thr * 100)}% del massimo)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.6)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(f"{path}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# Statistiche sulle mappe

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = np.minimum.accumulate((pv[order] * n / (np.arange(n) + 1))[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def cam_stats(cam, thr=0.6):
    c = np.maximum(cam, 0)
    mx = c.max()
    if mx <= 0:
        return None, None
    n = c / mx
    w = n / n.sum()
    h, wd = c.shape
    yy, xx = np.mgrid[0:h, 0:wd] / max(1, h - 1)
    cx, cy = (w * xx).sum(), (w * yy).sum()
    border = w[0, :].sum() + w[-1, :].sum() + w[1:-1, 0].sum() + w[1:-1, -1].sum()
    boxes = cam_to_boxes(cam_up(cam), thr)
    return n, {
        "com_x": float(cx),
        "com_y": float(cy),
        "spread": float(np.sqrt((w * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum())),
        "border_frac": float(border),
        "box_area_frac": boxes[0]["area_frac"] if boxes else 0.0,
    }


def permutation_map_test(A, B, n_perm=1000, seed=SEED):
    nA, nB = len(A), len(B)
    X = np.vstack([A.reshape(nA, -1), B.reshape(nB, -1)]).astype(np.float64)
    obs = X[:nA].mean(0) - X[nA:].mean(0)
    order = np.argsort(np.random.default_rng(seed).random((n_perm, nA + nB)), axis=1)
    M = np.zeros((n_perm, nA + nB))
    np.put_along_axis(M, order[:, :nA], 1.0, axis=1)
    sa = M @ X
    perm = sa / nA - (X.sum(0) - sa) / nB
    p = (1 + (np.abs(perm) >= np.abs(obs)).sum(0)) / (n_perm + 1)
    shape = A.shape[1:]
    return obs.reshape(shape), p.reshape(shape), bh_fdr(p).reshape(shape)


def compare_cam_sets(cams_a, cams_b, thr, n_perm, seed):
    rows, maps = [], {"a": [], "b": []}
    for key, cams in (("a", cams_a), ("b", cams_b)):
        for c in cams:
            if c is None:
                continue
            n, st = cam_stats(c, thr)
            if n is not None:
                maps[key].append(n)
                rows.append({"group": key, **st})
    if len(maps["a"]) < 5 or len(maps["b"]) < 5:
        return None
    A, B = np.array(maps["a"]), np.array(maps["b"])
    diff, p, q = permutation_map_test(A, B, n_perm, seed)
    per = pd.DataFrame(rows)
    sc = []
    for stat in ("com_x", "com_y", "spread", "border_frac", "box_area_frac"):
        a, b = per.loc[per.group == "a", stat].values, per.loc[per.group == "b", stat].values
        u, pv = mannwhitneyu(a, b, alternative="two-sided")
        sc.append({
            "statistica": stat, "media_A": a.mean(), "media_B": b.mean(),
            "differenza": a.mean() - b.mean(), "rank_biserial": 2 * u / (len(a) * len(b)) - 1, "p_value": pv,
        })
    sc = pd.DataFrame(sc)
    sc["q_FDR"] = bh_fdr(sc["p_value"].values)
    return {
        "mean_a": A.mean(0), "mean_b": B.mean(0), "diff": diff, "q": q,
        "n_a": len(A), "n_b": len(B), "scalar": sc, "n_sig_cells": int((q < 0.05).sum()),
    }


def plot_map_comparison(res, label_a, label_b, title, path):
    vmax = max(res["mean_a"].max(), res["mean_b"].max(), 1e-6)
    lim = max(np.abs(res["diff"]).max(), 1e-6)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for ax, m, name in ((axes[0], res["mean_a"], f"{label_a} (n={res['n_a']})"), (axes[1], res["mean_b"], f"{label_b} (n={res['n_b']})")):
        im = ax.imshow(m, cmap="jet", vmin=0, vmax=vmax)
        ax.set_title(f"Grad-CAM medio: {name}", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes[:2], fraction=0.03, pad=0.02)
    im2 = axes[2].imshow(res["diff"], cmap="RdBu_r", vmin=-lim, vmax=lim)
    h, w = res["q"].shape
    for i in range(h):
        for j in range(w):
            if res["q"][i, j] < 0.05:
                axes[2].add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.6))
    axes[2].set_title(f"{label_a} - {label_b}\n(riquadri: q_FDR < 0.05; {res['n_sig_cells']} celle)", fontsize=9)
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.02)
    fig.suptitle(title, y=1.04, fontsize=10)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(f"{path}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# Selezione e appaiamento dei casi

def error_pools(df, disease, thr):
    y, s = df[f"y_{disease}"], df[f"score_{disease}"]
    ok = y.isin([0.0, 1.0]) & s.notna()
    pools = {
        "FP": df[ok & (y == 0) & (s >= thr)].sort_values(f"score_{disease}", ascending=False),
        "FN": df[ok & (y == 1) & (s < thr)].sort_values(f"score_{disease}", ascending=True),
        "TP": df[ok & (y == 1) & (s >= thr)].sort_values(f"score_{disease}", ascending=False),
        "TN": df[ok & (y == 0) & (s < thr)].sort_values(f"score_{disease}", ascending=True),
    }
    return {k: v.drop_duplicates("subject_id") for k, v in pools.items()}


def match_on_score(a, b, col, n_max, seed, n_bins=4):
    if len(a) == 0 or len(b) == 0:
        return a.iloc[:0], b.iloc[:0]
    edges = np.unique(np.quantile(np.concatenate([a[col].values, b[col].values]), np.linspace(0, 1, n_bins + 1)[1:-1]))
    a = a.assign(_b=np.digitize(a[col].values, edges))
    b = b.assign(_b=np.digitize(b[col].values, edges))
    k = {int(x): int(min((a["_b"] == x).sum(), (b["_b"] == x).sum())) for x in np.unique(np.concatenate([a["_b"], b["_b"]]))}
    tot = sum(k.values())
    if tot > n_max:
        k = {x: int(np.floor(v * n_max / tot)) for x, v in k.items()}
    sel = lambda d: pd.concat([d[d["_b"] == x].sample(n=v, random_state=seed) for x, v in k.items() if v > 0]) if tot else d.iloc[:0]
    return sel(a), sel(b)


def match_demographic_groups(df, disease, thr, contrast_key, kind, n_max=40, seed=SEED):
    # Appaiamento sullo stesso esito stratificando con quantili di score."""
    cfg = DEMO_CONTRASTS[contrast_key]
    if cfg["col"] not in df.columns:
        return df.iloc[:0], df.iloc[:0]
    y, s = df[f"y_{disease}"], df[f"score_{disease}"]
    ok = y.isin([0.0, 1.0]) & s.notna()
    kind_mask = {
        "TP": (y == 1) & (s >= thr), "FN": (y == 1) & (s < thr),
        "TN": (y == 0) & (s < thr),  "FP": (y == 0) & (s >= thr),
    }[kind]
    base = df[ok & kind_mask]

    pools = {}
    for g in ("a", "b"):
        sub = base[base[cfg["col"]].astype(str) == cfg[g]]
        pools[g] = sub.sample(frac=1.0, random_state=seed).drop_duplicates("subject_id")

    both = set(pools["a"]["subject_id"]) & set(pools["b"]["subject_id"])
    for g in pools:
        pools[g] = pools[g][~pools[g]["subject_id"].isin(both)]

    if cfg["strata_col"] in df.columns:
        strata = sorted(set(pools["a"][cfg["strata_col"]].dropna()) & set(pools["b"][cfg["strata_col"]].dropna()))
        strata = [st for st in strata if str(st) not in {"Unknown", "Unknown / Missing", "<18", "nan", ""}]
        if strata:
            parts_a, parts_b = [], []
            n_per_stratum = max(2, n_max // len(strata))
            for st in strata:
                sa = pools["a"][pools["a"][cfg["strata_col"]] == st]
                sb = pools["b"][pools["b"][cfg["strata_col"]] == st]
                ma, mb = match_on_score(sa, sb, f"score_{disease}", n_per_stratum, seed)
                if len(ma) > 0:
                    parts_a.append(ma)
                    parts_b.append(mb)
            if parts_a:
                return pd.concat(parts_a, ignore_index=True), pd.concat(parts_b, ignore_index=True)

    return match_on_score(pools["a"], pools["b"], f"score_{disease}", n_max, seed)

# Co-occorrenze e audit delle scorciatoie

def patient_weights(subject_ids, n_boot, seed):
    codes, _ = pd.factorize(subject_ids)
    return codes, np.random.default_rng(seed).poisson(1.0, size=(n_boot, int(codes.max()) + 1)).astype(np.float32)


def _ci(a, alpha=0.05):
    a = np.asarray(a, float)
    if np.isnan(a).sum() > 0.5 * len(a):
        return (np.nan, np.nan)
    return tuple(np.nanpercentile(a, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def boot_auc(y, s, codes, W, block=100):
    if len(np.unique(y)) < 2:
        return np.full(W.shape[0], np.nan)
    order = np.argsort(s, kind="stable")
    ss = s[order]
    starts = np.concatenate([[0], np.flatnonzero(ss[1:] != ss[:-1]) + 1])
    pos = (y == 1)
    out = []
    for i in range(0, W.shape[0], block):
        Wr = W[i:i + block][:, codes].astype(np.float64)
        wp, wn = Wr * pos, Wr * ~pos
        Wp, Wn = wp.sum(1), wn.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            wpg = np.add.reduceat(wp[:, order], starts, axis=1)
            wng = np.add.reduceat(wn[:, order], starts, axis=1)
            below = np.cumsum(wng, axis=1) - wng
            out.append(np.where((Wp > 0) & (Wn > 0), (wpg * (below + 0.5 * wng)).sum(1) / (Wp * Wn), np.nan))
    return np.concatenate(out)


def cooccurrence_matrix(df, cols):
    return df[cols].astype(float).corr()


def pair_cooccurrence(df, disease, shortcut, ycol_prefix, n_boot, seed):
    a, b = df[f"{ycol_prefix}{disease}"], df[f"{ycol_prefix}{shortcut}"]
    ok = a.isin([0.0, 1.0]) & b.isin([0.0, 1.0])
    d = df[ok]
    if len(d) < 50 or d[f"{ycol_prefix}{disease}"].nunique() < 2:
        return None
    A, B = (d[f"{ycol_prefix}{disease}"].values == 1), (d[f"{ycol_prefix}{shortcut}"].values == 1)
    codes, W = patient_weights(d["subject_id"].values, n_boot, seed)
    Wr = W[:, codes]
    n11, n10, n01, n00 = (
        Wr @ (A & B).astype(np.float32), Wr @ (A & ~B).astype(np.float32),
        Wr @ (~A & B).astype(np.float32), Wr @ (~A & ~B).astype(np.float32),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        p1, p0 = n11 / (n11 + n10), n01 / (n01 + n00)
        orr = ((n11 + 0.5) * (n00 + 0.5)) / ((n10 + 0.5) * (n01 + 0.5))
    pt = {
        "p1": (A & B).sum() / max(1, A.sum()),
        "p0": (~A & B).sum() / max(1, (~A).sum()),
        "or": (((A & B).sum() + 0.5) * ((~A & ~B).sum() + 0.5)) / (((A & ~B).sum() + 0.5) * ((~A & B).sum() + 0.5)),
    }
    return {
        "patologia": disease, "scorciatoia": shortcut, "N": len(d), "N_pazienti": d["subject_id"].nunique(),
        "P(scorc|patologia)": pt["p1"], "P(scorc|patologia)_lo": _ci(p1)[0], "P(scorc|patologia)_hi": _ci(p1)[1],
        "P(scorc|no patologia)": pt["p0"], "P(scorc|no patologia)_lo": _ci(p0)[0], "P(scorc|no patologia)_hi": _ci(p0)[1],
        "odds_ratio": pt["or"], "OR_lo": _ci(orr)[0], "OR_hi": _ci(orr)[1],
    }


def shortcut_audit(df, disease, shortcut, thr, n_boot, seed):
    y, s, b = df[f"y_{disease}"], df[f"score_{disease}"], df[f"y_{shortcut}"]
    ok = y.isin([0.0, 1.0]) & b.isin([0.0, 1.0]) & s.notna()
    d = df[ok]
    if len(d) < 100 or d[f"y_{disease}"].nunique() < 2:
        return None
    yv, sv, bv = d[f"y_{disease}"].values.astype(int), d[f"score_{disease}"].values, d[f"y_{shortcut}"].values.astype(int)
    codes, W = patient_weights(d["subject_id"].values, n_boot, seed)
    m1, m0 = bv == 1, bv == 0
    rec = {
        "patologia": disease, "scorciatoia": shortcut, "N": len(d), "N_con_scorciatoia": int(m1.sum()),
        "N_senza": int(m0.sum()), "prevalenza_con": yv[m1].mean() if m1.any() else np.nan,
        "prevalenza_senza": yv[m0].mean() if m0.any() else np.nan, "soglia": thr,
    }
    auc_all, auc_sc = boot_auc(yv, sv, codes, W), boot_auc(yv, bv.astype(float), codes, W)
    auc1 = boot_auc(yv[m1], sv[m1], codes[m1], W) if m1.sum() > 20 else np.full(n_boot, np.nan)
    auc0 = boot_auc(yv[m0], sv[m0], codes[m0], W) if m0.sum() > 20 else np.full(n_boot, np.nan)
    pt = lambda yy, ss: roc_auc_score(yy, ss) if len(np.unique(yy)) > 1 else np.nan
    for name, rep, val in (
        ("AUC_modello", auc_all, pt(yv, sv)),
        ("AUC_solo_scorciatoia", auc_sc, pt(yv, bv)),
        ("AUC_con_scorciatoia", auc1, pt(yv[m1], sv[m1])),
        ("AUC_senza_scorciatoia", auc0, pt(yv[m0], sv[m0])),
        ("Delta_AUC_con-senza", auc1 - auc0, pt(yv[m1], sv[m1]) - pt(yv[m0], sv[m0])),
    ):
        lo, hi = _ci(rep)
        rec[name], rec[f"{name}_lo"], rec[f"{name}_hi"] = val, lo, hi

    Wr = W[:, codes]
    neg = (yv == 0)
    fp = (sv >= thr)

    def wmean(mask, v):
        den = Wr @ mask.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, (Wr @ (mask * v).astype(np.float32)) / den, np.nan)

    for name, v in (("punteggio_medio_negativi", sv), ("tasso_FP", fp.astype(float))):
        rep1, rep0 = wmean(neg & m1, v), wmean(neg & m0, v)
        pt1 = v[neg & m1].mean() if (neg & m1).any() else np.nan
        pt0 = v[neg & m0].mean() if (neg & m0).any() else np.nan
        lo, hi = _ci(rep1 - rep0)
        rec[f"{name}_con"], rec[f"{name}_senza"] = pt1, pt0
        rec[f"{name}_diff"], rec[f"{name}_diff_lo"], rec[f"{name}_diff_hi"] = pt1 - pt0, lo, hi
    return rec


def plot_cooccurrence(M, title, path):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(M.columns)))
    ax.set_xticklabels([c.replace("y_", "") for c in M.columns], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(M.index)))
    ax.set_yticklabels([c.replace("y_", "") for c in M.index], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if pd.notna(M.values[i, j]):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="coefficiente phi")
    ax.set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(f"{path}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# Main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Pipeline unificata Grad-CAM, fairness explainability e audit scorciatoie.")
    ap.add_argument("--dataset", choices=list(KEYS), default="mimic")
    ap.add_argument("--checkpoint", default=None, help="Checkpoint .pth per EfficientNet")
    ap.add_argument("--arch", choices=["efficientnet", "densenet-rsna", "densenet-pc", "densenet-chex", "densenet-mimic", "densenet-nih", "densenet-all"], default="densenet-rsna")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--master-csv", default=None, help="CSV completo con etichette originali (opzionale)")
    ap.add_argument("--cache-dir", default=None, help="Cartella cache .npy di fallback")
    ap.add_argument("--out-dir", default="./gradcam_out")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--diseases", nargs="+", default=["Cardiomegaly", "Edema", "Pleural Effusion", "Pneumonia"])
    ap.add_argument("--control-diseases", nargs="*", default=[], help="Patologie di controllo senza disparita in RQ2")
    ap.add_argument("--demo-contrasts", nargs="*", choices=["sex", "age"], default=["sex", "age"], help="Confronti demografici A vs B")
    ap.add_argument("--shortcut-labels", nargs="+", default=["Support Devices"])
    ap.add_argument("--box-threshold", type=float, default=0.6)
    ap.add_argument("--shape", choices=["ellipse", "rect"], default="ellipse")
    ap.add_argument("--k-visual", type=int, default=8)
    ap.add_argument("--n-stats", type=int, default=40, help="Casi max per gruppo nei test statistici")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--layer", default=None, help="Layer Grad-CAM (auto: bn2 per EfficientNet, features.norm5 per DenseNet)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--analytic-only", action="store_true", help="Solo Parte 3 (co-occorrenze e audit scorciatoie)")
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args(argv)


def pick_device(arg):
    if arg:
        return arg
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()

    if args.tag:
        tag = args.tag
    elif args.checkpoint:
        tag = os.path.splitext(os.path.basename(args.checkpoint))[0]
    else:
        tag = args.arch

    out = os.path.join(args.out_dir, tag)
    os.makedirs(out, exist_ok=True)
    device = pick_device(args.device)
    print(f"Modello: {tag} ({args.arch}) | dispositivo: {device}")

    df_tr = load_split(args.train_csv, args.master_csv, args.dataset, cache_dir=args.cache_dir, u_zeros_cols=args.shortcut_labels)
    df_va = load_split(args.val_csv, args.master_csv, args.dataset, cache_dir=args.cache_dir, u_zeros_cols=args.shortcut_labels)
    df_te = load_split(args.test_csv, args.master_csv, args.dataset, cache_dir=args.cache_dir, u_zeros_cols=args.shortcut_labels)
    assert not (set(df_tr["subject_id"]) & set(df_te["subject_id"])), "Pazienti in comune tra train e test!"
    assert not (set(df_va["subject_id"]) & set(df_te["subject_id"])), "Pazienti in comune tra validation e test!"

    _bundle = {}
    def model_bundle_fn():
        if "b" not in _bundle:
            _bundle["b"] = load_model(args.arch, args.checkpoint, device)
        return _bundle["b"]

    df_va = get_scores(df_va, "val", model_bundle_fn, out, tag, args.arch, args.batch_size, device)
    df_te = get_scores(df_te, "test", model_bundle_fn, out, tag, args.arch, args.batch_size, device)

    all_diseases = list(dict.fromkeys(args.diseases + args.control_diseases))
    thr = {}
    for d in all_diseases:
        t_val = youden_threshold(df_va[f"y_{d}"].values.astype(float), df_va[f"score_{d}"].values)
        thr[d] = t_val if np.isfinite(t_val) else 0.5
    print("Soglie di Youden (validation):", {d: round(t, 3) for d, t in thr.items()})

    aucs = {}
    for d in all_diseases:
        ok = df_te[f"y_{d}"].isin([0.0, 1.0]) & df_te[f"score_{d}"].notna()
        aucs[d] = round(roc_auc_score(df_te.loc[ok, f"y_{d}"], df_te.loc[ok, f"score_{d}"]), 3) if ok.sum() and df_te.loc[ok, f"y_{d}"].nunique() > 1 else np.nan
    print("AUC sul test:", aucs)

    # Co-occorrenze nel training
    ycols = [f"y_{p}" for p in PATHOLOGIES if f"y_{p}" in df_tr.columns and df_tr[f"y_{p}"].notna().sum() > 0]
    if len(ycols) >= 2:
        phi_exp = cooccurrence_matrix(df_tr, ycols)
        phi_exp.to_csv(os.path.join(out, "cooccorrenze_phi_esplicite.csv"))
        plot_cooccurrence(phi_exp, f"Co-occorrenze (phi) nel training - {args.dataset}", os.path.join(out, "cooccorrenze_phi_esplicite"))

    pair_rows = [
        r for d in args.diseases for s in args.shortcut_labels if d != s
        for r in [pair_cooccurrence(df_tr, d, s, "y_", args.n_boot, args.seed)] if r
    ]
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(os.path.join(out, "cooccorrenze_coppie.csv"), index=False)
    if not pairs.empty:
        print("\Co-occorrenze nel training (IC bootstrap per paziente):")
        print(pairs[["patologia", "scorciatoia", "N", "P(scorc|patologia)", "P(scorc|no patologia)", "odds_ratio", "OR_lo", "OR_hi"]].round(3).to_string(index=False))

    # Audit delle scorciatoie sul test
    audit_rows = [
        r for d in args.diseases for s in args.shortcut_labels if d != s
        for r in [shortcut_audit(df_te, d, s, thr[d], args.n_boot, args.seed)] if r
    ]
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(os.path.join(out, "audit_scorciatoie.csv"), index=False)
    if not audit.empty:
        print("\Audit delel scorciatoie su test:")
        cols = [
            "patologia", "scorciatoia", "N_con_scorciatoia", "AUC_modello", "AUC_solo_scorciatoia",
            "AUC_con_scorciatoia", "AUC_senza_scorciatoia", "punteggio_medio_negativi_diff", "tasso_FP_con", "tasso_FP_senza",
        ]
        print(audit[cols].round(3).to_string(index=False))

    if args.analytic_only:
        print(f"\nSolo parti analitiche completate in {(time.time() - t0) / 60:.1f} min. File in {out}")
        return

    # Grad-CAM
    stores = {d: CamStore(out, tag, d) for d in all_diseases}
    err_summary = []

    for d in args.diseases:
        if df_te[f"score_{d}"].isna().all():
            print(f"\n[{d}] saltata (non predetta da {tag})")
            continue
        pools = error_pools(df_te, d, thr[d])
        print(f"\n[{d}] soglia {thr[d]:.3f}: " + ", ".join(f"{k}={len(v)}" for k, v in pools.items()))
        selection = {
            (e, c): match_on_score(pools[e], pools[c], f"score_{d}", args.n_stats, args.seed)
            for e, c in (("FP", "TP"), ("FN", "TN"))
        }
        visual = {k: pools[k].head(args.k_visual) for k in ("FP", "FN", "TP", "TN")}

        ids = set()
        for a, b in selection.values():
            ids |= set(a["image_id"]) | set(b["image_id"])
        for v in visual.values():
            ids |= set(v["image_id"])

        allcases = pd.concat([pools[k] for k in pools]).drop_duplicates("image_id")
        allcases = allcases[allcases["image_id"].isin(ids)].reset_index(drop=True)
        cam_of = stores[d].get_or_compute(allcases, model_bundle_fn, d, args.arch, args.layer, device, args.batch_size)
        if not cam_of:
            continue

        # Griglie casi piu sicuri con area cerchiata
        for k, sub in visual.items():
            rows = [
                {
                    "image": load_image(r["path_cache_npy"]),
                    "cam": cam_of[str(r["image_id"])],
                    "title": f"{k} | p={r[f'score_{d}']:.2f} | {r.get('sex', '?')} {r.get('age_macro', '')}",
                }
                for _, r in sub.iterrows() if str(r["image_id"]) in cam_of
            ]
            plot_case_grid(
                rows, os.path.join(out, "casi", f"{safe_id(d)}_{k}"),
                args.box_threshold, args.shape, f"{d} - {k} piu sicuri ({tag})",
            )

        # Errori contro corretti a parita di punteggio
        for (e, c), (a, b) in selection.items():
            res = compare_cam_sets(
                [cam_of.get(str(i)) for i in a["image_id"]],
                [cam_of.get(str(i)) for i in b["image_id"]],
                args.box_threshold, args.n_perm, args.seed,
            )
            if res is None:
                continue
            plot_map_comparison(
                res, e, c, f"{d} - {e} vs {c} a parita di punteggio ({tag})",
                os.path.join(out, "confronti", f"{safe_id(d)}_{e}_vs_{c}"),
            )
            res["scalar"].assign(patologia=d, confronto=f"{e}_vs_{c}").to_csv(
                os.path.join(out, "confronti", f"{safe_id(d)}_{e}_vs_{c}_statistiche.csv"), index=False,
            )
            row = {"patologia": d, "confronto": f"{e} vs {c}", "n_A": res["n_a"], "n_B": res["n_b"], "celle_significative": res["n_sig_cells"]}
            for _, s in res["scalar"].iterrows():
                row[f"{s['statistica']}_diff"], row[f"{s['statistica']}_q"] = s["differenza"], s["q_FDR"]
            err_summary.append(row)

    sm = pd.DataFrame(err_summary)
    sm.to_csv(os.path.join(out, "riepilogo_errori.csv"), index=False)
    if not sm.empty:
        print("\Errori contro corretti (celle significative su 49 con q_FDR < 0.05):")
        print(sm[["patologia", "confronto", "n_A", "n_B", "celle_significative"]].to_string(index=False))

    # Confronti demografici A vs B a parità di esito
    if args.demo_contrasts:
        demo_summary = []
        for d in all_diseases:
            if df_te[f"score_{d}"].isna().all():
                continue
            role = "controllo" if (d in args.control_diseases and d not in args.diseases) else "effetto"
            for c_key in args.demo_contrasts:
                cfg = DEMO_CONTRASTS[c_key]
                for kind in ("TP", "FN", "FP", "TN"):
                    ga, gb = match_demographic_groups(df_te, d, thr[d], c_key, kind, args.n_stats, args.seed)
                    if len(ga) < 5 or len(gb) < 5:
                        continue
                    needed = pd.concat([ga, gb]).drop_duplicates("image_id").reset_index(drop=True)
                    cam_d = stores[d].get_or_compute(needed, model_bundle_fn, d, args.arch, args.layer, device, args.batch_size)
                    res = compare_cam_sets(
                        [cam_d.get(str(i)) for i in ga["image_id"]],
                        [cam_d.get(str(i)) for i in gb["image_id"]],
                        args.box_threshold, args.n_perm, args.seed,
                    )
                    if res is None:
                        continue
                    out_sub = os.path.join(out, "confronti_demografici", f"{safe_id(d)}_{c_key}_{kind}")
                    os.makedirs(os.path.dirname(out_sub), exist_ok=True)
                    if kind in ("FN", "FP") or role == "controllo" or res["n_sig_cells"] > 0:
                        plot_map_comparison(
                            res, cfg["a"], cfg["b"],
                            f"{d} ({role}) | {kind} | {cfg['a']} vs {cfg['b']} ({tag})", out_sub,
                        )
                    res["scalar"].assign(patologia=d, ruolo=role, confronto=c_key, esito=kind).to_csv(
                        f"{out_sub}_statistiche.csv", index=False,
                    )
                    row = {
                        "patologia": d, "ruolo": role, "confronto": c_key, "esito": kind,
                        "n_A": res["n_a"], "n_B": res["n_b"], "celle_significative": res["n_sig_cells"],
                    }
                    for _, s in res["scalar"].iterrows():
                        row[f"{s['statistica']}_diff"], row[f"{s['statistica']}_q"] = s["differenza"], s["q_FDR"]
                    demo_summary.append(row)

        df_demo = pd.DataFrame(demo_summary)
        df_demo.to_csv(os.path.join(out, "riepilogo_demografico_gradcam.csv"), index=False)
        if not df_demo.empty:
            print("\Confronti demografici Grad-CAM (celle significative su 49 con q_FDR < 0.05):")
            print(df_demo[["patologia", "ruolo", "confronto", "esito", "n_A", "n_B", "celle_significative"]].to_string(index=False))

    print(f"\nCompletato con successo in {(time.time() - t0) / 60:.2f} minuti. Risultati salvati in: {out}")


if __name__ == "__main__":
    main()
