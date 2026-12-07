import argparse
import os
import re
import time
import warnings
from collections import defaultdict

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from dotenv import load_dotenv
from PIL import Image
from scipy.stats import rankdata
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, accuracy_score, f1_score, confusion_matrix, auc
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchxrayvision as xrv
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()

SEED = 42

EXCLUDED_VALUES = {"Unknown", "Unknown / Missing", "<18", "nan", ""}

TARGET_DISEASES = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion', 
    'Lung Opacity', 'No Finding', 'Pleural Effusion', 
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]

DATASET_CONFIGS = {
    "mimic": {
        "csv_name": "test_split_mimic.csv",
        "forbidden_weights": ["densenet121-res224-mimic_nb", "densenet121-res224-mimic_ch", "densenet121-res224-all"],
    },
    "chexpert": {
        "csv_name": "test_split_chexpert.csv",
        "forbidden_weights": ["densenet121-res224-chex", "densenet121-res224-all"],
    },
}

def check_out_of_distribution(model_weights_list, dataset):
    bad = [w for w in model_weights_list if w in DATASET_CONFIGS[dataset]["forbidden_weights"]]
    if bad:
        raise ValueError(f"I modelli {bad} hanno visto '{dataset}' in training: non sono out-of-distribution su questo dataset.")

def _find_col(df, *candidates):
    norm = {re.sub(r"[^a-z]", "", c.lower()): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"[^a-z]", "", cand.lower())
        if key in norm:
            return norm[key]
    return None

def select_frontal(df, dataset):
    if dataset == "mimic":
        return df[df["ViewPosition"].isin(["PA", "AP"])].copy()
    fl = _find_col(df, "Frontal/Lateral", "frontal_lateral")
    ap = _find_col(df, "AP/PA", "ap_pa")
    if fl is None:
        raise KeyError(f"Colonna frontale/laterale non trovata in {dataset}. Colonne: {list(df.columns)}")
    mask = df[fl].astype(str).str.upper().str.startswith("FRONTAL")
    if ap is not None:
        mask &= df[ap].astype(str).str.upper().isin(["AP", "PA"])
    return df[mask].copy()

# Gestione cache

class XRVInferenceDataset(Dataset):
    def __init__(self, df, target_cols, dataset):
        self.df = df.reset_index(drop=True)
        self.target_cols = target_cols
        self.dataset = dataset

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        local_path = row["image_id"]
        
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"L'array pre-elaborato .npy non è presente: {local_path}")
            
        img_trans = np.load(local_path)

        if img_trans.ndim == 2:
            img_trans = img_trans[None, ...]
        elif img_trans.ndim == 3 and img_trans.shape[2] == 1:
            img_trans = img_trans.transpose(2, 0, 1)

        img_norm = xrv.datasets.normalize(img_trans, 255)
        img_tensor = torch.from_numpy(img_norm)

        labels = torch.tensor(row[self.target_cols].values.astype(np.float32))
        return img_tensor, labels, idx, local_path

# Cache predizioni

def pred_cache_path(cache_dir, dataset, model):
    return os.path.join(cache_dir, dataset, "predictions", f"{model}.parquet")

def _concat_frames(frames):
    frames = [f for f in frames if len(f)]
    return pd.concat(frames) if frames else None

def load_pred_cache(cache_dir, dataset, model, target_cols):
    path = pred_cache_path(cache_dir, dataset, model)
    if os.path.exists(path):
        cache = pd.read_parquet(path).set_index("image_id")
        if set(target_cols) <= set(cache.columns):
            return cache[~cache.index.duplicated(keep="last")]
    return pd.DataFrame(columns=list(target_cols), index=pd.Index([], name="image_id"), dtype=float)

def save_pred_cache(cache, cache_dir, dataset, model):
    path = pred_cache_path(cache_dir, dataset, model)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    cache.reset_index().to_parquet(tmp, index=False)
    os.replace(tmp, path)

def model_outputs_are_probabilities(model):
    return bool(getattr(model, "apply_sigmoid", False)) or (getattr(model, "op_threshs", None) is not None)

# Inferenza multi-modello

def run_multi_model_ood_inference(model_weights_list, df_sampled, target_cols, cache_dir, dataset, batch_size=8, device="cuda", save_every=50):
    device = torch.device(device if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Device in uso: {device}")

    PATHOLOGY_ALIASES = {"pleural effusion": "effusion"}

    models = {}
    already_prob = {}
    for mw in model_weights_list:
        try:
            model = xrv.models.DenseNet(weights=mw).to(device)
        except Exception as e:
            print(f"Impossibile caricare {mw}: {e}. Modello saltato.")
            continue
        model.eval()
        models[mw] = model
        already_prob[mw] = model_outputs_are_probabilities(model)
        
    if not models:
        raise RuntimeError("Nessun modello caricato.")
    model_weights_list = list(models)

    caches = {mw: load_pred_cache(cache_dir, dataset, mw, target_cols) for mw in model_weights_list}
    ids = df_sampled["image_id"]
    missing = {mw: df_sampled[~ids.isin(caches[mw].index)] for mw in model_weights_list}

    print("\nStato della cache predizioni:")
    for mw in model_weights_list:
        print(f"  {mw}: {len(df_sampled) - len(missing[mw])} già calcolate, {len(missing[mw])} da calcolare")

    for mw, model in models.items():
        todo = missing[mw]
        if todo.empty: continue
        
        loader = DataLoader(
            XRVInferenceDataset(todo, target_cols, dataset),
            batch_size=batch_size, shuffle=False, num_workers=0
        )

        xrv_pathologies = model.pathologies
        col_idx = {}
        for target in target_cols:
            t_lookup = PATHOLOGY_ALIASES.get(target.lower(), target.lower())
            matched_xrv = next((p for p in xrv_pathologies if p.lower() == t_lookup), None)
            col_idx[target] = xrv_pathologies.index(matched_xrv) if matched_xrv else None

        new_blocks = []
        with torch.no_grad():
            for b, (images, labels, indices, paths) in enumerate(tqdm(loader, desc=f"Inferenza {mw.replace('densenet121-res224-', '')}", unit="batch")):
                images = images.to(device)
                probs_np = (model(images) if already_prob[mw] else torch.sigmoid(model(images))).cpu().numpy()

                batch_ids = todo["image_id"].iloc[indices.numpy()].tolist()
                new_blocks.append(pd.DataFrame(
                    {t: (probs_np[:, col_idx[t]] if col_idx[t] is not None else np.nan) for t in target_cols},
                    index=pd.Index(batch_ids, name="image_id")))

                if (b + 1) % save_every == 0:
                    caches[mw] = _concat_frames([caches[mw]] + new_blocks)
                    new_blocks = []
                    save_pred_cache(caches[mw], cache_dir, dataset, mw)

        if new_blocks:
            caches[mw] = _concat_frames([caches[mw]] + new_blocks)
            save_pred_cache(caches[mw], cache_dir, dataset, mw)

    df_results = df_sampled.copy()

    for target in target_cols:
        target_stack = []
        for mw in model_weights_list:
            col_name = f"pred_{mw}_{target}"
            df_results[col_name] = df_results["image_id"].map(caches[mw][target]).to_numpy(dtype=float)
            target_stack.append(df_results[col_name].to_numpy())

        stacked_matrix = np.stack(target_stack, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            df_results[f"pred_{target}"] = np.nanmean(stacked_matrix, axis=0)

    return df_results

# Evaluation, grafici e fairness

def compute_intersectional_metrics(df, groupby_cols, clinical_pathologies, min_samples=30):
    results = []
    for group_vals, group_df in df.groupby(groupby_cols):
        if len(group_df) < min_samples: continue
            
        path_sens, path_specs = [], []
        for path in clinical_pathologies:
            y_true_g = group_df[path].values
            y_pred_g = group_df[f'pred_bin_{path}'].values
            
            valid_mask = ((y_true_g == 0) | (y_true_g == 1)) & ~np.isnan(y_pred_g)
            yt = y_true_g[valid_mask]
            yp = y_pred_g[valid_mask]
            
            if len(np.unique(yt)) == 2:
                tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
                sens_g = tp / (tp + fn) if (tp + fn) > 0 else np.nan
                spec_g = tn / (tn + fp) if (tn + fp) > 0 else np.nan
                
                if not np.isnan(sens_g): path_sens.append(sens_g)
                if not np.isnan(spec_g): path_specs.append(spec_g)
                
        if path_sens and path_specs:
            record = {col: str(val) for col, val in zip(groupby_cols, group_vals)}
            record.update({
                'Sensitivity': np.mean(path_sens),
                'Specificity': np.mean(path_specs),
                'N_Campioni': len(group_df)
            })
            results.append(record)
    return pd.DataFrame(results)

def evaluate_and_plot_model(df_val, df_test, pathologies, m_key, base_out_dir):
    out_dir = os.path.join(base_out_dir, m_key)
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"\n{'='*60}\Valutazione e grafici modello: {m_key}\n{'='*60}")
    
    clinical_pathologies = [p for p in pathologies if p != 'Support Devices']
    demo_cols = ['sex', 'age_macro', 'race_macro', 'insurance']
    
    df_v, df_t = df_val.copy(), df_test.copy()
    
    # 1. Standardizzazione Nomi Colonne Probabilità
    for path in pathologies:
        col_name = f"pred_{m_key}_{path}" if m_key != "ensemble" else f"pred_{path}"
        if col_name in df_v.columns:
            df_v[f'prob_{path}'] = df_v[col_name]
            df_t[f'prob_{path}'] = df_t[col_name]
        else:
            df_v[f'prob_{path}'], df_t[f'prob_{path}'] = np.nan, np.nan

    # Filtro demografico sul test set
    available_demos = [c for c in demo_cols if c in df_t.columns]
    if available_demos:
        mask = ~df_t[available_demos].astype(str).isin(['Unknown', 'Unknown / Missing', 'Mixed', 'Other', 'Missing', 'Not_Provided']).any(axis=1)        
        df_t = df_t[mask].reset_index(drop=True)
        print(f"Immagini Test valide post-filtro demografico: {len(df_t)}")
        
    print("\nCalcolo Soglie Youden (Validation)")
    youden_thresholds = {}
    for path in pathologies:
        y_true, y_prob = df_v[path].values, df_v[f'prob_{path}'].values
        valid_mask = ((y_true == 0) | (y_true == 1)) & ~np.isnan(y_prob)
        yt, yp = y_true[valid_mask], y_prob[valid_mask]
        
        if len(np.unique(yt)) == 2:
            fpr, tpr, ths = roc_curve(yt, yp)
            best_idx = np.argmax(tpr - fpr)
            youden_thresholds[path] = ths[best_idx]
            print(f"  - {path}: {youden_thresholds[path]:.4f}")
        else:
            youden_thresholds[path] = 0.5
            
    for path in pathologies:
        thresh = youden_thresholds.get(path, 0.5)
        probs = df_t[f'prob_{path}'].values
        preds_bin = np.zeros_like(probs)
        preds_bin[probs >= thresh] = 1
        preds_bin[np.isnan(probs)] = np.nan
        df_t[f'pred_bin_{path}'] = preds_bin


    print("\n-Generazione Metriche Globali")
    global_metrics = []
    plt.figure(figsize=(10, 8))
    sns.set_style("whitegrid")
    all_fpr, tprs = np.linspace(0, 1, 100), []
    
    for path in pathologies:
        y_true, y_prob, y_pred = df_t[path].values, df_t[f'prob_{path}'].values, df_t[f'pred_bin_{path}'].values
        valid_mask = ((y_true == 0) | (y_true == 1)) & ~np.isnan(y_prob)
        yt, yp, yp_bin = y_true[valid_mask], y_prob[valid_mask], y_pred[valid_mask]
        
        if len(np.unique(yt)) == 2:
            auroc = roc_auc_score(yt, yp)
            acc = accuracy_score(yt, yp_bin)
            f1 = f1_score(yt, yp_bin, zero_division=0)
            tn, fp, fn, tp = confusion_matrix(yt, yp_bin).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            global_metrics.append({
                'Patologia': path, 'AUROC': auroc, 'Accuracy': acc, 'F1_Score': f1,
                'Sensitivity': sens, 'Specificity': spec,
                'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn
            })
            
            fpr, tpr_curve, _ = roc_curve(yt, yp)
            if path != 'Support Devices':
                plt.plot(fpr, tpr_curve, color='gray', alpha=0.2)
                interp_tpr = np.interp(all_fpr, fpr, tpr_curve)
                interp_tpr[0] = 0.0
                tprs.append(interp_tpr)
        else:
            global_metrics.append({
                'Patologia': path, 'AUROC': np.nan, 'Accuracy': np.nan, 'F1_Score': np.nan,
                'Sensitivity': np.nan, 'Specificity': np.nan,
                'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0
            })
    pd.DataFrame(global_metrics).to_csv(f"{out_dir}/global_metrics_all.csv", index=False)
    
    if tprs:
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        macro_auc = auc(all_fpr, mean_tpr)
        plt.plot(all_fpr, mean_tpr, color='black', lw=3, label=f"Macro-Average Clinical (AUC = {macro_auc:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title(f'Global ROC Curve ({m_key})')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_curve_macro_global.png", dpi=300)
    plt.close()

    # Barplot Summary
    df_global = pd.DataFrame(global_metrics)
    if not df_global.empty:
        df_clinical = df_global[df_global['Patologia'] != 'Support Devices']
        mean_metrics = df_clinical[['AUROC', 'F1_Score', 'Sensitivity', 'Specificity']].mean().reset_index()
        mean_metrics.columns = ['Metrica', 'Valore Medio']
        plt.figure(figsize=(8, 6))
        sns.barplot(data=mean_metrics, x='Metrica', y='Valore Medio', hue='Metrica', palette='viridis', legend=False)
        plt.title(f'Mean Clinical Metrics ({m_key})', fontsize=14)
        plt.ylim(max(0, mean_metrics['Valore Medio'].min() - 0.05), 1.02)
        for i, v in enumerate(mean_metrics['Valore Medio']):
            plt.text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{out_dir}/metrics_barplot_summary.png", dpi=300)
        plt.close()

    # Matrici di confusione
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    axes = axes.flatten()
    for i, path in enumerate(pathologies):
        y_true, y_pred = df_t[path].values, df_t[f'pred_bin_{path}'].values
        valid_mask = ((y_true == 0) | (y_true == 1)) & ~np.isnan(y_pred)
        yt, yp = y_true[valid_mask], y_pred[valid_mask]
        
        if len(np.unique(yt)) > 0:
            cm = confusion_matrix(yt, yp)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
        axes[i].set_title(path, fontsize=12, fontweight='bold')
    for j in range(len(pathologies), 16):
        axes[j].axis('off')
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrices_all.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("\n Avvio Analisi Fairness Demografica")
    for demo in available_demos:
        print(f"Generazione grafici per: {demo}")
        group_macro_metrics, group_path_metrics = [], []
        
        for group_name, group_df in df_t.groupby(demo):
            if len(group_df) < 30: continue
            
            p_aucs, p_sens, p_specs, p_fnr, p_fpr = [], [], [], [], []
            for path in clinical_pathologies:
                y_true_g, y_prob_g, y_pred_g = group_df[path].values, group_df[f'prob_{path}'].values, group_df[f'pred_bin_{path}'].values
                valid_mask = ((y_true_g == 0) | (y_true_g == 1)) & ~np.isnan(y_prob_g)
                yt, yp, yp_bin = y_true_g[valid_mask], y_prob_g[valid_mask], y_pred_g[valid_mask]
                
                if len(np.unique(yt)) == 2:
                    auroc_g = roc_auc_score(yt, yp)
                    tn, fp, fn, tp = confusion_matrix(yt, yp_bin).ravel()
                    sens_g = tp / (tp + fn) if (tp + fn) > 0 else 0
                    spec_g = tn / (tn + fp) if (tn + fp) > 0 else 0
                    
                    p_aucs.append(auroc_g); p_sens.append(sens_g); p_specs.append(spec_g)
                    p_fnr.append(1 - sens_g); p_fpr.append(1 - spec_g)
                    
                    group_path_metrics.append({
                        'Gruppo': str(group_name), 'Patologia': path, 
                        'AUROC': auroc_g, 'Sensitivity': sens_g, 'Specificity': spec_g
                    })
                    
            if p_aucs:
                group_macro_metrics.append({
                    'Gruppo': str(group_name), 'Macro_AUROC': np.nanmean(p_aucs),
                    'Mean_Sensitivity': np.nanmean(p_sens), 'Mean_Specificity': np.nanmean(p_specs),
                    'Mean_FNR': np.nanmean(p_fnr), 'Mean_FPR': np.nanmean(p_fpr),
                    'N_Campioni': len(group_df)
                })

        if group_macro_metrics:
            df_macro = pd.DataFrame(group_macro_metrics)
            
            # Macro Barplot
            df_macro_plot = df_macro[['Gruppo', 'Macro_AUROC', 'Mean_Sensitivity', 'Mean_Specificity']].melt(id_vars='Gruppo', var_name='Metrica', value_name='Valore')
            plt.figure(figsize=(10, 6))
            sns.barplot(data=df_macro_plot, x='Metrica', y='Valore', hue='Gruppo', palette='tab10')
            plt.ylim(max(0, df_macro_plot['Valore'].min() - 0.05), 1.02)
            plt.title(f'Macro Clinical Metrics by {demo}', fontsize=14)
            plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(f"{out_dir}/fairness_{demo}_barplot_macro.png", dpi=300, bbox_inches='tight')
            plt.close()

            # Butterfly
            fig, ax = plt.subplots(figsize=(10, 6))
            gruppi = df_macro['Gruppo'].values
            y_pos = np.arange(len(gruppi))
            ax.barh(y_pos, -df_macro['Mean_FNR'].values, color='#f4a261', label='FNR', height=0.6)
            ax.barh(y_pos, df_macro['Mean_FPR'].values, color='#0077b6', label='FPR', height=0.6)
            ax.axvline(0, color='black', linewidth=1)
            for i, (fnr, fpr) in enumerate(zip(df_macro['Mean_FNR'], df_macro['Mean_FPR'])):
                ax.text(-fnr - 0.005, i, f"{fnr:.4f}", va='center', ha='right', fontsize=10)
                ax.text(fpr + 0.005, i, f"{fpr:.4f}", va='center', ha='left', fontsize=10)
            ax.set_yticks(y_pos); ax.set_yticklabels(gruppi)
            ax.set_xticklabels([f"{abs(tick):.2f}" for tick in ax.get_xticks()])
            ax.set_title(f'Macro FNR vs FPR by {demo}', fontsize=14)
            plt.tight_layout()
            plt.savefig(f"{out_dir}/fairness_{demo}_butterfly_FNR_FPR.png", dpi=300, bbox_inches='tight')
            plt.close()

            # Boxplot e Barplot AUROC per patologia
            df_paths = pd.DataFrame(group_path_metrics)
            plt.figure(figsize=(18, 6))
            sns.barplot(data=df_paths, x='Patologia', y='AUROC', hue='Gruppo', palette='tab10')
            plt.ylim(max(0, df_paths['AUROC'].min() - 0.05), 1.02)
            plt.xticks(rotation=45, ha='right')
            plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(f"{out_dir}/fairness_{demo}_pathology_AUROC.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            plt.figure(figsize=(12, 6))
            sns.boxplot(data=df_paths, x='Gruppo', y='AUROC', hue='Gruppo', palette='Set3', showmeans=False, fliersize=0, legend=False)
            sns.stripplot(data=df_paths, x='Gruppo', y='AUROC', color='black', alpha=0.5, jitter=0.2)
            plt.title(f'AUROC Distribution by {demo}', fontsize=14)
            plt.tight_layout()
            plt.savefig(f"{out_dir}/fairness_{demo}_pathology_auc_boxplot.png", dpi=300, bbox_inches='tight')
            plt.close()

            # Heatmaps
            for metric, cmap in [('Sensitivity', 'YlGnBu'), ('Specificity', 'OrRd')]:
                pivot = df_paths.pivot(index='Patologia', columns='Gruppo', values=metric)
                plt.figure(figsize=(10, 8))
                sns.heatmap(pivot, annot=True, fmt=".3f", cmap=cmap, cbar_kws={'label': metric}, linewidths=.5)
                plt.title(f'{metric} Heatmap by Pathology and {demo}', fontsize=16)
                plt.tight_layout()
                plt.savefig(f"{out_dir}/fairness_{demo}_heatmap_{metric.lower()}.png", dpi=300, bbox_inches='tight')
                plt.close()

    print("\nAvvio Analisi Intersezionale")
    if 'race_macro' in df_t.columns and 'age_macro' in df_t.columns:
        print("Razza x Età")
        df_race_age = compute_intersectional_metrics(df_t, ['race_macro', 'age_macro'], clinical_pathologies)
        if not df_race_age.empty:
            df_race_age.to_csv(f"{out_dir}/fairness_race_x_age_metrics.csv", index=False)
            uraces = df_race_age['race_macro'].unique()
            fig, axes = plt.subplots(1, len(uraces), figsize=(6*len(uraces), 5), sharey=True)
            if len(uraces) == 1: axes = [axes]
            y_min = max(0, min(df_race_age['Sensitivity'].min(), df_race_age['Specificity'].min()) - 0.05)
            for i, race in enumerate(uraces):
                df_r = df_race_age[df_race_age['race_macro'] == race].melt(id_vars=['age_macro'], value_vars=['Sensitivity', 'Specificity'], var_name='M', value_name='V')
                sns.barplot(data=df_r, x='age_macro', y='V', hue='M', ax=axes[i], palette='Set2')
                axes[i].set_title(f'Race: {race}'); axes[i].set_ylim(y_min, 1.02)
            plt.tight_layout()
            plt.savefig(f"{out_dir}/fairness_race_x_age_barplots.png", dpi=300, bbox_inches='tight')
            plt.close()

    if 'race_macro' in df_t.columns and 'sex' in df_t.columns:
        print("Razza x Sesso")
        df_race_sex = compute_intersectional_metrics(df_t, ['race_macro', 'sex'], clinical_pathologies)
        if not df_race_sex.empty:
            df_race_sex.to_csv(f"{out_dir}/fairness_race_x_sex_metrics.csv", index=False)
            uraces = df_race_sex['race_macro'].unique()
            fig, axes = plt.subplots(1, len(uraces), figsize=(5*len(uraces), 5), sharey=True)
            if len(uraces) == 1: axes = [axes]
            y_min = max(0, min(df_race_sex['Sensitivity'].min(), df_race_sex['Specificity'].min()) - 0.05)
            for i, race in enumerate(uraces):
                df_r = df_race_sex[df_race_sex['race_macro'] == race].melt(id_vars=['sex'], value_vars=['Sensitivity', 'Specificity'], var_name='M', value_name='V')
                sns.barplot(data=df_r, x='sex', y='V', hue='M', ax=axes[i], palette='Pastel1')
                axes[i].set_title(f'Race: {race}'); axes[i].set_ylim(y_min, 1.02)
            plt.tight_layout()
            plt.savefig(f"{out_dir}/fairness_race_x_sex_barplots.png", dpi=300, bbox_inches='tight')
            plt.close()

    if all(c in df_t.columns for c in ['race_macro', 'sex', 'age_macro']):
        print("  -> Razza x Sesso x Età (Solo CSV)")
        df_rs_age = compute_intersectional_metrics(df_t, ['race_macro', 'sex', 'age_macro'], clinical_pathologies)
        if not df_rs_age.empty:
            df_rs_age.sort_values(by=['race_macro', 'sex', 'age_macro']).to_csv(f"{out_dir}/fairness_race_x_sex_x_age_metrics.csv", index=False)


def prepare_stratified_manifest(dataset, processed_csv_path, target_diseases, max_pos_per_group=3, max_neg_per_group=3, random_state=42, intersection_cols=("sex", "race_macro", "age_macro")):
    cfg = DATASET_CONFIGS[dataset]
    csv_file = os.path.join(processed_csv_path, cfg["csv_name"])
    
    df = pd.read_csv(csv_file, keep_default_na=False, na_values=[""])
    df = select_frontal(df, dataset)

    if "path_cache_npy" in df.columns:
        valid_mask = df["path_cache_npy"].apply(os.path.exists)
        if valid_mask.sum() == 0:
            es_path = df["path_cache_npy"].iloc[0] if len(df) > 0 else "N/A"
            raise RuntimeError(f"TUTTI i file .npy risultano mancanti! Esempio cercato: {es_path}")
        df = df[valid_mask].reset_index(drop=True)

    for col in intersection_cols:
        if col in df.columns:
            df = df[df[col].notna() & ~df[col].isin(EXCLUDED_VALUES)]

    if all(c in df.columns for c in intersection_cols):
        df["intersection"] = df[intersection_cols[0]].astype(str)
        for col in intersection_cols[1:]:
            df["intersection"] += "_" + df[col].astype(str)

        sampled_indices = set()
        for name in df["intersection"].unique():
            group_df = df[df["intersection"] == name]
            for disease in target_diseases:
                if disease not in group_df.columns: continue
                pos_subset = group_df[group_df[disease] == 1.0]
                neg_subset = group_df[group_df[disease] == 0.0]

                n_pos = min(len(pos_subset), max_pos_per_group)
                n_neg = min(len(neg_subset), max_neg_per_group)

                if n_pos > 0: sampled_indices.update(pos_subset.sample(n=n_pos, random_state=random_state).index.tolist())
                if n_neg > 0: sampled_indices.update(neg_subset.sample(n=n_neg, random_state=random_state).index.tolist())
        df_sampled = df.loc[sorted(sampled_indices)].reset_index(drop=True)
    else:
        df_sampled = df.copy()
    
    if "path_cache_npy" in df_sampled.columns:
        df_sampled["image_id"] = df_sampled["path_cache_npy"]
    else:
        df_sampled["image_id"] = df_sampled["dicom_id"] if dataset == "mimic" else df_sampled["path_to_image"]
        
    return df_sampled

def parse_args():
    ap = argparse.ArgumentParser(description="Analisi di bias OOD su DenseNet (Lettura diretta da cache).")
    ap.add_argument("--dataset", choices=list(DATASET_CONFIGS), default="mimic")
    ap.add_argument("--max-per-group", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cache-dir", default="../cache")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    t_start = time.time()
    DATASET = args.dataset
    PROCESSED_CSV_PATH = "./"

    OUTPUT_DIR = f"./results_metrics/{DATASET}_explicit"

    MODELS_BY_DATASET = {
        "mimic": ["densenet121-res224-nih", "densenet121-res224-rsna", "densenet121-res224-pc", "densenet121-res224-chex"],
        "chexpert": ["densenet121-res224-nih", "densenet121-res224-rsna", "densenet121-res224-pc", "densenet121-res224-mimic_nb", "densenet121-res224-mimic_ch"],
    }
    MODELS_TO_ENSEMBLE = MODELS_BY_DATASET[DATASET]
    check_out_of_distribution(MODELS_TO_ENSEMBLE, DATASET)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    val_csv_name = f"val_split_{DATASET}.csv"
    test_csv_name = f"test_split_{DATASET}.csv"

    DATASET_CONFIGS[DATASET]["csv_name"] = val_csv_name
    print(f"Caricamento VALIDATION set da: {val_csv_name}")
    df_val = prepare_stratified_manifest(
        dataset=DATASET, processed_csv_path=PROCESSED_CSV_PATH, target_diseases=TARGET_DISEASES,
        max_pos_per_group=args.max_per_group, max_neg_per_group=args.max_per_group
    )

    DATASET_CONFIGS[DATASET]["csv_name"] = test_csv_name
    print(f"Caricamento TEST set da: {test_csv_name}")
    df_test = prepare_stratified_manifest(
        dataset=DATASET, processed_csv_path=PROCESSED_CSV_PATH, target_diseases=TARGET_DISEASES,
        max_pos_per_group=args.max_per_group, max_neg_per_group=args.max_per_group
    )
    df_combined = pd.concat([df_val, df_test]).drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    
    df_combined_results = run_multi_model_ood_inference(
        model_weights_list=MODELS_TO_ENSEMBLE, df_sampled=df_combined, target_cols=TARGET_DISEASES,
        cache_dir=args.cache_dir, dataset=DATASET, batch_size=args.batch_size
    )

    df_val_results = df_combined_results[df_combined_results["image_id"].isin(set(df_val["image_id"]))].reset_index(drop=True)
    df_test_results = df_combined_results[df_combined_results["image_id"].isin(set(df_test["image_id"]))].reset_index(drop=True)

    for m_key in MODELS_TO_ENSEMBLE:
        evaluate_and_plot_model(df_val_results, df_test_results, TARGET_DISEASES, m_key, OUTPUT_DIR)

    evaluate_and_plot_model(df_val_results, df_test_results, TARGET_DISEASES, "ensemble", OUTPUT_DIR)

    print(f"\nTutto generato. Tempo totale: {(time.time() - t_start) / 60:.1f} minuti")