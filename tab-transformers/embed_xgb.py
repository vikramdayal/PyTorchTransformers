#!/usr/bin/env python3
# embed_xgb.py
import os
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ==============================
# Config
# ==============================
@dataclass
class CONFIG:
    csv_path: str = "train.csv"          # input CSV with: timestamp, source, str1, str2, num1,num2,num3,label
    timestamp_col: str = "timestamp"
    label_col: str = "label"
    cat_cols: Tuple[str, ...] = ("source", "str1", "str2")
    num_cols: Tuple[str, ...] = ("num1", "num2", "num3")
    add_time_feats: bool = True          # add hour/dow sin/cos
    test_size: float = 0.2
    random_state: int = 42

    # Embedding learner (PyTorch)
    emb_dim: int = 8                     # <-- categorical embedding size
    hidden: int = 128
    dropout: float = 0.1
    max_epochs: int = 10
    batch_size: int = 1024
    lr: float = 3e-4
    weight_decay: float = 1e-5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # XGBoost
    xgb_params_binary: dict = None
    xgb_params_multiclass: dict = None

    # Output
    out_dir: str = "emb_xgb_out"

CFG = CONFIG()
if CFG.xgb_params_binary is None:
    CFG.xgb_params_binary = dict(
        objective="binary:logistic",
        n_estimators=600, max_depth=8, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        eval_metric="auc"
    )
if CFG.xgb_params_multiclass is None:
    CFG.xgb_params_multiclass = dict(
        objective="multi:softprob",
        n_estimators=800, max_depth=8, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        eval_metric="mlogloss"
    )

# ==============================
# Features
# ==============================
def add_time_features(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    d = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    hour = d.dt.hour.fillna(0).astype(int)
    dow = d.dt.dayofweek.fillna(0).astype(int)
    df["_hour_sin"] = np.sin(2*np.pi*hour/24)
    df["_hour_cos"] = np.cos(2*np.pi*hour/24)
    df["_dow_sin"]  = np.sin(2*np.pi*dow/7)
    df["_dow_cos"]  = np.cos(2*np.pi*dow/7)
    return df

def build_vocabs(df: pd.DataFrame, cat_cols: List[str], min_count: int = 1) -> Dict[str, Dict[str, int]]:
    vocabs = {}
    for c in cat_cols:
        counts = df[c].astype(str).value_counts()
        kept = counts[counts >= min_count].index.tolist()
        stoi = {"<UNK>": 0}
        for i, tok in enumerate(sorted(kept), start=1):
            stoi[tok] = i
        vocabs[c] = stoi
    return vocabs

def cats_to_indices(df: pd.DataFrame, cat_cols: List[str], vocabs: Dict[str, Dict[str,int]]) -> np.ndarray:
    mats = []
    for c in cat_cols:
        stoi = vocabs[c]
        idx = df[c].astype(str).map(lambda x: stoi.get(x, 0)).astype(np.int64).to_numpy()
        mats.append(idx.reshape(-1,1))
    return np.concatenate(mats, axis=1) if mats else np.zeros((len(df),0), dtype=np.int64)

# ==============================
# PyTorch embedding learner
# ==============================
class CatEmbedDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cat_cols: List[str], num_cols: List[str],
                 vocabs: Dict[str, Dict[str,int]], label_col: str, num_classes: int, add_time: bool):
        self.df = df.copy()
        if add_time:
            # ensure time feats exist (idempotent)
            if "_hour_sin" not in self.df.columns:
                self.df = add_time_features(self.df, CFG.timestamp_col)
            num_cols = num_cols + ["_hour_sin","_hour_cos","_dow_sin","_dow_cos"]

        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.vocabs = vocabs
        self.num_classes = num_classes

        self.cat_ix = cats_to_indices(self.df, self.cat_cols, self.vocabs)
        self.num_mat = self.df[self.num_cols].astype(np.float32).to_numpy() if self.num_cols else np.zeros((len(self.df),0), np.float32)
        y = self.df[label_col].to_numpy()
        if num_classes == 1:
            self.y = y.astype(np.float32).reshape(-1,1)
        else:
            self.y = y.astype(np.int64).reshape(-1)

        # simple numeric normalization (fit on provided df)
        if self.num_mat.size:
            m = self.num_mat.mean(axis=0, keepdims=True)
            s = self.num_mat.std(axis=0, keepdims=True) + 1e-6
            self.num_mat = (self.num_mat - m) / s
            self.num_mean = m
            self.num_std = s
        else:
            self.num_mean = None
            self.num_std = None

    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.cat_ix[idx]),
            torch.from_numpy(self.num_mat[idx]),
            torch.tensor(self.y[idx])
        )

class EmbeddingLearner(nn.Module):
    def __init__(self, vocab_sizes: List[int], emb_dim: int, num_numeric: int, hidden: int, dropout: float, num_classes: int):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(v, emb_dim) for v in vocab_sizes])
        in_dim = len(vocab_sizes) * emb_dim + (num_numeric if num_numeric else 0)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes if num_classes > 1 else 1)
        )
        self.num_classes = num_classes

    def forward(self, cat_ix: torch.LongTensor, num_x: torch.FloatTensor):
        toks = [self.embs[i](cat_ix[:, i]) for i in range(cat_ix.shape[1])] if cat_ix.shape[1] > 0 else []
        cat_vec = torch.cat(toks, dim=1) if toks else torch.zeros((cat_ix.shape[0],0), device=cat_ix.device)
        x = torch.cat([cat_vec, num_x], dim=1) if num_x.numel() else cat_vec
        return self.net(x)

    @torch.no_grad()
    def export_embeddings(self) -> List[np.ndarray]:
        return [e.weight.detach().cpu().numpy() for e in self.embs]

def train_embeddings(df_train: pd.DataFrame, df_val: pd.DataFrame, cfg: CONFIG):
    os.makedirs(cfg.out_dir, exist_ok=True)
    cat_cols = list(cfg.cat_cols)
    num_cols = list(cfg.num_cols)

    # time features (added inside dataset if enabled)
    # Vocabs from TRAIN ONLY
    vocabs = build_vocabs(df_train, cat_cols)

    # Determine task type
    y_unique = pd.unique(df_train[cfg.label_col])
    num_classes = 1 if set(y_unique) <= {0,1} else len(y_unique)

    train_ds = CatEmbedDataset(df_train, cat_cols, num_cols, vocabs, cfg.label_col, num_classes, cfg.add_time_feats)
    val_ds   = CatEmbedDataset(df_val,   cat_cols, num_cols, vocabs, cfg.label_col, num_classes, cfg.add_time_feats)

    tr_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    va_loader = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False)

    vocab_sizes = [len(vocabs[c]) for c in cat_cols]
    model = EmbeddingLearner(vocab_sizes, cfg.emb_dim, train_ds.num_mat.shape[1], cfg.hidden, cfg.dropout, num_classes).to(cfg.device)

    criterion = nn.BCEWithLogitsLoss() if num_classes == 1 else nn.CrossEntropyLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best = {"state": None, "val_acc": 0.0}
    for epoch in range(1, cfg.max_epochs+1):
        # train
        model.train(); tr_loss=0; tr_tot=0; tr_cor=0
        for cix, nx, y in tr_loader:
            cix, nx, y = cix.to(cfg.device), nx.to(cfg.device), y.to(cfg.device)
            logits = model(cix, nx)
            if num_classes == 1:
                loss = criterion(logits, y)
                preds = (torch.sigmoid(logits) >= 0.5).long()
                tr_cor += (preds.squeeze(-1) == y.long().squeeze(-1)).sum().item()
            else:
                loss = criterion(logits, y)
                preds = torch.argmax(logits, dim=1)
                tr_cor += (preds == y).sum().item()
            optim.zero_grad(); loss.backward(); optim.step()
            tr_loss += loss.item() * y.shape[0]; tr_tot += y.shape[0]

        # val
        model.eval(); va_loss=0; va_tot=0; va_cor=0
        with torch.no_grad():
            for cix, nx, y in va_loader:
                cix, nx, y = cix.to(cfg.device), nx.to(cfg.device), y.to(cfg.device)
                logits = model(cix, nx)
                if num_classes == 1:
                    loss = criterion(logits, y)
                    preds = (torch.sigmoid(logits) >= 0.5).long()
                    va_cor += (preds.squeeze(-1) == y.long().squeeze(-1)).sum().item()
                else:
                    loss = criterion(logits, y)
                    preds = torch.argmax(logits, dim=1)
                    va_cor += (preds == y).sum().item()
                va_loss += loss.item() * y.shape[0]; va_tot += y.shape[0]

        tr_acc = tr_cor / max(1,tr_tot); va_acc = va_cor / max(1,va_tot)
        print(f"Epoch {epoch:02d} | train {tr_loss/tr_tot:.4f}/{tr_acc:.4f} | val {va_loss/va_tot:.4f}/{va_acc:.4f}")
        if va_acc > best["val_acc"]:
            best["val_acc"] = va_acc
            best["state"] = model.state_dict()

    model.load_state_dict(best["state"])
    emb_tables = model.export_embeddings()  # list[np.ndarray] per categorical column order

    # Save embedding artifacts
    bundle = {
        "config": cfg.__dict__,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "vocabs": vocabs,
        "emb_dim": cfg.emb_dim,
        "emb_tables": {col: emb_tables[i] for i, col in enumerate(cat_cols)},
        "num_classes": num_classes,
        # store numeric normalization from TRAIN set to re-use when transforming (use dataset stats)
        "num_mean": train_ds.num_mean.tolist() if train_ds.num_mean is not None else None,
        "num_std": train_ds.num_std.tolist() if train_ds.num_std is not None else None,
        "add_time_feats": cfg.add_time_feats,
    }
    torch.save(bundle, os.path.join(cfg.out_dir, "cat_embeddings.pt"))
    print("Saved embeddings →", os.path.join(cfg.out_dir, "cat_embeddings.pt"))
    return bundle

# ==============================
# Transform DF → embedding features
# ==============================
def transform_with_embeddings(df: pd.DataFrame, bundle: dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    df = df.copy()
    cfgd = bundle["config"]
    ts_col = cfgd["timestamp_col"]
    cat_cols = bundle["cat_cols"]
    num_cols = bundle["num_cols"]
    add_time = bundle.get("add_time_feats", True)

    if add_time:
        if "_hour_sin" not in df.columns:
            df = add_time_features(df, ts_col)
        num_cols = list(num_cols) + ["_hour_sin","_hour_cos","_dow_sin","_dow_cos"]

    # cat lookup
    embs_per_col = bundle["emb_tables"]  # dict col -> ndarray [vocab, emb_dim]
    vocabs = bundle["vocabs"]            # dict col -> stoi
    emb_dim = bundle["emb_dim"]

    feat_parts = []
    feat_names = []
    for c in cat_cols:
        table = embs_per_col[c]
        stoi = vocabs[c]
        idx = df[c].astype(str).map(lambda x: stoi.get(x, 0)).to_numpy()
        vecs = table[idx]  # [N, emb_dim]
        feat_parts.append(vecs)
        feat_names.extend([f"{c}_emb_{i}" for i in range(emb_dim)])

    X_cat = np.concatenate(feat_parts, axis=1) if feat_parts else np.zeros((len(df),0), np.float32)

    # numeric (normalize with TRAIN stats if present)
    if num_cols:
        X_num = df[num_cols].astype(np.float32).to_numpy()
        if bundle["num_mean"] is not None and bundle["num_std"] is not None:
            m = np.array(bundle["num_mean"], dtype=np.float32)
            s = np.array(bundle["num_std"], dtype=np.float32)
            X_num = (X_num - m) / (s + 1e-6)
        feat_names.extend(num_cols)
    else:
        X_num = np.zeros((len(df),0), np.float32)

    X = np.concatenate([X_cat, X_num], axis=1)
    y = df[bundle["config"]["label_col"]].to_numpy() if bundle["config"]["label_col"] in df.columns else None
    return X, y, feat_names

# ==============================
# Train & evaluate XGBoost
# ==============================
def train_eval_xgb(train_df: pd.DataFrame, test_df: pd.DataFrame, bundle: dict):
    Xtr, ytr, feat_names = transform_with_embeddings(train_df, bundle)
    Xte, yte, _ = transform_with_embeddings(test_df, bundle)

    num_classes = bundle["num_classes"]
    if num_classes == 1:
        model = XGBClassifier(**CFG.xgb_params_binary, random_state=CFG.random_state)
    else:
        model = XGBClassifier(**CFG.xgb_params_multiclass, num_class=num_classes, random_state=CFG.random_state)

    model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
    if num_classes == 1:
        p = model.predict_proba(Xte)[:, 1]
        pred = (p >= 0.5).astype(int)
        print("AUC:", roc_auc_score(yte, p))
        print("F1 :", f1_score(yte, pred))
        print("ACC:", accuracy_score(yte, pred))
    else:
        pred = model.predict(Xte)
        print("ACC:", accuracy_score(yte, pred))
        print(classification_report(yte, pred))

    # Save model + feature names
    os.makedirs(CFG.out_dir, exist_ok=True)
    model.save_model(os.path.join(CFG.out_dir, "xgb.json"))
    with open(os.path.join(CFG.out_dir, "xgb_features.json"), "w") as f:
        json.dump({"features": feat_names}, f, indent=2)
    print("Saved XGBoost →", os.path.join(CFG.out_dir, "xgb.json"))
    return model

# --- helper function ---
def time_ordered_split(df: pd.DataFrame, ts_col: str, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    # robust UTC parsing (handles tz-naive and tz-aware strings)
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    df = df.dropna(subset=[ts_col]).sort_values(ts_col).reset_index(drop=True)

    n = len(df)
    split_idx = max(1, min(n - 1, int(round(n * (1.0 - test_size)))))
    df_train = df.iloc[:split_idx].reset_index(drop=True)
    df_test  = df.iloc[split_idx:].reset_index(drop=True)
    return df_train, df_test

def main():
    os.makedirs(CFG.out_dir, exist_ok=True)
    df = pd.read_csv(CFG.csv_path)

    # Optional: if your CSV may contain rows without labels for inference, keep them out of the split.
    if CFG.label_col in df.columns:
        df = df.dropna(subset=[CFG.label_col]).reset_index(drop=True)

    # Time-ordered split (no stratification)
    df_tr, df_te = time_ordered_split(df, CFG.timestamp_col, CFG.test_size)

    # Learn categorical embeddings on TRAIN, evaluate XGBoost on TEST
    bundle = train_embeddings(df_tr, df_te, CFG)
    _ = train_eval_xgb(df_tr, df_te, bundle)

    # (Optional) export a single NPZ of the whole dataset transformed with embeddings
    X_all, y_all, names = transform_with_embeddings(pd.concat([df_tr, df_te], ignore_index=True), bundle)
    np.savez_compressed(os.path.join(CFG.out_dir, "dataset_for_xgb.npz"),
                        X=X_all.astype(np.float32),
                        y=(y_all if y_all is None else y_all.astype(np.int64)),
                        feature_names=np.array(names, dtype=object))
    print("Saved matrix →", os.path.join(CFG.out_dir, "dataset_for_xgb.npz"))


if __name__ == "__main__":
    main()

