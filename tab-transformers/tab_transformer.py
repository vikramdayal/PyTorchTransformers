# tab_transformer.py
import os
import json
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ===========================================
# Config
# ===========================================
@dataclass
class CONFIG:
    # IO
    csv_path: str = "train.csv"          # input CSV with columns:
                                        # timestamp, source, str1, str2, ..., num1,num2,num3,label
    out_dir: str = "tabtx_out"
    # Columns
    timestamp_col: str = "timestamp"
    label_col: str = "label"
    # timestamp,source,str1,str2,num1,num2,num3,label
    str_cols: Tuple[str, ...] = ("source", "str1", "str2")   # add more as needed
    num_cols: Tuple[float, ...] = ("num1", "num2", "num3")
    # Rolling window params (time-based)
    rolling_window: str = "15min"       # e.g., "15min", "30min", "2h"
    shift_current_row: bool = True      # True => shift by 1 step to avoid leakage
    include_cat_rolling: bool = True    # add nunique(str1/str2/...) per window
    # Model
    cat_emb_dim: int = 16
    cls_emb_dim: int = 16
    n_heads: int = 4
    n_layers: int = 2
    ff_hidden: int = 128
    dropout: float = 0.1
    # Optimization
    batch_size: int = 512
    lr: float = 3e-4
    weight_decay: float = 1e-5
    max_epochs: int = 15
    # Task
    num_classes: int = 1   # 1=binary (sigmoid), >1 = multi-class (softmax)
    # Vocabs
    min_category_count: int = 1
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    rolling_window: str = "15min"   # fixed 15-minute sliding window

CFG = CONFIG()

# ===========================================
# Time features
# ===========================================
def add_time_features(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    d = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    df["_hour"] = d.dt.hour.astype(np.int16)
    df["_dow"] = d.dt.dayofweek.astype(np.int16)
    df["_hour_sin"] = np.sin(2*np.pi*df["_hour"]/24)
    df["_hour_cos"] = np.cos(2*np.pi*df["_hour"]/24)
    df["_dow_sin"]  = np.sin(2*np.pi*df["_dow"]/7)
    df["_dow_cos"]  = np.cos(2*np.pi*df["_dow"]/7)
    return df

# ===========================================
# Rolling-window features (per source, time-aware, no leakage)
# ===========================================
def _rolling_per_group(g: pd.DataFrame, ts_col: str, num_cols: List[str],
                       cat_cols: List[str], window: str, shift_one: bool) -> pd.DataFrame:
    # sort within group, set time index for time-based rolling
    g = g.sort_values(ts_col).set_index(pd.to_datetime(g[ts_col], utc=True))
    # numeric rollings
    roll = g[num_cols].rolling(window=window, closed="both")
    agg = pd.DataFrame(index=g.index)

    # Common aggregations
    for c in num_cols:
        agg[f"rw_{c}_mean"] = roll[c].mean()
        agg[f"rw_{c}_std"]  = roll[c].std()
        agg[f"rw_{c}_min"]  = roll[c].min()
        agg[f"rw_{c}_max"]  = roll[c].max()
        agg[f"rw_{c}_sum"]  = roll[c].sum()

    # row count in window
    agg["rw_count"] = roll[num_cols[0]].count() if len(num_cols) else g.rolling(window=window).size()

    # categorical diversity (optional)
    if cat_cols:
        for c in cat_cols:
            agg[f"rw_{c}_nuniq"] = g[c].rolling(window=window).apply(lambda x: len(pd.unique(x)), raw=False)

    # lag-1 numeric (strong baseline feature)
    for c in num_cols:
        agg[f"lag1_{c}"] = g[c].shift(1)

    # avoid leakage: shift all rolling stats by 1 step if requested
    if shift_one:
        agg = agg.shift(1)

    # back to original row order (within group)
    agg = agg.reset_index(drop=True)
    g2 = g.reset_index(drop=True)
    return pd.concat([g2, agg], axis=1)

def add_rolling_features(df: pd.DataFrame,
                         source_col: str,
                         ts_col: str,
                         num_cols: List[str],
                         cat_cols_for_rolling: List[str],
                         window: str,
                         shift_one: bool) -> pd.DataFrame:
    # groupby source, compute rolling + lag features
    parts = []
    for src, g in df.groupby(source_col, sort=False, group_keys=False):
        parts.append(_rolling_per_group(
            g, ts_col, num_cols, cat_cols_for_rolling, window, shift_one
        ))
    out = pd.concat(parts, axis=0)
    # preserve original row order
    out = out.loc[df.index].reset_index(drop=True)
    return out

# ===========================================
# Vocabs
# ===========================================
def build_vocabs(df: pd.DataFrame, cat_cols: List[str], min_count: int) -> Dict[str, Dict[str, int]]:
    vocabs = {}
    for col in cat_cols:
        counts = df[col].astype(str).value_counts()
        kept = counts[counts >= min_count].index.tolist()
        stoi = {"<UNK>": 0}
        for i, tok in enumerate(sorted(kept), start=1):
            stoi[tok] = i
        vocabs[col] = stoi
    return vocabs

def cats_to_indices(df: pd.DataFrame, cat_cols: List[str], vocabs: Dict[str, Dict[str,int]]) -> np.ndarray:
    mats = []
    for col in cat_cols:
        stoi = vocabs[col]
        idx = df[col].astype(str).map(lambda x: stoi.get(x, 0)).astype(np.int64).to_numpy()
        mats.append(idx.reshape(-1, 1))
    return np.concatenate(mats, axis=1) if mats else np.zeros((len(df),0), dtype=np.int64)

# ===========================================
# Dataset
# ===========================================
class TabTxDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cat_cols: List[str], num_cols: List[str],
                 vocabs: Dict[str, Dict[str,int]], label_col: str, num_classes: int):
        self.df = df.copy()
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.vocabs = vocabs
        self.num_classes = num_classes

        self.cat_ix = cats_to_indices(self.df, self.cat_cols, self.vocabs)
        self.num_mat = self.df[self.num_cols].astype(np.float32).to_numpy() if self.num_cols else np.zeros((len(df),0), np.float32)

        y = self.df[label_col].to_numpy()
        if num_classes == 1:
            self.y = y.astype(np.float32).reshape(-1, 1)
        else:
            self.y = y.astype(np.int64).reshape(-1)

    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.cat_ix[idx]),
            torch.from_numpy(self.num_mat[idx]),
            torch.tensor(self.y[idx])
        )

# ===========================================
# Model
# ===========================================
class TabTransformer(nn.Module):
    def __init__(self, vocab_sizes: List[int], cat_emb_dim: int, cls_emb_dim: int,
                 n_heads: int, n_layers: int, dropout: float,
                 num_numeric: int, ff_hidden: int, num_classes: int):
        super().__init__()
        self.num_cat = len(vocab_sizes)
        self.embeds = nn.ModuleList([nn.Embedding(vs, cat_emb_dim) for vs in vocab_sizes])
        self.col_embed = nn.Embedding(self.num_cat + 1, cat_emb_dim)  # +[CLS]
        self.cls_token = nn.Parameter(torch.randn(1, 1, cls_emb_dim))

        d_model = cat_emb_dim
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=4*d_model, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.num_proj = nn.Identity()
        num_proj_dim = 0
        if num_numeric > 0:
            num_proj_dim = cat_emb_dim
            self.num_proj = nn.Sequential(
                nn.LayerNorm(num_numeric),
                nn.Linear(num_numeric, num_proj_dim),
                nn.GELU(),
            )

        head_in = cls_emb_dim + num_proj_dim
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, ff_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, ff_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, num_classes if num_classes > 1 else 1),
        )

    def forward(self, cat_ix: torch.LongTensor, num_x: torch.FloatTensor):
        B, C = cat_ix.shape if cat_ix.ndim == 2 else (cat_ix.shape[0], 0)

        if C > 0:
            tok_list = [self.embeds[j](cat_ix[:, j]) for j in range(C)]  # [B,D] * C
            cat_tok = torch.stack(tok_list, dim=1)                       # [B,C,D]
            col_ids = torch.arange(1, C+1, device=cat_ix.device).unsqueeze(0).expand(B, C)
            cat_tok = cat_tok + self.col_embed(col_ids)
            cls_tok = self.cls_token.expand(B, -1, -1) + self.col_embed(torch.zeros(B,1, dtype=torch.long, device=cat_ix.device))
            seq = torch.cat([cls_tok, cat_tok], dim=1)                   # [B,C+1,D]
            enc = self.encoder(seq)
            cls_out = enc[:, 0, :]
        else:
            # no categorical columns
            cls_out = self.cls_token.expand(B, -1, -1).squeeze(1)

        num_out = self.num_proj(num_x)
        fused = torch.cat([cls_out, num_out], dim=1) if num_out.numel() > 0 else cls_out
        return self.head(fused)

    @torch.no_grad()
    def encode_cls(self, cat_ix: torch.LongTensor, num_x: torch.FloatTensor):
        """
        Returns the [CLS] embedding (categorical summary) BEFORE fusion with numeric.
        Shape: [B, D], where D = cat_emb_dim
        """
        self.eval()
        B = cat_ix.shape[0]
        C = cat_ix.shape[1] if cat_ix.ndim == 2 else 0

        if C > 0:
            tok_list = [self.embeds[j](cat_ix[:, j]) for j in range(C)]
            cat_tok = torch.stack(tok_list, dim=1)                       # [B,C,D]
            col_ids = torch.arange(1, C+1, device=cat_ix.device).unsqueeze(0).expand(B, C)
            cat_tok = cat_tok + self.col_embed(col_ids)
            cls_tok = self.cls_token.expand(B, -1, -1) + self.col_embed(
                torch.zeros(B,1, dtype=torch.long, device=cat_ix.device)
            )
            seq = torch.cat([cls_tok, cat_tok], dim=1)                   # [B,C+1,D]
            enc = self.encoder(seq)
            cls_out = enc[:, 0, :]                                       # [B,D]
        else:
            cls_out = self.cls_token.expand(B, -1, -1).squeeze(1)

        return cls_out

        
# ===========================================
# Train / Eval
# ===========================================
def train_one_epoch(model, loader, optimizer, criterion, device, num_classes):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for cat_ix, num_x, y in loader:
        cat_ix, num_x, y = cat_ix.to(device), num_x.to(device), y.to(device)
        logits = model(cat_ix, num_x)
        if num_classes == 1:
            loss = criterion(logits, y)
            preds = (torch.sigmoid(logits) >= 0.5).long()
            correct += (preds.squeeze(-1) == y.long().squeeze(-1)).sum().item()
        else:
            loss = criterion(logits, y)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        loss_sum += loss.item() * y.shape[0]
        total += y.shape[0]
    return loss_sum/total, correct/total

@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for cat_ix, num_x, y in loader:
        cat_ix, num_x, y = cat_ix.to(device), num_x.to(device), y.to(device)
        logits = model(cat_ix, num_x)
        if num_classes == 1:
            loss = criterion(logits, y)
            preds = (torch.sigmoid(logits) >= 0.5).long()
            correct += (preds.squeeze(-1) == y.long().squeeze(-1)).sum().item()
        else:
            loss = criterion(logits, y)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
        loss_sum += loss.item() * y.shape[0]
        total += y.shape[0]
    return loss_sum/total, correct/total

# ===========================================
# Feature assembly (train & inference share this)
# ===========================================
def assemble_features(df: pd.DataFrame, cfg: CONFIG, is_training: bool,
                      vocabs: Dict[str,Dict[str,int]] = None):
    df = df.copy()
    if cfg.timestamp_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{cfg.timestamp_col}'")

    # Time features (stateless)
    df = add_time_features(df, cfg.timestamp_col)

    # Rolling-window features per source (stateless aside from params)
    ''' remove
    cat_cols_for_rolling = [c for c in cfg.str_cols if c != "source"] if cfg.include_cat_rolling else []
    df = add_rolling_features(
        df, source_col="source", ts_col=cfg.timestamp_col,
        num_cols=list(cfg.num_cols),
        cat_cols_for_rolling=cat_cols_for_rolling,
        window=cfg.rolling_window, shift_one=cfg.shift_current_row
    )
    '''

    # Collect numeric feature list (original + time + rolling)
    num_base = list(cfg.num_cols) + ["_hour_sin","_hour_cos","_dow_sin","_dow_cos"]
    roll_cols = [c for c in df.columns if c.startswith("rw_") or c.startswith("lag1_")]
    num_cols_full = num_base + roll_cols

    # Categorical columns as configured
    cat_cols = list(cfg.str_cols)

    # If training, build vocabs only on training split elsewhere; here just return
    return df, cat_cols, num_cols_full

# ===========================================
# Main training
# ===========================================
def main():
    os.makedirs(CFG.out_dir, exist_ok=True)
    df = pd.read_csv(CFG.csv_path)

    # Sort in time to respect order; drop rows without labels for training
    df = df.sort_values(CFG.timestamp_col).reset_index(drop=True)
    df = df.dropna(subset=[CFG.label_col]).reset_index(drop=True)

    # Train/val split by time
    split = int(0.8 * len(df))
    df_train_raw, df_val_raw = df.iloc[:split].copy(), df.iloc[split:].copy()

    # Build features for train/val (identical logic & params)
    df_train, cat_cols, num_cols_full = assemble_features(df_train_raw, CFG, is_training=True)
    df_val,   _,        _             = assemble_features(df_val_raw,   CFG, is_training=False)

    # Build vocabs on TRAIN ONLY to avoid leakage
    vocabs = build_vocabs(df_train, cat_cols, CFG.min_category_count)

    # Dataset / loaders
    train_ds = TabTxDataset(df_train, cat_cols, num_cols_full, vocabs, CFG.label_col, CFG.num_classes)
    val_ds   = TabTxDataset(df_val,   cat_cols, num_cols_full, vocabs, CFG.label_col, CFG.num_classes)
    train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG.batch_size, shuffle=False)

    # Model
    vocab_sizes = [len(vocabs[c]) for c in cat_cols]
    model = TabTransformer(
        vocab_sizes=vocab_sizes, cat_emb_dim=CFG.cat_emb_dim, cls_emb_dim=CFG.cls_emb_dim,
        n_heads=CFG.n_heads, n_layers=CFG.n_layers, dropout=CFG.dropout,
        num_numeric=len(num_cols_full), ff_hidden=CFG.ff_hidden, num_classes=CFG.num_classes
    ).to(CFG.device)

    # Loss/opt
    criterion = nn.BCEWithLogitsLoss() if CFG.num_classes == 1 else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)

    # Train
    best_val_acc, best_state = 0.0, None
    for epoch in range(1, CFG.max_epochs+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, CFG.device, CFG.num_classes)
        va_loss, va_acc = evaluate(model, val_loader, criterion, CFG.device, CFG.num_classes)
        print(f"Epoch {epoch:02d} | train {tr_loss:.4f}/{tr_acc:.4f} | val {va_loss:.4f}/{va_acc:.4f}")
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {
                "model_state": model.state_dict(),
                "vocabs": vocabs,
                "config": CFG.__dict__,
                "cat_cols": cat_cols,
                "num_cols_full": num_cols_full,
            }
            torch.save(best_state, os.path.join(CFG.out_dir, "tabtransformer_best.pt"))

    print(f"Best val acc: {best_val_acc:.4f}")
    print(CFG.device)

if __name__ == "__main__":
    main()
