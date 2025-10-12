# infer_tabtx.py
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, List, Tuple

# ---- import shared pieces from training file ----
# If these live elsewhere, refactor into a small package. For demo, we re-copy minimal bits.

def add_time_features(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    d = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    df["_hour"] = d.dt.hour.astype(np.int16)
    df["_dow"] = d.dt.dayofweek.astype(np.int16)
    df["_hour_sin"] = np.sin(2*np.pi*df["_hour"]/24)
    df["_hour_cos"] = np.cos(2*np.pi*df["_hour"]/24)
    df["_dow_sin"]  = np.sin(2*np.pi*df["_dow"]/7)
    df["_dow_cos"]  = np.cos(2*np.pi*df["_dow"]/7)
    return df

def _rolling_per_group(g: pd.DataFrame, ts_col: str, num_cols: List[str],
                       cat_cols: List[str], window: str, shift_one: bool) -> pd.DataFrame:
    g = g.sort_values(ts_col).set_index(pd.to_datetime(g[ts_col], utc=True))
    roll = g[num_cols].rolling(window=window, closed="both")
    agg = pd.DataFrame(index=g.index)
    for c in num_cols:
        agg[f"rw_{c}_mean"] = roll[c].mean()
        agg[f"rw_{c}_std"]  = roll[c].std()
        agg[f"rw_{c}_min"]  = roll[c].min()
        agg[f"rw_{c}_max"]  = roll[c].max()
        agg[f"rw_{c}_sum"]  = roll[c].sum()
        agg[f"lag1_{c}"]    = g[c].shift(1)
    agg["rw_count"] = roll[num_cols[0]].count() if len(num_cols) else g.rolling(window=window).size()
    if cat_cols:
        for c in cat_cols:
            agg[f"rw_{c}_nuniq"] = g[c].rolling(window=window).apply(lambda x: len(pd.unique(x)), raw=False)
    if shift_one:
        agg = agg.shift(1)
    agg = agg.reset_index(drop=True)
    g2  = g.reset_index(drop=True)
    return pd.concat([g2, agg], axis=1)

def add_rolling_features(df: pd.DataFrame,
                         source_col: str,
                         ts_col: str,
                         num_cols: List[str],
                         cat_cols_for_rolling: List[str],
                         window: str,
                         shift_one: bool) -> pd.DataFrame:
    parts = []
    for _, g in df.groupby(source_col, sort=False, group_keys=False):
        parts.append(_rolling_per_group(g, ts_col, num_cols, cat_cols_for_rolling, window, shift_one))
    out = pd.concat(parts, axis=0)
    out = out.loc[df.index].reset_index(drop=True)
    return out

def cats_to_indices(df: pd.DataFrame, cat_cols: List[str], vocabs: Dict[str, Dict[str,int]]) -> np.ndarray:
    mats = []
    for col in cat_cols:
        stoi = vocabs[col]
        idx = df[col].astype(str).map(lambda x: stoi.get(x, 0)).astype(np.int64).to_numpy()
        mats.append(idx.reshape(-1, 1))
    return np.concatenate(mats, axis=1) if mats else np.zeros((len(df),0), dtype=np.int64)

class TabTransformer(nn.Module):
    def __init__(self, vocab_sizes: List[int], cat_emb_dim: int, cls_emb_dim: int,
                 n_heads: int, n_layers: int, dropout: float,
                 num_numeric: int, ff_hidden: int, num_classes: int):
        super().__init__()
        self.num_cat = len(vocab_sizes)
        self.embeds = nn.ModuleList([nn.Embedding(vs, cat_emb_dim) for vs in vocab_sizes])
        self.col_embed = nn.Embedding(self.num_cat + 1, cat_emb_dim)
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
            tok_list = [self.embeds[j](cat_ix[:, j]) for j in range(C)]
            cat_tok = torch.stack(tok_list, dim=1)
            col_ids = torch.arange(1, C+1, device=cat_ix.device).unsqueeze(0).expand(B, C)
            cat_tok = cat_tok + self.col_embed(col_ids)
            cls_tok = self.cls_token.expand(B, -1, -1) + self.col_embed(torch.zeros(B,1, dtype=torch.long, device=cat_ix.device))
            seq = torch.cat([cls_tok, cat_tok], dim=1)
            enc = self.encoder(seq)
            cls_out = enc[:, 0, :]
        else:
            cls_out = self.cls_token.expand(B, -1, -1).squeeze(1)
        num_out = self.num_proj(num_x)
        fused = torch.cat([cls_out, num_out], dim=1) if num_out.numel() > 0 else cls_out
        return self.head(fused)

# ---- Predictor ----
class TabTxPredictor:
    def __init__(self, model_artifact_path: str, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bundle = torch.load(model_artifact_path, map_location=self.device)
        self.cfg = bundle["config"]
        self.vocabs = bundle["vocabs"]
        self.cat_cols = bundle["cat_cols"]
        self.num_cols_full = bundle["num_cols_full"]

        vocab_sizes = [len(self.vocabs[c]) for c in self.cat_cols]
        self.model = TabTransformer(
            vocab_sizes=vocab_sizes,
            cat_emb_dim=self.cfg["cat_emb_dim"],
            cls_emb_dim=self.cfg["cls_emb_dim"],
            n_heads=self.cfg["n_heads"],
            n_layers=self.cfg["n_layers"],
            dropout=self.cfg["dropout"],
            num_numeric=len(self.num_cols_full),
            ff_hidden=self.cfg["ff_hidden"],
            num_classes=self.cfg["num_classes"]
        ).to(self.device)
        self.model.load_state_dict(bundle["model_state"])
        self.model.eval()

    def _assemble_features_infer(self, df: pd.DataFrame) -> pd.DataFrame:
        # reproduce feature logic using saved CONFIG
        ts_col = self.cfg["timestamp_col"]
        df = df.sort_values(ts_col).reset_index(drop=True)
        df = add_time_features(df, ts_col)

        # rolling params from training
        window = self.cfg["rolling_window"]
        shift_one = self.cfg["shift_current_row"]
        ''' -- remove
        include_cat_rolling = self.cfg["include_cat_rolling"]
        cat_cols_for_rolling = [c for c in self.cat_cols if c != "source"] if include_cat_rolling else []

        df = add_rolling_features(
            df, source_col="source", ts_col=ts_col,
            num_cols=list(self.cfg["num_cols"]),
            cat_cols_for_rolling=cat_cols_for_rolling,
            window=window, shift_one=shift_one
        )
        '''

        # ensure numeric columns exist (if missing due to empty window early on)
        num_base = list(self.cfg["num_cols"]) + ["_hour_sin","_hour_cos","_dow_sin","_dow_cos"]
        roll_cols = [c for c in df.columns if c.startswith("rw_") or c.startswith("lag1_")]
        num_cols_full = list(dict.fromkeys(num_base + roll_cols))   # stable unique

        # fill NaNs from initial rows where window not filled
        df[num_cols_full] = df[num_cols_full].astype(float).fillna(method="ffill").fillna(0.0)

        # persist order
        return df, num_cols_full

    @torch.no_grad()
    def predict_proba_df(self, df: pd.DataFrame):
        df_feat, num_cols_full = self._assemble_features_infer(df)
        cat_ix = cats_to_indices(df_feat, self.cat_cols, self.vocabs)
        num_mat = df_feat[num_cols_full].astype(np.float32).to_numpy() if num_cols_full else np.zeros((len(df_feat),0), np.float32)

        cat_t = torch.from_numpy(cat_ix).to(self.device)
        num_t = torch.from_numpy(num_mat).to(self.device)
        logits = []
        bs = 4096
        for i in range(0, len(df_feat), bs):
            sl = slice(i, i+bs)
            out = self.model(cat_t[sl], num_t[sl])
            logits.append(out.cpu())
        logits = torch.cat(logits, dim=0)

        if self.cfg["num_classes"] == 1:
            probs = torch.sigmoid(logits).numpy().reshape(-1, 1)
        else:
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict_proba_csv(self, csv_path: str, output_csv: str = None):
        df = pd.read_csv(csv_path)
        probs = self.predict_proba_df(df)
        out = df.copy()
        if self.cfg["num_classes"] == 1:
            out["pred_proba"] = probs[:, 0]
        else:
            for k in range(probs.shape[1]):
                out[f"pred_proba_{k}"] = probs[:, k]
        if output_csv:
            out.to_csv(output_csv, index=False)
        return out

    @torch.no_grad()
    def cls_embeddings_df(self, df: pd.DataFrame, include_numeric: bool = False):
        """
        Returns a DataFrame with [CLS] embeddings (and optional numeric feature columns for convenience).
        """
        df_feat, num_cols_full = self._assemble_features_infer(df)

        # categorical indices
        cat_ix = cats_to_indices(df_feat, self.cat_cols, self.vocabs)
        cat_t = torch.from_numpy(cat_ix).to(self.device)

        # numeric tensor (not used to compute CLS, but might be exported)
        if include_numeric and len(num_cols_full) > 0:
            num_mat = df_feat[num_cols_full].astype(np.float32).to_numpy()
        else:
            num_mat = np.zeros((len(df_feat), 0), np.float32)
        num_t = torch.from_numpy(num_mat).to(self.device) if num_mat.size else torch.empty((len(df_feat),0), device=self.device)

        # batch for memory safety
        embs = []
        bs = 4096
        for i in range(0, len(df_feat), bs):
            sl = slice(i, i+bs)
            embs.append(self.model.encode_cls(cat_t[sl], num_t[sl]).cpu().numpy())
        embs = np.vstack(embs)  # [N, D]

        # assemble output
        out = df.copy().reset_index(drop=True)
        for j in range(embs.shape[1]):
            out[f"cls_{j}"] = embs[:, j]

        if include_numeric and len(num_cols_full) > 0:
            # (Optional) append numeric features you engineered for XGB too
            out = pd.concat([out, df_feat[num_cols_full].reset_index(drop=True)], axis=1)

        return out

    def export_cls_embeddings_csv(self, csv_path: str, output_csv: str,
                                  include_numeric: bool = False):
        df = pd.read_csv(csv_path)
        out = self.cls_embeddings_df(df, include_numeric=include_numeric)
        out.to_csv(output_csv, index=False)
        return output_csv

    def predict_proba_and_embeddings_csv(self, csv_path: str, output_csv: str,
                                         include_numeric: bool = False):
        df = pd.read_csv(csv_path)
        probs = self.predict_proba_df(df)
        out = self.cls_embeddings_df(df, include_numeric=include_numeric)
        if self.cfg["num_classes"] == 1:
            out["pred_proba"] = probs[:, 0]
        else:
            for k in range(probs.shape[1]):
                out[f"pred_proba_{k}"] = probs[:, k]
        out.to_csv(output_csv, index=False)
        return output_csv

        
# ---- CLI usage example ----
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="tabtx_out/tabtransformer_best.pt", help="Path to model artifact")
    ap.add_argument("--csv",       required=True, help="Path to input CSV")
    ap.add_argument("--out_csv",   default=None, help="Optional path to write predictions")
    args = ap.parse_args()

    predictor = TabTxPredictor(args.artifact)
    pred_df = predictor.predict_proba_csv(args.csv, args.out_csv)
    print(pred_df.head())
