# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from transformers import AutoModel, BertModel, BertTokenizer
from transformers import AutoTokenizer
import math
import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import Counter

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO
)
log = logger

class AntigenSequenceFeatureExtractor(nn.Module):
    def __init__(self, d_model: int = 1024):
        super().__init__()
        self.d_model = d_model
        self.hydrophobicity_scale = {
            'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
            'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
            'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
            'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
        }
        self.size_map = {
            'A':1, 'G':1, 'S':1, 'C':2, 'D':2, 'T':2, 'N':2,
            'P':2, 'E':2, 'Q':2, 'V':2, 'H':3, 'R':3, 'K':3,
            'I':3, 'L':3, 'M':3, 'F':3, 'Y':3, 'W':3
        }
        self.feature_proj = nn.Linear(10, d_model)

    def extract_features(self, sequence, target_length = 512):
        L = target_length
        device = self.feature_proj.weight.device

        if sequence:
            hydro = torch.tensor(
                [self.hydrophobicity_scale.get(aa, 0.0) for aa in sequence[:L]],
                device=device, dtype=torch.float32
            )
            if len(hydro) < L:
                hydro = torch.cat([hydro, torch.zeros(L - len(hydro), device=device)])
        else:
            hydro = torch.zeros(L, device=device)
        features_list = [hydro.unsqueeze(1)]

        if sequence:
            charge = torch.tensor(
                [1.0 if aa in 'KR' else (-1.0 if aa in 'DE' else 0.0) for aa in sequence[:L]],
                device=device, dtype=torch.float32
            )
            if len(charge) < L:
                charge = torch.cat([charge, torch.zeros(L - len(charge), device=device)])
        else:
            charge = torch.zeros(L, device=device)
        features_list.append(charge.unsqueeze(1))

        if sequence:
            polar = torch.tensor(
                [1.0 if aa in 'STNQY' else 0.0 for aa in sequence[:L]],
                device=device, dtype=torch.float32
            )
            if len(polar) < L:
                polar = torch.cat([polar, torch.zeros(L - len(polar), device=device)])
        else:
            polar = torch.zeros(L, device=device)
        features_list.append(polar.unsqueeze(1))

        if sequence:
            size = torch.tensor(
                [self.size_map.get(aa, 2) / 3.0 for aa in sequence[:L]],
                device=device, dtype=torch.float32
            )
            if len(size) < L:
                size = torch.cat([size, torch.zeros(L - len(size), device=device)])
        else:
            size = torch.zeros(L, device=device)
        features_list.append(size.unsqueeze(1))

        if sequence:
            aromatic = torch.tensor(
                [1.0 if aa in 'FWYH' else 0.0 for aa in sequence[:L]],
                device=device, dtype=torch.float32
            )
            if len(aromatic) < L:
                aromatic = torch.cat([aromatic, torch.zeros(L - len(aromatic), device=device)])
        else:
            aromatic = torch.zeros(L, device=device)
        features_list.append(aromatic.unsqueeze(1))

        pos = torch.arange(L, device=device, dtype=torch.float32) / L
        features_list.append(pos.unsqueeze(1))

        kernel = torch.ones(1, 1, 21, device=device)
        density = F.conv1d(
            torch.ones(1, 1, L, device=device), kernel, padding=10
        ).squeeze(0).squeeze(0) / 20.0
        density = density - 1.0 / 20.0  # exclude self
        features_list.append(density.unsqueeze(1))

        if sequence:
            seqL = sequence[:L]
            hydro_ratio = sum(1 for aa in seqL if aa in set('AIVLFYW')) / max(len(seqL), 1)
            charged_ratio = sum(1 for aa in seqL if aa in set('KRDEH')) / max(len(seqL), 1)
            polar_ratio = sum(1 for aa in seqL if aa in set('STNQY')) / max(len(seqL), 1)
        else:
            hydro_ratio = charged_ratio = polar_ratio = 0.0
        for r in (hydro_ratio, charged_ratio, polar_ratio):
            features_list.append(
                torch.full((L, 1), r, device=device, dtype=torch.float32)
            )

        features = torch.cat(features_list, dim=1)  # [L, 10]
        
        return self.feature_proj(features)  # [L, d_model]
        
class SPURSAdapterWithFeatures(nn.Module):
    def __init__(self, d_model, adapter_dim=None):
        super().__init__()
        
        if adapter_dim is None:
            adapter_dim = d_model // 2
        
        self.d_model = d_model
        
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads=8, batch_first=True, dropout=0.1
        )
        
        self.down_proj = nn.Linear(d_model, adapter_dim)
        self.up_proj = nn.Linear(adapter_dim, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.gate = nn.Parameter(torch.tensor(0.5))
        self.epitope_gate = nn.Parameter(torch.tensor(0.3))
        
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, h_ab, h_ag, ag_mask, h_ep=None):
        if ag_mask.dim() == 3:
            ag_mask = ag_mask.squeeze(1)
        elif ag_mask.dim() == 1:
            ag_mask = ag_mask.unsqueeze(0)
        
        ag_mask_bool = ag_mask.bool()
        bad_rows = ag_mask_bool.sum(dim=1) == 0
        if bad_rows.any():
            ag_mask_bool[bad_rows, 0] = True
        
        attn_out, _ = self.cross_attn(
            query=h_ab,
            key=h_ag,
            value=h_ag,
            key_padding_mask=~ag_mask_bool
        )
        h = self.norm1(h_ab + self.gate * attn_out)
        
        if h_ep is not None:
            if h_ep.shape[1] != ag_mask.shape[1]:
                if h_ep.shape[1] > ag_mask.shape[1]:
                    h_ep = h_ep[:, :ag_mask.shape[1], :]
                else:
                    pad = torch.zeros(
                        h_ep.shape[0], 
                        ag_mask.shape[1] - h_ep.shape[1], 
                        h_ep.shape[2], 
                        device=h_ep.device
                    )
                    h_ep = torch.cat([h_ep, pad], dim=1)
            
            h_ep_masked = h_ep * ag_mask.unsqueeze(-1).float()
            h_ep_sum = h_ep_masked.sum(dim=1)
            ag_mask_sum = ag_mask.sum(dim=1).clamp(min=1)
            h_ep_pooled = h_ep_sum / ag_mask_sum.unsqueeze(-1)
            
            h = h + self.epitope_gate * h_ep_pooled.unsqueeze(1)
        
        adapter_out = self.down_proj(h)
        adapter_out = self.act(adapter_out)
        adapter_out = self.dropout(adapter_out)
        adapter_out = self.up_proj(adapter_out)
        h = self.norm2(h + adapter_out)
        
        return h

class IgBERTWithAdapter(nn.Module):
    def __init__(self, igbert_model, d_model):
        super().__init__()
        
        self.igbert = igbert_model
        
        for param in self.igbert.parameters():
            param.requires_grad = False
        
        self.adapter = SPURSAdapterWithFeatures(d_model)
        
        self.layers = self.igbert.encoder.layer
        self.num_layers = len(self.layers)
        self.adapter_layer_index = self.num_layers - 1
        
    def forward(self, input_ids, attention_mask, h_ag, ag_mask, h_ep=None):
        hidden_states = self.igbert.embeddings(input_ids)
        
        extended_attention_mask = self.igbert.get_extended_attention_mask(
            attention_mask, 
            input_ids.shape, 
            input_ids.device
        )
        
        for i in range(self.adapter_layer_index):
            hidden_states = self.layers[i](
                hidden_states, 
                attention_mask=extended_attention_mask
            )[0]
        
        hidden_states = self.adapter(hidden_states, h_ag, ag_mask, h_ep)        
        hidden_states = self.layers[self.adapter_layer_index](hidden_states, attention_mask=extended_attention_mask)[0]
        
        if hasattr(self.igbert, 'pooler') and self.igbert.pooler is not None:
            pass
        
        return hidden_states
        
class DATBlock(nn.Module):
    def __init__(self, d_model, nhead=8):
        super().__init__()
        
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        
        self.adapter = SPURSAdapterWithFeatures(d_model)
        
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(4*d_model, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, h_ab, h_ag, ag_mask, h_ep=None, cdr_mask=None):
        attn_out, _ = self.self_attn(h_ab, h_ab, h_ab)
        h_ab = self.norm1(h_ab + attn_out)
        
        h_ab = self.adapter(h_ab, h_ag, ag_mask, h_ep)
        
        ff_out = self.ff(h_ab)
        h_ab = self.norm2(h_ab + ff_out)
        
        return h_ab


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin1 = nn.Linear(dim, dim)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, t):
        half = self.lin1.in_features // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        emb = self.lin2(F.silu(self.lin1(emb)))
        return emb


class DiffusionDenoiser(nn.Module):
    def __init__(self, d_model, n_layers=3, num_classes=20):
        super().__init__()

        self.time_emb = TimeEmbedding(d_model)

        self.dat_layers = nn.ModuleList([
            DATBlock(d_model) for _ in range(n_layers)
        ])

        self.out = nn.Linear(d_model, num_classes)

    def forward(self, h_ab, h_ag, ag_mask, h_ep, t, cdr_mask=None):
        t_emb = self.time_emb(t).unsqueeze(1)
        h_ab = h_ab + t_emb

        for layer in self.dat_layers:
            h_ab = layer(h_ab, h_ag, ag_mask, h_ep, cdr_mask)

        logits = self.out(h_ab)

        return logits, h_ab, h_ag

def cosine_beta_schedule(T, s=0.008, max_beta=0.4):
    steps = torch.arange(T + 1, dtype=torch.float32)
    alphas_cumprod = torch.cos(
        ((steps / T) + s) / (1 + s) * math.pi / 2
    ) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = betas.clamp(1e-5, max_beta)
    return betas


def decode_heavy_only(tokenizer, ids):
    seq = tokenizer.decode(ids, skip_special_tokens=False)
    seq = seq.replace(" ", "")
    seq = seq.replace("[CLS]", "")
    seq = seq.split("[SEP]")[0]
    return seq

def decode_with_X(tokenizer, ids, mask):
    seq = tokenizer.decode(ids, skip_special_tokens=False)
    seq = seq.replace(" ", "")

    seq = seq.split("[SEP]")[0]
    seq = seq.replace("[CLS]", "")
    seq = seq.replace("[MASK]", "")
    
    mask_aligned = mask[1:-1]
    
    out = []
    j = 0
    for m in mask_aligned:
        if m:
            out.append("X")
        else:
            if j < len(seq):
                out.append(seq[j])
                j += 1
    return "".join(out)
    
class Singleton(type):
    _instances = {}
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]

class ESM2Scorer(metaclass=Singleton):
    def __init__(self, esm_model_name="facebook/esm2_t12_35M_UR50D"):
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForMaskedLM.from_pretrained(esm_model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(esm_model_name)
        self.model.eval()

    def compute_pseudo_perplexity(self, input_ids, infill_mask, original_tokenizer):
        device = next(self.model.parameters()).device
        total_loss = 0
        total_sequences = 0

        for seq_ids, mask in zip(input_ids, infill_mask):
            seq_text = original_tokenizer.decode(seq_ids, skip_special_tokens=True)
            seq_text = ''.join(seq_text.split())

            if len(seq_text) == 0:
                continue

            inputs = self.tokenizer(seq_text, return_tensors='pt', add_special_tokens=True).to(device)

            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss.item()

            total_loss += loss
            total_sequences += 1

        if total_sequences == 0:
            return float('inf')

        avg_loss = total_loss / total_sequences
        return np.exp(avg_loss)


# =========================================================
# AbPilot V24 - Main Model
# =========================================================
class AbPilot(pl.LightningModule):
    def __init__(self, antibody_model_name, antigen_model_name, cache, lr, num_samples, T=40):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.T = T
        self.num_samples = num_samples
        self.temperature = 1.1

        self.lambda_contrastive = 0.3
        self.lambda_calibration = 0.1
        self.epitope_loss_weight = 0.3

        self.betas = cosine_beta_schedule(T)

        self.tokenizer = BertTokenizer.from_pretrained(
            antibody_model_name,
            do_lower_case=False,
            cache_dir=cache
        )

        self.ab_encoder = BertModel.from_pretrained(
            antibody_model_name,
            add_pooling_layer=False,
            cache_dir=cache
        )

        self.ag_encoder = AutoModel.from_pretrained(
            antigen_model_name,
            cache_dir=cache
        )


        self.ag_tokenizer = AutoTokenizer.from_pretrained(
            antigen_model_name, cache_dir=cache
        )

        d_model = self.ab_encoder.config.hidden_size
        
        for p in self.ab_encoder.parameters():
            p.requires_grad = False
        
        for p in self.ag_encoder.parameters():
            p.requires_grad = False

        self.ag_proj = nn.Linear(
            self.ag_encoder.config.hidden_size,
            d_model
        )

        self.ab_encoder_with_adapter = IgBERTWithAdapter(
            self.ab_encoder, d_model
        )

        self.epitope_head = nn.Linear(d_model, 1)
        self.bce = nn.BCEWithLogitsLoss()

        self.antigen_feature_extractor = AntigenSequenceFeatureExtractor(d_model)

        self.diffusion = DiffusionDenoiser(
            d_model=d_model,
            num_classes=self.tokenizer.vocab_size
        )

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=self.tokenizer.pad_token_id
        )

        self.allowed_token_ids = self._get_allowed_token_ids()
        self.test_outputs = []

    def _get_allowed_token_ids(self):
        allowed_aa = ['A','R','N','D','C', 'Q','E','G','H','I', 
                      'L','K','M','F','P', 'S','T','W','Y','V']
        allowed_ids = []
        for aa in allowed_aa:
            tid = self.tokenizer.convert_tokens_to_ids(aa)
            if tid != self.tokenizer.unk_token_id:
                allowed_ids.append(tid)
        return torch.LongTensor(allowed_ids)

    def _predict_epitope_mask(self, h_ag, ag_mask = None):
        epitope_logits = self.epitope_head(h_ag).squeeze(-1)    # [B, L]
        epitope_probs = torch.sigmoid(epitope_logits)           # [B, L]
        epitope_mask_pred = (epitope_probs > 0.5).float()

        if ag_mask is not None:
            L_valid = ag_mask.sum(dim=1)  # [B]
            top_k_per_sample = torch.clamp((L_valid * 0.1).long(), min=1)
        else:
            top_k_per_sample = torch.full((h_ag.size(0),), max(1, int(h_ag.size(1) * 0.1)), device=h_ag.device)

        bad_rows = epitope_mask_pred.sum(dim=1) == 0
        if bad_rows.any():
            bad_idx = bad_rows.nonzero(as_tuple=True)[0]
            for i in bad_idx:
                k = int(top_k_per_sample[i].item())
                topk_idx = torch.topk(epitope_probs[i], k=k, dim=0).indices
                epitope_mask_pred[i, topk_idx] = 1.0

        return epitope_mask_pred, epitope_logits
    
    def q_sample(self, x0, t, mask):
        B, L = x0.shape
        x_t = x0.clone()

        beta_t = self.betas.to(x0.device)[t].view(B, 1)
        rand = torch.rand(B, L, device=x0.device)

        corrupt = ((rand < beta_t) & mask)

        allowed = self.allowed_token_ids.to(x0.device)
        rand_idx = torch.randint(0, len(allowed), (B, L), device=x0.device)
        noise = allowed[rand_idx]

        special_tokens = set(self.tokenizer.all_special_ids)

        for tok in special_tokens:
            corrupt &= (x0 != tok)

        x_t[corrupt] = noise[corrupt]

        return x_t

    def mask_invalid_tokens(self, logits):
        device = logits.device
        allowed = self.allowed_token_ids.to(device)

        valid_mask = torch.zeros(
            logits.size(-1),
            device=device,
            dtype=torch.bool
        )

        valid_mask[allowed] = True
        logits[..., ~valid_mask] = -1e9

        return logits

    def training_step(self, batch, batch_idx):
        tgt_ids = batch["tgt_ids"]
        infill_mask = batch["infill_mask"]
        antigen_ids = batch["antigen_ids"]
        antigen_mask = batch["antigen_mask"]
        epitope_mask_real = batch["epitope_mask"]        
        B, L_ag = antigen_ids.shape
   
        h_ag_esm = self.ag_encoder(antigen_ids, attention_mask=antigen_mask).last_hidden_state
        h_ag_esm = self.ag_proj(h_ag_esm)  # [B, L_ag, d_model]
        
        features_list = []
        for i in range(B):
            seq = self.ag_tokenizer.decode(antigen_ids[i], skip_special_tokens=True).replace(" ", "")
            feats = self.antigen_feature_extractor.extract_features(seq, target_length=L_ag)
            features_list.append(feats)
        features = torch.stack(features_list, dim=0)  # [B, L_ag, d_model]
        
        h_ag_final = h_ag_esm + features  # [B, L_ag, d_model]
    
        epitope_mask_pred, epitope_logits_pred = self._predict_epitope_mask(h_ag_final, antigen_mask)
            
        use_predicted = (torch.rand(B, device=self.device) < 0.5)  # [B] bool
        epitope_mask_used = torch.where(
            use_predicted.unsqueeze(-1),
            epitope_mask_pred,
            epitope_mask_real.float(),
        )

        h_ep = h_ag_final * epitope_mask_used.unsqueeze(-1).float()

        t = torch.randint(0, self.T, (B,), device=self.device)
        x_t = self.q_sample(tgt_ids, t, infill_mask)
        attention_mask = (x_t != self.tokenizer.pad_token_id)
        
        h_ab_adapted = self.ab_encoder_with_adapter(
            input_ids=x_t,
            attention_mask=attention_mask,
            h_ag=h_ag_final,
            ag_mask=antigen_mask,
            h_ep=h_ep
        )
        
        logits, h_ab_out, h_ag_out = self.diffusion(
            h_ab=h_ab_adapted,
            h_ag=h_ag_final,
            ag_mask=antigen_mask,
            h_ep=h_ep,
            t=t,
            cdr_mask=infill_mask,
        )

        loss_diff = self.criterion(logits[infill_mask], tgt_ids[infill_mask])


        epitope_logits = torch.clamp(epitope_logits_pred, -20, 20)
        epitope_targets = epitope_mask_real.float()
        loss_epi = self.bce(epitope_logits, epitope_targets)
        
        
        epi_weight = self.epitope_loss_weight * min(1.0, max(0.05, self.current_epoch / 20))

        loss = (
            loss_diff 
            + epi_weight * loss_epi
        )

        self.log_dict({
            "train_loss": loss,
            "loss_diff": loss_diff,
            "loss_epi": loss_epi,
        }, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        tgt_ids = batch["tgt_ids"]
        infill_mask = batch["infill_mask"]
        antigen_ids = batch["antigen_ids"]
        antigen_mask = batch["antigen_mask"]
        epitope_mask_real = batch["epitope_mask"]
        
        B, L_ag = antigen_ids.shape
        t = torch.full((B,), self.T - 1, device=self.device)
        x_t = self.q_sample(tgt_ids, t, infill_mask)

        h_ag_esm = self.ag_encoder(antigen_ids, attention_mask=antigen_mask).last_hidden_state
        h_ag_esm = self.ag_proj(h_ag_esm)

        features_list = []
        for i in range(B):
            seq = self.ag_tokenizer.decode(antigen_ids[i], skip_special_tokens=True).replace(" ", "")
            feats = self.antigen_feature_extractor.extract_features(seq, target_length=L_ag)
            features_list.append(feats)
        features = torch.stack(features_list, dim=0)
        
        h_ag_final = h_ag_esm + features
        epitope_mask_pred, _ = self._predict_epitope_mask(h_ag_final, antigen_mask)
        h_ep = h_ag_final * epitope_mask_pred.unsqueeze(-1).float()
        
        
        attention_mask = (x_t != self.tokenizer.pad_token_id)
        h_ab_adapted = self.ab_encoder_with_adapter(
            input_ids=x_t,
            attention_mask=attention_mask,
            h_ag=h_ag_final,
            ag_mask=antigen_mask,
            h_ep=h_ep
        )

        logits, _, _ = self.diffusion(
            h_ab=h_ab_adapted,
            h_ag=h_ag_final,
            ag_mask=antigen_mask,
            h_ep=h_ep,
            t=t,
            cdr_mask=infill_mask
        )

        preds = logits.argmax(-1)

        correct = ((preds == tgt_ids) & infill_mask).sum()
        total = infill_mask.sum().clamp(min=1)
        aar = (correct.float() / total.float())

        self.log("valid_AAR_epoch", aar, prog_bar=True, on_epoch=True)

        ep_pred_binary = (epitope_mask_pred > 0.5).float()
        ep_real_binary = epitope_mask_real.float()
        ep_correct = (ep_pred_binary == ep_real_binary).sum().float()
        ep_total = ep_real_binary.numel()
        self.log("valid_epitopَ", ep_correct / ep_total, prog_bar=True, on_epoch=True)
        
    @torch.no_grad()
    def sample(self, batch, n_samples, temperature):
        src_ids = batch["src_ids"]
        infill_mask = batch["infill_mask"].bool()
        antigen_ids = batch["antigen_ids"]
        antigen_mask = batch["antigen_mask"]
        B, L = src_ids.shape
        
        h_ag_esm = self.ag_encoder(antigen_ids, attention_mask=antigen_mask).last_hidden_state
        h_ag_esm = self.ag_proj(h_ag_esm)

        L_ag = antigen_ids.size(1)
        features_list = []
        for i in range(B):
            seq = self.ag_tokenizer.decode(antigen_ids[i], skip_special_tokens=True).replace(" ", "")
            feats = self.antigen_feature_extractor.extract_features(seq, target_length=L_ag)
            features_list.append(feats)
        features = torch.stack(features_list, dim=0)

        h_ag_final = h_ag_esm + features
        epitope_mask_pred, _ = self._predict_epitope_mask(h_ag_final, antigen_mask)
        h_ep = h_ag_final * epitope_mask_pred.unsqueeze(-1).float()
        
        x_greedy = src_ids.clone()
        for t in reversed(range(self.T)):
            attention_mask = (x_greedy != self.tokenizer.pad_token_id)
            h_ab_adapted = self.ab_encoder_with_adapter(
                input_ids=x_greedy,
                attention_mask=attention_mask,
                h_ag=h_ag_final,
                ag_mask=antigen_mask,
                h_ep=h_ep,
            )
            logits, _, _ = self.diffusion(
                h_ab=h_ab_adapted,
                h_ag=h_ag_final,
                ag_mask=antigen_mask,
                h_ep=h_ep,
                t=torch.full((B,), t, device=self.device),
                cdr_mask=infill_mask,
            )
            logits = self.mask_invalid_tokens(logits)
            preds = logits.argmax(-1)
            x_greedy[infill_mask] = preds[infill_mask]

        print("go to Stochastic samples")
        samples = []
        for k in range(n_samples):
            print(f"create sample_{k+1}")
            x = src_ids.clone()
            for t in reversed(range(self.T)):
                attention_mask = (x != self.tokenizer.pad_token_id)
                h_ab_adapted = self.ab_encoder_with_adapter(
                    input_ids=x,
                    attention_mask=attention_mask,
                    h_ag=h_ag_final,
                    ag_mask=antigen_mask,
                    h_ep=h_ep,
                )
                logits, _, _ = self.diffusion(
                    h_ab=h_ab_adapted,
                    h_ag=h_ag_final,
                    ag_mask=antigen_mask,
                    h_ep=h_ep,
                    t=torch.full((B,), t, device=self.device),
                    cdr_mask=infill_mask,
                )
                logits = self.mask_invalid_tokens(logits)
                probs = F.softmax(logits / temperature, dim=-1)
                sampled = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(B, L)
                x[infill_mask] = sampled[infill_mask]
            samples.append(x.detach())

        return x_greedy.detach(), samples
        
    def test_step(self, batch, batch_idx):
        print(f"[test_step] batch {batch_idx} start")
        greedy, samples = self.sample(
            batch,
            n_samples=self.num_samples,
            temperature=self.temperature
        )

        self.test_outputs.append({
            "pdbs": batch["key"],
            "src_ids": batch["src_ids"],
            "tgt_ids": batch["tgt_ids"],
            "infill_mask": batch["infill_mask"],
            "samples": samples,
            "greedy": greedy
        })

    def on_test_epoch_end(self):
        succ_mean, tot_mean = 0, 0
        pdbs_all, src_all, tgt_all, best_all, greedy_all, div_all, all_samples = [], [], [], [], [], [], []

        esm = ESM2Scorer()
        ppl_sum, ppl_cnt = 0.0, 0

        for out in self.test_outputs:
            src_ids = out["src_ids"]
            tgt_ids = out["tgt_ids"]
            infill_mask = out["infill_mask"]
            samples = out["samples"]
            greedy = out["greedy"]
            pdbs = out["pdbs"]

            B = src_ids.size(0)
            K = len(samples)

            for i in range(B):
                smpls_i = torch.stack([samples[k][i] for k in range(K)], 0)
                mask = infill_mask[i]

                eq = smpls_i.unsqueeze(0) == smpls_i.unsqueeze(1)
                m = mask.view(1, 1, -1)
                sim = (eq * m).sum(dim=-1) / m.sum()
                div = 1.0 - sim.mean()
                div_all.append(div.item())

                ppl_scores = []
                infill_mask_i = mask.unsqueeze(0).repeat(K, 1).to(self.device)

                for j, s in enumerate(smpls_i):
                    #print(f"{i} ppl_{j+1}")
                    if (j + 1) % 10 == 0:
                        print(f"{i} ppl_{j+1}")
                    ppl = esm.compute_pseudo_perplexity(s.unsqueeze(0), infill_mask_i[j:j+1], self.tokenizer)
                    ppl_scores.append(ppl)

                    succ_mean += (s[mask] == tgt_ids[i][mask]).sum().item()
                    tot_mean += mask.sum().item()

                best_idx = int(np.argmin(ppl_scores))
                best = smpls_i[best_idx]
                greedy_i = greedy[i]

                ppl_sum += ppl_scores[best_idx]
                ppl_cnt += 1

                best_full = tgt_ids[i].clone()
                best_full[mask] = best[mask]

                pred_full = tgt_ids[i].clone()
                pred_full[mask] = greedy_i[mask]

                pdbs_all.append(pdbs[i])
                src_all.append(decode_with_X(self.tokenizer, src_ids[i], mask))
                tgt_all.append(decode_heavy_only(self.tokenizer, tgt_ids[i]))
                best_all.append(decode_heavy_only(self.tokenizer, best_full))
                greedy_all.append(decode_heavy_only(self.tokenizer, pred_full))

                decoded_samples = []
                for s in smpls_i:
                    decoded_samples.append(decode_heavy_only(self.tokenizer, s))
                all_samples.append(decoded_samples)

        aar = 100 * succ_mean / tot_mean
        div = 100 - 100 * np.mean(div_all)
        ppl = np.exp(ppl_sum / ppl_cnt)

        root = self.trainer.default_root_dir

        def write_fasta(path, keys, seqs):
            with open(path, "w") as f:
                for k, s in zip(keys, seqs):
                    f.write(f">{k}\n{''.join(s.split())}\n")

        write_fasta(f"{root}/masked.fasta", pdbs_all, src_all)
        write_fasta(f"{root}/true.fasta", pdbs_all, tgt_all)
        write_fasta(f"{root}/pred_bstsmpl.fasta", pdbs_all, best_all)
        write_fasta(f"{root}/pred.fasta", pdbs_all, greedy_all)

        with open(f"{root}/pred_smpls.fasta", "w") as f:
            for pdb_id, smpls in zip(pdbs_all, all_samples):
                for j, s in enumerate(smpls, 1):
                    f.write(f">{pdb_id}_{j}\n{''.join(s.split())}\n")

        results = {
            "AAR_test": aar,
            "PPL_test": ppl,
            "DIV_test": div,
            "num_samples": self.num_samples
        }

        print("\n" + "=" * 60)
        print("TEST RESULTS")
        print("=" * 60)
        print(f"AAR          {aar:.2f}")
        print(f"PPL          {ppl:.2f}")
        print(f"DIV          {div:.2f}")
        print("=" * 60 + "\n")

        with open(f"{root}/results.json", "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"AAR={aar:.2f}, PPL={ppl:.2f}, DIV={div:.2f}")
        self.test_outputs.clear()

    def configure_optimizers(self):
        adapter_params = []
        adapter_params.extend(list(self.ab_encoder_with_adapter.adapter.parameters()))
        for layer in self.diffusion.dat_layers:
            adapter_params.extend(list(layer.adapter.parameters()))
        
        adapter_ids = set(id(p) for p in adapter_params)
        diffusion_params = []
        for p in self.diffusion.parameters():
            if id(p) not in adapter_ids:
                diffusion_params.append(p)
        
        optimizer = torch.optim.AdamW([
            {"params": adapter_params,                       "lr": self.lr * 2.0, "weight_decay": 1e-3},
            {"params": diffusion_params,                     "lr": self.lr,       "weight_decay": 1e-2},
            {"params": self.ag_proj.parameters(),            "lr": self.lr,       "weight_decay": 1e-2},
            {"params": self.epitope_head.parameters(),       "lr": self.lr,       "weight_decay": 1e-2},
            {"params": self.antigen_feature_extractor.parameters(), "lr": self.lr, "weight_decay": 1e-2},
        ])
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs,
            eta_min=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
        

    def prepare_single_input(self, heavy_seq, light_seq, antigen_seq):
        device = self.device
        tokens, infill_mask_list = [], []
        for aa in heavy_seq:
            if aa == "*":
                tokens.append(self.tokenizer.mask_token)
                infill_mask_list.append(True)
            else:
                tokens.append(aa)
                infill_mask_list.append(False)

        paired_seq = f"{' '.join(tokens)} [SEP] {' '.join(light_seq)}"
        ab_enc = self.tokenizer(
            paired_seq,
            return_tensors="pt",
            add_special_tokens=True,
            padding=False,
            truncation=True,
            max_length=512,
        )
        src_ids = ab_enc["input_ids"].to(device)

        L = src_ids.size(1)
        infill_mask = torch.zeros(1, L, dtype=torch.bool, device=device)
        n_heavy_in_tokens = min(len(infill_mask_list), L - 1)  # -1 for [CLS]
        for i in range(n_heavy_in_tokens):
            infill_mask[0, i + 1] = infill_mask_list[i]
            

        ag_seq_spaced = " ".join(list(antigen_seq))
        ag_enc = self.ag_tokenizer(
            ag_seq_spaced,
            return_tensors="pt",
            add_special_tokens=True,
            padding=False,
            truncation=True,
            max_length=512
        )
        antigen_ids = ag_enc["input_ids"].to(device)
        antigen_mask = ag_enc["attention_mask"].to(device)

        return {
            "src_ids": src_ids,
            "infill_mask": infill_mask,
            "antigen_ids": antigen_ids,
            "antigen_mask": antigen_mask,
            "heavy_seq": heavy_seq,
            "light_seq": light_seq,
            "antigen_seq": antigen_seq,
        }
        
    @torch.no_grad()
    def generate(self, heavy_seq, light_seq, antigen_seq, num_samples, temperature):
        self.eval()
        device = self.device
        batch = self.prepare_single_input(heavy_seq, light_seq, antigen_seq)

        src_ids = batch["src_ids"]                  # [1, L_ab]
        infill_mask = batch["infill_mask"].bool()   # [1, L_ab]
        antigen_ids = batch["antigen_ids"]          # [1, L_ag]
        antigen_mask = batch["antigen_mask"]        # [1, L_ag]

        B, L = src_ids.shape
        L_ag = antigen_ids.size(1)

        h_ag_esm = self.ag_encoder(antigen_ids, attention_mask=antigen_mask).last_hidden_state
        h_ag_esm = self.ag_proj(h_ag_esm)

        features_list = []
        for i in range(B):
            seq = self.ag_tokenizer.decode(antigen_ids[i], skip_special_tokens=True).replace(" ", "")
            feats = self.antigen_feature_extractor.extract_features(seq, target_length=L_ag)
            features_list.append(feats)
        features = torch.stack(features_list, dim=0)

        h_ag_final = h_ag_esm + features
        epitope_mask_pred, _ = self._predict_epitope_mask(h_ag_final, antigen_mask)
        h_ep = h_ag_final * epitope_mask_pred.unsqueeze(-1).float()

        logger.info(f"Predicted epitope positions: {epitope_mask_pred.sum().item()} / {antigen_mask.sum().item()}")

        samples = []
        for k in range(num_samples):
            if (k + 1) % 10 == 0:
                print(f"Generating sample {k+1}/{num_samples}")
            x = src_ids.clone()
            for t in reversed(range(self.T)):
                attention_mask = (x != self.tokenizer.pad_token_id)
                h_ab_adapted = self.ab_encoder_with_adapter(
                    input_ids=x,
                    attention_mask=attention_mask,
                    h_ag=h_ag_final,
                    ag_mask=antigen_mask,
                    h_ep=h_ep,
                )
                logits, _, _ = self.diffusion(
                    h_ab=h_ab_adapted,
                    h_ag=h_ag_final,
                    ag_mask=antigen_mask,
                    h_ep=h_ep,
                    t=torch.full((B,), t, device=device),
                    cdr_mask=infill_mask,
                )
                logits = self.mask_invalid_tokens(logits)
                probs = F.softmax(logits / temperature, dim=-1)
                sampled = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(B, L)
                x[infill_mask] = sampled[infill_mask]
            samples.append(x[0].clone())

        return samples, infill_mask[0]
        
    def generate_fasta(self, heavy_seq, light_seq, antigen_seq, fasta_path, num_samples):
        samples, _ = self.generate(heavy_seq, light_seq, antigen_seq, num_samples=num_samples, temperature = self.temperature)

        with open(fasta_path, "w") as f:
            for i, s in enumerate(samples, 1):
                seq = decode_heavy_only(self.tokenizer, s)
                seq = "".join(seq.split())
                f.write(f">sample_{i}\n{seq}\n")
    