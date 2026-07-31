from __future__ import absolute_import, division, print_function

import json
import os
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .model_utils import *

try:
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer
except Exception:
    create_model_from_pretrained = get_tokenizer = None


class Adapter(nn.Module):
    def __init__(self, c_in, reduction=4):
        super(Adapter, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_in // reduction, c_in, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.fc(x)
        return x
    
def encode_text(self, input_ids: torch.Tensor, normalize: bool = False) -> torch.Tensor:
    '''
    Args:
        input_ids: torch.Tensor, shape (B, L)
    '''
    input_ids = input_ids[:, :-1]  # make space for CLS token
    text_latent, tokens = self.text_encoder(input_ids)
    if normalize:
        text_latent = F.normalize(text_latent, dim=-1)
    return text_latent, tokens

class TextEncoder(nn.Module):
    # Unchanged from the original implementation
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.text_encoder.transformer
        self.positional_embedding = clip_model.text_encoder.positional_embedding
        self.ln_final = clip_model.text_encoder.ln_final
        self.text_projection = clip_model.text_encoder.text_projection

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding[:-1, :]
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        row_indices = torch.arange(x.shape[0], device=x.device)
        eot_indices = tokenized_prompts.argmax(dim=-1).to(x.device)
        x = x[row_indices, eot_indices] @ self.text_projection
        return x


class LearnedPromptLearner(nn.Module):
    # Unchanged from the original implementation
    def __init__(self, slide_classnames, slide_descriptions, entity_names, entity_descriptions, cell_class_names,
                 cell_descriptions, clip_model, n_ctx=16):
        super().__init__()
        device = next(clip_model.parameters()).device
        self.n_ctx = n_ctx
        ctx_dim = clip_model.text_encoder.text_projection.shape[1]

        prompt_prefix = " ".join(["X"] * n_ctx)

        slide_prompts = []
        for name, desc in zip(slide_classnames, slide_descriptions):
            slide_prompts.append(f"{prompt_prefix} {name.replace('_', ' ')} {desc}")
        self.n_slide = len(slide_classnames)

        entity_prompts = []
        if entity_names:
            for name, desc in zip(entity_names, entity_descriptions):
                entity_prompts.append(f"{prompt_prefix} {name.replace('_', ' ')} {desc}")
            self.n_entity = len(entity_names)
        else:
            self.n_entity = 0

        cell_prompts = []
        if cell_class_names:
            for name, desc in zip(cell_class_names, cell_descriptions):
                cell_prompts.append(f"{prompt_prefix} {name.replace('_', ' ')} {desc}")
            self.n_cell_classes = len(cell_class_names)
        else:
            self.n_cell_classes = 0

        # Shared learnable context tokens within each semantic level (paper-consistent).
        self.slide_ctx = nn.Parameter(torch.empty(n_ctx, ctx_dim))
        self.entity_ctx = nn.Parameter(torch.empty(n_ctx, ctx_dim)) if self.n_entity > 0 else None
        self.cell_ctx = nn.Parameter(torch.empty(n_ctx, ctx_dim)) if self.n_cell_classes > 0 else None

        nn.init.normal_(self.slide_ctx, std=0.02)
        if self.entity_ctx is not None:
            nn.init.normal_(self.entity_ctx, std=0.02)
        if self.cell_ctx is not None:
            nn.init.normal_(self.cell_ctx, std=0.02)

        tokenizer = getattr(clip_model.text_encoder, 'tokenizer', None)
        if tokenizer is None and hasattr(clip_model, 'tokenizer'):
            tokenizer = clip_model.tokenizer

        if tokenizer is None:
            raise ValueError("No tokenizer found in CLIP model")

        all_prompts = slide_prompts + entity_prompts + cell_prompts
        tokenized_prompts = tokenizer(all_prompts).to(device)

        with torch.no_grad():
            _, embedding = clip_model.encode_text(tokenized_prompts)

        slide_end = self.n_slide
        entity_end = slide_end + self.n_entity
        cell_end = entity_end + self.n_cell_classes

        self.register_buffer("slide_token_prefix", embedding[:slide_end, :1, :])
        self.register_buffer("slide_token_suffix", embedding[:slide_end, 1 + n_ctx:, :])

        if self.n_entity > 0:
            self.register_buffer("entity_token_prefix", embedding[slide_end:entity_end, :1, :])
            self.register_buffer("entity_token_suffix", embedding[slide_end:entity_end, 1 + n_ctx:, :])

        if self.n_cell_classes > 0:
            self.register_buffer("cell_token_prefix", embedding[entity_end:cell_end, :1, :])
            self.register_buffer("cell_token_suffix", embedding[entity_end:cell_end, 1 + n_ctx:, :])

        self.tokenized_prompts = tokenized_prompts

    def forward(self, text_encoder):
        slide_prefix = self.slide_token_prefix
        slide_suffix = self.slide_token_suffix
        slide_ctx = self.slide_ctx.unsqueeze(0).expand(self.n_slide, -1, -1)
        slide_prompts = torch.cat([slide_prefix, slide_ctx, slide_suffix], dim=1)
        slide_feat = text_encoder(slide_prompts, self.tokenized_prompts[: self.n_slide])
        results = {'slide': slide_feat}

        if self.n_entity > 0:
            entity_prefix = self.entity_token_prefix
            entity_suffix = self.entity_token_suffix
            entity_ctx = self.entity_ctx.unsqueeze(0).expand(self.n_entity, -1, -1)
            entity_prompts = torch.cat([entity_prefix, entity_ctx, entity_suffix], dim=1)
            entity_feat = text_encoder(entity_prompts,
                                       self.tokenized_prompts[self.n_slide: self.n_slide + self.n_entity])
            results['entity'] = entity_feat

        if self.n_cell_classes > 0:
            cell_prefix = self.cell_token_prefix
            cell_suffix = self.cell_token_suffix
            cell_ctx = self.cell_ctx.unsqueeze(0).expand(self.n_cell_classes, -1, -1)
            cell_prompts = torch.cat([cell_prefix, cell_ctx, cell_suffix], dim=1)
            start_idx = self.n_slide + self.n_entity
            cell_feat = text_encoder(cell_prompts, self.tokenized_prompts[start_idx: start_idx + self.n_cell_classes])
            results['cell'] = cell_feat

        return results

    def set_trainable_ctx_only(self):
        for p in self.parameters():
            p.requires_grad = False
        self.slide_ctx.requires_grad_(True)
        if self.entity_ctx is not None:
            self.entity_ctx.requires_grad_(True)
        if self.cell_ctx is not None:
            self.cell_ctx.requires_grad_(True)


def _tokenize_single(tokenizer, text):
    """Tokenize a single string → 1-D LongTensor, handling all tokenizer formats."""
    out = tokenizer(text)
    if isinstance(out, dict) or hasattr(out, 'input_ids'):
        ids = out['input_ids'] if isinstance(out, dict) else out.input_ids
    elif isinstance(out, (list, tuple)):
        ids = out[0] if isinstance(out[0], (list, torch.Tensor)) else out
    else:
        ids = out
    if isinstance(ids, torch.Tensor):
        return ids.view(-1).long()
    if isinstance(ids, (list, tuple)):
        flat = ids[0] if ids and isinstance(ids[0], (list, tuple)) else ids
        return torch.tensor(flat, dtype=torch.long)
    return torch.tensor(ids, dtype=torch.long)


def _pad_or_truncate(ids, max_length):
    """Pad with 0 or truncate a 1-D tensor to exactly max_length."""
    if ids.shape[0] >= max_length:
        return ids[:max_length]
    return torch.cat([ids, torch.zeros(max_length - ids.shape[0], dtype=ids.dtype)])


def _encode_strings_with_clip(clip_model, tokenizer, strings, device, max_length=77):
    if tokenizer is None:
        raise ValueError("tokenizer is None, cannot encode nested descriptions.")

    padded = []
    for s in strings:
        try:
            ids = _tokenize_single(tokenizer, s)
        except Exception:
            ids = torch.zeros(max_length, dtype=torch.long)
        padded.append(_pad_or_truncate(ids, max_length))
    input_ids = torch.stack(padded).to(device)

    with torch.no_grad():
        text_latent, _ = clip_model.encode_text(input_ids)
    return text_latent.float()


class NestedDescriptionEncoder(nn.Module):
    """Encode slide-, entity-, and cell-level nested descriptions."""

    def __init__(self, nested_description_path, clip_model, tokenizer, feature_dim, device,
                 use_learned_prompts=False,
                 learned_prompt_learner=None, slide_class_order=None):
        super().__init__()
        self.use_learned_prompts = use_learned_prompts
        self.feature_dim = feature_dim
        self.clip_model = clip_model
        self.tokenizer = tokenizer
        self.device = device

        if use_learned_prompts:
            if learned_prompt_learner is None:
                raise ValueError("learned_prompt_learner must be provided when use_learned_prompts=True")
            self.learned_prompt_learner = learned_prompt_learner
            self.text_encoder = TextEncoder(clip_model)
            self.slide_class_names, self.entity_names = [], []
            self.cell_class_names, self.cell_anchor_class_names = [], []
            self.cell_focus_order, self.cell_focus_to_slice, self.entity_related_focus = [], {}, []
            self.n_slide, self.n_entity = 0, 0
        else:
            with open(os.path.expanduser(nested_description_path), 'r', encoding='utf-8') as f:
                self.description_data = json.load(f)

            slide = self.description_data.get('slide_level', {})
            entity = self.description_data.get('entity_level', {})
            cell = self.description_data.get('cell_level', {})

            self.slide_class_names = list(slide.keys())
            if slide_class_order is not None:
                self.slide_class_names = list(slide_class_order)
            slide_texts = [slide[name].get('description', '') for name in self.slide_class_names]

            entity_list = entity.get('entities', [])
            entity_texts = [e.get('description', '') for e in entity_list]
            self.entity_names = [e.get('name', '') for e in entity_list]

            cell_focus_order = list(cell.keys())
            if 'description' in cell_focus_order:
                cell_focus_order.remove('description')
            self.cell_focus_order = [k for k in cell_focus_order if isinstance(cell.get(k), dict)]

            cell_texts = []
            self.cell_focus_to_slice = {}
            self.cell_class_names = None
            self.cell_anchor_class_names = []

            for focus in self.cell_focus_order:
                d = cell[focus]
                if isinstance(d, dict):
                    class_names = [k for k in d.keys() if k != 'description']
                    if self.cell_class_names is None:
                        self.cell_class_names = class_names
                    start_idx = len(cell_texts)
                    for class_name in self.cell_class_names:
                        if class_name in d:
                            cell_texts.append(d[class_name])
                            self.cell_anchor_class_names.append(class_name)
                    self.cell_focus_to_slice[focus] = (start_idx, len(cell_texts))

            slide_feat = _encode_strings_with_clip(clip_model, tokenizer, slide_texts, device)
            entity_feat = _encode_strings_with_clip(clip_model, tokenizer, entity_texts,
                                                    device) if entity_texts else torch.zeros(0, feature_dim,
                                                                                             device=device)
            cell_feat = _encode_strings_with_clip(clip_model, tokenizer, cell_texts,
                                                  device) if cell_texts else torch.zeros(0, feature_dim, device=device)

            self.register_buffer('slide_text_feat', slide_feat)
            self.register_buffer('entity_text_feat', entity_feat)
            self.register_buffer('cell_text_feat', cell_feat)
            self.n_slide = slide_feat.shape[0]
            self.n_entity = entity_feat.shape[0]

    def get_description_features(self):
        if self.use_learned_prompts:
            prompts = self.learned_prompt_learner(self.text_encoder)
            return {'slide': prompts['slide'].float(),
                    'entity': prompts.get('entity', torch.zeros(0, self.feature_dim, device=self.device)).float(),
                    'cell': prompts.get('cell', torch.zeros(0, self.feature_dim, device=self.device)).float()}
        return {'slide': self.slide_text_feat, 'entity': self.entity_text_feat, 'cell': self.cell_text_feat}

    def get_cell_class_names(self):
        return getattr(self, 'cell_class_names', []) if self.use_learned_prompts else (self.cell_class_names or [])

    def get_cell_anchor_class_names(self):
        return getattr(self, 'cell_anchor_class_names', [])

    def get_slide_class_names(self):
        return self.slide_class_names


class MIND(nn.Module):
    """
    Implementation follows the MIND paper architecture.
    """

    def __init__(
            self,
            input_size=768,
            nested_description_path='./prompt/camelyon16/camelyon16.json',
            num_heads=8,
            n_classes=None,
            encoder_model='TITAN',
            entity_topk=3,
            use_learned_prompts=False,
            prompt_n_ctx=16,
            slide_class_order=None,
            # MIND-specific hyperparameters
            tau_s=0.07,
            tau_c=0.07,
            beta=1.0,
            lambda_s=0.5,
            lambda_c=0.5,
            eta=1.0,
            lambda_e=1.0,
    ):
        super().__init__()
        self.entity_topk = entity_topk
        self.use_learned_prompts = use_learned_prompts

        # Paper hyperparameters
        self.tau_s = nn.Parameter(torch.tensor(tau_s))
        self.tau_c = nn.Parameter(torch.tensor(tau_c))
        self.beta = nn.Parameter(torch.tensor(beta))
        self.lambda_s = lambda_s
        self.lambda_c = lambda_c
        self.eta = eta
        self.lambda_e = lambda_e

        if encoder_model == 'TITAN':
            clip_model = AutoModel.from_pretrained('MahmoodLab/TITAN', trust_remote_code=True)
            clip_model.encode_text = types.MethodType(encode_text, clip_model)
        elif encoder_model == 'CONCH' and create_model_from_pretrained is not None and get_tokenizer is not None:
            conch_ckpt_path = os.environ.get("CONCH_CKPT_PATH")
            if not conch_ckpt_path:
                raise ValueError(
                    "CONCH encoder requires checkpoint path. Please set env CONCH_CKPT_PATH to your conch "
                    "pytorch_model.bin location."
                )
            clip_model, _ = create_model_from_pretrained("conch_ViT-B-16", conch_ckpt_path)
            clip_model.text_encoder = clip_model.text
            clip_model.text_encoder.tokenizer = get_tokenizer()
        else:
            raise ValueError("Only supports 'TITAN' or 'CONCH'.")

        _ = clip_model.eval()
        self.device = next(clip_model.parameters()).device
        clip_model = clip_model.to(self.device)
        self.feature_dim = clip_model.text_encoder.text_projection.shape[1]

        tokenizer = getattr(clip_model.text_encoder, 'tokenizer', None) or getattr(clip_model, 'tokenizer', None)

        if self.use_learned_prompts:
            with open(os.path.expanduser(nested_description_path), 'r', encoding='utf-8') as f:
                description_data = json.load(f)

            slide_class_names = list(description_data.get('slide_level', {}).keys())
            slide_descriptions = [description_data['slide_level'][name].get('description', '') for name in
                                  slide_class_names]

            entity_list = description_data.get('entity_level', {}).get('entities', [])
            entity_names = [e.get('name', '') for e in entity_list]
            entity_descriptions = [e.get('description', '') for e in entity_list]

            cell_data = description_data.get('cell_level', {})
            cell_class_names = None
            cell_anchor_class_names, cell_descriptions = [], []
            cell_focus_order = list(cell_data.keys())
            if 'description' in cell_focus_order:
                cell_focus_order.remove('description')
            for focus in cell_focus_order:
                d = cell_data.get(focus)
                if isinstance(d, dict):
                    class_names = [k for k in d.keys() if k != 'description']
                    if cell_class_names is None:
                        cell_class_names = class_names
                    for class_name in cell_class_names:
                        if class_name in d:
                            cell_anchor_class_names.append(class_name)
                            cell_descriptions.append(d[class_name])

            self.learned_prompt_learner = LearnedPromptLearner(
                slide_class_names, slide_descriptions, entity_names, entity_descriptions,
                cell_class_names or [], cell_descriptions or [], clip_model.float(), n_ctx=prompt_n_ctx
            )
            for p in clip_model.parameters():
                p.requires_grad = False
            self.learned_prompt_learner.set_trainable_ctx_only()

            self.nested_descriptions = NestedDescriptionEncoder(
                nested_description_path, clip_model.float(), tokenizer, self.feature_dim, self.device,
                use_learned_prompts=True, learned_prompt_learner=self.learned_prompt_learner,
                slide_class_order=slide_class_order,
            )
            self.nested_descriptions.slide_class_names = slide_class_names
            self.nested_descriptions.entity_names = entity_names
            self.nested_descriptions.cell_class_names = cell_class_names or []
            self.nested_descriptions.cell_anchor_class_names = cell_anchor_class_names
            self.nested_descriptions.n_slide = len(slide_class_names)
            self.nested_descriptions.n_entity = len(entity_names)
        else:
            for p in clip_model.parameters():
                p.requires_grad = False
            self.nested_descriptions = NestedDescriptionEncoder(
                nested_description_path, clip_model.float(), tokenizer, self.feature_dim, self.device,
                slide_class_order=slide_class_order,
            )
        self.n_entity = self.nested_descriptions.n_entity
        self.n_classes = n_classes if n_classes is not None else len(self.nested_descriptions.slide_class_names)

        # Map cell logits to slide classes
        self.slide_class_names = self.nested_descriptions.get_slide_class_names()
        if self.use_learned_prompts:
            cell_class_names_for_mapping = self.nested_descriptions.get_cell_class_names()
        else:
            cell_class_names_for_mapping = self.nested_descriptions.get_cell_anchor_class_names()
            if not cell_class_names_for_mapping:
                cell_class_names_for_mapping = self.nested_descriptions.get_cell_class_names()
        mapping_tensor = None
        if self.slide_class_names and cell_class_names_for_mapping:
            name_to_idx = {name: i for i, name in enumerate(self.slide_class_names)}
            lower_name_to_idx = {name.lower(): i for i, name in enumerate(self.slide_class_names)}
            mapping = []
            for cname in cell_class_names_for_mapping:
                idx = name_to_idx.get(cname, None)
                if idx is None:
                    idx = lower_name_to_idx.get(cname.lower(), -1)
                mapping.append(idx if idx is not None else -1)
            if any(i >= 0 for i in mapping):
                mapping_tensor = torch.tensor(mapping, dtype=torch.long)
        if mapping_tensor is None:
            mapping_tensor = torch.empty(0, dtype=torch.long)
        self.register_buffer("cell_to_slide_index", mapping_tensor)

        # Visual Embedders
        self.Path_Adapter = Adapter(c_in=input_size, reduction=4)
        self.entity_patch_proj_low = nn.Linear(input_size,
                                               self.feature_dim) if input_size != self.feature_dim else nn.Identity()
        self.entity_patch_proj_high = nn.Linear(input_size,
                                                self.feature_dim) if input_size != self.feature_dim else nn.Identity()

        # Entity Grounding Cross Attention
        self.cross_attention_entity = nn.MultiheadAttention(embed_dim=self.feature_dim, num_heads=num_heads,
                                                            batch_first=True)
        self.entity_norm = nn.LayerNorm(self.feature_dim)

    def forward(self, **kwargs):
        data = kwargs['data']
        if len(data) < 2:
            raise ValueError("MIND requires both low- and high-magnification feature bags.")
        h_low = data[0]
        h_high = data[1]

        device = h_low.device

        # --- 0. Multi-Scale Bag Construction ---
        X_l = self.Path_Adapter(h_low.clone().float().squeeze(0))
        X_l = self.entity_patch_proj_low(X_l)  # [N_l, d]

        X_h = self.Path_Adapter(h_high.clone().float().squeeze(0))
        X_h = self.entity_patch_proj_high(X_h)  # [N_h, d]

        description_features = self.nested_descriptions.get_description_features()
        Z_s = description_features['slide']  # [C, d]
        Z_e = description_features['entity']  # [K_e, d]
        Z_c = description_features['cell']  # [K_c, d]

        K_e = Z_e.shape[0]
        if K_e == 0:
            raise ValueError("MIND requires at least one entity-level semantic anchor.")
        if Z_c.shape[0] == 0:
            raise ValueError("MIND requires at least one cell-level semantic anchor.")

        # --- 1. Slide-level: Coarse-to-fine aggregation process ---
        # Coarse global descriptor
        v_s_coarse = X_l.mean(dim=0, keepdim=True)  # [1, d]

        # Entity filtering
        sim_e_s = F.cosine_similarity(Z_e, v_s_coarse, dim=-1)  # [K_e]
        top_Re = min(self.entity_topk, K_e)
        _, top_e_idx = torch.topk(sim_e_s, k=top_Re)
        Z_e_tilde = Z_e[top_e_idx]  # [R_e, d]

        # --- 2. Entity-level: Grounding via Cross-Attention ---
        Q = Z_e_tilde.unsqueeze(0)  # [1, R_e, d]
        KV = X_l.unsqueeze(0)  # [1, N_l, d]
        V_e_tilde, _ = self.cross_attention_entity(Q, KV, KV)
        V_e_tilde = self.entity_norm(V_e_tilde + Q).squeeze(0)  # [R_e, d]

        # \tilde{v}^{s} = MeanPool(\widetilde{V}^{e})
        v_s_tilde = V_e_tilde.mean(dim=0, keepdim=True)  # [1, d]

        # --- 3. Cell-level: Gated Aggregation ---
        sim_h_c = F.normalize(X_h, dim=-1) @ F.normalize(Z_c, dim=-1).T  # [N_h, K_c]

        sim_h_e = F.normalize(X_h, dim=-1) @ F.normalize(V_e_tilde, dim=-1).T  # [N_h, R_e]
        g_m, _ = sim_h_e.max(dim=-1, keepdim=True)  # [N_h, 1]
        s_jm = sim_h_c / self.tau_c + self.beta * g_m  # [N_h, K_c]

        # Aggregation weights & Aggregated Cell Features
        alpha_jm = F.softmax(s_jm, dim=0)  # [N_h, K_c]
        V_c = alpha_jm.T @ X_h  # \sum \alpha_{j,m} x_m^h  => [K_c, d]

        # --- 4. Joint Prediction ---
        # 4.1 Slide branch logits
        l_s = (F.normalize(v_s_tilde, dim=-1) @ F.normalize(Z_s, dim=-1).T) / self.tau_s  # [1, C]

        # 4.2 Cell branch logits
        # \ell_c^{\mathrm{cell}} = 1/|\mathcal I(c)| \sum \mathrm{sim}(v_j^c, z_j^c)/\tau_c
        sim_c_c = F.cosine_similarity(V_c, Z_c, dim=-1) / self.tau_c  # [K_c]
        l_cell = torch.zeros(1, self.n_classes, device=device)
        class_counts = torch.zeros(1, self.n_classes, device=device)

        mapping = self.cell_to_slide_index.to(device)
        valid = (mapping >= 0) & (mapping < self.n_classes)
        if valid.any():
            l_cell.index_add_(1, mapping[valid], sim_c_c[valid].unsqueeze(0))
            class_counts.index_add_(1, mapping[valid], torch.ones_like(sim_c_c[valid]).unsqueeze(0))

        # Average per class
        l_cell = l_cell / class_counts.clamp(min=1e-5)

        # 4.3 Final fused logits
        logits = self.lambda_s * l_s + self.lambda_c * l_cell

        # Predictions
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.topk(Y_prob, 1, dim=1)[1]

        # Entity grounding regularizer L_{ent}
        # \mathcal L_{ent} = \frac{1}{R_e}\sum (1-\mathrm{sim}(\tilde v_r^e,\tilde z_r^e))
        L_ent = 1.0 - F.cosine_similarity(V_e_tilde, Z_e_tilde, dim=-1).mean()

        results = {
            'logits': logits,
            'logits_slide': l_s,  # for auxiliary supervision (L_aux)
            'logits_cell': l_cell,  # for auxiliary supervision (L_aux)
            'loss_ent': L_ent,  # entity alignment regularizer (L_ent)
            'Y_prob': Y_prob,
            'Y_hat': Y_hat
        }

        return results
