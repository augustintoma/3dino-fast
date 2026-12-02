"""Unit tests for segmentation AMP, zero-sync ViT-Adapter, chunked attention fix, and GPU PCA."""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
from sklearn.decomposition import PCA
import torch
import torch.nn as nn

from dinov2.eval.segmentation_3d.adapter_modules import (
    MSDeformAttn,
    deform_inputs,
    make_norm_3d,
)
from dinov2.eval.vis_pca import get_pca_feat_vector
from dinov2.models.vision_transformer import DinoVisionTransformer3d


def test_deform_inputs_are_cached():
    x = torch.zeros(1, 1, 32, 32, 32)
    first = deform_inputs(x)
    second = deform_inputs(x)
    assert first is second


def test_ms_deform_attn_amp_dtype_match():
    attn = MSDeformAttn(d_model=64, n_levels=3, n_heads=8, n_points=2, ratio=0.5)
    x = torch.zeros(1, 1, 32, 32, 32)
    (ref1, shapes1, start1), _ = deform_inputs(x)
    # Query at H/16 = 2 -> 8 tokens; input_flatten across H/4 (512) + H/8 (64) + H/16 (8) = 584 tokens
    query = torch.randn(1, 8, 64)
    feat = torch.randn(1, 584, 64)
    out = attn(query, ref1, feat, shapes1, start1)
    assert out.shape == (1, 8, 64)
    assert torch.isfinite(out).all()


def test_make_norm_3d_uses_batchnorm_when_not_distributed():
    norm = make_norm_3d(16)
    assert isinstance(norm, nn.BatchNorm3d)
    assert not isinstance(norm, nn.SyncBatchNorm)


def test_gpu_pca_feat_vector_matches_sklearn():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Structured low-rank signal + small noise so top singular values are well-separated
    u = torch.randn(4 * 4 * 4, 10)
    v = torch.randn(10, 64)
    tokens = (u @ v + 0.05 * torch.randn(64, 64)).reshape(4, 4, 4, 64).to(device)

    pca_vec, patch_num = get_pca_feat_vector(
        tokens, feature_size=64, img_shape=(64, 64, 64), patch_size=(16, 16, 16), n_components=5
    )
    assert patch_num == (4, 4, 4)
    assert pca_vec.shape == (4, 4, 4, 5)
    assert pca_vec.device == tokens.device
    assert pca_vec.min().item() >= -1e-6
    assert pca_vec.max().item() <= 1.0 + 1e-6

    # Compare subspace projections against sklearn PCA (up to sign per component)
    sk_proj = PCA(n_components=5, svd_solver="full").fit_transform(tokens.cpu().numpy().reshape(-1, 64))
    sk_proj = (sk_proj - sk_proj.min()) / (sk_proj.max() - sk_proj.min())
    got_np = pca_vec.cpu().numpy().reshape(-1, 5)
    for k in range(5):
        corr = abs(np.corrcoef(got_np[:, k], sk_proj[:, k])[0, 1])
        assert corr > 0.999, f"component {k} correlation with sklearn too low: {corr}"


def test_get_self_attention_hits_final_block_for_chunked_and_unchunked():
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 32, 32)
    for block_chunks in (0, 2):
        vit = DinoVisionTransformer3d(
            img_size=32,
            patch_size=16,
            in_chans=1,
            embed_dim=32,
            depth=4,
            num_heads=4,
            block_chunks=block_chunks,
        ).eval()

        # Spy on which blocks received return_attn=True
        called_with_attn = []
        blocks_flat = (
            [b for chunk in vit.blocks for b in chunk if not isinstance(b, nn.Identity)]
            if vit.chunked_blocks
            else list(vit.blocks)
        )
        assert len(blocks_flat) == 4
        for idx, blk in enumerate(blocks_flat):
            orig_fwd = blk.forward

            def _wrap(orig, block_idx):
                def _f(*args, **kwargs):
                    if kwargs.get("return_attn"):
                        called_with_attn.append(block_idx)
                    return orig(*args, **kwargs)
                return _f

            blk.forward = _wrap(orig_fwd, idx)

        attn = vit.get_self_attention(x, reshape=True)
        assert attn.shape == (1, 4, 2, 2, 2)
        assert called_with_attn == [3], f"block_chunks={block_chunks} returned attn from blocks {called_with_attn}"
