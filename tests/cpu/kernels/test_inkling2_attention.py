"""CPU contract tests for ``halo.kernels.inkling2_attention``: eligibility, kill-switch, exact packed/window/padding
bounds (including ``searchsorted(..., right=True)`` on repeated document starts), cache invalidation and inference-mode
safety, and direct ``relative_position_bias`` plain-tensor scoping."""

from __future__ import annotations

import pytest
import torch

from halo.kernels import inkling2_attention as ka
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def test_env_flag_default_and_kill_switch(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FUSED_ATTN", raising=False)
    assert ka.inkling2_fused_attn_enabled() is True
    monkeypatch.setenv("HALO_INKLING2_FUSED_ATTN", "0")
    assert ka.inkling2_fused_attn_enabled() is False
    monkeypatch.setenv("HALO_INKLING2_FUSED_ATTN", "1")
    assert ka.inkling2_fused_attn_enabled() is True


def test_eligibility_refuses_cpu_and_invalid_configs():
    q = torch.zeros(2, 4, 32, 64, dtype=torch.bfloat16)
    k = torch.zeros(2, 2, 32, 64, dtype=torch.bfloat16)
    v = torch.zeros(2, 2, 32, 64, dtype=torch.bfloat16)
    bias = torch.zeros(2, 4, 32, 16, dtype=torch.bfloat16)
    sinks = torch.zeros(2, 4, 32, 1, dtype=torch.bfloat16)
    assert ka.can_use_fused_inkling2_attention(q, k, v, bias, sinks) is False


def test_attention_bounds_exactness_and_last_q_right_boundary():
    """Verify ``first``, ``valid``, and ``last_q_excl`` cover every reachable query including repeated document starts."""
    batch, length = 3, 200
    pos = torch.arange(length).unsqueeze(0).expand(batch, -1).clone()
    # Repeated restarts including right at block boundaries (64, 128) and mid-block (63, 127).
    pos[0, 63:] = torch.arange(length - 63)
    pos[1, 64:] = torch.arange(length - 64)
    pos[2, 127:] = torch.arange(length - 127)
    pad = torch.ones(batch, length, dtype=torch.long)
    pad[0, :11] = 0
    pad[1, 60:70] = 0
    pad[2, :] = 0

    for window in (None, 1, 32, 64, 128, 500):
        for bn in (32, 64):
            first, valid, last_q_excl, has_pad = ka._attention_bounds(pos, pad, window, batch, length, bn)
            assert has_pad is True
            docs = (pos == 0).cumsum(dim=-1)
            idx = torch.arange(length)
            keep = (idx[:, None] >= idx[None, :]) & (docs[:, :, None] == docs[:, None, :])
            if window is not None:
                keep = keep & ((idx[:, None] - idx[None, :]) < window)
            keep_padded = keep & pad.bool()[:, None, :]

            # Check per-element predicate matches dense reference exactly.
            reconstructed = (
                (idx[None, None, :] <= idx[None, :, None])
                & (idx[None, None, :] >= first[:, :, None])
                & (valid[:, None, :] > 0)
            )
            assert torch.equal(reconstructed, keep_padded)

            # Every reachable (q, k) in KV block pid_n MUST satisfy q < last_q_excl[b, pid_n].
            num_blocks = (length + bn - 1) // bn
            for b in range(batch):
                for pid_n in range(num_blocks):
                    k0 = pid_n * bn
                    k1 = min(k0 + bn, length)
                    reach_q = torch.nonzero(keep[b, :, k0:k1].any(dim=-1), as_tuple=False).flatten()
                    q_lim = int(last_q_excl[b, pid_n])
                    if reach_q.numel() > 0:
                        assert int(reach_q.max()) < q_lim
                        assert int(reach_q.min()) >= k0
                    # Tightness: no query >= q_lim has first[b, q] <= k1 - 1.
                    if q_lim < length:
                        assert int(first[b, q_lim]) > k1 - 1


def test_bounds_cache_invalidates_and_skips_inference_mode():
    pos = torch.arange(96).unsqueeze(0).clone()
    pad = torch.ones(2, 96, dtype=torch.long)

    with torch.inference_mode():
        inf_res = ka._attention_bounds(pos, pad, 32, 2, 96, 64)
        assert not hasattr(pos, ka._BOUNDS_CACHE_ATTR)
        assert inf_res[0].shape == (2, 96)

    first_res = ka._attention_bounds(pos, pad, 32, 2, 96, 64)
    assert ka._attention_bounds(pos, pad, 32, 2, 96, 64) is first_res
    pad[1, :5] = 0
    second_res = ka._attention_bounds(pos, pad, 32, 2, 96, 64)
    assert second_res is not first_res


def test_direct_relative_position_bias_returns_plain_tensor():
    """Direct calls to ``relative_position_bias`` always return a plain ``torch.Tensor``, never an internal marker."""
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    rpb = model.model.layers[0].self_attn.relative_position_bias
    rpb.emits_compact_logits = True
    x = torch.randn(2, 16, model.config.hidden_size)
    pos = torch.arange(16).unsqueeze(0).expand(2, -1)
    rel_dist = torch.zeros((), dtype=torch.long).expand(16, 16)
    out = rpb(x, rel_dist, pos)
    assert type(out) is torch.Tensor
    assert not isinstance(out, ka.ReversedCompactBias)
    assert out.shape == (2, rpb.num_heads, 16, rpb.rel_extent)


def test_invalid_sliding_window_and_padding_mask_raise():
    pos = torch.arange(16).unsqueeze(0)
    with pytest.raises(ValueError, match="sliding_window"):
        ka._attention_bounds(pos, None, 0, 1, 16, 64)
    bad_mask = torch.ones(1, 16, dtype=torch.long)
    with pytest.raises(ValueError, match="padding_mask"):
        ka._attention_bounds(pos, bad_mask, None, 2, 16, 64)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
