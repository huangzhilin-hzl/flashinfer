"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import math

import pytest
import torch

import flashinfer
from flashinfer.utils import is_sm90a_supported


def _require_sm90():
    if not torch.cuda.is_available() or not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("SM90A GPU is required")


def _build_paged_inputs(
    pairs,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    page_size,
    kv_layout,
    dtype,
    poison_nan=False,
    seed=42,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q_lens = [q for q, _ in pairs]
    kv_lens = [kv for _, kv in pairs]
    total_q = sum(q_lens)

    qo_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(q_lens, dtype=torch.int32), 0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )
    pages_per_req = [(kv + page_size - 1) // page_size for kv in kv_lens]
    total_pages = sum(pages_per_req)
    kv_indptr = torch.tensor(
        [0]
        + list(
            torch.cumsum(torch.tensor(pages_per_req, dtype=torch.int32), 0).tolist()
        ),
        dtype=torch.int32,
        device="cuda",
    )
    last_page_len = torch.tensor(
        [((kv - 1) % page_size + 1) if kv > 0 else 0 for kv in kv_lens],
        dtype=torch.int32,
        device="cuda",
    )

    # Permute physical page IDs to test non-sequential gather.
    num_pool_pages = max(total_pages + 4, 8)
    perm = torch.randperm(
        num_pool_pages, generator=gen, device="cuda", dtype=torch.int32
    )
    kv_indices = perm[:total_pages].contiguous()

    q = torch.randn(
        (total_q, num_qo_heads, head_dim), dtype=dtype, device="cuda", generator=gen
    )
    if kv_layout == "NHD":
        cache_shape = (num_pool_pages, page_size, num_kv_heads, head_dim)
    else:
        cache_shape = (num_pool_pages, num_kv_heads, page_size, head_dim)

    if poison_nan:
        k_cache = torch.full(cache_shape, float("nan"), dtype=dtype, device="cuda")
        v_cache = torch.full(cache_shape, float("nan"), dtype=dtype, device="cuda")
        # Overwrite only the valid token slots [0, kv_len) for every request.
        page_cursor = 0
        for kv_len, n_pages in zip(kv_lens, pages_per_req, strict=True):
            for p_local in range(n_pages):
                phys_pid = int(kv_indices[page_cursor + p_local].item())
                valid = (
                    kv_len - p_local * page_size
                    if p_local == n_pages - 1
                    else page_size
                )
                k_vals = torch.randn(
                    (valid, num_kv_heads, head_dim),
                    dtype=dtype,
                    device="cuda",
                    generator=gen,
                )
                v_vals = torch.randn(
                    (valid, num_kv_heads, head_dim),
                    dtype=dtype,
                    device="cuda",
                    generator=gen,
                )
                if kv_layout == "NHD":
                    k_cache[phys_pid, :valid, :, :] = k_vals
                    v_cache[phys_pid, :valid, :, :] = v_vals
                else:
                    k_cache[phys_pid, :, :valid, :] = k_vals.transpose(0, 1)
                    v_cache[phys_pid, :, :valid, :] = v_vals.transpose(0, 1)
            page_cursor += n_pages
    else:
        k_cache = torch.randn(cache_shape, dtype=dtype, device="cuda", generator=gen)
        v_cache = torch.randn(cache_shape, dtype=dtype, device="cuda", generator=gen)

    return q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, last_page_len


def _sdpa_ref_with_lse(
    q,
    k_cache,
    v_cache,
    qo_indptr,
    kv_indptr,
    kv_indices,
    last_page_len,
    causal,
    window_left,
    kv_layout="NHD",
):
    page_size = k_cache.shape[1] if kv_layout == "NHD" else k_cache.shape[2]
    hq, D = q.shape[1], q.shape[2]
    hk = k_cache.shape[2] if kv_layout == "NHD" else k_cache.shape[1]
    scale = 1.0 / math.sqrt(D)
    outs = []
    lses = []
    B = len(qo_indptr) - 1
    for b in range(B):
        qs, qe = int(qo_indptr[b]), int(qo_indptr[b + 1])
        ps, pe = int(kv_indptr[b]), int(kv_indptr[b + 1])
        ql = qe - qs
        npages = pe - ps
        kvl = (npages - 1) * page_size + int(last_page_len[b])
        pids = kv_indices[ps:pe]
        if kv_layout == "NHD":
            kb = k_cache[pids].reshape(-1, hk, D)[:kvl]
            vb = v_cache[pids].reshape(-1, hk, D)[:kvl]
        else:
            kb = k_cache[pids].transpose(1, 2).reshape(-1, hk, D)[:kvl]
            vb = v_cache[pids].transpose(1, 2).reshape(-1, hk, D)[:kvl]
        kv_lo = max(0, kvl - ql - window_left) if window_left >= 0 else 0
        kb_s = kb[kv_lo:].float().repeat_interleave(hq // hk, dim=1).transpose(0, 1)
        vb_s = vb[kv_lo:].float().repeat_interleave(hq // hk, dim=1).transpose(0, 1)
        qb = q[qs:qe].float().transpose(0, 1)
        scores = torch.matmul(qb, kb_s.transpose(-1, -2)) * scale
        qi = torch.arange(ql, device="cuda")[:, None]
        ki = torch.arange(kv_lo, kvl, device="cuda")[None, :]
        mask = torch.ones((ql, kvl - kv_lo), dtype=torch.bool, device="cuda")
        if causal:
            mask &= ki <= qi + kvl - ql
        if window_left >= 0:
            mask &= ki >= qi + kvl - ql - window_left
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        lse_e = torch.logsumexp(scores, dim=-1)
        lse_2 = (lse_e / math.log(2.0)).transpose(0, 1)
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        ob = torch.matmul(probs, vb_s).transpose(0, 1).to(q.dtype)
        outs.append(ob)
        lses.append(lse_2)
    return torch.cat(outs, dim=0), torch.cat(lses, dim=0)


def _assert_close_to_ref(o, lse, o_ref, lse_ref, dtype):
    assert not torch.isnan(o).any(), "Output contains NaN"
    assert not torch.isinf(o).any(), "Output contains Inf"
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, o_ref, rtol=rtol, atol=atol)
    if lse is not None and lse_ref is not None:
        assert not torch.isnan(lse).any(), "LSE contains NaN"
        # Compare finite entries and ensure -inf locations agree.
        fin = torch.isfinite(lse_ref)
        assert torch.equal(torch.isfinite(lse), fin), "Finite LSE mask mismatch"
        if fin.any():
            torch.testing.assert_close(lse[fin], lse_ref[fin], rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "head_dim,page_size,num_qo_heads,num_kv_heads,window_left",
    [
        (128, 64, 8, 1, -1),
        (128, 64, 16, 4, 127),
        (128, 16, 8, 1, -1),
        (128, 32, 8, 8, -1),
        (128, 128, 8, 1, -1),
        (128, 8, 8, 1, -1),
        # Non-TMA fallback cases (page_size < 8 or non-power-of-2)
        (128, 1, 8, 1, -1),
        (128, 5, 8, 1, -1),
        (64, 64, 8, 1, -1),
        (256, 64, 8, 1, -1),
    ],
)
def test_hopper_paged_prefill_tma_matrix(
    dtype,
    kv_layout,
    causal,
    head_dim,
    page_size,
    num_qo_heads,
    num_kv_heads,
    window_left,
):
    _require_sm90()
    pairs = [(193, 517), (64, 128), (129, 300)]
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, last_page_len = (
        _build_paged_inputs(
            pairs, num_qo_heads, num_kv_heads, head_dim, page_size, kv_layout, dtype
        )
    )

    ws_fa3 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ws_fa2 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_fa3 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_fa3, kv_layout=kv_layout, backend="fa3"
    )
    w_fa2 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_fa2, kv_layout=kv_layout, backend="fa2"
    )

    plan_kwargs = dict(
        qo_indptr=qo_indptr,
        paged_kv_indptr=kv_indptr,
        paged_kv_indices=kv_indices,
        paged_kv_last_page_len=last_page_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        page_size=page_size,
        causal=causal,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    w_fa3.plan(**plan_kwargs)
    o_fa3, lse_fa3 = w_fa3.run(q, (k_cache, v_cache), return_lse=True)
    if window_left >= 0 and not causal:
        # Use exact FP32 SDPA for non-causal sliding window (FA2 differs on window_left + !causal).
        o_ref, lse_ref = _sdpa_ref_with_lse(
            q,
            k_cache,
            v_cache,
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            causal,
            window_left,
            kv_layout,
        )
    else:
        w_fa2.plan(**plan_kwargs)
        o_ref, lse_ref = w_fa2.run(q, (k_cache, v_cache), return_lse=True)
    _assert_close_to_ref(o_fa3, lse_fa3, o_ref, lse_ref, dtype)

    o_fa3_only = w_fa3.run(q, (k_cache, v_cache), return_lse=False)
    torch.testing.assert_close(o_fa3_only, o_fa3, rtol=0, atol=0)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "pairs,head_dim,window_left",
    [
        ([(1, 65536), (4095, 8192)], 128, -1),
        ([(256, 65536), (2048, 4096)], 128, -1),
        ([(65, 65536)], 128, -1),
        ([(512, 32768), (128, 16384), (1, 49152)], 128, 2048),
        ([(128, 32768)], 64, -1),
        ([(128, 32768)], 256, -1),
    ],
)
def test_hopper_paged_prefill_split_kv_mixed_varlen(
    kv_layout, causal, pairs, head_dim, window_left
):
    _require_sm90()
    dtype = torch.bfloat16
    num_qo_heads, num_kv_heads, page_size = 8, 1, 64
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, last_page_len = (
        _build_paged_inputs(
            pairs, num_qo_heads, num_kv_heads, head_dim, page_size, kv_layout, dtype
        )
    )

    ws_fa3 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ws_fa2 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_fa3 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_fa3, kv_layout=kv_layout, backend="fa3"
    )
    w_fa2 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_fa2, kv_layout=kv_layout, backend="fa2"
    )

    plan_kwargs = dict(
        qo_indptr=qo_indptr,
        paged_kv_indptr=kv_indptr,
        paged_kv_indices=kv_indices,
        paged_kv_last_page_len=last_page_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        page_size=page_size,
        causal=causal,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    w_fa3.plan(**plan_kwargs)

    # Split-KV should engage on all long/skewed/underfilled batches without window clipping below 4608.
    if window_left == -1:
        assert w_fa3._plan_info[15] > 0, "Expected Selective Split-KV to activate"

    # Also verify non-contiguous output tensor strides with merge kernel.
    out_full = torch.empty(
        (q.shape[0], num_qo_heads * 2, head_dim), dtype=dtype, device="cuda"
    )
    out_strided = out_full[:, ::2, :]
    o_fa3, lse_fa3 = w_fa3.run(q, (k_cache, v_cache), out=out_strided, return_lse=True)
    if window_left >= 0 and not causal:
        o_ref, lse_ref = _sdpa_ref_with_lse(
            q,
            k_cache,
            v_cache,
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            causal,
            window_left,
            kv_layout,
        )
    else:
        w_fa2.plan(**plan_kwargs)
        o_ref, lse_ref = w_fa2.run(q, (k_cache, v_cache), return_lse=True)
    _assert_close_to_ref(o_fa3, lse_fa3, o_ref, lse_ref, dtype)

    # Verify disable_split_kv=True disables splitting and still matches.
    w_fa3.plan(**plan_kwargs, disable_split_kv=True)
    assert w_fa3._plan_info[15] == 0, (
        "Expected disable_split_kv=True to emit 0 merge items"
    )
    o_nosplit, lse_nosplit = w_fa3.run(q, (k_cache, v_cache), return_lse=True)
    _assert_close_to_ref(o_nosplit, lse_nosplit, o_ref, lse_ref, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("last_page_len", [1, 7, 33, 63])
def test_hopper_paged_prefill_nan_poisoned_page_tail(
    dtype, kv_layout, causal, last_page_len
):
    _require_sm90()
    num_qo_heads, num_kv_heads, head_dim, page_size = 8, 1, 128, 64
    pairs = [
        (min(last_page_len, 17), last_page_len),
        (135, 256 + last_page_len),
        (65, 16384 + last_page_len),
    ]
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, last_page_len_t = (
        _build_paged_inputs(
            pairs,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            kv_layout,
            dtype,
            poison_nan=True,
        )
    )

    ws_fa3 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ws_fa2 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_fa3 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_fa3, kv_layout=kv_layout, backend="fa3"
    )
    w_fa2 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_fa2, kv_layout=kv_layout, backend="fa2"
    )
    plan_kwargs = dict(
        qo_indptr=qo_indptr,
        paged_kv_indptr=kv_indptr,
        paged_kv_indices=kv_indices,
        paged_kv_last_page_len=last_page_len_t,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        page_size=page_size,
        causal=causal,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    w_fa3.plan(**plan_kwargs)
    w_fa2.plan(**plan_kwargs)
    o_fa3, lse_fa3 = w_fa3.run(q, (k_cache, v_cache), return_lse=True)
    o_ref, lse_ref = w_fa2.run(q, (k_cache, v_cache), return_lse=True)
    _assert_close_to_ref(o_fa3, lse_fa3, o_ref, lse_ref, dtype)


def test_hopper_paged_prefill_cuda_graph_dynamic_split_replay():
    _require_sm90()
    dtype = torch.bfloat16
    num_qo_heads, num_kv_heads, head_dim, page_size = 8, 1, 128, 64
    kv_layout = "NHD"
    batch_size = 2
    total_q = 256
    max_pages = 2048

    ws_graph = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ws_ref = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    qo_indptr_buf = torch.empty(batch_size + 1, dtype=torch.int32, device="cuda")
    kv_indptr_buf = torch.empty(batch_size + 1, dtype=torch.int32, device="cuda")
    kv_indices_buf = torch.empty(max_pages, dtype=torch.int32, device="cuda")
    kv_last_page_len_buf = torch.empty(batch_size, dtype=torch.int32, device="cuda")

    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_graph,
        kv_layout=kv_layout,
        use_cuda_graph=True,
        qo_indptr_buf=qo_indptr_buf,
        paged_kv_indptr_buf=kv_indptr_buf,
        paged_kv_indices_buf=kv_indices_buf,
        paged_kv_last_page_len_buf=kv_last_page_len_buf,
        backend="fa3",
    )
    ref_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_ref, kv_layout=kv_layout, backend="fa2"
    )

    gen = torch.Generator(device="cuda").manual_seed(123)
    q_buf = torch.randn(
        (total_q, num_qo_heads, head_dim), dtype=dtype, device="cuda", generator=gen
    )
    k_cache = torch.randn(
        (max_pages, page_size, num_kv_heads, head_dim),
        dtype=dtype,
        device="cuda",
        generator=gen,
    )
    v_cache = torch.randn(
        (max_pages, page_size, num_kv_heads, head_dim),
        dtype=dtype,
        device="cuda",
        generator=gen,
    )

    def make_meta(pairs):
        q_lens = [q for q, _ in pairs]
        kv_lens = [kv for _, kv in pairs]
        assert sum(q_lens) == total_q
        q_ind = torch.tensor(
            [0, q_lens[0], q_lens[0] + q_lens[1]], dtype=torch.int32, device="cuda"
        )
        pages = [(kv + page_size - 1) // page_size for kv in kv_lens]
        kv_ind = torch.tensor(
            [0, pages[0], pages[0] + pages[1]], dtype=torch.int32, device="cuda"
        )
        kv_idx = torch.arange(pages[0] + pages[1], dtype=torch.int32, device="cuda")
        last_len = torch.tensor(
            [(kv - 1) % page_size + 1 for kv in kv_lens],
            dtype=torch.int32,
            device="cuda",
        )
        return q_ind, kv_ind, kv_idx, last_len

    # Capture on an unsplit batch
    q_ind0, kv_ind0, kv_idx0, last0 = make_meta([(128, 512), (128, 512)])
    wrapper.plan(
        q_ind0,
        kv_ind0,
        kv_idx0,
        last0,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    captured_plan_info = list(wrapper._plan_info)

    # Warmup before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            wrapper.run_return_lse(q_buf, (k_cache, v_cache))
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o_out, lse_out = wrapper.run_return_lse(q_buf, (k_cache, v_cache))

    # Replay across dynamic transitions: split -> split -> unsplit -> causal-short-kv+long-kv
    replay_cases = [
        [(1, 32768), (255, 2048)],
        [(128, 32768), (128, 16384)],
        [(128, 1024), (128, 256)],
        [(128, 64), (128, 32768)],
    ]
    for pairs in replay_cases:
        q_ind, kv_ind, kv_idx, last_len = make_meta(pairs)
        wrapper.plan(
            q_ind,
            kv_ind,
            kv_idx,
            last_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            causal=True,
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        assert list(wrapper._plan_info) == captured_plan_info, (
            "CUDA graph plan_info layout must stay invariant across split/unsplit transitions"
        )
        g.replay()

        if any(ql > kvl for ql, kvl in pairs):
            # Causal qo_len > kv_len has fully-masked prefix rows; validate against FP32 SDPA.
            o_ref, lse_ref = _sdpa_ref_with_lse(
                q_buf,
                k_cache,
                v_cache,
                q_ind,
                kv_ind,
                kv_idx,
                last_len,
                True,
                -1,
                kv_layout,
            )
        else:
            ref_wrapper.plan(
                q_ind,
                kv_ind,
                kv_idx,
                last_len,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                causal=True,
                q_data_type=dtype,
                kv_data_type=dtype,
            )
            o_ref, lse_ref = ref_wrapper.run_return_lse(q_buf, (k_cache, v_cache))
        _assert_close_to_ref(o_out, lse_out, o_ref, lse_ref, dtype)


def test_hopper_ragged_prefill_split_kv():
    _require_sm90()
    dtype = torch.bfloat16
    num_qo_heads, num_kv_heads, head_dim = 8, 1, 128
    pairs = [(1, 32768), (2047, 4096)]
    q_lens = [q for q, _ in pairs]
    kv_lens = [kv for _, kv in pairs]
    qo_indptr = torch.tensor(
        [0, q_lens[0], sum(q_lens)], dtype=torch.int32, device="cuda"
    )
    kv_indptr = torch.tensor(
        [0, kv_lens[0], sum(kv_lens)], dtype=torch.int32, device="cuda"
    )
    gen = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn(
        (sum(q_lens), num_qo_heads, head_dim), dtype=dtype, device="cuda", generator=gen
    )
    k = torch.randn(
        (sum(kv_lens), num_kv_heads, head_dim),
        dtype=dtype,
        device="cuda",
        generator=gen,
    )
    v = torch.randn(
        (sum(kv_lens), num_kv_heads, head_dim),
        dtype=dtype,
        device="cuda",
        generator=gen,
    )

    ws_fa3 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ws_fa2 = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_fa3 = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws_fa3, "NHD", backend="fa3"
    )
    w_fa2 = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws_fa2, "NHD", backend="fa2"
    )

    w_fa3.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    assert w_fa3._plan_info[15] > 0, "Expected Ragged Split-KV to activate"
    w_fa2.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=dtype,
        kv_data_type=dtype,
    )

    o_fa3, lse_fa3 = w_fa3.run(q, k, v, return_lse=True)
    o_fa2, lse_fa2 = w_fa2.run(q, k, v, return_lse=True)
    _assert_close_to_ref(o_fa3, lse_fa3, o_fa2, lse_fa2, dtype)

    w_fa3.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=dtype,
        kv_data_type=dtype,
        disable_split_kv=True,
    )
    assert w_fa3._plan_info[15] == 0
    o_nosplit, lse_nosplit = w_fa3.run(q, k, v, return_lse=True)
    _assert_close_to_ref(o_nosplit, lse_nosplit, o_fa2, lse_fa2, dtype)
