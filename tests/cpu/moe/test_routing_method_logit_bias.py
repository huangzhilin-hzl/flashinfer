# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for RoutingMethodType.LogitBiasSigmoid, RoutingConfig, and SM90 routing gates."""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

from packaging.version import Version
import pytest
import torch

from flashinfer.fused_moe import api as moe_api
from flashinfer.fused_moe.api import RoutingConfig
from flashinfer.fused_moe.batch_invariant.runner import routing_term
from flashinfer.fused_moe.batch_invariant.spec import SIGMOID
from flashinfer.fused_moe.core import _validate_fused_shared_experts
from flashinfer.fused_moe.trtllm_gen_routing import _TRTLLM_GEN_ROUTING_SUPPORTED_CC
from flashinfer.tllm_enums import RoutingMethodType


def test_routing_method_type_in_sync_with_cpp_header():
    repo_root = Path(__file__).resolve().parents[3]
    header = (
        repo_root / "include" / "flashinfer" / "trtllm" / "fused_moe" / "runner.h"
    ).read_text()

    enum_match = re.search(
        r"enum class RoutingMethodType\s*:\s*int64_t\s*\{(.*?)\};",
        header,
        re.DOTALL,
    )
    assert enum_match is not None
    cpp_members = {
        name: int(val)
        for name, val in re.findall(r"(\w+)\s*=\s*(\d+)\s*,", enum_match.group(1))
    }
    py_members = {m.name: int(m.value) for m in RoutingMethodType}
    assert py_members == cpp_members
    assert RoutingMethodType.LogitBiasSigmoid == 10
    assert RoutingMethodType.Unspecified == 11
    assert (
        'case RoutingMethodType::LogitBiasSigmoid:\n      return "LogitBiasSigmoid";'
        in header
    )


def test_routing_config_norm_topk_prob_repr_roundtrip_and_kw_only():
    cfg_default = RoutingConfig(64, 6)
    assert cfg_default.norm_topk_prob is True
    # Default repr must remain identical to preserve trace/config snapshots.
    assert repr(cfg_default) == "RoutingConfig(num_experts=64, top_k=6)"
    assert eval(repr(cfg_default), vars(moe_api)) == cfg_default

    cfg_unnorm = RoutingConfig(
        num_experts=512,
        top_k=22,
        method=RoutingMethodType.LogitBiasSigmoid,
        routed_scaling_factor=2.5,
        norm_topk_prob=False,
    )
    assert cfg_unnorm.norm_topk_prob is False
    assert "norm_topk_prob=False" in repr(cfg_unnorm)
    assert eval(repr(cfg_unnorm), vars(moe_api)) == cfg_unnorm

    # norm_topk_prob must remain keyword-only (declared after _: KW_ONLY).
    with pytest.raises(TypeError):
        RoutingConfig(64, 6, RoutingMethodType.LogitBiasSigmoid, None, None, 2.5, False)  # type: ignore[misc]


def test_trtllm_gen_routing_sm90_supported():
    assert 90 in _TRTLLM_GEN_ROUTING_SUPPORTED_CC


def test_batch_invariant_routing_term_logit_bias_and_unnorm_sigmoid():
    cfg_lb = RoutingConfig(
        num_experts=64,
        top_k=4,
        method=RoutingMethodType.LogitBiasSigmoid,
        norm_topk_prob=False,
    )
    assert routing_term(cfg_lb, "TestRunner") == (None, False)

    cfg_sig = RoutingConfig(
        num_experts=64,
        top_k=4,
        method=RoutingMethodType.SigmoidRenorm,
        norm_topk_prob=False,
    )
    method, grouped_other = routing_term(cfg_sig, "TestRunner")
    assert method == SIGMOID
    assert grouped_other is False


def test_batch_invariant_routing_term_int_deserialization():
    """Integer method after JSON round-trip must preserve unnormalized SigmoidRenorm
    and LogitBiasSigmoid handling (no identity `is` comparison against enum)."""
    cfg_sig = RoutingConfig(
        num_experts=64,
        top_k=4,
        method=RoutingMethodType.SigmoidRenorm,
        norm_topk_prob=False,
    )
    restored_dict = json.loads(json.dumps(dataclasses.asdict(cfg_sig)))
    assert type(restored_dict["method"]) is int
    restored_sig = RoutingConfig(**restored_dict)
    assert routing_term(restored_sig, "TestRunner") == (SIGMOID, False)

    restored_lb = RoutingConfig(
        num_experts=64,
        top_k=4,
        method=int(RoutingMethodType.LogitBiasSigmoid),
        norm_topk_prob=False,
    )
    assert routing_term(restored_lb, "TestRunner") == (None, False)


def test_validate_fused_shared_experts_rejects_negative():
    with pytest.raises(ValueError, match="num_fused_shared_experts"):
        _validate_fused_shared_experts(
            -1,
            local_expert_offset=0,
            local_num_experts=64,
            num_experts=64,
            routing_method_type=int(RoutingMethodType.LogitBiasSigmoid),
        )


def test_gen_trtllm_gen_routing_module_readonly_cubin_dir(tmp_path, monkeypatch):
    """gen_trtllm_gen_routing_module must stage header symlinks/locks under
    an artifact-root-keyed subdir of FLASHINFER_GEN_SRC_DIR and never write
    into FLASHINFER_CUBIN_DIR."""
    from flashinfer import compilation_context as cc_mod
    from flashinfer.jit import env as jit_env
    from flashinfer.jit import fused_moe as jit_fused_moe

    ro_cubin = tmp_path / "cubin_ro"
    ro_cubin_alt = tmp_path / "cubin_ro_alt"
    gen_src = tmp_path / "gen_src"
    bmm_export_path = (
        f"{jit_fused_moe.ArtifactPath.TRTLLM_GEN_BMM}/include/trtllmGen_bmm_export"
    )

    def _populate_cubin_root(root: Path) -> bytes:
        export_dir = root / bmm_export_path
        export_dir.mkdir(parents=True)
        checksum_lines = []
        for header in jit_fused_moe.BMM_EXPORT_HEADERS:
            if header == "trtllm/gen/CommonUtils.h":
                content = b"constexpr unsigned long long XLargeN = 1ULL << 35;\n"
            else:
                content = f"// dummy {header}\n".encode()
            header_path = export_dir / header
            header_path.parent.mkdir(parents=True, exist_ok=True)
            header_path.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            checksum_lines.append(f"{digest}  include/trtllmGen_bmm_export/{header}")
        return ("\n".join(checksum_lines) + "\n").encode()

    checksum_bytes = _populate_cubin_root(ro_cubin)
    checksum_bytes_alt = _populate_cubin_root(ro_cubin_alt)

    # Record initial snapshot of ro_cubin and make directories read-only.
    before_entries = sorted(p.relative_to(ro_cubin) for p in ro_cubin.rglob("*"))
    dirs_to_lock = sorted(
        [ro_cubin] + [p for p in ro_cubin.rglob("*") if p.is_dir()],
        reverse=True,
    )
    for d in dirs_to_lock:
        os.chmod(d, 0o555)

    monkeypatch.setattr(jit_env, "FLASHINFER_CUBIN_DIR", ro_cubin)
    monkeypatch.setattr(jit_env, "FLASHINFER_GEN_SRC_DIR", gen_src)
    monkeypatch.setattr(
        jit_fused_moe,
        "get_artifact",
        lambda path, _hash: checksum_bytes if path.endswith("checksums.txt") else b"ok",
    )
    monkeypatch.setattr(
        jit_fused_moe.current_compilation_context, "TARGET_CUDA_ARCHS", {(9, "0a")}
    )
    monkeypatch.setattr(cc_mod, "_nvcc_supports_sm107", lambda: False)

    try:
        spec = jit_fused_moe.gen_trtllm_gen_routing_module()
    finally:
        for d in reversed(dirs_to_lock):
            os.chmod(d, 0o755)

    after_entries = sorted(p.relative_to(ro_cubin) for p in ro_cubin.rglob("*"))
    assert after_entries == before_entries, (
        "gen_trtllm_gen_routing_module modified FLASHINFER_CUBIN_DIR"
    )
    assert spec.name == "trtllm_gen_routing"
    expected_hash = hashlib.sha256(
        str((ro_cubin / bmm_export_path).resolve()).encode("utf-8")
    ).hexdigest()[:12]
    gen_root = gen_src / "trtllm_export" / f"trtllm_gen_routing_{expected_hash}"
    assert spec.extra_include_dirs is not None
    assert gen_root in spec.extra_include_dirs
    assert ro_cubin not in spec.extra_include_dirs
    assert any(
        "-gencode=arch=compute_90a,code=sm_90a" in flag
        for flag in spec.extra_cuda_cflags
    )

    # Distinct cubin roots sharing FLASHINFER_GEN_SRC_DIR must stage to distinct
    # directories so concurrent builds cannot race on a shared symlink.
    monkeypatch.setattr(jit_env, "FLASHINFER_CUBIN_DIR", ro_cubin_alt)
    monkeypatch.setattr(
        jit_fused_moe,
        "get_artifact",
        lambda path, _hash: (
            checksum_bytes_alt if path.endswith("checksums.txt") else b"ok"
        ),
    )
    spec_alt = jit_fused_moe.gen_trtllm_gen_routing_module()
    expected_hash_alt = hashlib.sha256(
        str((ro_cubin_alt / bmm_export_path).resolve()).encode("utf-8")
    ).hexdigest()[:12]
    assert expected_hash_alt != expected_hash
    gen_root_alt = gen_src / "trtllm_export" / f"trtllm_gen_routing_{expected_hash_alt}"
    assert spec_alt.extra_include_dirs is not None
    assert gen_root_alt in spec_alt.extra_include_dirs
    assert gen_root not in spec_alt.extra_include_dirs


@pytest.mark.parametrize(
    "sm_capabilities,expected_present",
    [
        pytest.param({"sm90": True}, True, id="sm90_only"),
        pytest.param({"sm120": True}, True, id="sm120_only"),
        pytest.param({"sm121": True}, True, id="sm121_only"),
        pytest.param(
            {
                "sm90": True,
                "sm100": True,
                "sm100a_exact": True,
                "sm100f": True,
                "sm103": True,
                "sm103a_exact": True,
                "sm107": True,
                "sm120": True,
                "sm121": True,
            },
            True,
            id="all_supported_mixed",
        ),
        pytest.param({"sm80": True}, False, id="sm80_unsupported"),
    ],
)
def test_aot_registers_trtllm_gen_routing_once_for_supported_arches(
    monkeypatch, sm_capabilities, expected_present
):
    """AOT must register gen_trtllm_gen_routing_module once for every supported
    architecture (SM90, SM100, SM103, SM107, SM120, SM121), including SM120/121-only builds."""
    from flashinfer import aot
    from flashinfer.jit import comm as jit_comm

    call_count = 0

    def _counting_routing_stub():
        nonlocal call_count
        call_count += 1
        return SimpleNamespace(name="gen_trtllm_gen_routing_module")

    for module in (aot, jit_comm):
        for attr in dir(module):
            if (
                attr.startswith("gen_")
                and "_module" in attr
                and attr != "gen_all_modules"
            ):
                spec = SimpleNamespace(name=attr)
                result = [spec] if attr.endswith("_modules") else spec
                monkeypatch.setattr(
                    module, attr, lambda *args, _result=result, **kwargs: _result
                )
    monkeypatch.setattr(aot, "gen_trtllm_gen_routing_module", _counting_routing_stub)
    monkeypatch.setattr(aot, "_gen_blackwell_bf16_bmm_aot_specs", lambda caps: [])
    monkeypatch.setattr(aot, "get_cuda_version", lambda: Version("13.0"))

    specs = aot.gen_all_modules(
        [],
        [],
        [],
        [],
        [False],
        [],
        sm_capabilities,
        True,
        False,
        False,
        True,
        False,
        True,
        True,
    )
    names = {s.name for s in specs}
    if expected_present:
        assert "gen_trtllm_gen_routing_module" in names
        assert call_count == 1
    else:
        assert "gen_trtllm_gen_routing_module" not in names
        assert call_count == 0


def test_fused_moe_trace_logit_bias_sigmoid_dispatch_and_standalone_references(
    monkeypatch,
):
    """Fused MoE trace dispatch tables and standalone references must support
    LogitBiasSigmoid (10) and honor norm_topk_prob=True vs False."""
    from flashinfer.trace.template import _render_reference_source
    from flashinfer.trace.templates.moe import (
        _trtllm_bf16_moe_reference,
        _trtllm_fp4_block_scale_moe_logit_bias_sigmoid_routing_reference,
        _trtllm_fp8_block_scale_moe_logit_bias_sigmoid_routing_reference,
        _trtllm_fp8_per_tensor_scale_moe_reference,
        _trtllm_mxint4_block_scale_moe_reference,
        trtllm_bf16_moe_trace,
        trtllm_fp4_block_scale_moe_logit_bias_sigmoid_routing_trace,
        trtllm_fp4_block_scale_moe_trace_dispatch,
        trtllm_fp8_block_scale_moe_logit_bias_sigmoid_routing_trace,
        trtllm_fp8_block_scale_moe_trace_dispatch,
        trtllm_fp8_per_tensor_scale_moe_trace,
        trtllm_mxint4_block_scale_moe_trace,
    )

    assert (
        trtllm_fp8_block_scale_moe_trace_dispatch(routing_method_type=10)
        is trtllm_fp8_block_scale_moe_logit_bias_sigmoid_routing_trace
    )
    assert trtllm_fp8_block_scale_moe_trace_dispatch(routing_method_type=11) is None
    assert (
        trtllm_fp4_block_scale_moe_trace_dispatch(routing_method_type=10)
        is trtllm_fp4_block_scale_moe_logit_bias_sigmoid_routing_trace
    )
    assert trtllm_fp4_block_scale_moe_trace_dispatch(routing_method_type=11) is None

    for tpl in (
        trtllm_fp8_block_scale_moe_logit_bias_sigmoid_routing_trace,
        trtllm_fp4_block_scale_moe_logit_bias_sigmoid_routing_trace,
        trtllm_bf16_moe_trace,
        trtllm_fp8_per_tensor_scale_moe_trace,
        trtllm_mxint4_block_scale_moe_trace,
    ):
        assert "norm_topk_prob" in tpl.inputs

    # Every reference must render and exec standalone without importing flashinfer.
    rendered_ns = {}
    for ref_fn in (
        _trtllm_fp8_block_scale_moe_logit_bias_sigmoid_routing_reference,
        _trtllm_fp4_block_scale_moe_logit_bias_sigmoid_routing_reference,
        _trtllm_bf16_moe_reference,
        _trtllm_fp8_per_tensor_scale_moe_reference,
        _trtllm_mxint4_block_scale_moe_reference,
    ):
        ns: dict = {}
        exec(_render_reference_source(ref_fn), ns)  # noqa: S102
        assert "_logit_bias_sigmoid_routing_weights" in ns
        assert ref_fn.__name__ in ns
        rendered_ns[ref_fn.__name__] = ns[ref_fn.__name__]

    # Verify standalone BF16 reference uses logit+bias selection, unbiased sigmoid
    # weights, and distinct outputs for norm_topk_prob=True vs False.
    # Expert 0: logit=-1.0, bias=+3.0 -> score=+2.0 (wins; sigmoid(-1.0)=0.2689)
    # Expert 1: logit=+1.0, bias=-2.0 -> score=-1.0 (loses even though raw logit is higher)
    routing_logits = torch.tensor([[-1.0, 1.0]], dtype=torch.float32)
    routing_bias = torch.tensor([3.0, -2.0], dtype=torch.bfloat16)
    hidden_states = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    # Expert 0 maps [1, 1] -> gate=1, up=1 -> silu(1)*1; expert 1 maps to 0.
    gemm1_weights = torch.zeros((2, 2, 2), dtype=torch.bfloat16)
    gemm1_weights[0, 0, 0] = 1.0
    gemm1_weights[0, 1, 1] = 1.0
    gemm2_weights = torch.zeros((2, 2, 1), dtype=torch.bfloat16)
    gemm2_weights[0, 0, 0] = 1.0

    bf16_ref = rendered_ns["_trtllm_bf16_moe_reference"]
    out_norm = bf16_ref(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        num_experts=2,
        top_k=1,
        local_expert_offset=0,
        routed_scaling_factor=2.5,
        routing_method_type=10,
        norm_topk_prob=True,
    )
    out_unnorm = bf16_ref(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        num_experts=2,
        top_k=1,
        local_expert_offset=0,
        routed_scaling_factor=2.5,
        routing_method_type=10,
        norm_topk_prob=False,
    )
    silu_1 = (1.0 * torch.sigmoid(torch.tensor(1.0))).item()
    sig_neg1 = torch.sigmoid(torch.tensor(-1.0)).item()
    # Normalized top-1 weight = 1.0 * 2.5; unnormalized = sigmoid(-1.0) * 2.5.
    torch.testing.assert_close(
        out_norm[0, 0].float(),
        torch.tensor(silu_1 * 2.5),
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        out_unnorm[0, 0].float(),
        torch.tensor(silu_1 * sig_neg1 * 2.5),
        atol=2e-2,
        rtol=2e-2,
    )
    assert not torch.allclose(out_norm, out_unnorm, atol=1e-1)

    # Trace definitions must distinguish norm_topk_prob=True vs False and method 10 vs 0.
    import inspect

    from flashinfer.fused_moe import (
        trtllm_bf16_moe,
        trtllm_fp4_block_scale_moe,
        trtllm_fp8_block_scale_moe,
    )
    from flashinfer.trace.templates.moe import (
        _logit_bias_sigmoid_routing_weights,
        _moe_fp8_block_scale_logit_bias_sigmoid_init,
    )

    bf16_kwargs = dict(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        num_experts=2,
        top_k=1,
        n_group=None,
        topk_group=None,
        intermediate_size=1,
        local_expert_offset=0,
        local_num_experts=2,
        routed_scaling_factor=2.5,
    )
    def_default = trtllm_bf16_moe.fi_trace(
        **bf16_kwargs, routing_method_type=0, norm_topk_prob=True
    )
    def_lb_norm = trtllm_bf16_moe.fi_trace(
        **bf16_kwargs, routing_method_type=10, norm_topk_prob=True
    )
    def_lb_unnorm = trtllm_bf16_moe.fi_trace(
        **bf16_kwargs, routing_method_type=10, norm_topk_prob=False
    )
    assert def_default["name"] != def_lb_norm["name"]
    assert def_lb_norm["name"] != def_lb_unnorm["name"]
    assert "norm_topk_prob" not in def_lb_norm["axes"]
    assert def_lb_unnorm["axes"]["norm_topk_prob"]["value"] == 0
    assert def_lb_norm["axes"]["routing_method_type"]["value"] == 10

    # Block FP8 & FP4 LogitBiasSigmoid initializers must expose explicit shape
    # parameters (for smoke overrides) and bind cleanly to public signatures.
    from flashinfer.trace.template import _render_init_source
    from flashinfer.trace.templates.moe import (
        _moe_fp4_block_scale_logit_bias_sigmoid_init,
        _trtllm_gen_routing_init,
    )

    for init_fn in (
        _moe_fp8_block_scale_logit_bias_sigmoid_init,
        _moe_fp4_block_scale_logit_bias_sigmoid_init,
    ):
        params = set(inspect.signature(init_fn).parameters)
        assert {
            "seq_len",
            "routing_method_type",
            "num_experts",
            "top_k",
            "num_local_experts",
            "hidden_size",
            "intermediate_size",
            "norm_topk_prob",
        } <= params

    # Public decorated .fi_init(routing_method_type=10, ...) must succeed and
    # clamp top_k <= num_experts when smoke overrides shrink num_experts.
    fp8_fi_init_out = trtllm_fp8_block_scale_moe.fi_init(
        routing_method_type=10,
        seq_len=2,
        num_experts=4,
        num_local_experts=4,
        hidden_size=128,
        intermediate_size=128,
        norm_topk_prob=False,
        device="cpu",
    )
    assert fp8_fi_init_out["routing_method_type"] == 10
    assert fp8_fi_init_out["top_k"] <= fp8_fi_init_out["num_experts"]
    assert fp8_fi_init_out["norm_topk_prob"] is False
    assert fp8_fi_init_out["n_group"] is None
    assert fp8_fi_init_out["topk_group"] is None
    inspect.signature(trtllm_fp8_block_scale_moe).bind(**fp8_fi_init_out)

    import flashinfer

    def _cpu_stub_fp4_quantize(
        tensor,
        _global_sf,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
    ):
        del sf_use_ue8m0, is_sf_swizzled_layout
        wq = torch.zeros(
            (tensor.shape[0], tensor.shape[1] // 2),
            dtype=torch.uint8,
            device=tensor.device,
        )
        ws = torch.zeros(
            (tensor.shape[0], tensor.shape[1] // sf_vec_size),
            dtype=torch.uint8,
            device=tensor.device,
        )
        return wq, ws

    monkeypatch.setattr(flashinfer, "fp4_quantize", _cpu_stub_fp4_quantize)
    fp4_fi_init_out = trtllm_fp4_block_scale_moe.fi_init(
        routing_method_type=10,
        seq_len=2,
        num_experts=4,
        num_local_experts=4,
        hidden_size=128,
        intermediate_size=128,
        norm_topk_prob=False,
        device="cpu",
    )
    assert fp4_fi_init_out["routing_method_type"] == 10
    assert fp4_fi_init_out["top_k"] <= fp4_fi_init_out["num_experts"]
    assert fp4_fi_init_out["norm_topk_prob"] is False
    assert fp4_fi_init_out["n_group"] is None
    assert fp4_fi_init_out["topk_group"] is None
    inspect.signature(trtllm_fp4_block_scale_moe).bind(**fp4_fi_init_out)

    # Rendered standalone initializers must bake Const axes (routing_method=10,
    # norm_topk_prob=0) into defaults so replaying without manually resupplying
    # those flags preserves the captured routing semantics.
    routing_init_ns: dict = {}
    exec(
        _render_init_source(
            _trtllm_gen_routing_init,
            const_axes={
                "num_experts": 16,
                "top_k": 4,
                "tile_tokens_dim": 8,
                "routing_method": 10,
                "norm_topk_prob": 0,
            },
        ),
        routing_init_ns,
    )  # noqa: S102
    replayed_routing = routing_init_ns["_trtllm_gen_routing_init"](
        num_tokens=4, device="cpu"
    )
    assert replayed_routing["routing_method"] == 10
    assert replayed_routing["norm_topk_prob"] is False
    assert replayed_routing["routing_bias"] is not None
    assert replayed_routing["routing_logits"].shape == (4, 16)

    fp8_init_ns: dict = {}
    exec(
        _render_init_source(
            _moe_fp8_block_scale_logit_bias_sigmoid_init,
            const_axes={
                "num_experts": 4,
                "top_k": 2,
                "num_local_experts": 4,
                "hidden_size": 128,
                "intermediate_size": 128,
                "norm_topk_prob": 0,
            },
        ),
        fp8_init_ns,
    )  # noqa: S102
    replayed_fp8 = fp8_init_ns["_moe_fp8_block_scale_logit_bias_sigmoid_init"](
        seq_len=2, device="cpu"
    )
    assert replayed_fp8["routing_method_type"] == 10
    assert replayed_fp8["norm_topk_prob"] is False
    assert replayed_fp8["n_group"] is None
    assert replayed_fp8["topk_group"] is None
    assert replayed_fp8["routing_logits"].shape == (2, 4)

    # Stable tie-breaking: smaller expert ID wins on equal logits + bias.
    tied_logits = torch.tensor([[1.0, 2.0, 2.0, 2.0, 2.0]], dtype=torch.float32)
    _, tied_idx = _logit_bias_sigmoid_routing_weights(
        tied_logits, None, top_k=2, scale=1.0, norm_topk_prob=True
    )
    assert tied_idx[0].tolist() == [1, 2]
