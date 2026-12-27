"""Muse-Glimmer text-only patch for vLLM's Transformers modeling backend."""
import os

if os.environ.get("MUSE_VLLM_TEXT_ONLY") == "1":
    try:
        from transformers import AutoModel
        from transformers.modeling_utils import PreTrainedModel
        import transformers.models.muse_glimmer.modeling_muse_glimmer as mg

        def _init_text_only(self, config):
            PreTrainedModel.__init__(self, config)
            self.language_model = AutoModel.from_config(config.text_config)
            self.vision_tower = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None
            self.post_init()

        mg.MuseGlimmerModel.__init__ = _init_text_only

        # Outer MuseGlimmerModel.forward does **outputs into
        # MuseGlimmerModelOutputWithPast; allow captured aux hidden-state keys
        # to pass through so Base.forward can hand them to DFlash2.
        _OutputCls = mg.MuseGlimmerModelOutputWithPast
        _orig_output_init = _OutputCls.__init__

        def _output_init(self, *args, **kwargs):
            extras = {
                k: kwargs.pop(k)
                for k in list(kwargs)
                if k.startswith("aux_hidden_state_")
            }
            _orig_output_init(self, *args, **kwargs)
            for k, v in extras.items():
                self[k] = v

        _OutputCls.__init__ = _output_init

        # vLLM's Transformers backend replaces RMSNorm modules. Weightless norms
        # (Muse qk_norm / embed_norm) have no `weight`, so hidden_size falls back
        # to text hidden_size (6656) while qk_norm is applied to head_dim=128.
        # Keep the HF module for weightless norms.
        import vllm.model_executor.models.transformers.base as vtb
        import vllm.model_executor.models.transformers.utils as vtu
        import torch

        _orig_replace_rms = vtu.replace_rms_norm_class

        def _replace_rms_norm_class(rms_norm, hidden_size):
            if getattr(rms_norm, "weight", None) is None:
                return rms_norm
            return _orig_replace_rms(rms_norm, hidden_size)

        vtu.replace_rms_norm_class = _replace_rms_norm_class
        vtb.replace_rms_norm_class = _replace_rms_norm_class

        # Base.__init__ replaces MuseGlimmerTextNormedEmbedding with
        # VocabParallelEmbedding, dropping the weightless embed_norm. Route
        # embedding through Base.embed_input_ids and apply that norm there.
        _orig_base_init = vtb.Base.__init__

        def _base_init(self, *args, **kwargs):
            _orig_base_init(self, *args, **kwargs)
            cfg = getattr(self, "config", None)
            tcfg = getattr(cfg, "text_config", None)
            if getattr(cfg, "model_type", None) == "muse_glimmer" or getattr(
                tcfg, "model_type", None
            ) == "muse_glimmer":
                self._muse_embed_norm_eps = float(
                    getattr(self.text_config, "rms_norm_eps", 1e-6)
                )
                if self.embed_scale is None:
                    self.embed_scale = 1.0

        vtb.Base.__init__ = _base_init

        _orig_embed_input_ids = vtb.Base.embed_input_ids

        def _embed_input_ids(self, input_ids):
            inputs_embeds = _orig_embed_input_ids(self, input_ids)
            eps = getattr(self, "_muse_embed_norm_eps", None)
            if eps is not None:
                normed = inputs_embeds.float()
                normed = normed * torch.pow(
                    normed.pow(2).mean(-1, keepdim=True) + eps, -0.5
                )
                inputs_embeds = normed.type_as(inputs_embeds)
            return inputs_embeds

        vtb.Base.embed_input_ids = _embed_input_ids

        # Muse outer config has no layer_types/sliding_window; they live on
        # text_config. create_attention_instances reads self.config, so mirror
        # them there before creation to get proper sliding-window layers.
        _orig_create_attention_instances = vtb.Base.create_attention_instances

        def _create_attention_instances(self):
            cfg = getattr(self, "config", None)
            tcfg = getattr(cfg, "text_config", None)
            if tcfg is not None and hasattr(tcfg, "layer_types"):
                if not hasattr(cfg, "layer_types"):
                    cfg.layer_types = tcfg.layer_types
                if not hasattr(cfg, "sliding_window") and hasattr(
                    tcfg, "sliding_window"
                ):
                    cfg.sliding_window = tcfg.sliding_window
            return _orig_create_attention_instances(self)

        vtb.Base.create_attention_instances = _create_attention_instances

        # Aux hidden-state capture for DFlash2/Eagle on the text decoder
        # nested inside MuseGlimmerModel. The stock Base hook targets the
        # outer model, but the decoder layers live in the composite
        # `language_model` submodel whose own capture registry is used.
        _orig_set_aux = vtb.Base.set_aux_hidden_state_layers

        def _set_aux_hidden_state_layers(self, layers):
            cfg = getattr(self, "config", None)
            tcfg = getattr(cfg, "text_config", None)
            is_muse = getattr(cfg, "model_type", None) == "muse_glimmer" or getattr(
                tcfg, "model_type", None
            ) == "muse_glimmer"
            inner = getattr(getattr(self, "model", None), "language_model", None)
            if is_muse and inner is not None and hasattr(inner, "layers"):
                from transformers.utils.output_capturing import (
                    OutputRecorder,
                    maybe_install_capturing_hooks,
                )

                if inner._can_record_outputs is None:
                    inner._can_record_outputs = {}
                for layer in layers:
                    idx = int(layer) - 1
                    target_cls = type(inner.layers[idx])
                    key = f"aux_hidden_state_{layer}"
                    inner._can_record_outputs[key] = OutputRecorder(
                        target_cls, layer_name=f"layers.{idx}"
                    )
                    self._output_aux_hidden_states_kwargs[f"output_{key}"] = True
                maybe_install_capturing_hooks(inner)
                return
            return _orig_set_aux(self, layers)

        vtb.Base.set_aux_hidden_state_layers = _set_aux_hidden_state_layers

        # Muse logits: T * tanh(logits * mult / T). LogitsProcessor computes
        # tanh(logits / soft_cap) * soft_cap * scale, so soft_cap=T/mult and
        # scale=mult reproduce it when CausalMixin does not read these fields.
        import vllm.model_executor.models.transformers.causal as vtc

        _orig_causal_init = vtc.CausalMixin.__init__

        def _causal_init(self, *args, **kwargs):
            _orig_causal_init(self, *args, **kwargs)
            tcfg = getattr(self, "text_config", None)
            mult = getattr(tcfg, "output_multiplier", None)
            cap = getattr(tcfg, "final_logit_softcapping", None)
            lp = getattr(self, "logits_processor", None)
            if mult is not None and cap is not None and lp is not None:
                lp.soft_cap = float(cap) / float(mult)
                lp.scale = float(mult)

        vtc.CausalMixin.__init__ = _causal_init

        # Register reasoning parser for Muse's `to=self<|message|>` /
        # `<|start|>assistant to=user<|message|>` protocol.
        from vllm.reasoning import ReasoningParserManager
        from muse_reasoning_parser import MuseReasoningParser

        ReasoningParserManager.register_module(name="muse", module=MuseReasoningParser)

        # Optional: allow Muse's unfused projection role names to use SM70 QPN2
        # when VLLM_SM70_NVFP4_QPN2=1 and MUSE_QPN2_ALL_ROLES=1 are set.
        try:
            import vllm.model_executor.models.config as vmcfg

            _orig_proj_qualified = vmcfg.sm70_nvfp4_projection_qualified

            def _muse_proj_qualified(prefix):
                if _orig_proj_qualified(prefix):
                    return True
                if os.environ.get("MUSE_QPN2_ALL_ROLES") != "1":
                    return False
                return prefix.rsplit(".", 1)[-1] in {
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                    "o_proj",
                    "lm_head",
                }

            vmcfg.sm70_nvfp4_projection_qualified = _muse_proj_qualified

            # Muse is not in the builtin non-spec Qwen architecture list, so
            # sm70_dflash2_nvfp4_qualified() returns False without DFlash and
            # layers fall back to the slower shared TurboMind layout. With
            # MUSE_VLLM_NATIVE_QPN2=1 admit Muse to the native QPN2 layout +
            # 27B fast prefill route under the same structural constraints.
            _orig_nvfp4_qualified = vmcfg.sm70_dflash2_nvfp4_qualified

            def _muse_nvfp4_qualified(vllm_config):
                if _orig_nvfp4_qualified(vllm_config):
                    return True
                if os.environ.get("MUSE_VLLM_NATIVE_QPN2") != "1":
                    return False
                model = getattr(vllm_config, "model_config", None)
                if model is None:
                    return False
                hf = getattr(model, "hf_config", None)
                tcfg = getattr(hf, "text_config", hf)
                is_muse = getattr(hf, "model_type", None) == "muse_glimmer" or getattr(
                    tcfg, "model_type", None
                ) == "muse_glimmer"
                if not is_muse or str(getattr(model, "dtype", "")) not in (
                    "torch.float16",
                    "float16",
                ):
                    return False
                parallel = vllm_config.parallel_config
                return bool(
                    parallel.pipeline_parallel_size == 1
                    and not parallel.enable_dbo
                    and int(parallel.ubatch_size or 0) <= 1
                )

            vmcfg.sm70_dflash2_nvfp4_qualified = _muse_nvfp4_qualified

            # Optional custom SM70 kernels from MUSE_SM70_EXT_DIR
            # (standalone muse_sm70 extension; loaded the same way as
            # gguf_skinny_sm70: torch.ops.load_library, no PyInit).
            _custom_attn_op = None
            _custom_attn_tc_op = None
            _custom_prefill_op = None
            _custom_qpn2_op = None
            _custom_qkv_gate_op = None
            _custom_mlp_op = None
            _ext_dir = os.environ.get("MUSE_SM70_EXT_DIR", "")
            if _ext_dir:
                try:
                    import glob as _glob

                    _sos = sorted(_glob.glob(os.path.join(_ext_dir, "muse_sm70*.so")))
                    if len(_sos) != 1:
                        raise RuntimeError(
                            f"expected one muse_sm70*.so in {_ext_dir}, got {_sos}"
                        )
                    torch.ops.load_library(_sos[0])
                    _custom_attn_op = torch.ops.muse_sm70.muse_decode_attn_out
                    if hasattr(torch.ops.muse_sm70, "muse_decode_attn_tc_out"):
                        _custom_attn_tc_op = (
                            torch.ops.muse_sm70.muse_decode_attn_tc_out
                        )
                    if hasattr(torch.ops.muse_sm70, "muse_prefill_attn_out"):
                        _custom_prefill_op = (
                            torch.ops.muse_sm70.muse_prefill_attn_out
                        )
                    if hasattr(torch.ops.muse_sm70, "muse_qpn2_gemm_out"):
                        _custom_qpn2_op = torch.ops.muse_sm70.muse_qpn2_gemm_out
                    if hasattr(torch.ops.muse_sm70, "muse_qkv_gate_out"):
                        _custom_qkv_gate_op = torch.ops.muse_sm70.muse_qkv_gate_out
                    if hasattr(torch.ops.muse_sm70, "muse_mlp_gate_up_silu_out"):
                        _custom_mlp_op = torch.ops.muse_sm70.muse_mlp_gate_up_silu_out
                except Exception:
                    import sys as _sys
                    import traceback as _tb

                    _tb.print_exc(file=_sys.stderr)
                    _custom_attn_op = None
                    _custom_attn_tc_op = None
                    _custom_prefill_op = None
                    _custom_qpn2_op = None
                    _custom_qkv_gate_op = None
                    _custom_mlp_op = None

            if os.environ.get("MUSE_KERNEL_DEBUG") == "1":
                print(
                    "MUSE_EXT_DEBUG",
                    _custom_attn_op is not None,
                    _custom_attn_tc_op is not None,
                    _custom_prefill_op is not None,
                    _custom_qpn2_op is not None,
                    _custom_qkv_gate_op is not None,
                    flush=True,
                )

            if (
                _custom_attn_op is not None
                and os.environ.get("MUSE_VLLM_CUSTOM_ATTN", "1") == "1"
            ):
                import vllm.v1.attention.backends.flash_v100.decode as _fvd2

                _orig_decode_call2 = _fvd2.DecodeExecutor._call_flash_attn_decode_paged
                _attn_ws = {}
                _attn_ws_retired = []
                _attn_part = 64

                def _attn_workspace(device, batch, max_parts):
                    key = (device.index, max_parts)
                    entry = _attn_ws.get(key)
                    if entry is not None and entry[0] >= batch:
                        return entry[1][:batch], entry[2][:batch], entry[3][:batch]
                    cap = max(batch, 8)
                    if entry is not None:
                        _attn_ws_retired.extend(entry[1:4])
                    partial = torch.empty(
                        (cap, 16, max_parts, 128),
                        dtype=torch.float16,
                        device=device,
                    )
                    maxl = torch.empty(
                        (cap, 16, max_parts), dtype=torch.float32, device=device
                    )
                    exps = torch.empty_like(maxl)
                    _attn_ws[key] = (cap, partial, maxl, exps)
                    return partial[:batch], maxl[:batch], exps[:batch]

                def _muse_custom_decode_call(
                    self,
                    query,
                    key_cache,
                    value_cache,
                    block_table,
                    seq_lens,
                    *,
                    softmax_scale,
                    out,
                    kv_cache_dtype,
                    k_scale,
                    v_scale,
                    window_size=(-1, -1),
                    max_seq_len_hint=None,
                    workspace_seq_capacity_hint=None,
                    active_num_partitions=None,
                    partition_size_hint=None,
                    anchor_lens=None,
                    anchored_window=0,
                    record=None,
                ):
                    try:
                        ok = (
                            query.dtype == torch.float16
                            and out.dtype == torch.float16
                            and key_cache.dtype == torch.float16
                            and value_cache.dtype == torch.float16
                            and query.dim() == 3
                            and query.size(1) == 16
                            and query.size(2) == 128
                            and tuple(query.stride()) == (2048, 128, 1)
                            and out.shape == query.shape
                            and tuple(out.stride()) == (2048, 128, 1)
                            and key_cache.dim() == 4
                            and key_cache.size(2) == 1
                            and key_cache.size(3) == 128
                            and value_cache.shape == key_cache.shape
                            and tuple(value_cache.stride()) == tuple(key_cache.stride())
                            and key_cache.stride(3) == 1
                            and key_cache.stride(0) % 8 == 0
                            and key_cache.stride(1) % 8 == 0
                            and key_cache.stride(2) % 8 == 0
                            and block_table.dtype == torch.int32
                            and seq_lens.dtype == torch.int32
                            and block_table.dim() == 2
                            and block_table.size(0) == query.size(0)
                            and block_table.stride(1) == 1
                            and block_table.stride(0) == block_table.size(1)
                            and anchor_lens is None
                            and int(anchored_window) == 0
                            and int(window_size[1]) in (-1, 0)
                        )
                        if ok:
                            wl = int(window_size[0])
                            if wl < 0:
                                wl = -1
                            if wl >= 0:
                                part = 16
                                max_parts = (wl + 1 + part - 1) // part + 2
                            else:
                                part = 64
                                max_seq = int(block_table.size(1)) * int(
                                    key_cache.size(1)
                                )
                                max_parts = (max_seq + part - 1) // part + 1
                            bs = int(query.size(0))
                            partial, maxl, exps = _attn_workspace(
                                query.device, bs, max_parts
                            )
                            if wl < 0 and _custom_attn_tc_op is not None:
                                _custom_attn_tc_op(
                                    out,
                                    query,
                                    key_cache,
                                    value_cache,
                                    block_table,
                                    seq_lens,
                                    partial,
                                    maxl,
                                    exps,
                                    float(softmax_scale),
                                    wl,
                                    max_parts,
                                    160,
                                )
                            else:
                                _custom_attn_op(
                                    out,
                                    query,
                                    key_cache,
                                    value_cache,
                                    block_table,
                                    seq_lens,
                                    partial,
                                    maxl,
                                    exps,
                                    float(softmax_scale),
                                    wl,
                                    max_parts,
                                    160,
                                    part,
                                )
                            return
                    except Exception:
                        import sys as _sys
                        import traceback as _tb

                        _tb.print_exc(file=_sys.stderr)
                    kwargs = {}
                    if record is not None:
                        kwargs["record"] = record
                    return _orig_decode_call2(
                        self,
                        query,
                        key_cache,
                        value_cache,
                        block_table,
                        seq_lens,
                        softmax_scale=softmax_scale,
                        out=out,
                        kv_cache_dtype=kv_cache_dtype,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        window_size=window_size,
                        max_seq_len_hint=max_seq_len_hint,
                        workspace_seq_capacity_hint=workspace_seq_capacity_hint,
                        active_num_partitions=active_num_partitions,
                        partition_size_hint=partition_size_hint,
                        anchor_lens=anchor_lens,
                        anchored_window=anchored_window,
                        **kwargs,
                    )

                _fvd2.DecodeExecutor._call_flash_attn_decode_paged = (
                    _muse_custom_decode_call
                )

            if (
                _custom_prefill_op is not None
                and os.environ.get("MUSE_VLLM_CUSTOM_PREFILL", "1") == "1"
            ):
                import vllm.v1.attention.backends.flash_v100.prefill_candidates as _fvc

                _orig_paged_prefill_run = _fvc.PagedPrefill.run

                def _muse_paged_prefill_run(self, request, record):
                    try:
                        q_seq = request.q_seq
                        key_cache = request.key_cache
                        value_cache = request.value_cache
                        window_size = request.window_size
                        bt = request.attn_metadata.block_table[
                            request.i : request.i + 1
                        ]
                        ok = (
                            q_seq.is_cuda
                            and q_seq.dtype == torch.float16
                            and q_seq.dim() == 4
                            and q_seq.size(0) == 1
                            and q_seq.size(1) == int(request.q_len)
                            and q_seq.size(2) == 16
                            and q_seq.size(3) == 128
                            and q_seq.stride(3) == 1
                            and int(request.head_dim) == 128
                            and int(request.num_kv_heads) == 1
                            and bool(request.causal)
                            and key_cache.dtype == torch.float16
                            and value_cache.dtype == torch.float16
                            and key_cache.dim() == 4
                            and key_cache.size(2) == 1
                            and key_cache.size(3) == 128
                            and value_cache.shape == key_cache.shape
                            and key_cache.stride(3) == 1
                            and value_cache.stride(3) == 1
                            and key_cache.stride(0) % 8 == 0
                            and key_cache.stride(1) % 8 == 0
                            and value_cache.stride(0) % 8 == 0
                            and value_cache.stride(1) % 8 == 0
                            and bt.is_cuda
                            and bt.dtype == torch.int32
                            and bt.dim() == 2
                            and bt.size(0) == 1
                            and bt.is_contiguous()
                            and tuple(window_size)[1] in (-1, 0)
                            and int(request.seq_len) >= int(request.q_len)
                        )
                        if ok:
                            wl = int(window_size[0])
                            if wl < 0:
                                wl = -1
                            out_seq = torch.empty(
                                q_seq.shape,
                                dtype=q_seq.dtype,
                                device=q_seq.device,
                            )
                            _custom_prefill_op(
                                out_seq,
                                q_seq,
                                key_cache,
                                value_cache,
                                bt,
                                int(request.seq_len),
                                float(self.executor.config.scale),
                                wl,
                            )
                            try:
                                record(
                                    _fvc._routing.ROUTE_SPECS[
                                        "prefill_prefix_paged"
                                    ].name
                                )
                            except Exception:
                                pass
                            return _fvc.PrefillResult(out_seq, False, False)
                    except Exception:
                        import sys as _sys
                        import traceback as _tb

                        _tb.print_exc(file=_sys.stderr)
                    return _orig_paged_prefill_run(self, request, record)

                _fvc.PagedPrefill.run = _muse_paged_prefill_run

            if (
                _custom_qpn2_op is not None
                and os.environ.get("MUSE_VLLM_CUSTOM_QPN2", "1") == "1"
            ):
                try:
                    torch.library.register_fake(
                        "muse_sm70::muse_qpn2_gemm_out",
                        lambda *args, **kwargs: None,
                    )
                except Exception:
                    pass
                try:
                    import vllm._sm70_ops as _sm70_ops_mod

                    _orig_qpn2_op = _sm70_ops_mod.nvfp4_qpn2_gemm_sm70_out
                    # (k, n) -> (tile_columns, split_k, nacc, prefetch)
                    _muse_qpn2_cfg = {
                        (6656, 9984): (32, 16, 1, False),
                        (9984, 6656): (32, 12, 1, False),
                        (6656, 2048): (32, 32, 1, False),
                        (6656, 128): (16, 32, 2, True),
                        (2048, 6656): (32, 8, 2, True),
                        (6656, 101024): (32, 8, 1, False),
                    }

                    def _muse_qpn2_gemm_out(
                        out,
                        input,
                        codes,
                        scales,
                        global_scale,
                        split_k,
                        accumulator_chains,
                        native_policy=(),
                    ):
                        try:
                            if (
                                out.dtype == torch.float16
                                and input.dtype == torch.float16
                                and codes.dtype == torch.uint8
                                and out.dim() == 2
                                and input.dim() == 2
                                and out.is_contiguous()
                                and input.is_contiguous()
                                and codes.is_contiguous()
                                and scales.is_contiguous()
                                and scales.numel() == codes.numel() // 8
                            ):
                                m = int(input.shape[0])
                                k = int(input.shape[1])
                                n = int(out.shape[1])
                                cfg = _muse_qpn2_cfg.get((k, n))
                                if cfg is not None and 1 <= m <= 8:
                                    tc, sk, nacc, pf = cfg
                                    if (n % tc == 0) and ((k // 16) % sk == 0):
                                        _custom_qpn2_op(
                                            out,
                                            input,
                                            codes,
                                            scales,
                                            float(global_scale),
                                            tc,
                                            sk,
                                            nacc,
                                            pf,
                                        )
                                        return
                        except Exception:
                            import sys as _sys
                            import traceback as _tb

                            _tb.print_exc(file=_sys.stderr)
                        if native_policy:
                            return _orig_qpn2_op(
                                out,
                                input,
                                codes,
                                scales,
                                global_scale,
                                split_k,
                                accumulator_chains,
                                native_policy,
                            )
                        return _orig_qpn2_op(
                            out,
                            input,
                            codes,
                            scales,
                            global_scale,
                            split_k,
                            accumulator_chains,
                        )

                    _sm70_ops_mod.nvfp4_qpn2_gemm_sm70_out = _muse_qpn2_gemm_out
                except Exception:
                    import sys as _sys
                    import traceback as _tb

                    _tb.print_exc(file=_sys.stderr)

            if (
                _custom_qkv_gate_op is not None
                and os.environ.get("MUSE_VLLM_FUSED_QKV_GATE", "1") == "1"
            ):
                try:
                    torch.library.register_fake(
                        "muse_sm70::muse_qkv_gate_out",
                        lambda *args, **kwargs: None,
                    )
                except Exception:
                    pass
                try:
                    from vllm.model_executor.layers.quantization import (
                        sm70_turbomind as _sm70_tm2,
                    )

                    _qkv_gate_schema = (
                        "(Tensor(a!) q_out, Tensor(b!) k_out, Tensor(c!) v_out, "
                        "Tensor(d!) g_out, Tensor x, Tensor q_codes, "
                        "Tensor q_scales, float q_gs, Tensor k_codes, "
                        "Tensor k_scales, float k_gs, Tensor v_codes, "
                        "Tensor v_scales, float v_gs, Tensor g_codes, "
                        "Tensor g_scales, float g_gs) -> ()"
                    )
                    try:
                        _muse_dispatch_lib = torch.library.Library(
                            "muse_dispatch", "DEF"
                        )
                        _muse_dispatch_lib.define("qkv_gate" + _qkv_gate_schema)
                    except Exception:
                        _muse_dispatch_lib = None

                    def _qkv_gate_dispatch_impl(
                        q_out,
                        k_out,
                        v_out,
                        g_out,
                        x,
                        q_codes,
                        q_scales,
                        q_gs,
                        k_codes,
                        k_scales,
                        k_gs,
                        v_codes,
                        v_scales,
                        v_gs,
                        g_codes,
                        g_scales,
                        g_gs,
                    ):
                        m = int(x.shape[0])
                        ok_fused = (
                            _custom_qkv_gate_op is not None
                            and 1 <= m <= 8
                            and x.dtype == torch.float16
                            and x.is_contiguous()
                            and q_out.is_contiguous()
                            and k_out.is_contiguous()
                            and v_out.is_contiguous()
                            and g_out.is_contiguous()
                            and q_codes.dtype == torch.uint8
                            and q_codes.is_contiguous()
                            and q_scales.is_contiguous()
                            and k_codes.is_contiguous()
                            and k_scales.is_contiguous()
                            and v_codes.is_contiguous()
                            and v_scales.is_contiguous()
                            and g_codes.is_contiguous()
                            and g_scales.is_contiguous()
                            and q_scales.numel() * 8 == q_codes.numel()
                            and k_scales.numel() * 8 == k_codes.numel()
                            and v_scales.numel() * 8 == v_codes.numel()
                            and g_scales.numel() * 8 == g_codes.numel()
                        )
                        if ok_fused:
                            try:
                                _custom_qkv_gate_op(
                                    q_out,
                                    k_out,
                                    v_out,
                                    g_out,
                                    x,
                                    q_codes,
                                    q_scales,
                                    float(q_gs),
                                    k_codes,
                                    k_scales,
                                    float(k_gs),
                                    v_codes,
                                    v_scales,
                                    float(v_gs),
                                    g_codes,
                                    g_scales,
                                    float(g_gs),
                                    16,
                                    1,
                                    False,
                                )
                                return
                            except Exception:
                                import sys as _sys
                                import traceback as _tb

                                _tb.print_exc(file=_sys.stderr)
                        # Fallback: engine dispatch per projection (prefill etc.)
                        from vllm.model_executor.kernels.linear.qpn.nvfp4 import (
                            _qpn2_config as _cfg2,
                        )
                        from vllm.model_executor.layers.quantization.utils import (
                            sm70_nvfp4_native as _nat,
                        )

                        kx = int(x.shape[1])
                        xx = x if x.is_contiguous() else x.contiguous()
                        for out, codes, scales, gs in (
                            (q_out, q_codes, q_scales, float(q_gs)),
                            (k_out, k_codes, k_scales, float(k_gs)),
                            (v_out, v_codes, v_scales, float(v_gs)),
                            (g_out, g_codes, g_scales, float(g_gs)),
                        ):
                            sk, nacc = _cfg2(kx, int(out.shape[1]), False)
                            _nat._dispatch(
                                out, xx, codes, scales, gs, sk, nacc, False, None
                            )

                    if _muse_dispatch_lib is not None:
                        _muse_dispatch_lib.impl(
                            "qkv_gate", _qkv_gate_dispatch_impl, "CUDA"
                        )
                        _muse_dispatch_lib._register_fake(
                            "qkv_gate", lambda *args, **kwargs: None
                        )
                    _orig_attn_forward = mg.MuseGlimmerTextAttention.forward

                    def _muse_attn_forward_fused(
                        self,
                        hidden_states,
                        position_embeddings=None,
                        attention_mask=None,
                        cache=None,
                        **kwargs,
                    ):
                        if "past_key_values" in kwargs:
                            cache = kwargs.pop("past_key_values")
                        try:
                            if (
                                isinstance(hidden_states, torch.Tensor)
                                and hidden_states.dtype == torch.float16
                                and hidden_states.dim() >= 2
                                and hidden_states.shape[-1] == 6656
                            ):
                                x2 = hidden_states.reshape(
                                    -1, hidden_states.shape[-1]
                                )
                                if True:
                                    projs = (
                                        self.q_proj,
                                        self.k_proj,
                                        self.v_proj,
                                        self.gate_proj,
                                    )
                                    sts = []
                                    ok = True
                                    for p in projs:
                                        st = getattr(p, _sm70_tm2.STATE_ATTR, None)
                                        if (
                                            st is None
                                            or getattr(st, "op_kind", None)
                                            != "nvfp4_qpn2_dense"
                                            or not getattr(
                                                p, "sm70_nvfp4_qpn2_native", False
                                            )
                                            or getattr(p, "bias", None) is not None
                                            or not st.weight.is_contiguous()
                                            or not st.scales.is_contiguous()
                                        ):
                                            ok = False
                                            break
                                        sts.append(st)
                                    if ok:
                                        input_shape = hidden_states.shape[:-1]
                                        hidden_shape = (
                                            *input_shape,
                                            -1,
                                            self.head_dim,
                                        )
                                        nq = int(
                                            self.q_proj.output_size_per_partition
                                        )
                                        nk = int(
                                            self.k_proj.output_size_per_partition
                                        )
                                        nv = int(
                                            self.v_proj.output_size_per_partition
                                        )
                                        ng = int(
                                            self.gate_proj.output_size_per_partition
                                        )
                                        tdim = x2.shape[0]
                                        q_out = torch.empty(
                                            (tdim, nq),
                                            dtype=hidden_states.dtype,
                                            device=hidden_states.device,
                                        )
                                        k_out = torch.empty(
                                            (tdim, nk),
                                            dtype=hidden_states.dtype,
                                            device=hidden_states.device,
                                        )
                                        v_out = torch.empty(
                                            (tdim, nv),
                                            dtype=hidden_states.dtype,
                                            device=hidden_states.device,
                                        )
                                        g_out = torch.empty(
                                            (tdim, ng),
                                            dtype=hidden_states.dtype,
                                            device=hidden_states.device,
                                        )
                                        torch.ops.muse_dispatch.qkv_gate(
                                            q_out,
                                            k_out,
                                            v_out,
                                            g_out,
                                            x2,
                                            sts[0].weight,
                                            sts[0].scales,
                                            float(sts[0].global_scale),
                                            sts[1].weight,
                                            sts[1].scales,
                                            float(sts[1].global_scale),
                                            sts[2].weight,
                                            sts[2].scales,
                                            float(sts[2].global_scale),
                                            sts[3].weight,
                                            sts[3].scales,
                                            float(sts[3].global_scale),
                                        )
                                        query_states = q_out.view(
                                            hidden_shape
                                        ).transpose(1, 2)
                                        key_states = k_out.view(
                                            hidden_shape
                                        ).transpose(1, 2)
                                        value_states = v_out.view(
                                            hidden_shape
                                        ).transpose(1, 2)
                                        gate_hidden = g_out.reshape(
                                            *input_shape, ng
                                        )
                                        query_states = (
                                            self.qk_norm(query_states)
                                            * self.qk_scale_factor
                                        )
                                        key_states = self.qk_norm(key_states)
                                        if position_embeddings is not None:
                                            cos, sin = position_embeddings
                                            query_states, key_states = (
                                                mg.apply_rotary_pos_emb(
                                                    query_states,
                                                    key_states,
                                                    cos,
                                                    sin,
                                                )
                                            )
                                        if cache is not None:
                                            key_states, value_states = cache.update(
                                                key_states,
                                                value_states,
                                                self.layer_idx,
                                                kwargs=kwargs,
                                            )
                                        attention_interface = (
                                            mg.ALL_ATTENTION_FUNCTIONS.get_interface(
                                                self.config._attn_implementation,
                                                mg.eager_attention_forward,
                                            )
                                        )
                                        attn_output, attn_weights = (
                                            attention_interface(
                                                self,
                                                query_states,
                                                key_states,
                                                value_states,
                                                attention_mask,
                                                dropout=self.attention_dropout
                                                if self.training
                                                else 0.0,
                                                scaling=self.scaling,
                                                sliding_window=self.sliding_window,
                                                **kwargs,
                                            )
                                        )
                                        attn_output = attn_output.reshape(
                                            *input_shape, -1
                                        ).contiguous()
                                        attn_output = attn_output * torch.sigmoid(
                                            gate_hidden
                                        )
                                        attn_output = self.o_proj(attn_output)
                                        return attn_output, attn_weights
                        except Exception:
                            import sys as _sys
                            import traceback as _tb

                            _tb.print_exc(file=_sys.stderr)
                        return _orig_attn_forward(
                            self,
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            cache=cache,
                            **kwargs,
                        )

                    mg.MuseGlimmerTextAttention.forward = _muse_attn_forward_fused
                except Exception:
                    import sys as _sys
                    import traceback as _tb

                    _tb.print_exc(file=_sys.stderr)

            if (
                _custom_mlp_op is not None
                and _muse_dispatch_lib is not None
                and os.environ.get("MUSE_VLLM_FUSED_MLP", "1") == "1"
            ):
                try:
                    _mlp_schema = (
                        "(Tensor(a!) out, Tensor x, Tensor g_codes, "
                        "Tensor g_scales, float g_gs, Tensor u_codes, "
                        "Tensor u_scales, float u_gs) -> ()"
                    )
                    _muse_dispatch_lib.define("mlp_gate_up_silu" + _mlp_schema)

                    def _mlp_gate_up_dispatch_impl(
                        out,
                        x,
                        g_codes,
                        g_scales,
                        g_gs,
                        u_codes,
                        u_scales,
                        u_gs,
                    ):
                        m = int(x.shape[0])
                        ok_fused = (
                            _custom_mlp_op is not None
                            and 1 <= m <= 8
                            and x.dtype == torch.float16
                            and x.is_contiguous()
                            and out.is_contiguous()
                            and g_codes.dtype == torch.uint8
                            and g_codes.is_contiguous()
                            and u_codes.is_contiguous()
                            and g_scales.is_contiguous()
                            and u_scales.is_contiguous()
                            and g_scales.numel() * 8 == g_codes.numel()
                            and u_scales.numel() * 8 == u_codes.numel()
                        )
                        if ok_fused:
                            try:
                                _custom_mlp_op(
                                    out,
                                    x,
                                    g_codes,
                                    g_scales,
                                    float(g_gs),
                                    u_codes,
                                    u_scales,
                                    float(u_gs),
                                    16,
                                    1,
                                    False,
                                )
                                return
                            except Exception:
                                import sys as _sys
                                import traceback as _tb

                                _tb.print_exc(file=_sys.stderr)
                        from vllm.model_executor.kernels.linear.qpn.nvfp4 import (
                            _qpn2_config as _cfg2,
                        )
                        from vllm.model_executor.layers.quantization.utils import (
                            sm70_nvfp4_native as _nat,
                        )

                        kx = int(x.shape[1])
                        n = int(out.shape[1])
                        sk, nacc = _cfg2(kx, n, False)
                        gate = torch.empty_like(out)
                        up = torch.empty_like(out)
                        _nat._dispatch(
                            gate, x, g_codes, g_scales, float(g_gs), sk, nacc,
                            False, None,
                        )
                        _nat._dispatch(
                            up, x, u_codes, u_scales, float(u_gs), sk, nacc,
                            False, None,
                        )
                        torch.mul(torch.nn.functional.silu(gate), up, out=out)

                    _muse_dispatch_lib.impl(
                        "mlp_gate_up_silu", _mlp_gate_up_dispatch_impl, "CUDA"
                    )
                    _muse_dispatch_lib._register_fake(
                        "mlp_gate_up_silu", lambda *args, **kwargs: None
                    )
                    _orig_mlp_forward = mg.MuseGlimmerTextMLP.forward

                    def _muse_mlp_forward_fused(self, x):
                        try:
                            if (
                                isinstance(x, torch.Tensor)
                                and x.dtype == torch.float16
                                and x.dim() >= 2
                                and x.shape[-1] == 6656
                                and getattr(
                                    getattr(self, "config", None),
                                    "hidden_activation",
                                    "silu",
                                )
                                == "silu"
                            ):
                                x2 = x.reshape(-1, x.shape[-1])
                                gp = self.gate_proj
                                up = self.up_proj
                                stg = getattr(gp, _sm70_tm2.STATE_ATTR, None)
                                stu = getattr(up, _sm70_tm2.STATE_ATTR, None)
                                if (
                                    stg is not None
                                    and stu is not None
                                    and getattr(stg, "op_kind", None)
                                    == "nvfp4_qpn2_dense"
                                    and getattr(stu, "op_kind", None)
                                    == "nvfp4_qpn2_dense"
                                    and getattr(gp, "sm70_nvfp4_qpn2_native", False)
                                    and getattr(up, "sm70_nvfp4_qpn2_native", False)
                                    and getattr(gp, "bias", None) is None
                                    and getattr(up, "bias", None) is None
                                    and stg.weight.is_contiguous()
                                    and stg.scales.is_contiguous()
                                    and stu.weight.is_contiguous()
                                    and stu.scales.is_contiguous()
                                ):
                                    ng = int(gp.output_size_per_partition)
                                    nu = int(up.output_size_per_partition)
                                    if ng == nu:
                                        tdim = x2.shape[0]
                                        out = torch.empty(
                                            (tdim, ng),
                                            dtype=x.dtype,
                                            device=x.device,
                                        )
                                        torch.ops.muse_dispatch.mlp_gate_up_silu(
                                            out,
                                            x2,
                                            stg.weight,
                                            stg.scales,
                                            float(stg.global_scale),
                                            stu.weight,
                                            stu.scales,
                                            float(stu.global_scale),
                                        )
                                        hidden = out.reshape(*x.shape[:-1], ng)
                                        return self.down_proj(hidden)
                        except Exception:
                            import sys as _sys
                            import traceback as _tb

                            _tb.print_exc(file=_sys.stderr)
                        return _orig_mlp_forward(self, x)

                    mg.MuseGlimmerTextMLP.forward = _muse_mlp_forward_fused
                except Exception:
                    import sys as _sys
                    import traceback as _tb

                    _tb.print_exc(file=_sys.stderr)

            # Kernel-lab debug probe: log one shape signature per decode
            # attention call site when MUSE_ATTN_DEBUG=1.
            if os.environ.get("MUSE_ATTN_DEBUG") == "1":
                import vllm.v1.attention.backends.flash_v100.decode as _fvd

                _orig_decode_call = _fvd.DecodeExecutor._call_flash_attn_decode_paged
                _debug_seen = set()

                def _muse_debug_decode_call(
                    self,
                    query,
                    key_cache,
                    value_cache,
                    block_table,
                    seq_lens,
                    *,
                    softmax_scale,
                    out,
                    kv_cache_dtype,
                    k_scale,
                    v_scale,
                    window_size=(-1, -1),
                    max_seq_len_hint=None,
                    workspace_seq_capacity_hint=None,
                    active_num_partitions=None,
                    partition_size_hint=None,
                    anchor_lens=None,
                    anchored_window=0,
                    record=None,
                ):
                    sig = (
                        tuple(query.shape),
                        query.stride(),
                        tuple(key_cache.shape),
                        key_cache.stride(),
                        tuple(value_cache.shape),
                        tuple(block_table.shape),
                        tuple(seq_lens.shape),
                        tuple(window_size),
                        kv_cache_dtype,
                        str(key_cache.dtype),
                        str(value_cache.dtype),
                        round(float(softmax_scale), 6),
                        anchor_lens is not None,
                        anchored_window,
                        partition_size_hint,
                        tuple(out.shape),
                        out.stride(),
                        (
                            -1
                            if torch.cuda.is_current_stream_capturing()
                            else (
                                int(seq_lens[0].item())
                                if seq_lens.numel()
                                else -1
                            )
                        ),
                    )
                    if sig not in _debug_seen:
                        _debug_seen.add(sig)
                        print("MUSE_ATTN_DEBUG", sig, flush=True)
                    kwargs = {}
                    if record is not None:
                        kwargs["record"] = record
                    return _orig_decode_call(
                        self,
                        query,
                        key_cache,
                        value_cache,
                        block_table,
                        seq_lens,
                        softmax_scale=softmax_scale,
                        out=out,
                        kv_cache_dtype=kv_cache_dtype,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        window_size=window_size,
                        max_seq_len_hint=max_seq_len_hint,
                        workspace_seq_capacity_hint=workspace_seq_capacity_hint,
                        active_num_partitions=active_num_partitions,
                        partition_size_hint=partition_size_hint,
                        anchor_lens=anchor_lens,
                        anchored_window=anchored_window,
                        **kwargs,
                    )

                _fvd.DecodeExecutor._call_flash_attn_decode_paged = (
                    _muse_debug_decode_call
                )
        except Exception:
            import sys
            import traceback

            traceback.print_exc(file=sys.stderr)
    except Exception:
        import sys
        import traceback
        traceback.print_exc(file=sys.stderr)
