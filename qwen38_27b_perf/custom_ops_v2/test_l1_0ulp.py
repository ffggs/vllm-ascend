#!/usr/bin/env python3
"""Strict 0-ULP L1 correctness and microbenchmark test for custom AscendC ops on A3."""

if __name__ == "__main__":
    import time
    import torch
    import torch_npu
    from vllm_ascend.utils import enable_custom_op
    from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu

    enable_custom_op()
    torch.npu.set_device(0)


    def bench(fn, iters=40, warm=10):
        for _ in range(warm):
            fn()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        return (time.perf_counter() - t0) * 1e6 / iters


    print("=== 1. swiglu_bf16_dynamic_quant ===")
    for M, H in [(1, 8704), (17, 8704), (65, 8704), (160, 8704), (320, 8704), (16384, 8704), (80, 17408), (160, 17408), (16384, 17408)]:
        torch.manual_seed(M + H)
        x = torch.randn(M, H, device="npu", dtype=torch.bfloat16) * 2.5
        q_ref, s_ref = torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(x), dst_type=torch.int8)
        q, s = torch.ops._C_ascend.swiglu_bf16_dynamic_quant(x)
        q_eq = torch.equal(q, q_ref)
        s_eq = torch.equal(s, s_ref)
        q_mis = (q != q_ref).sum().item()
        s_max = (s - s_ref).abs().max().item()
        iters = 10 if M >= 8192 else 40
        t_ref = bench(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(x), dst_type=torch.int8), iters=iters)
        t_opt = bench(lambda: torch.ops._C_ascend.swiglu_bf16_dynamic_quant(x), iters=iters)
        print(
            f"  M={M:5d} H={H:5d} | 0-ULP q={q_eq} (mis={q_mis}) s={s_eq} (s_max={s_max:.2e}) | "
            f"ref={t_ref:7.1f}us opt={t_opt:7.1f}us speedup={t_ref/t_opt:.2f}x save_65L={(t_ref-t_opt)*65/1000:+.2f}ms",
            flush=True,
        )

    print("\n=== 2. gated_rmsnorm_bf16_dynamic_quant ===")
    for w_dtype in [torch.float32, torch.bfloat16]:
        print(f"  -- weight dtype={w_dtype} --")
        for M, nH in [(1, 12), (17, 12), (160, 12), (320, 12), (1435, 12), (16384, 12), (80, 24), (160, 24), (16384, 24)]:
            torch.manual_seed(M * 100 + nH)
            x = torch.randn(M, nH, 128, device="npu", dtype=torch.bfloat16) * 2.0
            z = torch.randn(M, nH, 128, device="npu", dtype=torch.bfloat16) * 2.0
            w = torch.randn(128, device="npu", dtype=w_dtype) * 0.5 + 1.0
            eps = 1e-6

            def ref_fn():
                y, _, _ = layer_norm_fwd_npu(
                    x.reshape(-1, 128), w, None, eps, z=z.reshape(-1, 128),
                    norm_before_gate=True, is_rms_norm=True, activation="swish",
                )
                return torch_npu.npu_dynamic_quant(y.reshape(M, nH * 128), dst_type=torch.int8)

            q_ref, s_ref = ref_fn()
            q, s = torch.ops._C_ascend.gated_rmsnorm_bf16_dynamic_quant(x, z, w, eps)
            q_eq = torch.equal(q, q_ref)
            s_eq = torch.equal(s, s_ref)
            q_mis = (q != q_ref).sum().item()
            s_max = (s - s_ref).abs().max().item()
            iters = 10 if M >= 8192 else 40
            t_ref = bench(ref_fn, iters=iters)
            t_opt = bench(lambda: torch.ops._C_ascend.gated_rmsnorm_bf16_dynamic_quant(x, z, w, eps), iters=iters)
            print(
                f"  M={M:5d} H={nH:2d} | 0-ULP q={q_eq} (mis={q_mis}) s={s_eq} (s_max={s_max:.2e}) | "
                f"ref={t_ref:7.1f}us opt={t_opt:7.1f}us speedup={t_ref/t_opt:.2f}x save_48L={(t_ref-t_opt)*48/1000:+.2f}ms",
                flush=True,
            )

    print("\n=== 3. add_rms_norm_bf16_dynamic_quant ===")
    for M in [1, 17, 65, 160, 320, 1435, 16384]:
        D = 5120
        torch.manual_seed(M + 77)
        x1 = torch.randn(M, D, device="npu", dtype=torch.bfloat16) * 2.0
        x2 = torch.randn(M, D, device="npu", dtype=torch.bfloat16) * 2.0
        g = torch.randn(D, device="npu", dtype=torch.bfloat16) * 0.5 + 1.0
        eps = 1e-6

        def ref_fn():
            y_bf16, _, x_out = torch_npu.npu_add_rms_norm(x1, x2, g, eps)
            q_r, s_r = torch_npu.npu_dynamic_quant(y_bf16, dst_type=torch.int8)
            return q_r, s_r, x_out

        q_ref, s_ref, xo_ref = ref_fn()
        q, s, xo = torch.ops._C_ascend.add_rms_norm_bf16_dynamic_quant(x1, x2, g, eps)
        q_eq = torch.equal(q, q_ref)
        s_eq = torch.equal(s, s_ref)
        xo_eq = torch.equal(xo, xo_ref)
        q_mis = (q != q_ref).sum().item()
        s_max = (s - s_ref).abs().max().item()
        iters = 10 if M >= 8192 else 40
        t_ref = bench(ref_fn, iters=iters)
        t_opt = bench(lambda: torch.ops._C_ascend.add_rms_norm_bf16_dynamic_quant(x1, x2, g, eps), iters=iters)
        print(
            f"  M={M:5d} D={D:4d} | 0-ULP q={q_eq} (mis={q_mis}) s={s_eq} (s_max={s_max:.2e}) x_out={xo_eq} | "
            f"ref={t_ref:7.1f}us opt={t_opt:7.1f}us speedup={t_ref/t_opt:.2f}x save_48L={(t_ref-t_opt)*48/1000:+.2f}ms",
            flush=True,
        )
