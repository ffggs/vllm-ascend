#!/usr/bin/env python3
"""Single-node PD disaggregation bringup, tuning & 2K/200 benchmark runner for Qwen3.8-27B W8A8C8."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PROXY_PULL = "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
PROXY_LAYERWISE = "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"
MODEL_PATH = "/mnt/weight/Qwen3.8-27B-w8a8c8"
VLLM_ASCEND_DIR = Path("/vllm-workspace/vllm-ascend")
CUSTOM_OPP = "/opt/flashinfer_vendors/flashinfer_quant_flash_attn_int8:/opt/flashinfer_vendors/flashinfer_quant_flash_attn_int8_metadata"


def mooncake_lib_dir() -> str:
    try:
        import mooncake  # type: ignore

        p = Path(mooncake.__file__).resolve().parent
        for cand in (p / "lib", p, p.parent):
            if cand.is_dir() and any(cand.glob("libmooncake*")):
                return str(cand)
    except Exception:
        pass
    return "/usr/local/python3.12.13/lib/python3.12/site-packages/mooncake"


def base_env(visible_devices: str, hccl_base_port: int = 61000) -> dict[str, str]:
    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = visible_devices
    env["HCCL_IF_BASE_PORT"] = str(hccl_base_port)
    old_opp = env.get("ASCEND_CUSTOM_OPP_PATH", "")
    env["ASCEND_CUSTOM_OPP_PATH"] = f"{CUSTOM_OPP}:{old_opp}" if old_opp else CUSTOM_OPP
    mlib = mooncake_lib_dir()
    old_ld = env.get("LD_LIBRARY_PATH", "")
    if mlib and mlib not in old_ld:
        env["LD_LIBRARY_PATH"] = f"{mlib}:{old_ld}" if old_ld else mlib
    env["VLLM_USE_MODELSCOPE"] = "True"
    env["HCCL_BUFFSIZE"] = "512"
    env["HCCL_OP_EXPANSION_MODE"] = "AIV"
    env["HCCL_DETERMINISTIC"] = "true"
    env["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    env["VLLM_MOONCAKE_CONNECTOR_TIMEOUT"] = "1800"
    env["VLLM_RPC_TIMEOUT"] = "3600000"
    env["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "30000"
    env["OMP_PROC_BIND"] = "false"
    env["OMP_NUM_THREADS"] = "1"
    return env


def build_vllm_cmd(
    role: str,
    tp_size: int,
    port: int,
    kv_port: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    mtp_k: int,
    use_layerwise: bool,
    enforce_eager: bool,
    max_model_len: int,
    gpu_mem_util: float,
    max_cudagraph_capture_size: int | None,
) -> list[str]:
    kv_role = "kv_producer" if role == "prefill" else "kv_consumer"
    engine_id = "0" if role == "prefill" else "1"
    kv_cfg = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_buffer_device": "npu",
        "kv_role": kv_role,
        "kv_port": str(kv_port),
        "engine_id": engine_id,
        "kv_connector_extra_config": {
            "use_ascend_direct": True,
            "use_layerwise": use_layerwise,
            "prefill": {"dp_size": 1, "tp_size": tp_size},
            "decode": {"dp_size": 1, "tp_size": tp_size},
        },
    }
    cmd = [
        "vllm",
        "serve",
        MODEL_PATH,
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--enable-prompt-tokens-details",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--data-parallel-size", "1",
        "--tensor-parallel-size", str(tp_size),
        "--quantization", "ascend",
        "--kv-cache-dtype", "int8",
        "--served-model-name", "qwen3.8",
        "--max-num-seqs", str(max_num_seqs),
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--trust-remote-code",
        "--dtype", "bfloat16",
        "--reasoning-parser", "qwen3",
        "--mm-processor-cache-gb", "0",
        "--mm-encoder-tp-mode", "data",
        "--mm-processor-cache-type", "shm",
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--no-enable-prefix-caching",
        "--kv-transfer-config", json.dumps(kv_cfg),
        "--additional-config", '{"enable_cpu_binding":true}',
    ]
    if mtp_k > 0:
        cmd.extend(["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": mtp_k})])
    if enforce_eager:
        cmd.append("--enforce-eager")
    else:
        cc: dict = {"cudagraph_mode": "FULL_DECODE_ONLY"}
        if max_cudagraph_capture_size is not None:
            cc["max_cudagraph_capture_size"] = max_cudagraph_capture_size
        cmd.extend(["--compilation-config", json.dumps(cc)])
    return cmd


def wait_http(url: str, proc: subprocess.Popen, name: str, timeout_s: int = 480) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"[{name}] exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    print(f"  [{name}] READY in {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"[{name}] timed out after {timeout_s}s")


def stop_proc(proc: subprocess.Popen | None, name: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    for _ in range(15):
        if proc.poll() is not None:
            break
        time.sleep(1)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    print(f"  [{name}] stopped", flush=True)


def check_sanity(proxy_url: str) -> dict:
    req_body = json.dumps({
        "model": "qwen3.8",
        "prompt": "Explain what TCP three-way handshake is in two sentences.",
        "max_tokens": 32,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{proxy_url}/v1/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = (time.perf_counter() - t0) * 1000.0
    txt = data["choices"][0]["text"]
    print(f"  [SANITY] OK in {dt:.1f}ms | text={txt[:100]!r}", flush=True)
    return {"latency_ms": round(dt, 1), "text": txt, "usage": data.get("usage")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--topo", choices=["2p2d", "4p4d"], required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prefill-npus", default=None)
    p.add_argument("--decode-npus", default=None)
    p.add_argument("--prefill-port", type=int, default=8200)
    p.add_argument("--decode-port", type=int, default=8201)
    p.add_argument("--proxy-port", type=int, default=8210)
    p.add_argument("--prefill-kv-port", type=int, default=30200)
    p.add_argument("--decode-kv-port", type=int, default=30300)
    p.add_argument("--prefill-max-batched-tokens", type=int, default=8192)
    p.add_argument("--decode-max-batched-tokens", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--mtp-k", type=int, default=4)
    p.add_argument("--prefill-eager", action="store_true")
    p.add_argument("--use-layerwise", action="store_true")
    p.add_argument("--max-cudagraph-capture-size", type=int, default=None)
    p.add_argument("--proxy-workers", type=int, default=1)
    p.add_argument("--concurrencies", type=int, nargs="+", default=[32])
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    tp_size = 2 if args.topo == "2p2d" else 4
    p_npus = args.prefill_npus or ("8,9" if args.topo == "2p2d" else "8,9,10,11")
    d_npus = args.decode_npus or ("10,11" if args.topo == "2p2d" else "12,13,14,15")

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rev = subprocess.check_output(
        ["git", "-C", str(VLLM_ASCEND_DIR), "rev-parse", "HEAD"], text=True
    ).strip()

    p_cmd = build_vllm_cmd(
        "prefill", tp_size, args.prefill_port, args.prefill_kv_port,
        args.prefill_max_batched_tokens, args.max_num_seqs, args.mtp_k,
        args.use_layerwise, args.prefill_eager, args.max_model_len,
        args.gpu_memory_utilization, None,
    )
    d_cmd = build_vllm_cmd(
        "decode", tp_size, args.decode_port, args.decode_kv_port,
        args.decode_max_batched_tokens, args.max_num_seqs, args.mtp_k,
        args.use_layerwise, False, args.max_model_len,
        args.gpu_memory_utilization, args.max_cudagraph_capture_size,
    )
    proxy_script = PROXY_LAYERWISE if args.use_layerwise else PROXY_PULL
    proxy_cmd = [
        sys.executable, proxy_script,
        "--host", "127.0.0.1",
        "--port", str(args.proxy_port),
        "--workers", str(args.proxy_workers),
        "--prefiller-hosts", "127.0.0.1",
        "--prefiller-ports", str(args.prefill_port),
        "--decoder-hosts", "127.0.0.1",
        "--decoder-ports", str(args.decode_port),
    ]

    meta = {
        "topo": args.topo,
        "tag": args.tag,
        "git_rev": rev,
        "prefill_npus": p_npus,
        "decode_npus": d_npus,
        "prefill_max_batched_tokens": args.prefill_max_batched_tokens,
        "decode_max_batched_tokens": args.decode_max_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "max_model_len": args.max_model_len,
        "mtp_k": args.mtp_k,
        "prefill_eager": args.prefill_eager,
        "use_layerwise": args.use_layerwise,
        "max_cudagraph_capture_size": args.max_cudagraph_capture_size,
        "concurrencies": args.concurrencies,
        "p_cmd": p_cmd,
        "d_cmd": d_cmd,
        "proxy_cmd": proxy_cmd,
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n================ PD {args.topo} [{args.tag}] rev={rev[:12]} P={p_npus} D={d_npus} ================", flush=True)

    p_proc = d_proc = proxy_proc = None
    try:
        with open(out_dir / "prefill.log", "wb") as plf:
            p_proc = subprocess.Popen(p_cmd, env=base_env(p_npus, 61000), stdout=plf, stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(5)
        with open(out_dir / "decode.log", "wb") as dlf:
            d_proc = subprocess.Popen(d_cmd, env=base_env(d_npus, 62000), stdout=dlf, stderr=subprocess.STDOUT, start_new_session=True)

        wait_http(f"http://127.0.0.1:{args.prefill_port}/health", p_proc, "prefill")
        wait_http(f"http://127.0.0.1:{args.decode_port}/health", d_proc, "decode")

        with open(out_dir / "proxy.log", "wb") as xlf:
            proxy_proc = subprocess.Popen(proxy_cmd, stdout=xlf, stderr=subprocess.STDOUT, start_new_session=True)
        wait_http(f"http://127.0.0.1:{args.proxy_port}/healthcheck", proxy_proc, "proxy", timeout_s=60)

        sanity = check_sanity(f"http://127.0.0.1:{args.proxy_port}")
        results = {"meta": meta, "sanity": sanity, "benchmarks": {}}

        for c in args.concurrencies:
            print(f"\n  [2K/200 PD {args.topo} {args.tag}] Running C={c}...", flush=True)
            bj = out_dir / f"bench_2k200_c{c}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "bench_2k200.py"),
                    "--base-url", f"http://127.0.0.1:{args.proxy_port}",
                    "--concurrency", str(c),
                    "--repeats", str(args.repeats),
                    "--out-json", str(bj),
                ],
                check=True,
            )
            results["benchmarks"][f"c{c}"] = json.loads(bj.read_text())

        (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\n=== SUMMARY ===", flush=True)
        for ck, bv in results["benchmarks"].items():
            print(f"  {args.topo}/{args.tag} {ck}: {json.dumps(bv['median'])}", flush=True)
    finally:
        stop_proc(proxy_proc, "proxy")
        stop_proc(d_proc, "decode")
        stop_proc(p_proc, "prefill")
        time.sleep(3)


if __name__ == "__main__":
    main()
