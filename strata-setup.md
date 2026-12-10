# Strata local inference setup

- Engine: `strata serve` (HIP/ROCm, AMD Navi32 GPU), control plane on port **8080**.
- Served model: Qwen 35B-A3B — checkpoint `qwen4-35b-a3b-gsq-rco-iq3_xxs` (name carries the quant/engine tags; IQ3-class quant, ~99.6% BF16 equivalent).
- Owner does not use the `…-compact` build (separate loop-adapter model, `--loop-passes 2`, drafting off); it stays unloaded. Pi's models.json lists both ids; requests naming `-compact` are served by the loaded gsq checkpoint.
- Runtime flags that matter: MTP speculative decoding `--spec 4 --spec-min-p 0.5` (~78% draft acceptance), chunked prefill 4096, KV `k8v4`, expert cache auto (~99% hit rate), conversation/prefix cache 4 GiB, max-context 262144, vram-reserve 2048 MiB.
- Server config defaults: thinking=on, effort=high; Pi sessions override with PI_REASONING_LEVEL=off.
- Quant ladder reference (Netsphere plate 120, Dec 2026): cliff at IQ2 — long-context/MBPP/MMLU degrade below it; GSM8K and short agentic jobs barely move until ~IQ1. Q4_K_M (~35 GB) is a safe floor if more fidelity is wanted.
