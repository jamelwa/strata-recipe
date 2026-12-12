# Strata local inference setup (RX 7800 XT 16 GB · `gfx1101`)

Verified `2026-12-12` baseline on Arch Linux (`RX 7800 XT 16 GB`, `Ryzen 7 7800X3D`, `30 GiB` usable RAM).

## Stack & Model
- **Engine:** `strata serve` (`v0.2.29` / engine `0.1.76`, HIP/ROCm), control plane on port **8080**.
- **Model:** `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` (`IQ3_XXS`, `~99.6%` BF16 equivalent, `15.54 GB` trunk + `11.52 GB` `PLE-Q4`, zero runtime `cvec` decode penalty).
- **Drafter:** `incoai/Qwen4-35B-A3B-DFlash2` (`rev c5a9152`), packed with `tools/dflash2_pack.py --q4_0 --q4_0-selector` to `222,655,488` bytes (`SHA-256: 6c783393d76cbcc15551bfb374c65b814a49d41d181b92d41723b3016cc2d980`).
  - Uses `"drafting": "manual"` to bypass Strata's AMD UI gate on the GGUF engine (`strata`).
  - Flags: `--draft dflash2 --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35` (skips loading the `498 MB` MTP layer, freeing `~380 MiB` VRAM for the expert cache).
- **Vision:** CPU sidecar (`strata-vision` + `mmproj-BF16.gguf`, `gpu: false`, `threads: 8`) — `0 MiB` VRAM, `~7.7 s` image read, zero text speed regression.
- **Unloaded:** `…-compact` (`--loop-passes 2`, drafting off) stays unloaded.

## Critical Runtime & OS Tuning
- **`--kv int8` (instead of `k8v4`):** Unlocks RDNA3 (`gfx11`) WMMA matrix-core QSA prompt attention + fused gate epilogue (`qsa attn` drops `14.8×` from `10.25 s` → `0.69 s` on 20K prompts) while improving V-cache precision.
- **Context & caches:** `--max-context 262144`, `--kv-resident 32768`, `--prefill 8192`, `--vram-reserve-mib 1536`, `--conversation-cache-mib 6144`, `--conversation-cache-min-free-mib 1536`, `--expert-cache auto` (`8,934` resident experts, `~99.7%` hit rate).
- **HIP env (`systemd/strata-qwen4.service`):**
  - `STRATA_HIP_VMM=0`
  - `STRATA_ENGINE_NICE=0`
  - `STRATA_HC_Q8=0` (fixes RDNA3 reasoning degradation `#8345` at zero speed cost)
  - `STRATA_HIPBLASLT_TUNING` (86-row accuracy-gated `gfx1101` table for `T=4096+8192`)
- **Anti-loop sampling:** `temperature: 0.6`, `top_p: 0.95`, `top_k: 20`, `min_p: 0.0`, `presence_penalty: 1.0`, `repetition_penalty: 1.05`, `penalty_last_n: 256`.
- **Host headroom:** BIOS UMA shrunk `4 GB` → `512 MB` (`30 GiB` usable RAM), display plugged into motherboard iGPU so `strata` owns the RX 7800 XT exclusively (`0 ms` AMDGPU KFD pauses), `powerprofilesctl set performance`, KDE `baloo` and `ollama` disabled.
- **Server defaults:** `thinking=on`, `effort=high`; Pi sessions override reasoning effort as needed.

## Verified Baseline Benchmarks (`2026-12-12`)

| Workload | Prefill / TTFT | Decode | Notes |
|---|---:|---:|---|
| **Cold 20K prompt (`20,042` tok)** | **`6.93 s` (`2,893 tok/s`)** | **`102.5–105.5 tok/s`** | `0.05 s` warm TTFT, `0 ms` pause |
| **Python LRU cache (`512` tok)** | `0.26 s` TTFT | **`203.2 tok/s`** *(greedy)* / **`192.7 tok/s`** *(sampled)* | `~84%` draft acceptance |
| **Async token-bucket (`512` tok)** | `0.26 s` TTFT | **`114.0 tok/s`** | `99.8%` expert hit |
| **VRAM headroom (`16 GB` card)** | — | — | **`1,499 MiB` free** (`8,934` resident experts) |

## Quant Ladder Reference
- Netsphere plate 120 (Dec 2026): sharp quality cliff at `IQ2` — long-context, MBPP, and MMLU degrade below it (`IQ3_XXS` sits right above the cliff and is the 16 GB sweet spot). `Q4_K_M` (`~35 GB`) is the next fidelity tier if more VRAM is available.
