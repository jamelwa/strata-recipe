# Strata local inference setup (RX 7800 XT 16 GB · `gfx1101`)

Verified `2026-12-12` baseline on Arch Linux (`RX 7800 XT 16 GB`, `Ryzen 7 7800X3D`, `30 GiB` usable RAM).

## Stack & Model
- **Engine:** `strata serve` on a side-by-side `gfx1101` build of **Strata PR `#9016`** (`rocktboy1982/pancake-strata` `upstream-pr-1` @ `5d5388e`, compiled with TheRock `7.10.0a20251120` + `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8_BUILD=AUTO`), linking cleanly against stock `0.1.76` runtime `.so` libraries on port **8080**.
- **Model:** `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` (`IQ3_XXS`, `~99.6%` BF16 equivalent, `15.54 GB` trunk + `11.52 GB` `PLE-Q4`, zero runtime `cvec` decode penalty).
- **Drafter:** `incoai/Qwen4-35B-A3B-DFlash2` (`rev c5a9152`), packed with `tools/dflash2_pack.py --q4_0 --q4_0-selector` to `222,655,488` bytes (`SHA-256: 6c783393d76cbcc15551bfb374c65b814a49d41d181b92d41723b3016cc2d980`).
  - Uses `"drafting": "manual"` to bypass Strata's AMD UI gate on the GGUF engine (`strata`).
  - Flags: `--draft dflash2 --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35` (skips loading the `498 MB` MTP layer, freeing `~380 MiB` VRAM for the expert cache).
- **Vision:** CPU sidecar (`strata-vision` + `mmproj-BF16.gguf`, `gpu: false`, `threads: 8`) — `0 MiB` VRAM, `~7.7 s` image read, zero text speed regression.
- **Unloaded:** `…-compact` (`--loop-passes 2`, drafting off) stays unloaded.

## Building PR `#9016` for `gfx1101` (no `sudo`)
```sh
python3 -m venv /tmp/rocm-venv
/tmp/rocm-venv/bin/pip install --index-url https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/ "rocm[libraries,devel]==7.10.0a20251120"
git clone --depth 1 --branch upstream-pr-1 https://github.com/rocktboy1982/pancake-strata.git /tmp/strata-pr9016
ROOT=$(/tmp/rocm-venv/bin/rocm-sdk path --root)
SP=$(dirname "$ROOT")
cmake -S /tmp/strata-pr9016/engine -B /tmp/strata-pr9016/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8_BUILD=AUTO \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DCMAKE_HIP_COMPILER="$ROOT/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROOT" \
  -DCMAKE_PREFIX_PATH="$ROOT;$SP/_rocm_sdk_libraries_gfx110X_dgpu;$SP/_rocm_sdk_core" \
  -DCMAKE_HIP_FLAGS="-isystem $ROOT/include --rocm-path=$ROOT --rocm-device-lib-path=$ROOT/lib/llvm/amdgcn/bitcode"
cmake --build /tmp/strata-pr9016/build --target strata -j 12
cp /tmp/strata-pr9016/build/strata ~/.local/share/strata/components/shapes/q4_lite/engine/0.1.76-linux-x86_64-hip-rx7900/strata-pr9016
```

## Critical Runtime & OS Tuning
- **`--kv int8` (instead of `k8v4`):** Unlocks RDNA3 (`gfx11`) WMMA matrix-core QSA prompt attention + fused gate epilogue (`qsa attn` drops `14.8×` from `10.25 s` → `0.69 s` on 20K prompts) while improving V-cache precision; paired with `-DSTRATA_KV_FP8_BUILD=AUTO` eliminates `gfx11` register spills on int8 KV decode.
- **Context & caches:** `--max-context 262144`, `--kv-resident 32768`, `--prefill 8192`, `--vram-reserve-mib 1536`, `--conversation-cache-mib 6144`, `--conversation-cache-min-free-mib 1536`, `--expert-cache auto` (`~99.5–99.8%` hit rate).
- **HIP & PR `#9016` env (`systemd/strata-qwen4.service`):**
  - Core: `STRATA_HIP_VMM=0`, `STRATA_ENGINE_NICE=0`, `STRATA_HC_Q8=0` (fixes `#8345`), custom 86-row `gfx1101` hipBLASLt table (`STRATA_HIPBLASLT_TUNING`).
  - Exact PR `#9016` switches: `STRATA_GDN_AB_MULTI_EXACT=1`, `STRATA_DF2_COUPLED=1`, `STRATA_CONV_REWRITTEN_TAIL=1`, `STRATA_ARENA_THP_SLACK=1`, `STRATA_TOPK_REG_MIN_BLOCKS_FAST=1`, `STRATA_Q8_INPLACE=1`.
  - Quality-gate-passed PR `#9016` switches: `STRATA_Q4_OPT=1`, `STRATA_PF_BK64_SMALL_TILES=1`, `STRATA_PF_HCDOWN_64=1`, `STRATA_SELECT_F16=1` *(leave `STRATA_DF2_HEAD_Q4` off — it regressed peak code-gen decode)*.
- **Anti-loop sampling:** `temperature: 0.6`, `top_p: 0.95`, `top_k: 20`, `min_p: 0.0`, `presence_penalty: 1.0`, `repetition_penalty: 1.05`, `penalty_last_n: 256`.
- **Host headroom:** BIOS UMA shrunk `4 GB` → `512 MB` (`30 GiB` usable RAM), display plugged into motherboard iGPU so `strata` owns the RX 7800 XT exclusively (`0 ms` AMDGPU KFD pauses), `powerprofilesctl set performance`, KDE `baloo` and `ollama` disabled.
- **Server defaults:** `thinking=on`, `effort=high`; Pi sessions override reasoning effort as needed.

## Verified Baseline Benchmarks (`2026-12-12`)

| Workload | Prefill / TTFT | Decode | Notes |
|---|---:|---:|---|
| **Cold 20K prompt (`20,042` tok)** | **`4.88–5.16 s` (`3,882–4,103 tok/s`)** | **`119.9–131.9 tok/s`** | `0.04 s` warm TTFT, `0 ms` pause |
| **Cold 102K prompt (`101,983` tok)** | **`25.18 s` (`4,060.7 tok/s`)** | **`123.4 tok/s`** | `99.5%` expert hit, `95.4%` KV VRAM hit, `0 ms` pause |
| **Python LRU cache (`512` tok)** | `0.24 s` TTFT | **`206.4 tok/s`** | `79.8%` draft acceptance, `0 ms` pause |
| **Async token-bucket (`512` tok)** | `0.23 s` TTFT | **`131.3 tok/s`** | `0 ms` pause |
| **VRAM headroom (`16 GB` card)** | — | — | **`1,585–1,611 MiB` free** |

## Quant Ladder Reference
- Netsphere plate 120 (Dec 2026): sharp quality cliff at `IQ2` — long-context, MBPP, and MMLU degrade below it (`IQ3_XXS` sits right above the cliff and is the 16 GB sweet spot). `Q4_K_M` (`~35 GB`) is the next fidelity tier if more VRAM is available.
