# Strata local inference setup (RX 7800 XT 16 GB · `gfx1101`)

Verified `2026-12-13` optimized setup on Arch Linux (`RX 7800 XT 16 GB`, `Ryzen 7 7800X3D`, `30 GiB` usable RAM).

## Stack & Model
- **Engine (`strata-opt-lora-v2`):** `strata serve` (`0.1.77` control plane with greedy `temperature <= 0` penalty masking, `answer_room` reserve, and per-request `"lora": false|true` forwarding) on a side-by-side `gfx1101` Wave32+DPP build of **Strata PR `#9016`** (`rocktboy1982/pancake-strata` `upstream-pr-1` @ `5d5388e`) with upstream PRs **`#8693`** (PLE `gather_batch` prefetch reuse + DFlash2 `draft_conf`-sized PLE prefetch), **`#8738`** (`i8_d_type` expanded to `{16,17,18,21,22,23}` so `SC117` Layer 1 `IQ1_M` moves from FP16 onto `native_expert_i8`), **`#8512`** (`io_uring` + `O_DIRECT` async conversation restore `STRATA_SESSION_READ=async`, `quiet_spill`, and SHA-256 deployment manifest hashing), **`#9065`** (`--lora` / `--lora-scaled`, `stdray/Strata` `lora/pr`), **`#9012`** (spill-free templated `--kv int8` decode), and **`#9539`** (`STRATA_ZERO_COPY_COMBINE` / `STRATA_ADAPT_FETCH_DMA`), plus local engine fixes for staged SSD restore RAM accounting (`StagedSpillGuard` + full RAM reclaim + cross-LoRA `lora_cached = image.lora` crash fix), `STRATA_NO_ARENA_THP=1` (`MADV_NOHUGEPAGE` on the `11.8 GB` PLE arena), and `dflash2.cpp` `kv_f16`/`eff_draft` fixes — compiled with TheRock `7.10.0a20251120` + `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8_BUILD=AUTO -DSTRATA_HIP_DPP_SHFL=ON -DSTRATA_HIP_WAVE32_KERNELS=ON` (`liburing` + `openssl`), unlocking `STRATA_Q4_FUSED_ROUTER=1` + Wave32/DPP kernels and linking cleanly against stock `0.1.76` runtime `.so` libraries on port **8080**. Previous `strata-opt` and `strata-opt-lora` binaries remain alongside for one-line rollback.
- **Model:** `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` (`IQ3_XXS`, `~99.6%` BF16 equivalent, `15.54 GB` trunk + `11.52 GB` `PLE-Q4`, zero runtime `cvec` decode penalty).
- **Pi Coding LoRA (`--lora`):** [`harness-hub/Qwen4-35B-A3B-pi-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) (`adapter_model.safetensors` SHA-256 `5b38266dc1b4b96a1b7cfc1207590eb0d5e97d54499dedd7b63a7b0e264bdb38`), converted with `tools/peft_lora_to_gguf.py` into `qwen4-35b-a3b-pi-adapted-lora.gguf` (`40` QSA `q/k/v/o` projections across `10` full-attention layers, `r=32`, `alpha=64`, `26.3 MiB` VRAM, SHA-256 `1a4a3f3d2b1f02ace5db14799d82781a4c7e5df884bdade9a7587b6925cae6a8`). *(Avoid LoRAs targeting `linear_attn` or `shared_expert` — PR `#9065` refuses partial adapters.)*
- **Drafter:** `OceanZ/Qwen4-35B-A3B-DFlash2` (`rev bea6682`, `model.safetensors` SHA-256 `6e9dabea1616ab79cf83247374582824651f59f4979ecfc52c9a0d25ad035790`, warm-started from `incoai@c5a9152` on 92.3M agentic/coding trace tokens), packed with `tools/dflash2_pack.py --q4_0 --q4_0-selector` to `222,655,488` bytes (`SHA-256: c5b2edee5c5216e3f5c272adf6b0514cdb45e523e1154eafb2b9bc83dc745993`).
  - Uses `"drafting": "manual"` to bypass Strata's AMD UI gate on the GGUF engine (`strata`).
  - Flags: `--draft dflash2 --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35` (skips loading the `498 MB` MTP layer, freeing `~380 MiB` VRAM for the expert cache).
- **Vision:** CPU sidecar (`strata-vision` + `mmproj-BF16.gguf`, `gpu: false`, `max_tokens: 1024`, `threads: 16`) — `0 MiB` VRAM, `6.71 s` (`1920x1080`) / `6.76 s` (`2560x1440`) / `0.54 s` cached repeat, zero text speed regression.
- **Unloaded:** `…-compact` (`--loop-passes 2`, drafting off) stays unloaded and must not be advertised in client `models.json`.

## Building `strata-opt-lora-v2` for `gfx1101` (no `sudo`)
Prerequisites: `liburing` and `openssl` headers/libs installed on the host (Arch: `pacman -S liburing openssl`), plus `strata-qwen4` stopped before building or running `tune_gfx1101.py` (`T=16384` tuning allocates ~2.34 GiB VRAM). *Note: ensure `/tmp` has `>= 12 GiB` free or place both venv and build dir on NVMe (`~/.cache/rocm-venv`, `~/.cache/strata-build-v2`) since `rocm-sdk` expands `~2.2 GiB` of devel archives.*

```sh
python3 -m venv ~/.cache/rocm-venv
~/.cache/rocm-venv/bin/pip install --index-url https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/ "rocm[libraries,devel]==7.10.0a20251120"
git clone --depth 1 --branch upstream-pr-1 https://github.com/rocktboy1982/pancake-strata.git /tmp/strata-opt-src
cd /tmp/strata-opt-src
# Apply/cherry-pick upstream PRs #8693, #8738, #8512, #9065 (stdray/Strata lora/pr), #9012, #9539,
# plus staged SSD restore/STRATA_NO_ARENA_THP and dflash2.cpp kv_f16/eff_draft fixes.
# Note on GCC 16 libstdc++ + Clang 22: outline JsonValue::JsonValue/~JsonValue/copy/move/get/dump in engine/src/program/grammar/json_value.hpp
ROOT=$(~/.cache/rocm-venv/bin/rocm-sdk path --root)
BITCODE="$ROOT/lib/llvm/amdgcn/bitcode"
CLANGXX="$ROOT/lib/llvm/bin/clang++"
ROCM_PATH="$ROOT" HIP_PATH="$ROOT" HIP_PLATFORM=amd cmake -S /tmp/strata-opt-src/engine -B ~/.cache/strata-build-v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8_BUILD=AUTO \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_HIP_DPP_SHFL=ON -DSTRATA_HIP_WAVE32_KERNELS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DROCM_PATH="$ROOT" -DHIP_PATH="$ROOT" -DHIP_PLATFORM=amd -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_PREFIX_PATH="$ROOT;$ROOT/lib/cmake" \
  -DCMAKE_CXX_COMPILER="$CLANGXX" -DCMAKE_HIP_COMPILER="$CLANGXX" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROOT" \
  -DCMAKE_HIP_FLAGS="-isystem $ROOT/include --rocm-path=$ROOT --rocm-device-lib-path=$BITCODE" \
  -DCMAKE_CXX_FLAGS="-isystem $ROOT/include"
cmake --build ~/.cache/strata-build-v2 --target strata -j 6
cp ~/.cache/strata-build-v2/strata ~/.local/share/strata/components/shapes/q4_lite/engine/0.1.76-linux-x86_64-hip-rx7900/strata-opt-lora-v2

# Convert PEFT LoRA adapter (requires only safetensors / stdlib as used by tools/peft_lora_to_gguf.py)
python3 /tmp/strata-opt-src/tools/peft_lora_to_gguf.py /path/to/Qwen4-35B-A3B-pi-adapted \
  ~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/qwen4-35b-a3b-pi-adapted-lora.gguf
```

## Critical Runtime & OS Tuning
- **`--kv int8` (instead of `k8v4`):** Unlocks RDNA3 (`gfx11`) WMMA matrix-core QSA prompt attention + fused gate epilogue (`qsa attn` drops `14.8×` from `10.25 s` → `0.69 s` on 20K prompts) while improving V-cache precision; paired with `-DSTRATA_KV_FP8_BUILD=AUTO` eliminates `gfx11` register spills on int8 KV decode.
- **Prefill & hipBLASLt `T=16384`:** `--prefill 16384` paired with the 129-row `gfx1101` hipBLASLt tuning table (`config/gfx1101-hipblaslt-100200-v2.txt`, covering `T=4096, 8192, 16384`) and `STRATA_GDN_CHUNKED=1`.
- **Bounded persistent conversation cache & VRAM reserve:** `--vram-reserve-mib 1664` (`8,811` cached experts, `1,650–1,754 MiB` steady free VRAM) + `--conversation-cache-mib 2048 --conversation-cache-min-free-mib 3072 --conversation-spill-persist` prevents host RAM/swap thrashing while preserving `102K+` snapshots in RAM and eliminating `staged restore refused` failures on alternating `64K–135K` sessions (`0` refusals, `8/8` `io_uring` restores in `0.27–1.55 s`).
- **HIP, PR `#9016` & PR `#8512` env (`systemd/strata-qwen4.service`):**
  - Core: `STRATA_HIP_VMM=0`, `STRATA_ENGINE_NICE=0`, `STRATA_HC_Q8=0` (fixes `#8345`), `STRATA_HIPBLASLT_TUNING=%h/.local/share/strata/install/gfx1101-hipblaslt-100200-v2.txt`.
  - Exact PR `#9016` & arena THP switches: `STRATA_GDN_AB_MULTI_EXACT=1`, `STRATA_DF2_COUPLED=1`, `STRATA_CONV_REWRITTEN_TAIL=1`, `STRATA_ARENA_THP_SLACK=0`, `STRATA_NO_ARENA_THP=1` (`MADV_NOHUGEPAGE` on the PLE arena -> `AnonHugePages: 0 kB`, `VmSwap: 0 kB`, AMDGPU pauses cut `36 -> 12`), `STRATA_TOPK_REG_MIN_BLOCKS_FAST=1`, `STRATA_Q8_INPLACE=1`, `STRATA_GDN_CHUNKED=1`.
  - Quality-gate-passed PR `#9016` switches: `STRATA_Q4_OPT=1`, `STRATA_PF_BK64_SMALL_TILES=1`, `STRATA_PF_HCDOWN_64=1`, `STRATA_SELECT_F16=1` *(leave `STRATA_DF2_HEAD_Q4` off and leave `STRATA_DF2_MAX_DRAFTS` unset — both regressed peak code-gen decode)*.
  - PR `#8512` async restore & checkpoint streaming: `STRATA_SESSION_READ=async`, `STRATA_SPILL_STREAM=1`, `STRATA_CKPT_POOL_READY=6`, plus `STRATA_SESSION_TOKENIZER_DIR`, `STRATA_SESSION_TEMPLATE`, `STRATA_SESSION_VISION_MODEL`, and `STRATA_SESSION_VISION_MMPROJ` so SHA-256 deployment manifests adopt SSD conversations cleanly across restarts.
  - Verified zero-VRAM Phase 2/3 speed switches: `STRATA_HIPBLASLT_DESC_CACHE=1`, `STRATA_FUSE_HITS=1`, `STRATA_COMBINE_CPU=1`, `STRATA_WAIT_FUSE=1`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_FUSE_DENSE_MMVQ=1`, `STRATA_SELECT_LONG=1`.
- **Anti-loop sampling & control-plane fixes (`control/0.1.77`):** `temperature: 0.6`, `top_p: 0.95`, `top_k: 20`, `min_p: 0.0`, `presence_penalty: 1.0`, `repetition_penalty: 1.05`, `penalty_last_n: 256`; greedy requests (`temperature <= 0`) automatically mask inherited penalties unless explicitly supplied; `answer_room` reserves `2048`/`2048` at `max_tokens=4096`; per-request `"lora": false|true` forwards to engine with separate RAM/SSD cache keys.
- **Host headroom:** BIOS UMA shrunk `4 GB` → `512 MB` (`30 GiB` usable RAM), display plugged into motherboard iGPU so `strata` owns the RX 7800 XT exclusively, `powerprofilesctl set performance`, KDE `baloo` and `ollama` disabled. *(Optional root-level OS & GPU tuning to eliminate the remaining `kcompactd`/AMDGPU KFD pauses: set `/sys/kernel/mm/transparent_hugepage/enabled` to `madvise`, `vm.swappiness=10`, `vm.compaction_proactiveness=0`, `vm.watermark_scale_factor=50`, `vm.page-cluster=0`, raise `LimitMEMLOCK=infinity`/`LimitNOFILE=524288`, and set headless RX 7800 XT `power_dpm_force_performance_level=manual` + `pp_power_profile_mode=5` `COMPUTE`.)*
- **Server defaults:** `thinking=on`, `effort=high`; Pi sessions override reasoning effort as needed (`off`, `low`, `high`, `xhigh`).

## Verified Benchmarks (`2026-12-12` Baseline vs Final `strata-opt`)

| Workload | `2026-12-12` Baseline (`strata-pr9016`) | Final `strata-opt` (`pf16k` + PRs `#8693`/`#8738`/`#8512`) | Notes |
|---|---:|---:|---|
| **Cold 20K prompt (`20,042` tok)** | `4.88–5.16 s` (`3,882–4,103 tok/s`) | **`4.56–4.70 s` (`4,267–4,392 tok/s`)** | `0.04 s` warm TTFT (`4,416` engine tok/s) |
| **Cold 102K prompt (`101,983` tok)** | `25.18 s` (`4,060.7 tok/s`) | **`23.89–24.15 s` (`4,223–4,269 tok/s`)** | `4,279` engine tok/s, `~99.5%` expert hit |
| **Restart SSD restore (20K / 102K)** | Cold re-prefill (`4.88 s` / `25.18 s`) | **`0.21–0.24 s` / `0.62–0.63 s`** | `io_uring` `O_DIRECT` (`99.98%+` reused) |
| **Python LRU cache (`512` tok)** | `206.4 tok/s` | **`226.5 tok/s`** | `OceanZ@bea6682` (`85.2%` acc, `+6.8%` vs `incoai`) |
| **Coding-Agent JSON/diff (`512` tok)** | `124.8 tok/s` (`incoai`) | **`137.8 tok/s`** | `OceanZ@bea6682` (`59.4%` acc, `+10.4%` vs `incoai`) |
| **Async token-bucket (`512` tok)** | `131.3 tok/s` | **`132.1–165.1 tok/s`** | `62.4%` acc (`OceanZ`) |
| **Sampled 20K chat (`t=0.6`) / 102K decode** | `120.9` / `126.6 tok/s` (`incoai`) | **`126.5` / `127.7 tok/s`** | `+4.6%` sampled 20K, `0` loops |
| **CPU `strata-vision` (`2560x1440`)** | `~8.02 s` (`threads: 8`) | **`6.76 s` (`threads: 16`, `0.54 s` cached)** | `0 MiB` VRAM, `-15.7%` latency |
| **VRAM headroom (`16 GB` card)** | `1,585–1,611 MiB` free | **`1,587–1,648 MiB` free** | `>= 1,536 MiB` reserve respected |

## Verified LoRA & Wave32/DPP Optimization A/B (`2026-12-13` `strata-opt-lora-v2` + `pi-adapted` vs Pure `strata-opt`)

| Benchmark (`RX 7800 XT`, `OceanZ@bea6682`, `262K` ctx) | Pure `strata-opt` (No LoRA) | `strata-opt-lora` (v1) | Final `strata-opt-lora-v2` (Wave32+DPP) | Notes |
|---|---:|---:|---:|---|
| **12-task coding gauntlet** (`temp=0.0`, `4K` cap, `effort=high`) | `9/12` (`114.8 s`) | `11/12` (`84.3 s`) | **`11/12` (`77.7 s`)** | `-6.6 s` vs v1 (`11,998` pass tok); `07/08/10` at **`215–223 tok/s`** |
| **Real Pi multi-tool task** (`effort=high`, `20–25K` ctx) | `6/6` pytest | `6/6` (`13.17 s`, `4` turns) | **`6/6` (`14.41 s`, `5` turns)** | `1,217` out tok, `94.4K` cache read |
| **Verify warmup widths `1–8`** | `14–29 ms` | `14–31 ms` (`244 ms`) | **`13–28 ms` (`211–220 ms`)** | Width 8 **`27–28 ms`** (`-10%` to `-13%`), `8,812` cached experts |
| **Cold `41.5K` prefill / `agent512` / `lru512` / `tb512`** | `4,432` / `141.2` / `150.6` / `111.1` | `4,265` / `139.0` / `139.3` / `120.2` | **`4,286` / `161.2` / `159.4` / `140.7`** | `0` loops, `0 MiB` VRAM overhead |
| **Alternating `64K–135K` SSD stress (`4×3` rounds)** | Refusals under RAM pressure | `0` refusals (`8/8`, `12` pauses) | **`194–220 tok/s` decode (`7/7` `io_uring`, `0.25–1.36 s`)** | `0/12` needle failures, `11` pauses (`0` between reqs), `STRATA_SELECT_LONG=1` |
| **Per-request `"lora": false` parity (`20K` cold)** | `4,405 pf` (standalone) | Cross-LoRA `73.8K` `340.2 ms` | **`4,380 pf` (`4.48 s`) / `152.1 dec`** | `agent512 137.7`, `1,623 MiB` free VRAM without restart |
| **Idle / Steady free VRAM** | `1,559–1,648 MiB` | `1,650–1,754 MiB` | **`1,622–1,666 MiB`** | `8,812` cached experts, LoRA adapter `26.3 MiB` |

## Pi Client & M2 Mac Sync

Serve over tailnet-only Tailscale HTTPS (`tailscale serve --bg --https=8080 http://127.0.0.1:8080`, never Funnel) and list **only** the loaded `qwen4-35b-a3b-gsq-rco-iq3_xxs` model in `~/.pi/agent/models.json` on both the Linux host and any remote client (e.g., M2 Mac):

```json
{
  "providers": {
    "strata": {
      "baseUrl": "https://<your-tailnet-host>:8080/v1",
      "api": "openai-completions",
      "apiKey": "strata-local",
      "models": [
        {
          "id": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
          "name": "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (99.6% BF16, Strata)",
          "reasoning": true,
          "input": ["text", "image"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 262144,
          "maxTokens": 32768,
          "compat": {
            "supportsStore": false,
            "supportsDeveloperRole": false,
            "maxTokensField": "max_tokens",
            "supportsReasoningEffort": true
          },
          "thinkingLevelMap": {
            "off": "off",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh"
          }
        }
      ]
    }
  }
}
```

To sync an external M2 Mac's Pi client:
1. Ensure Tailscale is connected on the M2 Mac and `curl -fsS https://<your-tailnet-host>:8080/v1/models` returns `"status": {"value": "loaded"}`.
2. Update the `strata` block in `~/.pi/agent/models.json` on the M2 Mac to match the JSON above (removing any unloaded `qwen4-35b-a3b-compact` entry).
3. Verify on the M2 Mac with `pi --list-models | grep strata` and `pi -p --no-session --offline --model strata/qwen4-35b-a3b-gsq-rco-iq3_xxs:off "Reply with OK only."`.

## Quant Ladder & Tested Rejections
- Netsphere plate 120 (Dec 2026): sharp quality cliff at `IQ2` — long-context, MBPP, and MMLU degrade below it (`IQ3_XXS` sits right above the cliff and is the 16 GB sweet spot). `Q4_K_M` (`~35 GB`) is the next fidelity tier if more VRAM is available.
- **`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`15.47 GiB`, rejected `2026-12-13` at `effort=high`):** Dropped coding gauntlet to `9/12` (`67.8 s`, failing `04`/`05`/`06`) vs `11/12`, finished the real Pi `20–25K` task slower (`14.99 s` vs `13.17 s` despite `-23%` output tokens), cut `41.5K` cold prefill `-14.1%` (`3,671` vs `4,273 tok/s`), and reduced cached VRAM experts by `717` slots (`8,094` vs `8,811`). *(Note: Swift's model card recommends `xhigh` reasoning effort and also publishes a `14.47 GiB` `IQ3_XXS` quant.)*
- **Rejected Phase 2/3 runtime toggles (`2026-12-13`, `gfx1101`):** `--prefill auto` (doubled warm `41.5K` TTFT `3.56 → 6.79 s`, `1,435 MiB` free VRAM), `--kv-resident 65536` (`-295` experts, regressed `lru512`), `STRATA_DF2_HEAD_Q6P=1` (dropped free VRAM to `1,477 MiB` < `1,536 MiB`), `STRATA_PLE_COMPACT=1` + `--ple-row-cache 4194304` (slower `41.5K` cold/warm), `STRATA_EXPDEC_DOWN=1` (`255 ms` verify warmup regression), and `STRATA_DF2_KV_F16=1` (`225 ms` verify warmup regression).
