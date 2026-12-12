# Strata Recipe

Local inference serving recipe for [Strata](https://github.com/Niko1221/Strata) on AMD RDNA3 GPUs (HIP/ROCm, tested on **RX 7800 XT 16 GB / `gfx1101`**), tuned for long-context Pi agent sessions (`262K` context).

- **Engine (`strata-opt`):** Local `gfx1101` build of Strata PR `#9016` (`rocktboy1982/pancake-strata` `upstream-pr-1` @ `5d5388e`) + upstream PRs `#8693` (DFlash2/PLE prefetch), `#8738` (Layer 1 `IQ1_M` `native_expert_i8` prefill), and `#8512` (`io_uring` + `O_DIRECT` async conversation restore & SHA-256 deployment manifest), compiled with TheRock `7.10.0a20251120` (`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8_BUILD=AUTO`, linking `liburing` + `openssl` and stock `0.1.76` runtime `.so` libs)
- **Model:** `Qwen4-35B-A3B` — `SC117` abliterated `GSQ-RCO-IQ3_XXS` (`~99.6%` BF16 equivalent)
- **Drafter:** `incoai/Qwen4-35B-A3B-DFlash2` (`rev c5a9152`, `--q4_0 --q4_0-selector`, `--spec 6 --draft-conf 0.35`)
- **KV & Session Cache:** `--kv int8` (RDNA3 WMMA QSA prompt attention + zero-spill `gfx11` int8 KV decode), `--prefill 16384`, `--conversation-cache-mib 2048 --conversation-cache-min-free-mib 4096 --conversation-spill-persist`, `STRATA_SESSION_READ=async` (`io_uring`)
- **Vision:** CPU sidecar (`strata-vision` + `mmproj-BF16.gguf`, `gpu: false`, `threads: 16`, `max_tokens: 1024`) — `0 MiB` VRAM, `~6.7 s` at `1080p`/`1440p`
- **Verified final metrics (vs `2026-12-12` baseline):** **`4,267–4,392 tok/s`** cold 20K prefill (`4.56–4.70 s`, up from `4,103`) · **`4,223–4,269 tok/s`** cold 102K prefill (`23.89–24.15 s`, up from `4,061`) · **`0.21–0.24 s`** 20K / **`0.62–0.63 s`** 102K restart restore (`io_uring`) · **`216.2–225.8 tok/s`** peak Python code-gen (`206.4` baseline) · **`165.1 tok/s`** async token-bucket (`131.3` baseline) · **`1,587–1,631 MiB`** free VRAM

## Contents

- `strata-setup.md` — full setup notes, `strata-opt` `gfx1101` build commands (`5d5388e` + PRs `#8693`/`#8738`/`#8512`), `T=16384` hipBLASLt tuning, `2026-12-12` vs final verified benchmarks, Pi / M2 Mac client sync guide, and quant ladder reference.
- `config/install-strata-qwen4.json` — full engine install config: `strata-opt` binary, `SC117` model/pack paths, `incoai` DFlash2 manual drafting, `--kv int8`, `--prefill 16384`, bounded persistent conversation cache (`2048/4096`), anti-loop sampling, and 16-thread CPU vision sidecar. (`$HOME` = templated home; private host allowlist omitted.)
- `config/gfx1101-hipblaslt-100200-v2.txt` — 129-row `gfx1101` hipBLASLt tuning table covering `T=4096, 8192, 16384`.
- `systemd/strata-qwen4.service` — unified user service unit running `strata serve --config … --port 8080` with HIP, PR `#9016`, `STRATA_GDN_CHUNKED=1`, `STRATA_SPILL_STREAM=1`, `STRATA_CKPT_POOL_READY=6`, `STRATA_ARENA_THP_SLACK=0`, and PR `#8512` async restore env vars (`%h` = systemd home specifier).
