# Strata Recipe

Local inference serving recipe for [Strata](https://github.com/Niko1221/Strata) on AMD RDNA3 GPUs (HIP/ROCm, tested on **RX 7800 XT 16 GB / `gfx1101`**), tuned for long-context Pi agent sessions (`262K` context).

- **Engine:** Local `gfx1101` build of Strata PR `#9016` (`rocktboy1982/pancake-strata` `upstream-pr-1` @ `5d5388e`, TheRock `7.10.0a20251120`, `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8_BUILD=AUTO`) — links against stock `0.1.76` runtime `.so` libs
- **Model:** `Qwen4-35B-A3B` — `SC117` abliterated `GSQ-RCO-IQ3_XXS` (`~99.6%` BF16 equivalent)
- **Drafter:** `incoai/Qwen4-35B-A3B-DFlash2` (`rev c5a9152`, `--q4_0 --q4_0-selector`, `--spec 6 --draft-conf 0.35`)
- **KV Cache:** `--kv int8` (unlocks RDNA3 WMMA QSA prompt attention + zero-spill `gfx11` int8 KV decode)
- **Verified baseline (`2026-12-12`):** **`4,103 tok/s`** cold 20K prefill (`4.88 s`) · **`4,061 tok/s`** cold 102K prefill (`25.18 s`) · **`206.4 tok/s`** peak Python code-gen · **`131.9 tok/s`** 20K decode · **`123.4 tok/s`** 102K decode · **`1,585 MiB`** free VRAM

## Contents

- `strata-setup.md` — full setup notes, PR `#9016` `gfx1101` build commands, verified benchmarks (up to 102K context), DFlash2 packing hash, host/BIOS tuning, and quant ladder reference.
- `config/install-strata-qwen4.json` — full engine install config: `strata-pr9016` binary, `SC117` model/pack paths, `incoai` DFlash2 manual drafting, `--kv int8`, anti-loop sampling, CPU vision sidecar, and KV/expert cache settings. (`$HOME` = templated home; private host allowlist omitted.)
- `systemd/strata-qwen4.service` — user service unit running `strata serve --config … --port 8080` with HIP & PR `#9016` env tuning (`STRATA_HC_Q8=0`, custom `gfx1101` hipBLASLt table, Wave32/quality-gated switches; `%h` = systemd home specifier).
