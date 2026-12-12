# Strata Recipe

Local inference serving recipe for [Strata](https://github.com/Niko1221/Strata) on AMD RDNA3 GPUs (HIP/ROCm, tested on **RX 7800 XT 16 GB / `gfx1101`**), tuned for long-context Pi agent sessions (`262K` context).

- **Model:** `Qwen4-35B-A3B` — `SC117` abliterated `GSQ-RCO-IQ3_XXS` (`~99.6%` BF16 equivalent)
- **Drafter:** `incoai/Qwen4-35B-A3B-DFlash2` (`rev c5a9152`, `--q4_0 --q4_0-selector`, `--spec 6 --draft-conf 0.35`)
- **KV Cache:** `--kv int8` (unlocks RDNA3 WMMA QSA prompt attention, `2.38×` faster prefill than `k8v4`)
- **Verified baseline (`2026-12-12`):** **`2,893 tok/s`** cold 20K prefill (`6.93 s`) · **`203.2 tok/s`** peak Python code-gen · **`105.5 tok/s`** 20K decode · **`1,499 MiB`** free VRAM

## Contents

- `strata-setup.md` — full setup notes, verified benchmarks, DFlash2 packing hash, host/BIOS tuning, and quant ladder reference.
- `config/install-strata-qwen4.json` — full engine install config: `SC117` model/pack paths, `incoai` DFlash2 manual drafting, `--kv int8`, anti-loop sampling, CPU vision sidecar, and KV/expert cache settings. (`$HOME` = templated home; private host allowlist omitted.)
- `systemd/strata-qwen4.service` — user service unit running `strata serve --config … --port 8080` with HIP env tuning (`STRATA_HC_Q8=0`, custom `gfx1101` hipBLASLt table; `%h` = systemd home specifier).
