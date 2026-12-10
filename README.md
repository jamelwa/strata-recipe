# Strata Recipe

Local inference serving recipe for [Strata](https://github.com/mostly-ai/strata) on AMD GPUs (HIP/ROCm), tuned for Pi agent sessions. Model: **Qwen 35B-A3B** (checkpoint `qwen4-35b-a3b-gsq-rco-iq3_xxs` — IQ3-class GSQ-RCO quant, ~99.6% BF16 equivalent).

## Contents

- `strata-setup.md` — working notes: runtime flags, cache sizing, quant ladder reference.
- `config/install-strata-qwen4.json` — full engine install config: model/pack paths, MTP speculative drafting, sampling params, vision sidecar, KV/expert cache settings. (`$HOME` = templated home; private host allowlist omitted.)
- `systemd/strata-qwen4.service` — user service unit that runs `strata serve --config … --port 8080` with HIP env tuning (`%h` = systemd home specifier).
