# Changelog

All notable changes to SLM Forge. The format follows [Keep a Changelog](https://keepachangelog.com/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0]

### Added
- **Build specs.** `uv run slm spec <file.yaml>` imports a YAML build recipe (`kind: slm_build`) as a
  project: name, goal, the output contract as the system prompt, and a plan (data sources,
  evaluation, stop rule) the Tuner follows. What the Mac can't do (cloud GPUs, full fine-tuning,
  sweeps, thousands of synthetic rows, auto-publishing) is listed as warnings, not silently dropped.
  Dry run by default; `--start` creates the project on the running server and starts the Tuner,
  which still asks before every run. On Home, "Or import a build spec (YAML)" previews the
  project and its warnings before creating anything. API: `POST /api/projects/from-spec`
  (`preview: true` creates nothing). A spec with a section of the wrong shape is imported without
  it, or refused with the reason.

### Fixed
- **Fine-tuned Qwen3 models no longer score 0.** Qwen3's chat template trains an empty
  `<think></think>` block into every answer, so the model wrote it before its JSON and the scorer
  read the whole answer as invalid. The block is now stripped before scoring, and hidden in Try it
  and the Playground.
- Buttons show a pointer cursor again.
- **A published model card always has the Hub's YAML metadata.** Publishing an export made before
  model cards carried front matter now adds it (licence, base model, library, pipeline), plus the
  licence section and licence files, so Hugging Face no longer shows "empty or missing yaml
  metadata". Qwen's research licence is tagged the way Qwen tags it (`license: other`,
  `license_name: qwen-research`, with a link).
- The Llama publish check no longer mistakes SLM Forge's own `LICENSE-BASE-MODEL.md` for Meta's
  licence file.

## [0.2.0]

### Added
- **The Tuner runs on Claude or a local Ollama model, not only OpenAI.** `SLM_AGENT_PROVIDER` now
  picks the model for every agent, the Tuner and its specialists included: `openai` (default),
  `claude` (via the Agents SDK's LiteLLM extension; needs `ANTHROPIC_API_KEY`) or `ollama`
  (experimental, local, no key). The prompts are unchanged. The Tuner's header shows the model it runs
  on, tagged "experimental" for Ollama.

### Changed
- The default Claude model is `claude-fable-5-1`.
- A provider error reads as one plain sentence in the Tuner's chat ("Anthropic said: …"), instead
  of the SDK's wrapped exception.

### Fixed
- The "where?" key panel kept its long path, text and copy buttons inside the card. On a copy
  installed from PyPI they spilled past it.

## [0.1.1]

### Changed
- **A missing key names its file.** The top bar's "Tuner needs OPENAI_API_KEY · where?" badge
  opens the exact file to put it in, with a command to copy. For an install from PyPI that's
  `~/Library/Application Support/SLM Forge/.env`. The Tuner's key errors name the same file.
- The README says where an installed copy reads its keys: the app's home folder, the folder you
  start it from, or your shell.

## [0.1.0] — first public release

### Added
- **The Tuner:** an agent on the OpenAI Agents SDK that takes one sentence and builds a small
  model on your Mac. It picks a base model from a curated catalog, finds public data on Hugging Face
  (DataScout and DataPrep specialists), writes small synthetic sets only to fill gaps, trains with
  MLX LoRA (SFT, optional DPO), scores every checkpoint on a fixed test set, rolls back when a
  round made things worse, and exports. Every run and every paid call waits for your go-ahead.
- **Studio:** chat on the left and a live canvas of stages on the right. **Try it:** chat with an
  exported model exactly as it runs outside the app.
- **Exports:** fused, optionally quantized MLX models with the system prompt built into the chat
  template, a model card with the base model's licence, attribution and training data, and the base
  model's licence files.
- **Storage and spend:** a disk manager that shows and reclaims what the app uses, and an OpenAI
  spend meter.
- **GGUF and Hugging Face:** convert an export to GGUF (Q4_K_M and Q8_0) for llama.cpp, Ollama and
  LM Studio, with the built-in system prompt, using llama.cpp's converter, installed once into the
  workspace. Publish an export (MLX model, GGUF files, model card, licence files) to your Hugging
  Face account, public by default. Llama models require Meta's licence file, and local paths are
  never uploaded. The Tuner can propose both as cards.
- **Advanced:** every setting and number for ML experts, with the Studio's stages and green ticks.
  A **Studio | Advanced | ▶ Try it** switch in the same place on every project screen, and an
  Evaluate screen with each checkpoint's test-set score.
- Day and dark mode; a "trained before a reset" badge on models kept through a project reset.
- Keys in one place: `OPENAI_API_KEY` and `HF_TOKEN` both read from `.env`.
- Apache-2.0 licence, contributing guide, security policy and CI on Apple Silicon.

[Unreleased]: https://github.com/engagepy/SLM-Forge/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/engagepy/SLM-Forge/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/engagepy/SLM-Forge/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/engagepy/SLM-Forge/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/engagepy/SLM-Forge/releases/tag/v0.1.0
