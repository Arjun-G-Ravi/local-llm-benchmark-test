# OpenCode + Ollama HumanEval

This repo contains a minimal setup for running HumanEval through OpenCode while using an Ollama-backed local model.

Current target model:

- OpenCode model ID: `ollama-local/devstral-small`
- Ollama model ID: `devstral:small`

## Files

- `.opencode/opencode.jsonc`: OpenCode provider config for Ollama
- `configs/humaneval_devstral_small.py`: benchmark configuration
- `scripts/run_humaneval_opencode.py`: generates HumanEval completions through OpenCode
- `scripts/evaluate_humaneval.py`: optional evaluation wrapper if `human_eval` is already installed

## Expected layout

Place the HumanEval file here before running anything:

```text
data/HumanEval.jsonl.gz
```

Outputs are written here:

```text
outputs/humaneval_devstral_small/
```

## Manual run flow

1. Make sure Ollama is serving `devstral:small`.
2. Start OpenCode from this repo root so it picks up `.opencode/opencode.jsonc`.
3. Run `opencode serve --hostname 127.0.0.1 --port 4096`.
4. Run the generator script with `/home/arjun/ai_env/bin/python scripts/run_humaneval_opencode.py`.
5. If you already have `human_eval` installed, run `/home/arjun/ai_env/bin/python scripts/evaluate_humaneval.py`.

## Assumptions

- The OpenCode server is available at `http://127.0.0.1:4096`.
- Ollama exposes an OpenAI-compatible endpoint at `http://127.0.0.1:11434/v1`.
- OpenCode accepts the configured custom provider and the synchronous `POST /session/{id}/message` flow.

## Notes

- The benchmark script is config-driven. Edit `configs/humaneval_devstral_small.py` instead of passing CLI args.
- The generation script saves each raw model response alongside the final `samples.jsonl`.
- I did not run this setup, so endpoint details may need one round of adjustment against your local OpenCode build.
