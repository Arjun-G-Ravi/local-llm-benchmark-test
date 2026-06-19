import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "humaneval_devstral_small.py"


def load_config(path: Path):
    spec = importlib.util.spec_from_file_location("humaneval_config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load config from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cfg = load_config(CONFIG_PATH)


def main() -> None:
    if not cfg.SAMPLES_PATH.exists():
        raise FileNotFoundError(f"Sample file not found: {cfg.SAMPLES_PATH}")

    try:
        from human_eval.evaluation import evaluate_functional_correctness
    except ImportError as exc:
        raise RuntimeError(
            "human_eval is not installed in the active environment. "
            "Install it yourself, then rerun this script."
        ) from exc

    result = evaluate_functional_correctness(
        sample_file=str(cfg.SAMPLES_PATH),
        k=cfg.EVAL_K,
        n_workers=cfg.EVAL_N_WORKERS,
        timeout=cfg.EVAL_TIMEOUT_SECONDS,
        problem_file=str(cfg.HUMANEVAL_PATH),
    )

    cfg.EVAL_RESULTS_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
