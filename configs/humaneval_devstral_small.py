from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OPENCODE_BASE_URL = "http://127.0.0.1:4096"
OPENCODE_MODEL = "ollama-local/devstral-small"

HUMANEVAL_PATH = ROOT / "data" / "HumanEval.jsonl.gz"
OUTPUT_DIR = ROOT / "outputs" / "humaneval_devstral_small"
SAMPLES_PATH = OUTPUT_DIR / "samples.jsonl"
RAW_RESPONSES_DIR = OUTPUT_DIR / "raw_responses"
METADATA_PATH = OUTPUT_DIR / "run_metadata.json"
EVAL_RESULTS_PATH = OUTPUT_DIR / "eval_results.json"

REQUEST_TIMEOUT_SECONDS = 900
MAX_TASKS = None
SKIP_EXISTING = True

STOP_SEQUENCES = [
    "\nclass ",
    "\ndef ",
    "\nif __name__ ==",
    "\nprint(",
]

PROMPT_TEMPLATE = """You are completing one HumanEval Python task.

Rules:
- Return only Python code for the function completion.
- Do not wrap the answer in markdown fences.
- Do not restate the prompt.
- Do not add explanation or tests.
- Continue the function exactly from the given prompt.

HumanEval prompt:
{prompt}
"""

EVAL_K = [1]
EVAL_TIMEOUT_SECONDS = 3.0
EVAL_N_WORKERS = 4
