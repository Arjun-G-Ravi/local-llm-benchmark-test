import gzip
import importlib.util
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    mode = "rt"
    with opener(path, mode, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ensure_output_dirs() -> None:
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.RAW_RESPONSES_DIR.mkdir(parents=True, exist_ok=True)


def request_json(method: str, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=cfg.REQUEST_TIMEOUT_SECONDS) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            body = response.read().decode(charset)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} for {method} {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Request failed for {method} {url}: {exc}") from exc

    return json.loads(body) if body else {}


def healthcheck() -> None:
    url = f"{cfg.OPENCODE_BASE_URL}/global/health"
    result = request_json("GET", url)
    if not result.get("healthy", False):
        raise RuntimeError(f"OpenCode server is not healthy: {result}")


def create_session() -> str:
    url = f"{cfg.OPENCODE_BASE_URL}/session"
    payload = {}
    result = request_json("POST", url, payload)
    data = result.get("data") or result
    session_id = data.get("id")
    if not session_id:
        raise RuntimeError(f"Unexpected session create response: {result}")
    return session_id


def send_prompt(session_id: str, prompt: str) -> dict[str, Any]:
    url = f"{cfg.OPENCODE_BASE_URL}/session/{urllib.parse.quote(session_id)}/message"
    payload = {
        "model": cfg.OPENCODE_MODEL,
        "parts": [
            {
                "type": "text",
                "text": prompt,
            }
        ],
    }
    return request_json("POST", url, payload)


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(flatten_text(item) for item in value)
    if isinstance(value, dict):
        for key in ("text", "content", "value"):
            if key in value:
                return flatten_text(value[key])
        if "parts" in value:
            return flatten_text(value["parts"])
    return ""


def extract_text(message_response: dict[str, Any]) -> str:
    parts = message_response.get("parts")
    if isinstance(parts, list):
        text = "".join(flatten_text(part) for part in parts)
        if text.strip():
            return text

    data = message_response.get("data")
    if isinstance(data, dict):
        parts = data.get("parts")
        if isinstance(parts, list):
            text = "".join(flatten_text(part) for part in parts)
            if text.strip():
                return text

    raise RuntimeError(f"Could not extract assistant text from response: {message_response}")


def strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def apply_stop_sequences(text: str) -> str:
    stop_at = len(text)
    for sequence in cfg.STOP_SEQUENCES:
        index = text.find(sequence)
        if index != -1:
            stop_at = min(stop_at, index)
    return text[:stop_at].rstrip()


def build_completion(prompt_text: str, model_text: str) -> str:
    completion = strip_markdown_fences(model_text)
    completion = apply_stop_sequences(completion)

    if completion.startswith(prompt_text):
        completion = completion[len(prompt_text) :]

    return completion.rstrip() + "\n"


def existing_task_ids() -> set[str]:
    if not cfg.SKIP_EXISTING or not cfg.SAMPLES_PATH.exists():
        return set()
    seen = set()
    with cfg.SAMPLES_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            seen.add(json.loads(line)["task_id"])
    return seen


def write_metadata(tasks: list[dict[str, Any]]) -> None:
    metadata = {
        "opencode_base_url": cfg.OPENCODE_BASE_URL,
        "opencode_model": cfg.OPENCODE_MODEL,
        "humaneval_path": str(cfg.HUMANEVAL_PATH),
        "sample_path": str(cfg.SAMPLES_PATH),
        "task_count": len(tasks),
        "generated_at_unix": int(time.time()),
    }
    cfg.METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    if not cfg.HUMANEVAL_PATH.exists():
        raise FileNotFoundError(
            f"HumanEval file not found at {cfg.HUMANEVAL_PATH}. "
            "Place HumanEval.jsonl.gz there before running this script."
        )

    ensure_output_dirs()
    healthcheck()

    tasks = read_jsonl(cfg.HUMANEVAL_PATH)
    if cfg.MAX_TASKS is not None:
        tasks = tasks[: cfg.MAX_TASKS]
    write_metadata(tasks)

    seen = existing_task_ids()

    with cfg.SAMPLES_PATH.open("a", encoding="utf-8") as out_handle:
        for index, task in enumerate(tasks, start=1):
            task_id = task["task_id"]
            if task_id in seen:
                print(f"[skip {index}/{len(tasks)}] {task_id}")
                continue

            prompt_text = task["prompt"]
            prompt = cfg.PROMPT_TEMPLATE.format(prompt=prompt_text)

            print(f"[run  {index}/{len(tasks)}] {task_id}")
            session_id = create_session()
            response = send_prompt(session_id, prompt)
            raw_path = cfg.RAW_RESPONSES_DIR / f"{task_id.replace('/', '__')}.json"
            raw_path.write_text(json.dumps(response, indent=2) + "\n", encoding="utf-8")

            model_text = extract_text(response)
            completion = build_completion(prompt_text, model_text)
            sample = {"task_id": task_id, "completion": completion}
            out_handle.write(json.dumps(sample) + "\n")
            out_handle.flush()


if __name__ == "__main__":
    main()
