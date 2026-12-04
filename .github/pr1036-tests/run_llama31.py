"""Run the PR's unchanged compression benchmark on Llama 3.1 and retain evidence."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.request import urlopen

import yaml


MODEL_REPO = "second-state/Meta-Llama-3.1-8B-Instruct-GGUF"
MODEL_NAME = "Llama-3.1-8B-Instruct-f16.gguf"
EXAMPLE = Path("examples/llm-edge-benchmark-suite/single_task_bench_with_compression")
GIB = 1024 ** 3


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_model(repo, evidence):
    """Resolve one immutable model revision, then verify its published checksum."""
    url = f"https://huggingface.co/api/models/{MODEL_REPO}?blobs=true"
    with urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    save_json(evidence / "huggingface-metadata.json", metadata)
    revision = metadata["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Model metadata has no full immutable revision.")
    entry = next(item for item in metadata["siblings"] if item["rfilename"] == MODEL_NAME)
    checksum = entry["lfs"]["sha256"]
    size = entry["size"]
    if not re.fullmatch(r"[a-f0-9]{64}", checksum) or not 12 * 10**9 < size < 20 * 10**9:
        raise ValueError("Unexpected FP16 model metadata.")
    model = repo / "models/llama31" / MODEL_NAME
    model.parent.mkdir(parents=True, exist_ok=True)
    # Leave room for the Q8 output, runtime buffers and logs before downloading.
    required = size * 1.6 + 3 * GIB
    free = shutil.disk_usage(repo).free
    if free < required:
        raise RuntimeError(f"Need {required / GIB:.1f} GiB free; only {free / GIB:.1f} GiB available.")
    source = {
        "model_repo": MODEL_REPO,
        "conversion_provider": "Second State GGUF conversion of Meta Llama 3.1 8B Instruct",
        "revision": revision,
        "filename": MODEL_NAME,
        "size_bytes": size,
        "sha256": checksum,
        "url": f"https://huggingface.co/{MODEL_REPO}/resolve/{revision}/{MODEL_NAME}",
    }
    save_json(evidence / "source-model.json", source)
    partial = model.with_suffix(".gguf.part")
    subprocess.run([
        "curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "30",
        "--max-time", "1800", "--continue-at", "-", source["url"], "--output", str(partial),
    ], check=True)
    if partial.stat().st_size != size or sha256(partial) != checksum:
        raise ValueError("FP16 input length or SHA-256 did not match the publisher's metadata.")
    with partial.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError("Input is not a GGUF file.")
    partial.replace(model)
    print(f"Verified FP16 input: {size} bytes; SHA-256 {checksum}", flush=True)
    return model, source


def run(repo, evidence):
    if os.environ.get("IANVS_LLM_MOCK"):
        raise RuntimeError("This run requires real inference, not mock responses.")
    print("Available disk GiB:", round(shutil.disk_usage(repo).free / GIB, 2), flush=True)
    source_commit = os.environ["PR_SOURCE_SHA"]
    subprocess.run([
        "git", "diff", "--exit-code", source_commit, "HEAD", "--",
        "core", str(EXAMPLE), ".github/workflows/validator", "requirements.txt", "setup.py",
        "resources/third_party",
    ], check=True)
    save_json(evidence / "environment.json", {
        "pr_source_commit": source_commit,
        "test_workflow_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": sys.version,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("ianvs", "torch", "llama-cpp-python", "psutil", "PyYAML")},
        "cpu_count": os.cpu_count(),
        "memory": Path("/proc/meminfo").read_text(),
        "free_disk_bytes": shutil.disk_usage(repo).free,
    })
    model, source = prepare_model(repo, evidence)
    assets = load_module("compression_assets", repo / EXAMPLE / "scripts/prepare_assets.py")
    quantizer_dir = repo / "llama.cpp"
    quantizer_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="llama31-quantizer-") as temporary:
        archive = Path(temporary) / "llama.tar.gz"
        assets.download(assets.QUANTIZER_URL, archive)
        subprocess.run([
            "tar", "--extract", "--gzip", "--file", str(archive), "--no-same-owner",
            "--strip-components=1", "--directory", str(quantizer_dir),
        ], check=True)
    if not os.access(quantizer_dir / "llama-quantize", os.X_OK):
        raise RuntimeError("The quantizer executable was not prepared.")

    checks = load_module("compression_checks", repo / EXAMPLE / "scripts/validate_benchmark.py")
    algorithm = checks.read_yaml(repo / EXAMPLE / "testalgorithms/algorithm.yaml")
    relative_model = str(model.relative_to(repo))
    algorithm["algorithm"]["initial_model_url"] = relative_model
    changed = 0
    for module in algorithm["algorithm"]["modules"]:
        for parameter in module.get("hyperparameters", []):
            if "model_path" in parameter:
                parameter["model_path"]["values"] = [relative_model]
                changed += 1
    if changed != 1:
        raise ValueError("Expected one model_path override.")
    algorithm_file = evidence / "algorithm.yaml"
    algorithm_file.write_text(yaml.safe_dump(algorithm, sort_keys=False))
    benchmark = checks.read_yaml(repo / EXAMPLE / "benchmarkingjob.yaml")
    job = benchmark["benchmarkingjob"]
    job["workspace"] = str(evidence / "workspace")
    job["test_object"]["algorithms"][0]["url"] = str(algorithm_file)
    config = evidence / "benchmarkingjob.yaml"
    config.write_text(yaml.safe_dump(benchmark, sort_keys=False))
    output = checks.compressed_model_path(benchmark, repo)
    output.unlink(missing_ok=True)
    print("Starting fresh FP16 -> Q8_0 compression and the three-prompt benchmark.", flush=True)
    started = time.monotonic()
    log = checks.run_benchmark(config, evidence / "benchmark.log", 1200)
    rank = evidence / "workspace" / str(job["name"]) / "rank"
    rows = checks.verify_outputs(output, log, rank)
    summary = {
        "passed": True, "model": "Llama-3.1-8B-Instruct", "source": source,
        "pr_source_commit": source_commit, "compressed_model": str(output.relative_to(repo)),
        "source_bytes": model.stat().st_size, "compressed_bytes": output.stat().st_size,
        "compression_and_benchmark_seconds": time.monotonic() - started,
        "results": rows,
        "scope": "Execution for three bundled prompts; not answer accuracy or a compression speedup.",
    }
    save_json(evidence / "summary.json", summary)
    for line in log.splitlines():
        if line.startswith("INFO:root:Loading compressed GGUF:"):
            print(line)
    print("PASS: fresh Q8_0 loaded and both ranking tables verified.")
    print(json.dumps(summary, indent=2))
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write("## Llama 3.1 compression benchmark\n\n")
            handle.write("PASS: fresh Q8_0 loaded; both ranking tables verified.\n\n")
            handle.write(f"Source: {summary['source_bytes']} bytes; generated: {summary['compressed_bytes']} bytes.\n\n")
            handle.write("| Metric | Value |\n|---|---:|\n")
            for metric in checks.METRICS:
                handle.write(f"| {metric} | {rows[0][metric]} |\n")
            handle.write("\nLatency/first-text: ms; throughput: requests/s; process RSS: bytes.\n\n")
            handle.write(summary["scope"] + "\n")


def main():
    repo = Path.cwd().resolve()
    evidence = repo / "llama31-evidence"
    evidence.mkdir(exist_ok=True)
    try:
        run(repo, evidence)
    except Exception as error:
        save_json(evidence / "failure.json", {"passed": False, "error": str(error)})
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
