# Copyright 2026 The KubeEdge Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Download the README's FP16 Qwen input and Linux x86-64 quantizer for CI."""

import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from urllib.request import urlopen


MODEL_NAME = "qwen2.5-0.5b-instruct-fp16.gguf"
MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/"
    + MODEL_NAME
)
QUANTIZER_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b12110/"
    "llama-b12110-bin-ubuntu-x64.tar.gz"
)


def download(url, destination, gguf=False):
    """Publish a download only after checking its length and optional GGUF header."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(destination.parent)) as directory:
        partial = Path(directory) / "download"
        with urlopen(url, timeout=120) as response, partial.open("wb") as output:
            expected = response.headers.get("Content-Length")
            shutil.copyfileobj(response, output, length=1024 * 1024)
        size = partial.stat().st_size
        if not size or (expected is not None and size != int(expected)):
            raise RuntimeError(f"Incomplete download: {url}")
        if gguf:
            with partial.open("rb") as model:
                if model.read(4) != b"GGUF":
                    raise RuntimeError("The model download is not a GGUF file.")
        os.replace(str(partial), str(destination))


def main():
    """Prepare real input weights; quantization itself happens during the smoke run."""
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("This asset setup supports Linux x86-64, as used by CI.")
    repo_root = Path(__file__).resolve().parents[4]
    model = repo_root / "models" / "qwen" / MODEL_NAME
    download(MODEL_URL, model, gguf=True)
    quantizer_dir = repo_root / "llama.cpp"
    quantizer_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ianvs-quantizer-") as directory:
        archive = Path(directory) / "llama.tar.gz"
        download(QUANTIZER_URL, archive)
        subprocess.run(
            ["tar", "--extract", "--gzip", "--file", str(archive),
             "--no-same-owner", "--strip-components=1", "--directory", str(quantizer_dir)],
            check=True,
        )
    executable = quantizer_dir / "llama-quantize"
    if not executable.is_file() or not os.access(str(executable), os.X_OK):
        raise RuntimeError("The downloaded release does not provide llama-quantize.")
    print(f"Prepared FP16 input: {model.name} ({model.stat().st_size} bytes)")
    print("Prepared llama.cpp b12110 CPU quantizer.")


if __name__ == "__main__":
    main()
