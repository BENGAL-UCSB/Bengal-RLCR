"""Record immutable Hugging Face weight sources and per-file checksums."""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path


MODELS = {
    "base": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137", ""),
    "stage1": ("Alexps9yyy/rlcr4reccon", "9e8a3e1fde7ef381ed4f484601083c54c8f95c6e", "models/RLCR-JOINT-32B-opt"),
    "stage3": ("Alexps9yyy/rlcr4reccon", "9e8a3e1fde7ef381ed4f484601083c54c8f95c6e", "models/RLCR-QA-32B-opt"),
    "stage5": ("Alexps9yyy/rlcr4reccon", "9e8a3e1fde7ef381ed4f484601083c54c8f95c6e", "models/RLCR-CRED-32B-opt-s034"),
    "stage5_alternate": ("Alexps9yyy/rlcr4reccon", "9e8a3e1fde7ef381ed4f484601083c54c8f95c6e", "models/RLCR-CRED-32B-opt"),
}


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "BENGAL-Eval3-manifest/3.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def collect(repo: str, revision: str, subdir: str) -> dict:
    base = f"https://huggingface.co/api/models/{repo}/tree/{revision}"
    suffix = "/" + urllib.parse.quote(subdir, safe="/") if subdir else ""
    entries = json.loads(get(base + suffix + "?recursive=true&limit=1000"))
    files = []
    for entry in sorted(entries, key=lambda row: row["path"]):
        if entry["type"] != "file":
            continue
        path = entry["path"]
        lfs = entry.get("lfs")
        if lfs:
            digest = lfs["oid"]
        else:
            url = (f"https://huggingface.co/{repo}/resolve/{revision}/"
                   f"{urllib.parse.quote(path, safe='/')}?download=true")
            digest = hashlib.sha256(get(url)).hexdigest()
        files.append({"path": path, "size_bytes": entry["size"], "sha256": digest})
    if not files or not any(row["path"].endswith(".safetensors") for row in files):
        raise ValueError(f"No model weights found: {repo}/{subdir}")
    return {"repo": repo, "revision": revision, "subdirectory": subdir,
            "total_size_bytes": sum(row["size_bytes"] for row in files), "files": files}


def main() -> None:
    manifest = {"schema": "bengal-model-artifacts", "models": {}}
    for label, (repo, revision, subdir) in MODELS.items():
        manifest["models"][label] = collect(repo, revision, subdir)
        print(f"{label}: {len(manifest['models'][label]['files'])} files", flush=True)
    path = Path(__file__).with_name("weights_manifest.json")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()
