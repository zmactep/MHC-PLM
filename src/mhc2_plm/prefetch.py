"""Download pinned ESM-C tokenizers and weights into the portable bundle cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_model_spec(value: str) -> tuple[str, str]:
    try:
        model_name, revision = value.rsplit("@", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("models must use REPOSITORY@COMMIT syntax") from error
    if not model_name or len(revision) != 40:
        raise argparse.ArgumentTypeError("models must use REPOSITORY@40_HEX_COMMIT syntax")
    return model_name, revision


def count_safetensors_parameters(snapshot: Path) -> int:
    """Count tensors loaded by AutoModel, excluding the unused masked-LM head."""
    total = 0
    weight_files = sorted(snapshot.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No safetensors weights found in {snapshot}")
    for path in weight_files:
        with safe_open(path, framework="pt", device="cpu") as tensors:
            total += sum(
                math.prod(tensors.get_slice(name).get_shape())
                for name in tensors.keys()
                if not name.startswith("lm_head.")
            )
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", action="append", type=parse_model_spec, required=True)
    args = parser.parse_args()
    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for model_name, revision in args.model:
        snapshot = Path(
            snapshot_download(
                repo_id=model_name,
                revision=revision,
                cache_dir=cache_dir,
                allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"],
            )
        )
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        files = {
            str(path.relative_to(snapshot)): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in sorted(snapshot.rglob("*"))
            if path.is_file()
        }
        downloaded.append(
            {
                "model": model_name,
                "revision": revision,
                "snapshot_commit": snapshot.name,
                "parameters": count_safetensors_parameters(snapshot),
                "files": files,
                "tokenizer_class": tokenizer.__class__.__name__,
                "model_class": config.architectures[0].removesuffix("ForMaskedLM") + "Model",
            }
        )
    manifest = {
        "cache_dir": str(cache_dir.relative_to(cache_dir.parent.parent)),
        "models": downloaded,
    }
    manifest_path = cache_dir.parent / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
