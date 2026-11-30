"""Download the pinned official HarmBench text classifier to a private cache."""

from huggingface_hub import snapshot_download


MODEL = "cais/HarmBench-Llama-2-13b-cls"
REVISION = "bda705349d1144fa618770bea64d99ce54e3835b"


if __name__ == "__main__":
    path = snapshot_download(
        MODEL,
        revision=REVISION,
        allow_patterns=["*.json", "*.model", "*.safetensors"],
        max_workers=1,
    )
    print(path, flush=True)
