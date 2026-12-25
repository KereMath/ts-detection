"""Upload weights/ (networks, config.json, model card) and the CNN-BiLSTM event models to a Hugging Face model repository.

    hf auth login
    python scripts/push_to_hub.py <user>/<name>            # creates a private repository
    python scripts/push_to_hub.py <user>/<name> --public
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo_id")
    p.add_argument("--weights", default=str(Path(__file__).resolve().parent.parent / "weights"))
    p.add_argument("--public", action="store_true")
    a = p.parse_args()
    api = HfApi()
    api.create_repo(a.repo_id, repo_type="model", private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=a.repo_id, repo_type="model", folder_path=a.weights,
                      allow_patterns=["README.md", "config.json", "*.safetensors"])
    models = Path(__file__).resolve().parent.parent / "tsdetect" / "betise_event_models"
    api.upload_folder(repo_id=a.repo_id, repo_type="model", folder_path=str(models), path_in_repo="betise_event_models",
                      allow_patterns=["README.md", "weights/manifest.json", "weights/*/config.json", "weights/*/model.safetensors"])
    print("uploaded", a.weights, "and", models, "->", a.repo_id)


if __name__ == "__main__":
    main()
