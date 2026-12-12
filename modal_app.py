"""Modal CPU deployment definition. Importing this module does not deploy it."""
import os

import modal

MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
MODEL_DIR = "/opt/gpt2"
TEST = os.environ.get("GPT_RIVER_MODAL_TEST") == "1"


def download_checkpoint():
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL, revision=REVISION, local_dir=MODEL_DIR,
        allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"],
    )


app = modal.App("gpt-river-smoke" if TEST else "gpt-river")
state = modal.Volume.from_name("gpt-river-smoke-state" if TEST else "gpt-river-state")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("Flask==3.1.2", "transformers==5.27.1")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .run_function(download_checkpoint)
    .env({"GPT_RIVER_MODEL_DIR": MODEL_DIR, "HF_HUB_OFFLINE": "1"})
    .add_local_python_source("app")
    .add_local_dir("templates", remote_path="/root/templates")
    .add_local_dir("static", remote_path="/root/static")
)


@app.function(image=image, volumes={"/river-state": state}, cpu=2, memory=2048,
              min_containers=0, max_containers=1, buffer_containers=0,
              scaledown_window=15, timeout=45)
@modal.wsgi_app(requires_proxy_auth=TEST)
def river():
    from app import create_app

    return create_app("/river-state/river.json", commit=state.commit)
