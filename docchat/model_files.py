"""Downloads the embedding model.

Vercel runs this file during the build, so the model ships with the app. It uses only the standard
library because the build step runs outside the app's environment.
"""

import shutil
import tempfile
import urllib.request
from pathlib import Path

_REPOSITORY = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main"
_FILES = {"model.onnx": "onnx/model_quantized.onnx", "tokenizer.json": "tokenizer.json"}

BUNDLED = Path(__file__).parent.parent / "models" / "multilingual-e5-small"
# On Vercel, the temporary folder is the only place a running app can write to.
TEMPORARY = Path(tempfile.gettempdir()) / "multilingual-e5-small"


def _is_complete(folder: Path) -> bool:
    return all((folder / name).exists() for name in _FILES)


def download(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, remote in _FILES.items():
        # Rename only after a full download, so an interrupted one is never used.
        partial = folder / f"{name}.partial"
        with (
            urllib.request.urlopen(f"{_REPOSITORY}/{remote}", timeout=60) as response,
            partial.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
        partial.replace(folder / name)
    return folder


def get_model_folder() -> Path:
    """Return the folder with the model, downloading it if the build did not include it."""
    for folder in (BUNDLED, TEMPORARY):
        if _is_complete(folder):
            return folder
    return download(TEMPORARY)


if __name__ == "__main__":
    if not _is_complete(BUNDLED):
        download(BUNDLED)
    print(f"Embedding model ready in {BUNDLED}")
