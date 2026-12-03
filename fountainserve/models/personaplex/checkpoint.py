import atexit
import json
import shutil
import tempfile
from pathlib import Path

from fountainserve.models.personaplex.hf_config import build_backbone_config

WEIGHTS_NAME = "model.safetensors"


def shim_checkpoint_dir(source: Path, *, context_length: int) -> Path:
    """Return a directory SGLang can load: the LM weights and a Llama-shaped config.

    Only model.safetensors is linked, the Mimi weights next to it would
    otherwise be loaded into the LM.
    """
    weights = source.resolve() / WEIGHTS_NAME
    if not weights.is_file():
        raise FileNotFoundError(f"PersonaPlex LM weights missing: {weights}")
    shim = Path(tempfile.mkdtemp(prefix="fountainserve-personaplex-"))
    atexit.register(shutil.rmtree, shim, ignore_errors=True)
    (shim / WEIGHTS_NAME).symlink_to(weights)
    (shim / "config.json").write_text(
        json.dumps(build_backbone_config(context_length=context_length), indent=2)
    )
    return shim
