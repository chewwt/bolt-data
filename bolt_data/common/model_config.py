"""Architecture config.json for saved surrogate checkpoints.

A `.pt` records weights, not shape. Depth and width were historically implied by
the filename (or by whatever the default happened to be when it was trained),
which forced every consumer to be told the architecture out-of-band. Writing this
config.json at save time makes a checkpoint self-describing, and it is the same
schema `push_to_hf_hub.py` publishes as `config.json`, so what is validated
locally is what is uploaded.

Shape is also recoverable from the tensors alone (`config_from_state_dict`),
which is how checkpoints saved before this existed are still handled.
"""

import json
from pathlib import Path


def config_from_state_dict(state_dict) -> dict:
    """Infer {input_dim, hidden_dim, output_dim, n_layers} from the weights.

    Linear weights are the only 2-D tensors (LayerNorm's are 1-D), so the Linear
    stack is recoverable from shapes. n_layers counts the hidden
    Linear->LayerNorm->ReLU blocks, i.e. every Linear but the output head.
    """
    linear_shapes = [tuple(v.shape) for v in state_dict.values() if v.ndim == 2]
    if not linear_shapes:
        raise ValueError("No 2-D weights found; is this a FeatureNet checkpoint?")

    return {
        "input_dim": linear_shapes[0][1],
        "hidden_dim": linear_shapes[0][0],
        "output_dim": linear_shapes[-1][0],
        "n_layers": len(linear_shapes) - 1,
    }


def config_path_for(model_path) -> Path:
    """config.json path for a checkpoint: foo.pt -> foo_config.json."""
    p = Path(model_path)
    return p.with_name(f"{p.stem}_config.json")


def save_model_config(model_path, state_dict) -> Path:
    path = config_path_for(model_path)
    path.write_text(json.dumps(config_from_state_dict(state_dict), indent=2))
    return path


def resolve_arch(model_path, state_dict):
    """(n_layers, hidden_dim) for a checkpoint.

    The config.json written at training time is authoritative; for checkpoints saved
    before it existed the shape is read back off the weights themselves, so
    neither a flag nor the filename is ever needed.
    """
    cfg = load_model_config(model_path) or config_from_state_dict(state_dict)
    return cfg["n_layers"], cfg["hidden_dim"]


def load_model_config(model_path):
    """The config.json, or None if this checkpoint predates it."""
    path = config_path_for(model_path)
    if not path.exists():
        return None
    return json.loads(path.read_text())
