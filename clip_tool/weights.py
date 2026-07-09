"""Checkpoint auto-download for the Shorts Finder tool.

Downloads only the single checkpoint we actually use (CG-DETR with CLIP
features, which runs on CPU). GPU users can switch to clip_slowfast via the
CLIP_TOOL_FEATURE env var, which additionally fetches the SlowFast weights.
"""

import os
import sys
import urllib.request
from pathlib import Path

ZENODO_BASE = "https://zenodo.org/records/13960580/files"
SLOWFAST_URL = "https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl"

DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def feature_name() -> str:
    """Feature set to use. CPU default is 'clip'; override for GPU."""
    return os.environ.get("CLIP_TOOL_FEATURE", "clip")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[clip_tool] Lade {url} -> {dest} ...", file=sys.stderr)

    def _hook(block_num, block_size, total_size):
        if total_size > 0:
            done = min(block_num * block_size, total_size)
            pct = 100.0 * done / total_size
            print(f"\r[clip_tool]   {pct:5.1f}%  ({done/1e6:.1f}/{total_size/1e6:.1f} MB)",
                  end="", file=sys.stderr)

    urllib.request.urlretrieve(url, tmp, _hook)
    print("", file=sys.stderr)
    tmp.replace(dest)


def ensure_checkpoint(weights_dir: Path = DEFAULT_WEIGHTS_DIR, feature: str = None) -> Path:
    """Ensure the model checkpoint (and SlowFast weights if needed) exist.

    Returns the path to the model checkpoint.
    """
    feature = feature or feature_name()
    weights_dir = Path(weights_dir)
    ckpt_name = f"{feature}_cg_detr_qvhighlight.ckpt"
    ckpt_path = weights_dir / ckpt_name
    if not ckpt_path.exists():
        _download(f"{ZENODO_BASE}/{ckpt_name}", ckpt_path)
    return ckpt_path


def ensure_slowfast(weights_dir: Path = DEFAULT_WEIGHTS_DIR) -> Path:
    """Fetch SlowFast weights (only needed for clip_slowfast features)."""
    weights_dir = Path(weights_dir)
    path = weights_dir / "SLOWFAST_8x8_R50.pkl"
    if not path.exists():
        _download(SLOWFAST_URL, path)
    return path


if __name__ == "__main__":
    p = ensure_checkpoint()
    print(f"Checkpoint bereit: {p}")
