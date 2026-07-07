from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT/"config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["output_dir"] = Path(cfg["output_dir"])
    cfg["models_dir"] = Path(cfg["models_dir"])

    return cfg

def video_output_dir(cfg:dict, video_path: str | Path) -> Path:
    out = cfg["output_dir"]/Path(video_path).stem
    out.mkdir(parents = True, exist_ok = True)
    return out