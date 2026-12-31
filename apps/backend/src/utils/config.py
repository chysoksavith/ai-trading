from pathlib import Path
import yaml

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parents[1]


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    p = Path(path)
    if not p.exists():
        for base in (BACKEND_DIR, REPO_ROOT):
            candidate = base / p
            if candidate.exists():
                p = candidate
                break

    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg.get("paths")
    if isinstance(paths, dict):
        for key in ("raw_dir", "train_dataset", "models_dir"):
            val = paths.get(key)
            if isinstance(val, str) and not Path(val).is_absolute():
                if not Path(val).exists():
                    resolved = REPO_ROOT / val
                    if resolved.exists() or resolved.parent.exists():
                        paths[key] = str(resolved)
    return cfg
