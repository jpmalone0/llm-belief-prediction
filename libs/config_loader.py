from pathlib import Path
import yaml

def load_config(config_file: Path):
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    return config
