import os
import yaml
from typing import Any

class ConfigNode:
    """Wraps dictionary to allow dot notation lookup."""
    def __init__(self, data: dict[str, Any]):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, ConfigNode(value))
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:
        return str(self.__dict__)

_config_cache: ConfigNode | None = None

def get_config(config_path: str = "d:/Projects/Urban-Disaster-Response-Digital-Twin/configs/config.yaml") -> ConfigNode:
    """Loads and caches the configuration from config.yaml."""
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at {config_path}")

    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)

    _config_cache = ConfigNode(data)
    return _config_cache
