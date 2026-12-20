"""Compare the bot's loaded configuration with the API's saved configuration."""

import hashlib
from typing import Any

import yaml


def config_revision(config: dict[str, Any]) -> str:
    canonical = yaml.safe_dump(config, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
