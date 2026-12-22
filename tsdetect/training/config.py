"""config.json of a weights directory."""
import json
from pathlib import Path

from ..labels import BASE_TYPES, EVENT_TYPES


def update_config(directory, **parts):
    """Write the given parts into config.json, keeping what is already there."""
    path = Path(directory) / "config.json"
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
    else:
        config = {"format_version": 1, "base_types": list(BASE_TYPES), "event_types": list(EVENT_TYPES),
                  "seasonality": {"candidate_periods": [7, 12, 24, 52]}}
    config.update(parts)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config
