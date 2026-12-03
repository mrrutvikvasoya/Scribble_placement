"""Config loading."""

import yaml


def loadConfig(path):
    """Read a YAML config file into a plain dict."""
    with open(path) as handle:
        return yaml.safe_load(handle)
