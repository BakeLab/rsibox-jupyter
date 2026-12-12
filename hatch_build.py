"""Include the prebuilt JupyterLab 4 frontend in release distributions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Include prebuilt `@rsibox/jupyter` labextension in wheel shared-data when present."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel":
            return

        root = Path(self.root)
        labext_dir = root / "rsibox_jupyter" / "labextension"
        if not (labext_dir / "package.json").is_file() and version != "editable":
            raise RuntimeError("Build the JupyterLab frontend before building a release wheel")
        if (labext_dir / "package.json").is_file():
            shared_data = build_data.setdefault("shared_data", {})
            shared_data[str(labext_dir)] = "share/jupyter/labextensions/@rsibox/jupyter"
            install_json = root / "install.json"
            if install_json.is_file():
                shared_data[str(install_json)] = (
                    "share/jupyter/labextensions/@rsibox/jupyter/install.json"
                )
