"""Disease metadata lookup: joins raw model labels with treatment info."""

import json
from pathlib import Path


class DiseaseInfoService:
    """Loads disease_info.json and resolves class labels to metadata."""

    def __init__(self, info_path: str | Path, class_names_path: str | Path):
        self._info: dict[str, dict] = json.loads(Path(info_path).read_text())
        self._class_names: list[str] = [
            line.strip()
            for line in Path(class_names_path).read_text().splitlines()
            if line.strip()
        ]

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    def get_info(self, label: str) -> dict:
        """Return metadata for a class label, with sensible fallbacks."""
        info = self._info.get(label)
        if info is not None:
            return info
        # Fallback for labels missing from disease_info.json
        is_healthy = "healthy" in label.lower()
        return {
            "display_name": label.replace("___", " — ").replace("_", " "),
            "crop": "Unknown",
            "is_healthy": is_healthy,
            "description": "No description available for this class.",
            "prevention": [],
            "recommended_supplement": "Consult a local agricultural extension service.",
        }
