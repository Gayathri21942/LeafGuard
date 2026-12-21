"""Data integrity tests for the 39-class disease metadata mapping.

Verifies class_names.txt <-> disease_info.json consistency: all 39 labels
present, no missing/empty fields, valid indices, and healthy/background
flags consistent with label names.

Run: pytest tests/test_mappings.py -v
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES_PATH = ROOT / "data" / "class_names.txt"
DISEASE_INFO_PATH = ROOT / "data" / "disease_info.json"
DATASET_DIR = (
    ROOT / "data" / "PlantVillage"
    / "Plant_leave_diseases_dataset_without_augmentation"
)

REQUIRED_FIELDS = {
    "display_name",
    "crop",
    "is_healthy",
    "description",
    "prevention",
    "recommended_supplement",
}


@pytest.fixture(scope="module")
def class_names() -> list[str]:
    return [
        line.strip()
        for line in CLASS_NAMES_PATH.read_text().splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def disease_info() -> dict:
    return json.loads(DISEASE_INFO_PATH.read_text())


# ---------------------------------------------------------------------------
# Class list integrity
# ---------------------------------------------------------------------------

def test_exactly_39_classes(class_names):
    assert len(class_names) == 39


def test_class_names_unique(class_names):
    assert len(set(class_names)) == 39


def test_class_names_nonempty(class_names):
    assert all(name.strip() for name in class_names)


def test_class_names_match_dataset_folders(class_names):
    """Every class label must correspond to a real dataset folder."""
    if not DATASET_DIR.exists():
        pytest.skip("Dataset directory not present")
    folders = {p.name for p in DATASET_DIR.iterdir() if p.is_dir()}
    assert set(class_names) == folders


# ---------------------------------------------------------------------------
# Metadata coverage & field validation
# ---------------------------------------------------------------------------

def test_all_classes_have_metadata(class_names, disease_info):
    missing = [c for c in class_names if c not in disease_info]
    assert not missing, f"classes missing from disease_info.json: {missing}"


def test_no_orphan_metadata_entries(class_names, disease_info):
    orphans = [k for k in disease_info if k not in class_names]
    assert not orphans, f"disease_info.json keys not in class_names.txt: {orphans}"


@pytest.mark.parametrize("label", [line.strip() for line in CLASS_NAMES_PATH.read_text().splitlines() if line.strip()])
def test_metadata_fields_complete(label, disease_info):
    info = disease_info[label]
    assert REQUIRED_FIELDS <= set(info), f"{label}: missing fields"
    assert info["display_name"].strip(), f"{label}: empty display_name"
    assert info["crop"].strip(), f"{label}: empty crop"
    assert info["description"].strip(), f"{label}: empty description"
    assert info["recommended_supplement"].strip(), (
        f"{label}: empty recommended_supplement"
    )
    assert isinstance(info["is_healthy"], bool), f"{label}: is_healthy not bool"
    assert isinstance(info["prevention"], list) and info["prevention"], (
        f"{label}: prevention must be a non-empty list"
    )
    assert all(isinstance(s, str) and s.strip() for s in info["prevention"]), (
        f"{label}: prevention items must be non-empty strings"
    )


def test_healthy_flag_consistency(class_names, disease_info):
    """is_healthy must agree with the 'healthy' token in the class label."""
    for label in class_names:
        info = disease_info[label]
        has_healthy_token = "healthy" in label.lower()
        is_bg = "background" in label.lower()
        if is_bg:
            continue  # background class is neither healthy nor diseased
        assert info["is_healthy"] == has_healthy_token, (
            f"{label}: is_healthy={info['is_healthy']} but label implies {has_healthy_token}"
        )


def test_background_class_present(class_names):
    """The non-leaf class is required for the 'not a valid leaf' warning."""
    assert "Background_without_leaves" in class_names


def test_disease_vs_healthy_counts(class_names, disease_info):
    healthy = [c for c in class_names if disease_info[c]["is_healthy"]]
    diseased = [
        c for c in class_names
        if not disease_info[c]["is_healthy"]
        and "background" not in c.lower()
    ]
    assert len(healthy) == 12
    assert len(diseased) == 26
