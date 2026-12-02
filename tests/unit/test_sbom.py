"""SBOM generation (AC-186/AC-200 supply-chain evidence)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "generate_sbom", ROOT / "scripts" / "generate_sbom.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sbom_is_cyclonedx_without_the_project_itself() -> None:
    module = _load_module()
    bom = module.build_sbom()
    assert bom["bomFormat"] == "CycloneDX"
    assert bom["specVersion"] == "1.5"
    components = bom["components"]
    assert components
    names = {str(component["name"]).lower() for component in components}
    assert "torch" in names
    assert "tensorcompact-engine" not in names
    assert all(str(component["purl"]).startswith("pkg:pypi/") for component in components)
    assert bom["metadata"]["component"]["name"] == "tensorcompact-engine"
