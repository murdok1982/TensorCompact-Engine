#!/usr/bin/env python3
"""Generate a CycloneDX 1.5 SBOM from the installed environment (stdlib only).

The project itself is marked as the metadata component and excluded from the
dependency list. Editable installs are included by name/version but have no
reliable distribution hash, so no hash is claimed for them.

Usage:
    python scripts/generate_sbom.py [--output reports/sbom.cdx.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

PROJECT_NAME = "tensorcompact-engine"
ROOT = Path(__file__).resolve().parent.parent


def _purl(name: str, version: str) -> str:
    normalized = re.sub(r"[-_.]+", "-", name).lower()
    return f"pkg:pypi/{normalized}@{version}"


def _component(dist: metadata.Distribution) -> dict[str, object]:
    name = dist.metadata["Name"] or "unknown"
    version = dist.version or "0"
    component: dict[str, object] = {
        "type": "library",
        "name": name,
        "version": version,
        "purl": _purl(name, version),
    }
    try:
        license_text = dist.metadata["License"]
    except KeyError:
        license_text = None
    if license_text and len(license_text) <= 200:
        component["licenses"] = [{"license": {"name": license_text}}]
    return component


def build_sbom() -> dict[str, Any]:
    project_version = "0.1.0"
    components: dict[str, dict[str, object]] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or name.lower() == PROJECT_NAME:
            continue
        component = _component(dist)
        key = str(component["purl"])
        components[key] = component
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(),
            "tools": [
                {
                    "vendor": "TensorCompact-Engine",
                    "name": "generate_sbom.py",
                    "version": project_version,
                }
            ],
            "component": {
                "type": "application",
                "name": PROJECT_NAME,
                "version": project_version,
                "purl": _purl(PROJECT_NAME, project_version),
            },
        },
        "components": [components[key] for key in sorted(components)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/sbom.cdx.json")
    args = parser.parse_args()
    payload = build_sbom()
    path = Path(args.output)
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    components = payload["components"]
    print(f"SBOM written: {path} ({len(components)} components)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
