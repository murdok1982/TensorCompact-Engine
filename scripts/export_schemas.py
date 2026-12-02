#!/usr/bin/env python3
"""Export versioned JSON Schemas for the contracts that have them.

Currently: the serialised ``HardwareProfile`` (AC-014). The manifest schema is
exported by ``tensorcompact.serialization.serializer.write_schema``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tensorcompact.hardware.hardware_profile import HardwareProfile  # noqa: E402


def main() -> int:
    output = ROOT / "schemas" / "hardware_profile.schema.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    schema = HardwareProfile.model_json_schema(mode="serialization")
    output.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"schema written: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
