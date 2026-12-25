"""Readiness check for the optional upstream Prithvi burn-scar checkpoint.

This project does not bundle the 1.2 GB checkpoint. Run this script to inspect
the aligned configuration and test whether a local checkpoint exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wildfire_scar_mapping.prithvi import (
    PRITHVI_CHECKPOINT_URL,
    PRITHVI_CONFIG,
    PRITHVI_REPO_ID,
    prithvi_status,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional local path to burn_scars_Prithvi_100M.pth",
    )
    args = parser.parse_args()
    default_path = Path("models/prithvi/burn_scars_Prithvi_100M.pth")
    weights = args.weights or default_path
    status = prithvi_status(weights)
    payload = {
        "status": status,
        "upstream_repo": PRITHVI_REPO_ID,
        "checkpoint_url": PRITHVI_CHECKPOINT_URL,
        "aligned_config": PRITHVI_CONFIG,
        "measured_metrics": None,
        "note": (
            "No Prithvi inference or fine-tune was executed in the CPU/offline build. "
            "The module provides the official normalization/224px preprocessing bridge and "
            "documents the legacy geospatial_fm/MMSegmentation dependency."
        ),
    }
    print(json.dumps(payload, indent=2))
    if not status["local_file_present"]:
        print(
            "\nCheckpoint not found locally. Downloading is optional and requires network; "
            "do not commit the 1.2 GB file."
        )


if __name__ == "__main__":
    main()
