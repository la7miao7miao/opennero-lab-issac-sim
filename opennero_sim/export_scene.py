"""Export the composed OpenNero lab workcell USD stage without launching Isaac Kit.

Usage:
    python -m opennero_sim.export_scene --output outputs/opennero_workcell.usd --bottle ganten
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Usd

from opennero_sim.asset_spec import BOTTLE_SPECS, DEFAULT_BOTTLE_VARIANT, ROOT
from opennero_sim.scene_builder import build_stage


def export_workcell_usd(
    output: Path,
    *,
    bottle_variant: str = DEFAULT_BOTTLE_VARIANT,
    include_display_bottles: bool = True,
) -> Path:
    """Compose the OpenNero lab workcell into an in-memory USD stage and export it."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    build_stage(
        stage,
        bottle_variant=bottle_variant,
        include_display_bottles=include_display_bottles,
    )
    if not stage.Export(str(output)):
        raise RuntimeError(f"Failed to export USD stage to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/opennero_workcell.usd",
        help="Destination .usd or .usda file path",
    )
    parser.add_argument(
        "--bottle",
        choices=tuple(BOTTLE_SPECS),
        default=DEFAULT_BOTTLE_VARIANT,
        help="Active bottle variant placed at the task target",
    )
    parser.add_argument(
        "--no-display-bottles",
        action="store_true",
        help="Omit the two non-active display bottles on the left side of the shelf",
    )
    args = parser.parse_args()
    out = export_workcell_usd(
        args.output,
        bottle_variant=args.bottle,
        include_display_bottles=not args.no_display_bottles,
    )
    print(f"Exported OpenNero workcell USD to: {out}")


if __name__ == "__main__":
    main()
