"""Generate slide-disjoint Camelyon17-WILDS stream manifests for all CMP784 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset.camelyon17 import build_all_camelyon17_manifests  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root-dir",
        type=Path,
        required=True,
        help="Root directory containing camelyon17_v1.0 (e.g. /content/camelyon17_local).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where .pt stream manifests and manifests_summary.json will be written.",
    )
    parser.add_argument(
        "--existing-val-manifest",
        type=Path,
        default=None,
        help="Optional existing validation_indices.pt so generated eval streams exclude its exact slides.",
    )
    parser.add_argument(
        "--val-slides-per-hospital",
        type=int,
        default=2,
        help="Number of slides per target hospital reserved for validation tuning (default: 2 of 10).",
    )
    parser.add_argument(
        "--cap-per-hospital",
        type=int,
        default=15000,
        help="Max patches per target hospital in evaluation streams (default: 15000).",
    )
    parser.add_argument(
        "--forgetting-source-cap",
        type=int,
        default=15000,
        help="Number of source id_val patches interleaved into forgetting streams (default: 15000).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 999],
        help="Stream seeds to generate (default: 42 123 999).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_all_camelyon17_manifests(
        output_dir=args.output_dir,
        root_dir=args.root_dir,
        existing_val_manifest=args.existing_val_manifest,
        val_slides_per_hospital=args.val_slides_per_hospital,
        cap_per_hospital=args.cap_per_hospital,
        forgetting_source_cap=args.forgetting_source_cap,
        seeds=args.seeds,
    )
    print(f"Generated {len(summary['manifests'])} manifests in {args.output_dir}:")
    print(json.dumps(summary["val_slides_by_hospital"], indent=2))
    for name, meta in summary["manifests"].items():
        per_h = ", ".join(
            f"h{h_id}:n={h_info['count']}/tumor={h_info['tumor_fraction']:.4f}"
            for h_id, h_info in meta["per_hospital"].items()
        )
        print(
            f"  - {name}: total={meta['total']}, "
            f"tumor_frac={meta['overall_tumor_fraction']:.4f} [{per_h}]"
        )


if __name__ == "__main__":
    main()
