"""Named end-to-end ablations with isolated outputs and a preview mode."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from rankground.arguments import ArgumentParser

VARIANTS = {
    "baseline": [],
    "direct": ["--stage", "direct"],
    "uniform": ["--reranker-strategy", "uniform"],
    "no-upsample": ["--no-upsample"],
    "no-guide": ["--no-guide-text"],
    "spatial-hint": ["--spatial-hint"],
}
CONTROLLED = {"output", "reranker_output", "reranker_json", "prepared_json"}
VARIANT_FLAGS = {
    "stage",
    "reranker_strategy",
    "no_upsample",
    "upsample_factor",
    "use_guide_text",
    "no_guide_text",
    "spatial_hint",
}


def _matches(key, protected):
    """True if ``key`` names a protected flag exactly or as an argparse abbreviation.

    ``rankground infer`` uses argparse's default ``allow_abbrev=True``, so a
    unique prefix such as ``--reranker-o`` would silently resolve to
    ``--reranker-output``. Reject any (non-empty) prefix of a protected flag.
    """
    return bool(key) and any(name.startswith(key) for name in protected)


def build_commands(variants, output_dir, common):
    if len(set(variants)) != len(variants):
        raise ValueError("Choose each variant only once.")
    for token in common:
        if token.startswith("--"):
            key = token[2:].split("=", 1)[0].replace("-", "_")
            if _matches(key, CONTROLLED):
                raise ValueError(
                    f"The suite owns output/cache paths ({token!r} is or abbreviates "
                    "a controlled flag); use --output-dir."
                )
            if _matches(key, VARIANT_FLAGS):
                raise ValueError(
                    f"Choose variant switches with --variants, not common arguments "
                    f"({token!r} is or abbreviates a variant flag)."
                )
    commands = []
    for name in variants:
        folder = Path(output_dir) / name
        commands.append(
            [
                sys.executable,
                "-m",
                "rankground",
                "infer",
                *common,
                *VARIANTS[name],
                "--reranker-output",
                str(folder / "coverage.json"),
                "--output",
                str(folder / "grounding.json"),
            ]
        )
    return commands


def main():
    parser = ArgumentParser(prog="rankground ablate", description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=["baseline", "direct", "uniform", "no-upsample"],
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New directory for this suite; existing directories are rejected",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without running models"
    )
    parser.add_argument(
        "inference_args",
        nargs=argparse.REMAINDER,
        help="After --, supply the common infer arguments",
    )
    args = parser.parse_args()
    common = args.inference_args
    if common[:1] == ["--"]:
        common = common[1:]
    try:
        commands = build_commands(args.variants, args.output_dir, common)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.dry_run:
        if Path(args.output_dir).exists():
            parser.error("--output-dir already exists; choose a fresh directory")
        Path(args.output_dir).mkdir(parents=True)
    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
