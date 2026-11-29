"""Unified command line, with model runtimes imported only when needed."""

import argparse
import importlib
import sys

from rankground import __version__

COMMANDS = {
    "infer": ("rankground.inference.pipeline", "Rank crops and ground the top crop"),
    "rank": ("rankground.inference.reranker", "Score crops and evaluate coverage"),
    "train": ("rankground.training.trainer", "Fine-tune a reranker with LoRA"),
    "merge": ("rankground.training.merge", "Merge a LoRA adapter"),
    "ablate": ("rankground.experiments.sweep", "Run a named comparison suite"),
}

_EPILOG = (
    "subcommands:\n"
    + "\n".join(f"  {name:<8} {info[1]}" for name, info in COMMANDS.items())
    + "\n\nexample:\n"
    "  rankground infer --dataset sspro \\\n"
    "    --annotation-dir /path/to/annotations --image-dir /path/to/images"
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="rankground",
        description="RankGround: crop, rank, ground.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        metavar="COMMAND",
        help="Subcommand to run (see list below)",
    )
    if not argv or argv[0] in {"-h", "--help"}:
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    sys.argv = [f"rankground {command}", *argv[1:]]
    if command == "train":
        # Parse/help before importing torch or initializing any distributed state.
        from rankground.training.options import build_parser

        build_parser().parse_args()
    importlib.import_module(COMMANDS[command][0]).main()


if __name__ == "__main__":
    main()
