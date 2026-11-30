"""Command-line entry points for independent simulation and decoding."""
import argparse

from . import decode, simulate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    encode = commands.add_parser("simulate", help="Encode a CSV of still images")
    encode.add_argument("manifest")
    encode.add_argument("--output-dir", required=True)
    encode.add_argument("--encoder", default="tribev2")
    encode.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, or auto (default: cpu)")
    encode.add_argument("--cpu-threads", type=int, default=2, help="PyTorch CPU threads (default: 2)")
    encode.add_argument("--hub-cache", help="Hugging Face hub cache directory")
    encode.add_argument("--feature-cache", help="Directory for intermediate encoding features")

    replay = commands.add_parser("decode", help="Decode a saved response directory or manifest")
    replay.add_argument("responses")
    replay.add_argument("--output-dir", required=True)
    replay.add_argument("--decoder", default="gclda-terms")
    replay.add_argument("--decoder-cache", help="Directory for the pinned Gradec assets")
    replay.add_argument("--top-k", type=int, help="Keep this many terms per stimulus, or omit for the full vocabulary")

    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        print(simulate(**args) if command == "simulate" else decode(**args))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"stimulus-brain {command}: {exc}\n")


if __name__ == "__main__":
    main()
