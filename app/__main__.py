"""Command-line entry point."""

import argparse

from . import server


def main() -> None:
    parser = argparse.ArgumentParser(description="拼版小票训练与识读工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server.main(args.host, args.port)


if __name__ == "__main__":
    main()
