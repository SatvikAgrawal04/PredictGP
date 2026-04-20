from __future__ import annotations

from src.data.ingestion import build_cli_parser, run_cli


def main() -> int:
    parser = build_cli_parser()
    args = parser.parse_args()
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
