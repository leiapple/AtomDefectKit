"""Run the defect benchmark from a checkout; same as the ``atomdefectkit`` command.

See :mod:`atomdefectkit.cli` or ``python scripts/run_benchmark.py --help``.
"""

from atomdefectkit.cli import MODEL_PRESETS, main, parse_args

__all__ = ["MODEL_PRESETS", "main", "parse_args"]

if __name__ == "__main__":
    main()
