"""Progress messages for long benchmark runs.

Messages go to the ``atomdefectkit.progress`` logger at INFO level, so a library
user can silence or redirect them with :mod:`logging`. Scripts that want to see
them call ``logging.basicConfig(level=logging.INFO)``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("atomdefectkit.progress")


def progress(message: str) -> None:
    """Log a progress message at INFO level."""
    logger.info(message)
