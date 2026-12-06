"""Feature flags.

``MOONSHOT`` (the disputed block) is read from the environment: ``MOONSHOT=1`` turns it on, ``MOONSHOT=0``
off; without the variable the default below applies. Its tests always run; the flag only decides whether the
CLI and the site's demo data include the block by default.
"""

from __future__ import annotations

import os

MOONSHOT_DEFAULT = True


def moonshot_enabled() -> bool:
    raw = os.environ.get("MOONSHOT")
    if raw is None or raw.strip() == "":
        return MOONSHOT_DEFAULT
    return raw.strip().lower() in ("1", "true", "yes", "on")
