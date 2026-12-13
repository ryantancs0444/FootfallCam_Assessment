"""Check access to the gated SAM 3 checkpoint by downloading only config.json.

The user does these steps, never this script:
  1. accept the licence at https://huggingface.co/facebook/sam3
  2. run `hf auth login` in a terminal with the venv active
This script never reads, prints or stores the token.

Usage (from the project folder):
  python scripts/check_sam3_access.py
Exit codes: 0 = granted, 2 = not granted (licence or login), 3 = other error.
"""

from __future__ import annotations

import sys

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

REPO = "facebook/sam3"


def main() -> int:
    try:
        path = hf_hub_download(repo_id=REPO, filename="config.json")
    except GatedRepoError:
        print(f"NOT GRANTED: {REPO} is gated. Accept the licence on the model page and run `hf auth login`.")
        return 2
    except RepositoryNotFoundError:
        print(f"NOT GRANTED: {REPO} not visible to this account (licence or login).")
        return 2
    except Exception as exc:  # network or other failure: report the type only
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 3
    print(f"GRANTED: downloaded config.json -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
