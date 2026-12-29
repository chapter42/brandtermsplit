from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# dist/app.py is its own version (no Google login, BigQuery step first); these are plain copies.
COPIES = ("analysis.py", "LICENSE")


@pytest.mark.parametrize("name", COPIES)
def test_dist_copy_matches_the_source(name):
    assert (ROOT / "dist" / name).read_bytes() == (ROOT / name).read_bytes(), (
        f"dist/{name} differs from {name}: copy it again")
