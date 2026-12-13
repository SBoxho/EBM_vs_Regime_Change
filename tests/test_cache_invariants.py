"""Pin the code hashes that key the fit caches (Tier 1 rule: one wrong edit would invalidate
thousands of cached fits, including the 41,500 BTC vol perm-surrogate fits of D-65).

If this fails, a file matched by ``runner.jobs.FIT_CODE_FILES`` or ``surfloor_perm.py`` changed, or a
new file landed under those globs. Revert it; new code goes in non-hashed modules.
"""

from ebmregime import surfloor_perm as Q
from ebmregime.runner.jobs import fit_code_files, fit_code_hash

FIT_CODE_HASH = "5d2f0c664231bf9593f30f64f53e1a4e87fc15a4a0ee61fb63d602b1c7dddd72"
PERM_CODE_HASH = "c20d8c80669964d9f8645c30cc4a343ce65ef749b7c386da27aa465b9bb9ffa5"
FIT_CODE_FILE_LIST = [
    "config.py", "models/__init__.py", "models/ebm.py", "panel.py", "runner/execute.py", "runner/jobs.py",
    "series.py", "splits/__init__.py", "splits/bags.py", "splits/windows.py", "stability/surrogate.py",
]


def test_fit_code_files_unchanged():
    assert fit_code_files() == FIT_CODE_FILE_LIST


def test_fit_code_hash_pinned():
    assert fit_code_hash() == FIT_CODE_HASH


def test_perm_code_hash_pinned():
    assert Q.code_hash() == PERM_CODE_HASH


# surfloor_power.py and surfloor_block.py hash their own bytes into their fit caches
# (data/cache/surfloor_power, data/cache/fits_perm_mb*); pin them too (LF-normalised sha256).
OWN_HASHED_FILES = {
    "surfloor_perm.py": "f49bb765d328bdf567a431ce2ab00d153fc37de3302eb902b65ab59c54319e4c",
    "surfloor_power.py": "500410350e006355d0c05167b68d7132119541d83a9e6d72c1b9cc62ef4fe490",
    "surfloor_block.py": "d04a6c2c6308c8fa6f553ba728717a430f0319f9283a9a2307de630d9cde7f58",
}


def test_self_hashed_modules_unchanged():
    import hashlib

    from ebmregime.runner.jobs import PACKAGE_ROOT

    for rel, want in OWN_HASHED_FILES.items():
        data = (PACKAGE_ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == want, rel
