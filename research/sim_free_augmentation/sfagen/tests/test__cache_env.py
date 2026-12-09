"""Imported first by unittest discovery ('_' sorts before letters): Robot() caches (S2f) go to a temporary directory during
tests instead of ~/.cache/sfagen."""
import atexit, os, shutil, tempfile

if "SFAGEN_CACHE" not in os.environ:
    _d = tempfile.mkdtemp(prefix="sfagen_test_cache_"); os.environ["SFAGEN_CACHE"] = _d
    atexit.register(shutil.rmtree, _d, True)
