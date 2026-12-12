"""Shared test setup.

Every test gets its own empty data folders, so no test can read, change or leave
anything in the real ones (`media/`, `uploads/` next to the code, the meme drop
folder and the export folder in `~/Movies`), whatever it forgets to clean up.
"""

import pytest

from app import storage


@pytest.fixture(autouse=True)
def _own_data_folders(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("kitcut-data")
    media = root / "media"
    monkeypatch.setattr(storage, "MEDIA_DIR", media)
    monkeypatch.setattr(storage, "REELS_DIR", media / "reels")
    monkeypatch.setattr(storage, "LIBRARY_DIR", media / "library")
    monkeypatch.setattr(storage, "UPLOADS_DIR", root / "uploads")
    monkeypatch.setenv("KITCUT_MEMES_DIR", str(root / "memes"))  # dropfolder.default_folder
    monkeypatch.setenv("KITCUT_EXPORT_DIR", str(root / "exports"))  # planning.export_root
