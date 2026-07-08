import os

import pytest

from pneumonia_detection import fs_utils


def test_create_directory_creates_new(tmp_path):
    target = tmp_path / "new_dir"
    assert fs_utils.create_directory(str(target)) is True
    assert target.is_dir()


def test_create_directory_fails_when_exists_without_remove(tmp_path):
    target = tmp_path / "exists"
    target.mkdir()
    assert fs_utils.create_directory(str(target)) is False


def test_create_directory_with_remove_recreates_and_empties(tmp_path):
    target = tmp_path / "exists"
    target.mkdir()
    (target / "leftover.txt").write_text("data")

    assert fs_utils.create_directory(str(target), remove=True) is True
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_create_directory_fails_on_missing_parent(tmp_path):
    target = tmp_path / "missing_parent" / "child"
    assert fs_utils.create_directory(str(target)) is False
    assert not target.exists()


def test_remove_directory_removes_existing(tmp_path):
    target = tmp_path / "to_remove"
    target.mkdir()
    (target / "f.txt").write_text("x")

    assert fs_utils.remove_directory(str(target)) is True
    assert not target.exists()


def test_remove_directory_noop_when_missing(tmp_path):
    target = tmp_path / "does_not_exist"
    assert fs_utils.remove_directory(str(target)) is True


def test_clear_directory_removes_files_and_subdirs_but_keeps_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "file.txt").write_text("x")
    sub = root / "sub"
    sub.mkdir()
    (sub / "nested.txt").write_text("y")

    assert fs_utils.clear_directory(str(root)) is True
    assert root.is_dir()
    assert list(root.iterdir()) == []


def test_remove_empty_folders_removes_nested_empty(tmp_path):
    root = tmp_path / "root"
    (root / "empty_a" / "empty_b").mkdir(parents=True)

    fs_utils.remove_empty_folders(str(root))
    assert not root.exists()


def test_remove_empty_folders_keeps_root_when_remove_root_false(tmp_path):
    root = tmp_path / "root"
    (root / "empty_child").mkdir(parents=True)

    fs_utils.remove_empty_folders(str(root), remove_root=False)
    assert root.is_dir()
    assert list(root.iterdir()) == []


def test_remove_empty_folders_keeps_non_empty(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    keep = root / "keep"
    keep.mkdir()
    (keep / "file.txt").write_text("x")

    fs_utils.remove_empty_folders(str(root))
    assert keep.is_dir()
    assert (keep / "file.txt").exists()


def test_remove_empty_folders_noop_on_nonexistent(tmp_path):
    # Should simply return without raising.
    assert fs_utils.remove_empty_folders(str(tmp_path / "nope")) is None


def test_dir_file_count_counts_recursively(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.txt").write_text("2")
    (sub / "c.txt").write_text("3")

    assert fs_utils.dir_file_count(str(tmp_path)) == 3


def test_dir_file_count_empty(tmp_path):
    assert fs_utils.dir_file_count(str(tmp_path)) == 0


def test_create_directory_remove_branch_failure_returns_false(tmp_path, monkeypatch):
    target = tmp_path / "exists"
    target.mkdir()

    def boom(_):
        raise OSError("cannot remove")

    monkeypatch.setattr(fs_utils.shutil, "rmtree", boom)
    assert fs_utils.create_directory(str(target), remove=True) is False


def test_remove_directory_failure_returns_false(tmp_path, monkeypatch):
    target = tmp_path / "exists"
    target.mkdir()

    def boom(_):
        raise OSError("cannot remove")

    monkeypatch.setattr(fs_utils.shutil, "rmtree", boom)
    assert fs_utils.remove_directory(str(target)) is False


def test_clear_directory_swallows_unlink_errors(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    root.mkdir()
    (root / "file.txt").write_text("x")

    def boom(_):
        raise OSError("cannot unlink")

    monkeypatch.setattr(fs_utils.os, "unlink", boom)
    # Errors are printed and swallowed; the call still returns True.
    assert fs_utils.clear_directory(str(root)) is True
    assert "cannot unlink" in capsys.readouterr().out


def test_subdirectory_file_count(tmp_path):
    normal = tmp_path / "Normal"
    pneumonia = tmp_path / "Pneumonia"
    normal.mkdir()
    pneumonia.mkdir()
    (normal / "n1.jpg").write_text("x")
    (pneumonia / "p1.jpg").write_text("x")
    (pneumonia / "p2.jpg").write_text("x")

    names, counts = fs_utils.subdirectory_file_count(str(tmp_path))

    counts_by_name = dict(zip(names, counts))
    assert counts_by_name == {"Normal": 1, "Pneumonia": 2}
