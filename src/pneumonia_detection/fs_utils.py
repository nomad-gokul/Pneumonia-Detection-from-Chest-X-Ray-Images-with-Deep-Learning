"""Filesystem helper utilities.

Ported from the notebook cells that create, remove, clear and count files in
directories.  The functions intentionally swallow errors and return booleans
(matching the notebook behaviour) so callers can branch on success.
"""

import os
import shutil


def create_directory(directory_path, remove=False):
    """Create ``directory_path``.

    If ``remove`` is True and the directory already exists it is removed and
    recreated.  Returns True on success, False otherwise.
    """
    if remove and os.path.exists(directory_path):
        try:
            shutil.rmtree(directory_path)
            os.mkdir(directory_path)
        except OSError:
            print("Could not remove directory : ", directory_path)
            return False
    else:
        try:
            os.mkdir(directory_path)
        except OSError:
            print("Could not create directory: ", directory_path)
            return False

    return True


def remove_directory(directory_path):
    """Remove ``directory_path`` recursively if it exists.

    Returns True on success (including when the path does not exist), False if
    removal failed.
    """
    if os.path.exists(directory_path):
        try:
            shutil.rmtree(directory_path)
        except OSError:
            print("Could not remove directory : ", directory_path)
            return False

    return True


def clear_directory(directory_path):
    """Remove every file and sub-directory inside ``directory_path``.

    The directory itself is preserved.  Returns True.
    """
    dirs_files = os.listdir(directory_path)

    for item in dirs_files:
        item_path = os.path.join(directory_path, item)

        try:
            if os.path.isfile(item_path):
                os.unlink(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
        except OSError as e:
            print(e)

    return True


def remove_empty_folders(path, remove_root=True):
    """Recursively delete empty sub-folders under ``path``.

    When ``remove_root`` is True the top-level ``path`` is also removed if it
    ends up empty.
    """
    if not os.path.isdir(path):
        return

    # remove empty subfolders
    files = os.listdir(path)

    if len(files):
        for f in files:
            fullpath = os.path.join(path, f)

            if os.path.isdir(fullpath):
                remove_empty_folders(fullpath)

    # if folder empty, delete it
    files = os.listdir(path)

    if len(files) == 0 and remove_root:
        print("Removing empty folder:", path)
        os.rmdir(path)


def dir_file_count(directory):
    """Return the total number of files under ``directory`` (recursively)."""
    return sum(len(files) for _, _, files in os.walk(directory))


def subdirectory_file_count(master_directory):
    """Count files in each immediate sub-directory of ``master_directory``.

    Returns a tuple ``(names, counts)`` where ``names[i]`` has ``counts[i]``
    files directly inside it.
    """
    subdirectories = os.listdir(master_directory)

    subdirectory_names = []
    subdirectory_file_counts = []

    for subdirectory in subdirectories:
        current_directory = os.path.join(master_directory, subdirectory)
        file_count = len(os.listdir(current_directory))
        subdirectory_names.append(subdirectory)
        subdirectory_file_counts.append(file_count)

    return subdirectory_names, subdirectory_file_counts
