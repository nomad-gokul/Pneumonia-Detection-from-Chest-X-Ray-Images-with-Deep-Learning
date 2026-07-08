"""Dataset helper utilities ported from the notebook."""

import os
import random

import numpy as np
from sklearn.utils import class_weight


def select_image_by_category(image_dir, image_count_per_category):
    """Randomly select ``image_count_per_category`` files from each class.

    ``image_dir`` is expected to contain one sub-directory per class.  Returns a
    dict mapping each class name to a list of selected file paths (using ``/``
    as separator, matching the notebook).  Selection within a class is without
    replacement (assuming ``image_count_per_category`` does not exceed the
    number of files available in that class).

    Note: the original notebook seeded the running index with ``-1`` and used it
    directly, which (via negative indexing) could return the same file twice.
    This port draws a fresh random index for every pick so the "without
    replacement" contract actually holds.
    """
    classes = os.listdir(image_dir)
    class_count = len(classes)

    image_file_paths = {}

    for i in range(class_count):
        subdir_path = image_dir + "/" + classes[i]
        subdir_files = os.listdir(subdir_path)

        subdir_file_count = len(subdir_files)

        subdir_file_mem = set()

        image_file_paths[classes[i]] = []

        for _ in range(image_count_per_category):
            subdir_file_index = random.randint(0, subdir_file_count - 1)
            while subdir_file_index in subdir_file_mem:
                subdir_file_index = random.randint(0, subdir_file_count - 1)

            subdir_file_mem.add(subdir_file_index)

            subdir_file_name = subdir_files[subdir_file_index]
            subdir_file_path = subdir_path + "/" + subdir_file_name

            image_file_paths[classes[i]].append(subdir_file_path)

    return image_file_paths


def get_weight(y):
    """Return balanced class weights for label array ``y``.

    Thin wrapper around :func:`sklearn.utils.class_weight.compute_class_weight`
    using the ``"balanced"`` strategy.
    """
    classes = np.unique(y)
    class_weight_current = class_weight.compute_class_weight(
        class_weight="balanced", classes=classes, y=y
    )
    return class_weight_current
