"""Shared utilities for the Pneumonia Detection project.

This module collects the helper functions that were previously redefined
inline in the analysis notebooks (directory handling, timestamps, plotting
helpers, training/evaluation visualization, TensorFlow/Keras resets, etc.).

Keeping a single copy here removes the duplicated code that had accumulated
across the notebooks and gives every notebook one shared, tested source of
truth. Notebooks can simply do ``from utils import *`` (or import the names
they need).
"""

import os
import re
import gc
import random
import datetime

import numpy as np
import cv2

import seaborn as sns
import matplotlib.pyplot as plt

import shutil

import tensorflow as tf
from keras import backend as K

from sklearn.utils import class_weight


# --------------------------------------------------------------------------- #
# Directory utilities
# --------------------------------------------------------------------------- #
def _safe(operation, error_message):
    """Run ``operation`` returning True on success, or print ``error_message``
    and return False on failure.

    Centralizes the repeated ``try/except -> print -> return False`` pattern
    that the directory helpers used to duplicate.
    """
    try:
        operation()
        return True
    except Exception:
        print(error_message)
        return False


def create_directory(directory_path, remove=False):
    """Create ``directory_path``. If ``remove`` is True and it already exists,
    remove it first and recreate it."""
    if remove and os.path.exists(directory_path):
        return _safe(
            lambda: (shutil.rmtree(directory_path), os.mkdir(directory_path)),
            "Could not remove directory : " + str(directory_path),
        )
    return _safe(
        lambda: os.mkdir(directory_path),
        "Could not create directory: " + str(directory_path),
    )


def remove_directory(directory_path):
    """Remove ``directory_path`` if it exists."""
    if os.path.exists(directory_path):
        return _safe(
            lambda: shutil.rmtree(directory_path),
            "Could not remove directory : " + str(directory_path),
        )
    return True


def clear_directory(directory_path):
    """Remove every file/sub-directory inside ``directory_path``."""
    dirs_files = os.listdir(directory_path)

    for item in dirs_files:
        item_path = directory_path + item

        try:
            if os.path.isfile(item_path):
                os.unlink(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
        except Exception as e:
            print(e)

    return True


def remove_empty_folders(path, removeRoot=True):
    """Recursively delete empty sub-folders under ``path``."""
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

    if len(files) == 0 and removeRoot:
        print("Removing empty folder:", path)
        os.rmdir(path)


def dir_file_count(directory):
    """Total number of files (recursively) under ``directory``."""
    return sum([len(files) for r, d, files in os.walk(directory)])


def subdirectory_file_count(master_directory):
    """Return (names, counts) of files in each immediate sub-directory."""
    subdirectories = os.listdir(master_directory)

    subdirectory_names = []
    subdirectory_file_counts = []

    for subdirectory in subdirectories:
        current_directory = os.path.join(master_directory, subdirectory)
        file_count = len(os.listdir(current_directory))
        subdirectory_names.append(subdirectory)
        subdirectory_file_counts.append(file_count)

    return subdirectory_names, subdirectory_file_counts


# --------------------------------------------------------------------------- #
# Misc helpers
# --------------------------------------------------------------------------- #
def date_time(x):
    """Return a formatted timestamp/date string for the given representation."""
    if x == 1:
        return 'Timestamp: {:%Y-%m-%d %H:%M:%S}'.format(datetime.datetime.now())
    if x == 2:
        return 'Timestamp: {:%Y-%b-%d %H:%M:%S}'.format(datetime.datetime.now())
    if x == 3:
        return 'Date now: %s' % datetime.datetime.now()
    if x == 4:
        return 'Date today: %s' % datetime.date.today()


def debug(x):
    """Print ``x`` surrounded by dashes for quick debugging."""
    print("-" * 40, x, "-" * 40)


def name_correct(name):
    """Remove everything except alphabetical/selected characters and title-case."""
    return re.sub(r'[^a-zA-Z,:]', ' ', name).title()


def print_metric(label, value, as_percent=True, suffix="%"):
    """Print a metric using the project's ``label + value`` formatting.

    Replaces the many duplicated ``print("%s%.2f%s" % (...))`` calls.
    """
    if as_percent:
        print("%s%.2f%s" % (label, value * 100, suffix))
    else:
        print("%s%.2f  " % (label, value))


# --------------------------------------------------------------------------- #
# Plot parameter builders
# --------------------------------------------------------------------------- #
def get_reset_subplot_params(nrows, ncols, dpi):
    subplot_params = {}
    subplot_params["nrows"] = nrows
    subplot_params["ncols"] = ncols

    subplot_params["figsize_col"] = subplot_params["ncols"] * 2.5
    subplot_params["figsize_row"] = subplot_params["nrows"] * 2.5
    subplot_params["dpi"] = dpi
    subplot_params["facecolor"] = 'w'
    subplot_params["edgecolor"] = 'k'
    subplot_params["subplot_kw"] = {'xticks': [], 'yticks': []}
    subplot_params["axes.titlesize"] = 'small'
    subplot_params["hspace"] = 0.5
    subplot_params["wspace"] = 0.3

    return subplot_params


def get_reset_plot_params(figsize=(15, 5), title="", xlabel="", ylabel="",
                          legends=[], title_fontsize=18, label_fontsize=14,
                          image_file_name="", save=False, dpi=100,
                          update_image=True):
    plot_params = {}

    plot_params["figsize"] = figsize

    plot_params["title"] = title

    plot_params["xlabel"] = xlabel
    plot_params["ylabel"] = ylabel

    plot_params["legends"] = legends

    plot_params["title_fontsize"] = title_fontsize
    plot_params["axes.titlesize"] = "small"
    plot_params["label_fontsize"] = label_fontsize

    plot_params["image_file_name"] = image_file_name
    plot_params["save"] = save
    plot_params["update_image"] = update_image

    plot_params["subplot"] = None
    return plot_params


# --------------------------------------------------------------------------- #
# Plotting helpers
# --------------------------------------------------------------------------- #
def get_fig_axs(subplot_params):
    fig, axs = plt.subplots(
        nrows=subplot_params["nrows"], ncols=subplot_params["ncols"],
        figsize=(subplot_params["figsize_col"], subplot_params["figsize_row"]),
        dpi=subplot_params["dpi"], facecolor=subplot_params["facecolor"],
        edgecolor=subplot_params["edgecolor"], subplot_kw=subplot_params["subplot_kw"])

    return fig, axs


def _init_image_grid(subplot_params, plot_params):
    """Create the figure/axes grid and apply the shared title/spacing config.

    Both :func:`plot_sample_image` and :func:`show_predictions` used to repeat
    this exact setup block.
    """
    fig, axs = get_fig_axs(subplot_params)
    plt.rcParams.update({'axes.titlesize': plot_params["axes.titlesize"]})
    plt.subplots_adjust(hspace=subplot_params["hspace"], wspace=subplot_params["wspace"])
    return fig, axs


def _save_figure(fig, image_file_name, dpi, update_image):
    """Optionally remove a stale image then save ``fig`` to ``image_file_name``."""
    if update_image and os.path.exists(image_file_name):
        os.remove(image_file_name)
    fig.savefig(image_file_name, dpi=dpi)


def select_image_by_category(image_dir, image_count_per_category):
    classes = os.listdir(image_dir)
    class_count = len(classes)

    image_file_paths = {}

    for i in range(class_count):
        subdir_path = image_dir + "/" + classes[i]
        subdir_files = os.listdir(subdir_path)

        subdir_file_count = len(subdir_files)

        subdir_file_mem = {}

        subdir_file_index = -1

        image_file_paths[classes[i]] = []

        for j in range(image_count_per_category):
            while subdir_file_index in subdir_file_mem:
                subdir_file_index = random.randint(0, subdir_file_count - 1)

            subdir_file_mem[subdir_file_index] = 1

            subdir_file_name = subdir_files[subdir_file_index]
            subdir_file_path = subdir_path + "/" + subdir_file_name

            image_file_paths[classes[i]].append(subdir_file_path)

    return image_file_paths


def plot_sample_image(image_file_paths, plot_params, subplot_params, update_image=True):
    fig, axs = _init_image_grid(subplot_params, plot_params)

    i = 0
    for img_filepath in image_file_paths:
        img = cv2.imread(img_filepath, 1)
        plt.title(img_filepath.split("/")[-1])
        plt.subplot(subplot_params["nrows"], subplot_params["ncols"], i + 1)
        plt.imshow(img)

        plt.xticks([])
        plt.yticks([])

        i = i + 1

    if plot_params["save"]:
        _save_figure(fig, plot_params["image_file_name"],
                     plot_params["dpi"], plot_params["update_image"])

    plt.tight_layout()
    plt.show()


def show_class_sample_images(directory, image_count_per_category=5, save=False,
                             dpi=100, update_image=False):
    class_count = len(os.listdir(directory))
    print("Number of Class: ", class_count)
    sample_img_by_class = select_image_by_category(directory, image_count_per_category)
    for class_name in sample_img_by_class:
        plot_params = get_reset_plot_params(image_file_name="img.png", save=save,
                                            dpi=dpi, update_image=update_image)
        subplot_params = get_reset_subplot_params(nrows=1, ncols=image_count_per_category, dpi=dpi)
        print("%s%s%s" % ("-" * 55, name_correct(class_name), "-" * 55))
        plot_sample_image(sample_img_by_class[class_name], plot_params, subplot_params)
        print("")
    print("%s%s%d%s" % ("-" * 55, "All Class Printed:", class_count, "-" * 55))


def bar_plot(x, y, plot_property):
    if plot_property['subplot']:
        plt.subplot(plot_property['subplot'])
    sns.barplot(x=x, y=y)
    plt.title(plot_property['title'], fontsize=plot_property['title_fontsize'])
    plt.xlabel(plot_property['xlabel'], fontsize=plot_property['label_fontsize'])
    plt.ylabel(plot_property['ylabel'], fontsize=plot_property['label_fontsize'])
    plt.xticks(range(len(x)), x)


def count_bar_plot(master_directory, plot_property):
    dir_name, dir_file_count = subdirectory_file_count(master_directory)
    x = [name_correct(i) for i in dir_name]
    y = dir_file_count
    bar_plot(x, y, plot_property)


def show_train_val_test(training_dir, validation_dir, testing_dir, plot_property):
    plt.figure(figsize=plot_property['figsize'])

    title = plot_property['title']
    plot_property['title'] = title + " (Training)"
    subplot_no = plot_property['subplot']

    count_bar_plot(training_dir, plot_property)

    plot_property['title'] = title + " (Validation)"
    plot_property['subplot'] = subplot_no + 1
    count_bar_plot(validation_dir, plot_property)

    plot_property['title'] = title + " (Testing)"
    plot_property['subplot'] = subplot_no + 2
    count_bar_plot(testing_dir, plot_property)

    plt.show()


def _plot_history_metric(history, train_key, val_key, title, ylabel, subplot,
                         ylim_pad, xlabel, legends):
    """Plot one train/validation metric pair.

    Factored out of the training-history cell which repeated the same block for
    accuracy and loss.
    """
    y1 = history.history[train_key]
    y2 = history.history[val_key]

    min_y = min(min(y1), min(y2)) - ylim_pad
    max_y = max(max(y1), max(y2)) + ylim_pad

    plt.subplot(subplot)

    plt.plot(y1)
    plt.plot(y2)

    plt.title(title, fontsize=17)
    plt.xlabel(xlabel, fontsize=15)
    plt.ylabel(ylabel, fontsize=15)
    plt.ylim(min_y, max_y)
    plt.legend(list(legends), loc='upper left')
    plt.grid()


def plot_training_history(history, figsize=(15, 5), ylim_pad=(0.01, 0.1),
                          xlabel='Epoch', legends=('Training', 'Validation')):
    """Plot training/validation accuracy and loss side by side."""
    plt.figure(figsize=figsize)

    _plot_history_metric(history, 'acc', 'val_acc', 'Model Accuracy', 'Accuracy',
                         subplot=121, ylim_pad=ylim_pad[0], xlabel=xlabel, legends=legends)

    _plot_history_metric(history, 'loss', 'val_loss', 'Model Loss', 'Loss',
                         subplot=122, ylim_pad=ylim_pad[1], xlabel=xlabel, legends=legends)

    plt.show()


def show_predictions(y_img_batch, y_true, y_pred, subplot_params, plot_params,
                     class_map, testing_dir, image_file_name, test_generator,
                     count=8, sample=True):
    fig, axs = _init_image_grid(subplot_params, plot_params)

    file_names = test_generator.filenames
    m = {}
    length = len(y_true)
    for i in range(0, count):
        num = i
        if sample:
            num = random.randint(0, length - 1)
            while num in m:
                num = int(random.randint(0, length - 1))

            m[num] = 1

        plt.subplot(subplot_params["nrows"], subplot_params["ncols"], i + 1)
        img = cv2.imread(testing_dir + "\\" + file_names[num], 1)
        plt.imshow(img)

        plt.xticks([])
        plt.yticks([])

        original = class_map[y_true[num]]
        predicted = class_map[y_pred[num]]

        title_text = ("%s%s%s%s%s" % ("True: ", original, "\n", "Pred: ", predicted))

        if original == predicted:
            plt.title(title_text)
        else:
            plt.title(title_text, color='red')

        _save_figure(fig, image_file_name, subplot_params["dpi"], plot_params["update_image"])

    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- #
# TensorFlow / Keras resets
# --------------------------------------------------------------------------- #
def reset_graph(model=None):
    """Reset the TensorFlow graph/Keras session to free memory."""
    if model:
        try:
            del model
        except Exception:
            return False

    tf.reset_default_graph()

    K.clear_session()

    gc.collect()

    return True


def reset_callbacks(checkpoint=None, reduce_lr=None, early_stopping=None, tensorboard=None):
    """Reset callback references (kept for API compatibility)."""
    checkpoint = None
    reduce_lr = None
    early_stopping = None
    tensorboard = None


def reset_all(model=None):
    """Convenience wrapper for the repeated ``reset_graph(); reset_callbacks()``."""
    reset_graph(model)
    reset_callbacks()


# --------------------------------------------------------------------------- #
# Class weighting
# --------------------------------------------------------------------------- #
def get_weight(y):
    """Compute balanced class weights for label array ``y``."""
    class_weight_current = class_weight.compute_class_weight('balanced', np.unique(y), y)
    return class_weight_current
