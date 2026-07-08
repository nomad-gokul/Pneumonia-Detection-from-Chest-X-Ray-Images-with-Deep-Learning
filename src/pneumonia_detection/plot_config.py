"""Plot / subplot configuration builders ported from the notebook.

These functions only build plain dictionaries of matplotlib parameters; they do
not import matplotlib, which keeps them cheap and easy to unit test.
"""


def get_reset_subplot_params(nrows, ncols, dpi):
    """Build a dict of subplot parameters for a ``nrows`` x ``ncols`` grid."""
    subplot_params = {}
    subplot_params["nrows"] = nrows
    subplot_params["ncols"] = ncols

    subplot_params["figsize_col"] = subplot_params["ncols"] * 2.5
    subplot_params["figsize_row"] = subplot_params["nrows"] * 2.5
    subplot_params["dpi"] = dpi
    subplot_params["facecolor"] = "w"
    subplot_params["edgecolor"] = "k"
    subplot_params["subplot_kw"] = {"xticks": [], "yticks": []}
    subplot_params["axes.titlesize"] = "small"
    subplot_params["hspace"] = 0.5
    subplot_params["wspace"] = 0.3

    return subplot_params


def get_reset_plot_params(
    figsize=(15, 5),
    title="",
    xlabel="",
    ylabel="",
    legends=None,
    title_fontsize=18,
    label_fontsize=14,
    image_file_name="",
    save=False,
    dpi=100,
    update_image=True,
):
    """Build a dict of plot parameters.

    ``legends`` defaults to an empty list (a fresh list is created on every call
    to avoid the shared-mutable-default pitfall present in the notebook).
    """
    if legends is None:
        legends = []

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
