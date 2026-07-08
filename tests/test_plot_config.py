from pneumonia_detection import plot_config


def test_get_reset_subplot_params_values():
    params = plot_config.get_reset_subplot_params(nrows=2, ncols=4, dpi=120)

    assert params["nrows"] == 2
    assert params["ncols"] == 4
    assert params["dpi"] == 120
    assert params["figsize_col"] == 4 * 2.5
    assert params["figsize_row"] == 2 * 2.5
    assert params["facecolor"] == "w"
    assert params["edgecolor"] == "k"
    assert params["subplot_kw"] == {"xticks": [], "yticks": []}
    assert params["hspace"] == 0.5
    assert params["wspace"] == 0.3


def test_get_reset_plot_params_defaults():
    params = plot_config.get_reset_plot_params()

    assert params["figsize"] == (15, 5)
    assert params["title"] == ""
    assert params["xlabel"] == ""
    assert params["ylabel"] == ""
    assert params["legends"] == []
    assert params["title_fontsize"] == 18
    assert params["label_fontsize"] == 14
    assert params["save"] is False
    assert params["update_image"] is True
    assert params["subplot"] is None


def test_get_reset_plot_params_custom_values():
    params = plot_config.get_reset_plot_params(
        figsize=(10, 3),
        title="My Plot",
        xlabel="x",
        ylabel="y",
        legends=["a", "b"],
        save=True,
        dpi=200,
    )

    assert params["figsize"] == (10, 3)
    assert params["title"] == "My Plot"
    assert params["xlabel"] == "x"
    assert params["ylabel"] == "y"
    assert params["legends"] == ["a", "b"]
    assert params["save"] is True


def test_get_reset_plot_params_legends_not_shared_between_calls():
    first = plot_config.get_reset_plot_params()
    first["legends"].append("mutated")
    second = plot_config.get_reset_plot_params()

    assert second["legends"] == []
