"""
Tests of the graphical interface, with simulated mouse and keyboard events.

They are skipped without a display. On a server, run them with 'xvfb-run'.
"""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

tk = pytest.importorskip("tkinter")


@pytest.fixture
def app(h5_file, monkeypatch):
    """The whole program, with a processed file open."""
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    import matplotlib.pyplot as plt
    plt.switch_backend("TkAgg")

    import interekt_app
    import view as view_module
    from controller import Controller
    from model import Interekt

    messages = []

    def record(answer):
        def show(title, message=None, **kwargs):
            messages.append((title, message))
            return answer
        return show

    for name in ("showerror", "showwarning", "askokcancel"):
        monkeypatch.setattr(view_module.messagebox, name, record(True))
    # Exceptions in callbacks must not be silent
    errors = []
    root.report_callback_exception = lambda *error: errors.append(error)

    interekt_app.set_lang("en")
    model = Interekt()
    view = view_module.View(root, version="test")
    controller = Controller(model, view)
    view.set_controller(controller)
    view.open_hdf5_file(h5_file)
    root.update()

    yield SimpleNamespace(root=root, model=model, view=view, controller=controller,
                          messages=messages, h5_file=h5_file)

    view.reset()
    root.destroy()
    plt.close("all")
    assert not errors


def mouse(ax, name, x, y, button=1):
    """Simulate a mouse event at data coordinates (x, y)."""
    from matplotlib.backend_bases import MouseEvent
    ax.figure.canvas.draw()
    event = MouseEvent(name, ax.figure.canvas, *ax.transData.transform((x, y)), button)
    ax.figure.canvas.callbacks.process(name, event)


def click(ax, x, y, button=1):
    mouse(ax, "button_press_event", x, y, button)
    mouse(ax, "button_release_event", x, y, button)


def key(app, name):
    from matplotlib.backend_bases import KeyEvent
    canvas = app.view.canvas
    canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, name))


def drag(window, artist, start, end):
    """Drag an artist of an interactive window."""
    from matplotlib.backend_bases import MouseEvent, PickEvent
    canvas = artist.figure.canvas
    canvas.draw()
    to_pixels = artist.axes.transData.transform
    press = MouseEvent("button_press_event", canvas, *to_pixels(start), 1)
    canvas.callbacks.process("pick_event", PickEvent("pick_event", canvas, press, artist))
    move = MouseEvent("motion_notify_event", canvas, *to_pixels(end), 1)
    canvas.callbacks.process("motion_notify_event", move)
    release = MouseEvent("button_release_event", canvas, *to_pixels(end), 1)
    canvas.callbacks.process("button_release_event", release)


def open_window(app, name):
    import analysis_windows
    app.view.cur_organ = 0
    app.view.open_analysis(getattr(analysis_windows, name))
    app.root.update()
    assert app.messages == []
    window = app.view.analysis_windows[-1]
    assert type(window).__name__ == name
    return window


def set_model(app, name):
    app.view.model.set(name)
    assert app.model.model == name


############################### Main window ###################################

def test_navigation(app):
    assert app.view.cur_image == 0
    key(app, "right")
    assert app.view.cur_image == 1
    key(app, "left")
    key(app, "left")
    assert app.view.cur_image == 0


def test_low_then_full_resolution(app):
    app.view.plot_image_fullres()
    line = app.view.organ_plot_objects[0]
    x = app.model.organ_data.xc[0, 0].compressed()
    np.testing.assert_allclose(np.asarray(line.get_xdata()), x)


def test_add_and_remove_base(app):
    app.view.plot_image_fullres()
    app.view.on_add_base_clicked()
    click(app.view.ax, 50, 40)
    click(app.view.ax, 50, 60)
    assert app.controller.get_number_of_organs() == 3
    np.testing.assert_allclose(app.controller.get_organ_bases()[2], [[50, 40], [50, 60]],
                               atol=1)
    # the skeletons of the other organs are still displayed
    assert app.view.organ_plot_objects[0] in app.view.ax.lines
    app.view.remove_organ(2)
    assert app.controller.get_number_of_organs() == 2


@pytest.mark.parametrize("cancel", ["escape", "right click"])
def test_cancel_base(app, cancel):
    app.view.on_add_base_clicked()
    click(app.view.ax, 50, 40)
    if cancel == "escape":
        key(app, "escape")
    else:
        click(app.view.ax, 60, 60, button=3)
    click(app.view.ax, 50, 60)
    assert app.controller.get_number_of_organs() == 2


def test_marks(app):
    view = app.view
    view.plot_image_fullres()
    assert str(view.button_suppr_all_marks["state"]) == "disabled"
    view.on_add_mark_clicked()
    click(view.ax, 100, 60)
    click(view.ax, 100, 200)
    assert app.controller.get_number_of_marks() == 1
    assert view.mark_plot_objects[0] in view.ax.lines
    assert str(view.button_suppr_all_marks["state"]) == "normal"
    window = open_window(app, "AngleAndCurvatureWindow")
    assert len(window.ax_angle.lines) == 2  # a line, and a dot for the mark

    # A mark beside the organs is refused
    view.on_add_mark_clicked()
    click(view.ax, 100, 10)
    click(view.ax, 110, 10)
    assert len(app.messages) == 1
    assert app.controller.get_number_of_marks() == 1

    # Marks are still there after having opened the file again
    view.open_hdf5_file(app.h5_file)
    assert app.controller.get_number_of_marks() == 1
    view.remove_all_marks()
    assert app.controller.get_number_of_marks() == 0
    assert not view.mark_plot_objects


def test_options(app):
    view = app.view
    raw = app.model.get_organ_series(0).lengths
    view.spline_smoothing.set(True)
    smoothed = app.model.get_organ_series(0).lengths
    assert not np.allclose(raw, smoothed)
    assert view.organ_spline_plot_objects[0] in view.ax.lines
    view.is_root.set(True)
    assert app.model.is_root and app.model.spline_smoothing
    view.spline_smoothing.set(False)
    assert view.organ_spline_plot_objects[0] is None
    view.is_root.set(False)
    view.angle_0_360.set(True)
    view.angle_0_360.set(False)
    np.testing.assert_allclose(app.model.get_organ_series(0).lengths, raw)


def test_processing(app):
    app.view.launch_process()
    assert str(app.view.button_ouvrir["state"]) == "disabled"
    while str(app.view.button_ouvrir["state"]) == "disabled":
        app.root.update()
    assert app.messages == []
    assert app.model.get_organ_series(0).lengths[0] == pytest.approx(160, abs=5)


def test_failure_of_processing_is_reported(app, monkeypatch):
    import model

    def fail(**kwargs):
        raise MemoryError("no memory")

    monkeypatch.setattr(model, "ProcessImages", fail)
    app.view.launch_process()
    while str(app.view.button_ouvrir["state"]) == "disabled":
        app.root.update()
    assert "no memory" in app.messages[0][1]


def test_import_images(app, tmp_path):
    from synthetic import write_images
    paths = write_images(tmp_path, nb_images=3)
    app.view.open_images(tuple(paths))
    assert app.controller.get_number_of_images() == 3
    assert app.controller.get_number_of_organs() == 0
    assert app.view.use_photo_times.get()
    # all analyses are refused, without error
    app.view.show_export_time_series()
    assert len(app.messages) == 2  # the file is replaced; no processed organ


def test_failure_of_import_keeps_former_file(app, tmp_path):
    before = open(app.h5_file, "rb").read()
    path = tmp_path / "bad.jpg"
    path.write_text("this is not an image")
    app.view.open_images((str(path),))
    assert len(app.messages) == 2
    assert app.view.cur_image is None
    assert open(app.h5_file, "rb").read() == before


################################## Popups #####################################

def test_organ_settings(app):
    app.view.cur_organ = 0
    app.view.show_organ_settings()
    popup = app.view.tk_toplevel_organ_settings
    popup.tk_name.delete(0, "end")
    popup.tk_name.insert(0, "2")
    popup.save_organ_settings()
    assert len(app.messages) == 1  # this name is already used
    popup.tk_name.insert(0, "control")
    popup.save_organ_settings()
    assert app.controller.get_organ_name(0) == "control2"
    app.view.cur_organ = 1
    app.view.show_organ_settings()
    assert app.view.tk_toplevel_organ_settings.organ_index == 1


def test_time_settings(app):
    app.view.show_time_settings()
    popup = app.view.tk_toplevel_time_settings
    popup.tk_use_timestamps.set(False)
    popup.entry_image_time_interval.insert(0, "15")
    popup.save_time_settings()
    assert app.view.tk_toplevel_time_settings is None
    np.testing.assert_allclose(app.model.get_organ_series(0).times, np.arange(8) * 15)


def test_scale_settings(app):
    app.view.show_interactive_scale_settings()
    app.view.measure_pixels()
    app.view.plot_image_fullres()
    click(app.view.ax, 100, 50)
    click(app.view.ax, 200, 50)
    assert float(app.view.pixel_distance.get()) == pytest.approx(100, abs=2)
    app.view.cm_distance.insert(0, "10")
    app.view.update_scale_pixel_to_cm()
    assert app.controller.get_scale_cmpix() == pytest.approx(0.1, rel=0.02)


def test_points_to_remove(app):
    app.view.cur_organ = 0
    app.view.show_points_to_remove()
    popup = app.view.tk_toplevel_points_to_remove
    before = app.model.get_organ_series(0).lengths
    popup.nb_points.delete(0, "end")
    popup.nb_points.insert(0, "100")
    popup.apply()
    assert np.all(app.model.get_organ_series(0).lengths < before)


def test_steady_state(app):
    app.view.show_steady_state_selection()
    popup = app.view.tk_toplevel_steady_state
    popup.listbox.selection_set(6)
    popup.on_select(None)
    assert app.view.cur_image == 6
    popup.exclude.set(True)
    popup.save()
    assert app.controller.get_steady_state() == (6, True)


################################ Analyses #####################################

@pytest.mark.parametrize("smoothing", [False, True])
@pytest.mark.parametrize("name", ["TimeSeriesWindow", "RadiusAndCurvatureWindow"])
def test_time_series(app, name, smoothing):
    app.view.spline_smoothing.set(smoothing)
    window = open_window(app, name)
    ax = list(window.time_axes)[0]
    click(ax, 95, np.mean(ax.get_ylim()))
    assert app.view.cur_image == 3


def test_clicked_image_with_excluded_image(app):
    """The clicked image is the right one when an image is excluded."""
    app.model.set_steady_state(2, True)
    window = open_window(app, "TimeSeriesWindow")
    ax = list(window.time_axes)[0]
    click(ax, 150, np.mean(ax.get_ylim()))
    assert app.view.cur_image == 5


@pytest.mark.parametrize("root", [False, True])
@pytest.mark.parametrize("name", ["HeatmapsWindow", "CurvatureHeatmapWindow"])
def test_heatmaps(app, name, root):
    app.view.is_root.set(root)
    window = open_window(app, name)
    ax = list(window.time_axes)[-1]
    click(ax, 50, 120)
    assert app.view.cur_image == 4


def test_mean_time_series(app):
    import analysis_windows
    app.view.open_analysis(analysis_windows.MeanTimeSeriesWindow, None)
    assert app.messages == []


def test_growth_rate(app):
    set_model(app, "ACE")
    window = open_window(app, "GrowthRateWindow")
    first = app.controller.get_growth_data(0)
    assert first["dLdt"] > 0
    drag(window, window.points[1], (first["t2"], first["L2"]), (180, 180))
    data = app.controller.get_growth_data(0)
    assert data["t2"] == pytest.approx(180, abs=1)
    assert data["L2"] == pytest.approx(180, abs=1)
    window.zone_selector.extents = (30, 100, 160, 180)
    window.on_select(None, None)
    data = app.controller.get_growth_data(0)
    assert 30 <= data["t1"] < data["t2"] <= 100
    # The same points are used when the window is opened again
    window = open_window(app, "GrowthRateWindow")
    assert app.controller.get_growth_data(0)["t1"] == pytest.approx(data["t1"])
    assert len(app.view.analysis_windows) == 1


@pytest.mark.parametrize("name", ["AC", "ACE"])
def test_estimations(app, name):
    set_model(app, name)
    if name == "ACE":
        open_window(app, "GrowthRateWindow")

    window = open_window(app, "GrowthLengthWindow")
    L0 = app.controller.get_growth_data(0)["Lgz"]
    drag(window, window.zone_line, (window.s_gz[0], 0), (window.s_gz[0] + 20, 0))
    assert app.controller.get_growth_data(0)["Lgz"] == pytest.approx(L0 - 20, abs=1)
    drag(window, window.time_line, (50, 0), (50, 60))
    assert window.position == 2

    for window_name, data_name in (("BetaWindow", "beta_data"),
                                   ("GammaWindow", "gamma_data")):
        window = open_window(app, window_name)
        t1 = window.data["t1"]
        y = np.mean(window.ax_fit.get_ylim())
        drag(window, window.bounds[0], (t1, y), (t1 + 31, y))
        data = app.controller.get_postprocessed_dict(data_name, organ_index=0)
        assert data["t1"] == pytest.approx(t1 + 31, abs=1)
        # An empty range is not an error
        t2 = float(data["t2"])
        drag(window, window.bounds[0], (t1 + 31, y), (t2, y))
        assert "not enough" in window.ax_profiles.get_title(loc="left").lower()

    app.model.set_steady_state(7, False)
    open_window(app, "BalanceNumberWindow")


def test_movement_fit(app):
    set_model(app, "AC")
    window = open_window(app, "MovementFitWindow")
    assert r"\beta" in window.ax_profiles.get_title(loc="left")
    y = np.mean(window.ax_fit.get_ylim())
    drag(window, window.bounds[0], (0, y), (31, y))
    data = app.controller.get_postprocessed_dict("movement_data", organ_index=0)
    assert data["t1"] == pytest.approx(31, abs=1)
    # Too short a range is not an error
    drag(window, window.bounds[0], (31, y), (data["t2"], y))
    assert "not enough" in window.ax_profiles.get_title(loc="left").lower()
    drag(window, window.bounds[0], (data["t2"], y), (31, y))
    assert window.mesh.get_visible()
    # The range is kept
    window = open_window(app, "MovementFitWindow")
    assert window.data["t1"] == pytest.approx(31, abs=1)
    phenotypes = app.model.get_phenotypes()
    assert phenotypes["movement_B"][0] == pytest.approx(window.data["B"])


def test_missing_data_are_reported(app):
    import analysis_windows
    set_model(app, "ACE")
    app.view.cur_organ = 0
    for name in ("GrowthLengthWindow", "BetaWindow", "GammaWindow",
                 "BalanceNumberWindow"):
        app.view.open_analysis(getattr(analysis_windows, name))
    assert len(app.messages) == 4
    assert app.view.analysis_windows == []


@pytest.mark.parametrize("name", ["No model", "Linear growth", "AC", "ACE"])
def test_floatmenu(app, name):
    set_model(app, name)
    app.view.cur_organ = 0
    app.view.update_floatmenu("skeleton")
    menu = app.view.floatmenu
    labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1)
              if menu.type(i) == "command"]
    assert "Remove end points" in labels
    assert ("Estimate growth rate" in labels) == (name in ("Linear growth", "ACE"))
    menu.invoke(0)
    assert len(app.view.analysis_windows) == 1


################################# Exports #####################################

def test_exports(app, tmp_path, monkeypatch):
    import view
    out = str(tmp_path / "out.csv")
    monkeypatch.setattr(view.filedialog, "asksaveasfilename", lambda **kwargs: out)
    monkeypatch.setattr(view.filedialog, "askdirectory", lambda **kwargs: str(tmp_path))

    def check():
        assert app.messages == []
        assert len(pd.read_csv(out)) > 0
        os.remove(out)

    app.view.export_global_time_series()
    check()
    app.view.export_global_time_series(with_skeletons=True)
    check()
    app.view.export_curvature_heatmaps()
    check()
    app.view.cur_organ = 1
    app.view.export_profile()
    check()
    set_model(app, "AC")
    app.view.export_phenotypes()
    check()

    app.view.show_export_time_series()
    popup = app.view.tk_toplevel_export_time_series
    popup.export()
    check()
    popup.organ_var.set("all organs")
    popup.export()
    assert (tmp_path / "time_series_for_organ_2.csv").exists()

    app.view.show_export_average_curvature()
    popup = app.view.tk_toplevel_export_average_curvature
    popup.export()
    check()
    popup.averaging_option.set("manually_defined")
    popup.start.set("0")
    popup.end.set("50")
    popup.export()
    check()
    popup.on_close()
    app.view.show_export_average_curvature()
    popup = app.view.tk_toplevel_export_average_curvature
    assert popup.averaging_option.get() == "manually_defined"


def test_start_with_a_file(h5_file):
    """Choose the language, then open the file given in command line."""
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    import matplotlib.pyplot as plt
    plt.switch_backend("TkAgg")
    import interekt_app
    selector = interekt_app.LanguageSelector(root, h5_file)
    selector.tk_lang.set("fr")
    selector.launch()
    root.update()
    assert "img0" in root.title()
    plt.close("all")
    root.destroy()
