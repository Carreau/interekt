"""
Comparison with the former, monolithic program (interekt.py).

The same analyses are made by both programs on copies of the same file, and the
results which are saved must be the same. The intended differences are listed in
the tests. These tests can be removed together with 'interekt.py'.
"""

import shutil
import sys

import numpy as np
import pandas as pd
import pytest

import interekt_hdf5_store as h5store

tk = pytest.importorskip("tkinter")


@pytest.fixture
def former(h5_file, tmp_path, monkeypatch):
    """The former program, with a copy of the processed file open."""
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    import matplotlib.pyplot as plt
    plt.switch_backend("TkAgg")
    # Its state is in global variables: import it anew for each test
    sys.modules.pop("interekt", None)
    import interekt as program

    def fail(title, message=None, **kwargs):
        raise AssertionError(message)

    monkeypatch.setattr(program.messagebox, "showerror", fail)
    program.root = root
    program.set_lang("en")
    program.interekt = program.Interekt(root)
    copy = str(tmp_path / "former.h5")
    shutil.copy(h5_file, copy)

    def load(scale=None, steady_state=None):
        """(Re)load the file, after having set some parameters."""
        if scale is not None:
            h5store.save_pixelscale(copy, scale)
        h5store.save_steady_state(copy, steady_state, steady_state is not None)
        program.hdf5file = copy
        program.load_hdf5_file(copy)
        program.Traite_data(save_to_hdf5=True)
        program.cur_tige = 0
        program.hdf_tige_id = 1  # 'show_B' uses this variable without defining it
        program.cur_image = 0

    program.load = load
    yield program
    if program.interekt.update_imgid is not None:
        root.after_cancel(program.interekt.update_imgid)
    while plt.get_fignums():
        try:
            plt.close(plt.get_fignums()[0])
        except tk.TclError:
            pass  # the windows of the former program close themselves twice
    root.destroy()


def both(former, model, scale, steady_state):
    former.load(scale, steady_state)
    model.scale_cmpix = scale
    model.set_steady_state(steady_state, steady_state is not None)
    model.postprocess_data()


def as_dict(program_file, name):
    return h5store.get_postprocessing(program_file, name, 1)


def assert_same(former, model, name, ignored=()):
    expected = as_dict(former.hdf5file, name)
    actual = as_dict(model.hdf5_file, name)
    for key in set(expected) - set(ignored):
        old, new = np.asarray(expected[key]), np.asarray(actual[key])
        if old.dtype.kind in "SUO":
            old, new = [v.item().decode() if isinstance(v.item(), bytes)
                        else str(v.item()) for v in (old, new)]
            assert old == new, key
        else:
            np.testing.assert_allclose(new.astype(float), old.astype(float),
                                       rtol=1e-9, err_msg=key)


@pytest.mark.parametrize("option", ["raw", "splines", "root", "root and splines",
                                    "0-360"])
def test_postprocessing(former, model, option):
    former.load()
    model.is_root = "root" in option
    model.spline_smoothing = "splines" in option
    model.angle_0_360 = option == "0-360"
    former.interekt.is_root.set("root" in option)
    former.interekt.spline_smoothing.set("splines" in option)
    former.interekt.angle_0_360.set(option == "0-360")
    former.Traite_data(save_to_hdf5=True)
    old = former.load_postprocessed_data(former.hdf5file, 1)
    new = model.get_postprocessed_data(0)
    for i, (a, b) in enumerate(zip(old, new)):
        np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
        np.testing.assert_allclose(np.ma.filled(a, 0), np.ma.filled(b, 0), rtol=1e-9,
                                   atol=1e-12, err_msg=str(i))


@pytest.mark.parametrize("scale", [None, 0.05])
@pytest.mark.parametrize("excluded", [None, 7])
@pytest.mark.parametrize("theory", ["AC", "ACE"])
def test_analyses(former, model, theory, excluded, scale):
    both(former, model, scale, excluded)
    former.interekt.model.set(theory)
    model.model = theory

    if theory == "ACE":
        former.show_growth_rate()
        series = model.get_organ_series(0)
        model.estimate_growth_rate(0, (series.times[0], series.lengths[0]),
                                   (series.times[-1], series.lengths[-1]))
        assert_same(former, model, "growth_data")

    # Same beginning of the growth zone, not at the base
    start = {"i_gz0": 100}
    for file in (former.hdf5file, model.hdf5_file):
        data = as_dict(file, "growth_data") or {}
        h5store.save_tige_dict_to_hdf(file, 1, {"growth_data": {**data, **start}})
    former.show_growth_length()
    model.estimate_growth_length(0)
    assert_same(former, model, "growth_data")

    former.show_beta()
    model.estimate_beta(0)
    # dA/dt is per hour, therefore β too: only its unit was wrong.
    assert_same(former, model, "beta_data", ignored=["beta_unit"])

    former.show_gamma()
    model.estimate_gamma(0)
    # The weights of the fit are now taken into account in R².
    assert_same(former, model, "gamma_data", ignored=["R2"])


@pytest.mark.parametrize("scale", [None, 0.05])
def test_balance_number(former, model, scale):
    former.load(scale, 7)
    former.interekt.exclude_steady_state_from_time_series.set(False)
    model.scale_cmpix = scale
    model.set_steady_state(7, False)
    former.interekt.model.set("AC")
    model.model = "AC"
    former.show_growth_length()
    model.estimate_growth_length(0)
    former.show_B()
    model.estimate_balance_number(0)
    assert_same(former, model, "B_data")


@pytest.mark.parametrize("scale", [None, 0.05])
def test_average_curvature(former, model, scale, tmp_path, monkeypatch):
    both(former, model, scale, None)
    old_file = str(tmp_path / "old.csv")
    monkeypatch.setattr(former, "base_dir_path", str(tmp_path), raising=False)
    monkeypatch.setattr(former.filedialog, "asksaveasfilename",
                        lambda **kwargs: old_file)
    bounds = {"start": 20, "end": 80} if scale is None else {"start": 1, "end": 4}
    names = model.organ_names
    for option, bounds in (("whole_organ", {}), ("manually_defined", bounds)):
        former.interekt.export_average_curvature(names, option, **bounds)
        new_file = str(tmp_path / "new.csv")
        model.export_average_curvature(new_file, names, option, **bounds)
        old, new = pd.read_csv(old_file), pd.read_csv(new_file)
        np.testing.assert_allclose(old, new, rtol=1e-9)
        if scale is not None:  # the unit "pix-1" was mistyped
            assert list(old.columns) == list(new.columns)


def test_phenotypes(former, model, tmp_path, monkeypatch):
    both(former, model, 0.05, None)
    former.interekt.model.set("ACE")
    model.model = "ACE"
    model.estimate_growth_rate(0, (0, 8), (210, 10))
    model.estimate_growth_length(0)
    model.estimate_beta(0)
    model.estimate_gamma(0)
    shutil.copy(model.hdf5_file, former.hdf5file)
    out = str(tmp_path / "old.csv")
    monkeypatch.setattr(former, "base_dir_path", str(tmp_path), raising=False)
    monkeypatch.setattr(former.filedialog, "asksaveasfilename", lambda **kwargs: out)
    former._export_tige_id_mapper_to_csv()
    old = pd.read_csv(out)
    model.export_phenotypes(out)
    new = pd.read_csv(out)
    pd.testing.assert_frame_equal(old, new, check_like=True)
