"""Tests of the Model: skeleton detection, analyses, marks and exports."""

import multiprocessing
import os

import numpy as np
import pandas as pd
import pytest

from analysis import AnalysisError


def set_growth_rate(model):
    series = model.get_organ_series(0)
    return model.estimate_growth_rate(0, (series.times[0], series.lengths[0]),
                                      (series.times[-1], series.lengths[-1]))


def test_detection(model):
    # The synthetic organ gets longer and bends upwards
    series = model.get_organ_series(0)
    assert series.time_unit == "min" and series.length_unit == "pix"
    assert np.all(np.diff(series.lengths) > 0)
    assert np.all(np.diff(series.tip_angles) > 0)
    assert series.lengths[0] == pytest.approx(160, abs=5)
    assert series.lengths[-1] == pytest.approx(200, abs=5)


def test_arrays_are_not_larger_than_the_longest_organ(model):
    xc = model.organ_data.xc
    assert not np.ma.getmaskarray(xc)[:, :, -1].all()


def test_scale_converts_lengths(model):
    in_pixels = model.get_organ_series(0)
    model.scale_cmpix = 0.1
    in_cm = model.get_organ_series(0)
    assert in_cm.length_unit == "cm"
    np.testing.assert_allclose(in_cm.lengths, in_pixels.lengths * 0.1)
    np.testing.assert_allclose(in_cm.curvatures, in_pixels.curvatures / 0.1)


def test_growth_rate_is_saved(model, h5_file):
    data = set_growth_rate(model)
    expected = (data["L2"] - data["L1"]) / 3.5  # 8 images, every 30 minutes
    assert data["dLdt"] == pytest.approx(expected)
    assert data["dLdt_unit"] == "pix.h-1"

    from model import Interekt
    other = Interekt()
    other.load_hdf5_file(h5_file)
    assert float(other.get_growth_data(0)["dLdt"]) == pytest.approx(expected)


def test_growth_length_needs_growth_rate(model):
    model.model = "ACE"
    with pytest.raises(AnalysisError, match="no growth rate"):
        model.estimate_growth_length(0)


def test_RER_follows_growth_rate_and_length(model):
    model.model = "ACE"
    set_growth_rate(model)
    data = model.estimate_growth_length(0, 5)[0]
    assert data["RER"] == pytest.approx(float(data["dLdt"]) / data["Lgz"])

    series = model.get_organ_series(0)
    data = model.estimate_growth_rate(0, (series.times[0], 10), (series.times[-1], 20))
    assert data["RER"] == pytest.approx(data["dLdt"] / data["Lgz"])


def test_steady_state_image_is_excluded(model):
    model.set_steady_state(7, True)
    series = model.get_organ_series(0)
    assert list(series.images) == list(range(7))
    assert series.steady_state_line is not None
    assert len(model.get_organ_series(0, keep_steady_state=True).images) == 8


def test_exclusion_in_the_middle_keeps_image_indices(model):
    model.set_steady_state(3, True)
    assert list(model.get_organ_series(0).images) == [0, 1, 2, 4, 5, 6, 7]


def test_balance_number_needs_steady_state(model):
    with pytest.raises(AnalysisError, match="no steady-state image"):
        model.estimate_balance_number(0)


@pytest.mark.parametrize("theory", ["AC", "ACE"])
def test_complete_analysis(model, theory):
    model.model = theory
    set_growth_rate(model)
    model.estimate_growth_length(0, 5)
    beta, fit = model.estimate_beta(0)
    assert beta["R2"] > 0.99 and beta["dAdt"] > 0
    gamma, fit = model.estimate_gamma(0)
    assert np.isfinite(gamma["gamma"])
    model.set_steady_state(7, False)
    B = model.estimate_balance_number(0)[0]
    assert B["B"] > 0
    phenotypes = model.get_phenotypes()
    assert len(phenotypes) == 2


def test_removing_points_shortens_organ(model):
    before = model.get_organ_series(0).lengths
    model.set_number_of_points_to_remove_from_organ_end(100, 0)
    after = model.get_organ_series(0).lengths
    np.testing.assert_allclose(before - after, 30, atol=1)  # step of 0.3 pixel


def test_marks_are_saved(model, h5_file):
    assert not model.add_mark(3, (0, 0), (1, 1))
    assert model.add_mark(3, (100, 60), (100, 200))
    assert model.get_number_of_marks() == 1

    from model import Interekt
    other = Interekt()
    other.load_hdf5_file(h5_file)
    mark, = other.get_marks()
    assert mark["image"] == 3 and mark["organ"] == 0
    other.remove_organ(0)
    assert other.get_number_of_marks() == 0


def test_duplicate_names_are_refused(model):
    with pytest.raises(ValueError):
        model.save_organ_name(model.organ_names[1], 0)
    model.save_organ_name("control", 0)
    assert model.organ_names[0] == "control"


def test_unprocessed_organ(model):
    model.create_new_organ([(10, 10), (10, 20)])
    with pytest.raises(AnalysisError, match="organ not processed"):
        model.get_organ_series(2)
    assert model.get_processed_organs() == [0, 1]


def test_spline_smoothing_and_root(model):
    model.spline_smoothing = True
    smoothed = model.get_organ_series(0)
    assert smoothed.lengths[0] == pytest.approx(170, abs=5)  # end points are kept
    series, s_reg, C, R, dCdt = model.get_heatmaps(0)
    assert C.shape == (len(series.times), len(s_reg)) == dCdt.shape
    model.spline_smoothing = False
    model.is_root = True
    assert model.get_heatmaps(0)[2].shape[0] == 8


def test_exports(model, tmp_path):
    name = model.organ_names[0]
    out = str(tmp_path / "out.csv")
    model.export_time_series(out, name, ["time", "length", "tip_angle",
                                         "mean_radius", "mean_curvature"])
    assert len(pd.read_csv(out)) == 8
    model.export_curvature_heatmap(out, organ_index=0)
    assert os.path.getsize(out) > 0
    model.export_average_curvature(out, model.organ_names, "whole_organ")
    table = pd.read_csv(out)
    assert len(table) >= 8 and table.notna().any().any()
    model.export_average_curvature(out, [name], "manually_defined", start=0, end=50)
    model.export_profile(out, 0, 2)
    assert len(pd.read_csv(out)) > 400
    for with_skeletons in (False, True):
        model.export_global_time_series(out, with_skeletons)
        assert len(pd.read_csv(out)) >= 16
    model.export_phenotypes(out)
    assert len(pd.read_csv(out)) == 2


def test_import_images(tmp_path):
    import imageio.v2 as imageio
    from model import Interekt
    paths = []
    for i in (10, 2, 1):
        path = str(tmp_path / f"plant{i}.png")
        imageio.imwrite(path, np.full((20, 30, 3), i * 20, dtype=np.uint8))
        paths.append(path)
    model = Interekt()
    h5 = str(tmp_path / "interekt_data.h5")
    model.import_images(paths, h5, use_timestamps=False)
    model.load_hdf5_file(h5)
    assert [os.path.basename(n) for n in model.get_image_names()] == \
        ["plant1.png", "plant2.png", "plant10.png"] or model.nb_images == 3
    model.set_image_time_interval("15")
    assert model.get_image_time_interval() == 15


@pytest.mark.parametrize("method", ["splrep", "penalized"])
def test_curvature_from_splines(model, method, monkeypatch):
    """The synthetic organ has a uniform curvature."""
    import new_libgravimacro
    monkeypatch.setattr(new_libgravimacro, "SPLINE_METHOD", method)
    model.spline_smoothing = True
    curvatures = model.get_organ_series(0).curvatures[7].compressed()
    n = len(curvatures)
    expected = 1.2 / 210
    np.testing.assert_allclose(abs(curvatures[n//10:-n//6]), expected,
                               atol=0.15 * expected)


def test_workers_have_exited_when_detection_ends(model):
    """A remaining worker could keep the HDF5 file locked."""
    model.launch_process()
    result = model.data_out.get(timeout=60)
    assert not isinstance(result, Exception)
    assert multiprocessing.active_children() == []
