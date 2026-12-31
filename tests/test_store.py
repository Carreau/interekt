import datetime

import numpy as np
import pytest
from PIL import Image

import interekt_hdf5_store as h5store
import new_libgravimacro as lib
import synthetic


def test_images_without_timestamp_are_sorted_by_number():
    paths = ["/a/i10.jpg", "/a/i2.jpg", "/a/i1.jpg"]
    assert h5store.sort_list_of_image_files(paths, use_timestamp=False) \
        == ["/a/i1.jpg", "/a/i2.jpg", "/a/i10.jpg"]


def test_timestamps(tmp_path):
    paths = synthetic.write_images(tmp_path, nb_images=2)
    assert h5store.get_image_datetime(paths[1]) \
        == synthetic.START + datetime.timedelta(minutes=30)
    assert h5store.all_images_have_timestamp(paths)


@pytest.mark.parametrize("date", ["", "0000:00:00 00:00:00", None])
def test_missing_or_invalid_timestamp(tmp_path, date):
    exif = Image.Exif()
    exif[271] = "some camera"  # there is EXIF data, but no usable date
    if date is not None:
        exif.get_ifd(0x8769)[36867] = date
    Image.new("L", (10, 10)).save(tmp_path / "a.jpg", exif=exif)
    assert h5store.get_image_datetime(tmp_path / "a.jpg") is None


@pytest.mark.parametrize("mode, extension", [
    ("L", "tif"), ("RGB", "png"), ("RGBA", "png"), ("P", "png"), ("I;16", "tif")])
def test_image_formats(tmp_path, mode, extension):
    path = str(tmp_path / f"image.{extension}")
    Image.new(mode, (40, 20)).save(path)
    h5_file = str(tmp_path / "data.h5")
    h5store.store_images_in_hdf([path], h5_file)
    assert h5store.open_hdf5_image(h5_file, 0, 0).shape[:2] == (20, 40)
    assert h5store.get_images_datetimes(h5_file) == [None]


def test_organs_are_in_numerical_order(tmp_path):
    h5_file = str(tmp_path / "data.h5")
    for i in (1, 2, 10):
        h5store.create_tige_in_hdf(h5_file, i)
        h5store.save_tige_name(h5_file, i, f"organ {i}")
    assert h5store.get_tiges_indices(h5_file) == [1, 2, 10]
    assert h5store.get_tiges_names(h5_file) == ["organ 1", "organ 2", "organ 10"]


def test_value_specific_to_an_organ(tmp_path):
    h5_file = str(tmp_path / "data.h5")
    h5store.create_tige_in_hdf(h5_file, 1)
    h5store.save_value(h5_file, 3.5, "some_key", organ_index=1)
    assert h5store.get_value(h5_file, "some_key", organ_index=1) == 3.5
    assert h5store.get_number_of_tiges(h5_file) == 1


def noisy_arc(curvature=1/600, noise=0, step=0.3, length=300):
    s = np.arange(0, length, step)
    rng = np.random.default_rng(0)
    x = np.sin(curvature * s) / curvature + rng.normal(0, noise, len(s))
    y = (1 - np.cos(curvature * s)) / curvature + rng.normal(0, noise, len(s))
    return np.ma.array(x), -np.ma.array(y), np.ma.array(np.full(len(s), 5.))


@pytest.mark.parametrize("is_root", [False, True])
@pytest.mark.parametrize("spline_smoothing", [False, True])
def test_curvature_of_an_arc(is_root, spline_smoothing):
    x, y, radius = noisy_arc(noise=0.2 if spline_smoothing else 0)
    _, _, s, angles, curvatures, _ = lib.traite_tige2(
        x, y, radius, 0.3, cutoff=0,
        spline_smoothing=spline_smoothing, is_root=is_root)
    # The curvature has to be the derivative of the angle.
    middle = slice(len(s) // 4, 3 * len(s) // 4)
    slope = np.polyfit(s[middle], angles[middle], 1)[0]
    assert abs(slope) == pytest.approx(1/600, rel=0.05)
    assert np.mean(curvatures[middle]) == pytest.approx(slope, rel=0.05)


def test_angle_0_360():
    x, y, radius = noisy_arc()
    angles = lib.traite_tige2(x, y, radius, 0.3, cutoff=0)[3]
    modulo = lib.traite_tige2(x, y, radius, 0.3, cutoff=0, angle_0_360=True)[3]
    np.testing.assert_allclose(modulo, np.abs(angles) % (2 * np.pi))


def test_interpolation_with_an_undetected_organ():
    s = np.ma.masked_equal([[0, 1, 2, 3], [-1, -1, -1, -1], [0, 1.5, 3, -1]], -1)
    C = np.ma.array(s * 2)
    s_reg, C_reg = lib.interpolate_on_regularly_spaced_grid(s, C)
    np.testing.assert_allclose(s_reg, [0, 1, 2, 3])
    assert np.isnan(C_reg[1]).all()
    np.testing.assert_allclose(C_reg[0, :3], [0, 2, 4])
