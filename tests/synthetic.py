"""Synthetic experiments, for testing Interekt without real photographs."""
import datetime
import os

import numpy as np
from PIL import Image

import interekt_hdf5_store as h5store

START = datetime.datetime(2020, 1, 1, 8, 0, 0)


def organ_midline(t, x0, y0, length, growth, nb_points=400):
    """Midline of an initially horizontal organ curving upward, in pixels.

    't' goes from 0 (first image) to 1 (last image).
    """
    s = np.linspace(0, length + growth * t, nb_points)
    # angle from the vertical: 90° at the base, decreasing toward the tip
    angle = np.pi/2 - 1.2 * t * s / s[-1]
    ds = s[1]
    x = x0 + np.concatenate(([0], np.cumsum(np.sin(angle[:-1]) * ds)))
    y = y0 - np.concatenate(([0], np.cumsum(np.cos(angle[:-1]) * ds)))
    return x, y


def draw_image(t, organs, shape=(260, 320), radius=5):
    """Grayscale image of bright organs on a dark background."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    distance = np.full(shape, np.inf)
    for x0, y0, length, growth in organs:
        x, y = organ_midline(t, x0, y0, length, growth)
        for xi, yi in zip(x[::4], y[::4]):
            distance = np.minimum(distance, (xx - xi)**2 + (yy - yi)**2)
    profile = 1 / (1 + np.exp(1.5 * (np.sqrt(distance) - radius)))
    return (20 + 200 * profile).astype(np.uint8)


ORGANS = [(30, 120, 170, 40), (30, 225, 140, 20)]  # x0, y0, length, growth


def write_images(folder, nb_images=8, minutes=30, organs=ORGANS, exif=True):
    """Write an image sequence, and return the list of paths."""
    paths = []
    for i in range(nb_images):
        image = Image.fromarray(draw_image(i / max(nb_images - 1, 1), organs))
        path = os.path.join(str(folder), f"img{i}.jpg")
        metadata = Image.Exif()
        if exif:
            date = START + datetime.timedelta(minutes=minutes * i)
            metadata.get_ifd(0x8769)[36867] = date.strftime("%Y:%m:%d %H:%M:%S")
        image.save(path, quality=95, exif=metadata)
        paths.append(path)
    return paths


def create_h5_file(folder, **kwargs):
    """Store an image sequence into a HDF5 file, and return its path."""
    organs = kwargs.get("organs", ORGANS)
    paths = write_images(folder, **kwargs)
    h5_file = os.path.join(str(folder), "interekt_data.h5")
    h5store.store_images_in_hdf(paths, h5_file)
    for i, (x0, y0, _, _) in enumerate(organs):
        h5store.create_tige_in_hdf(h5_file, i + 1)
        # the order of the points gives the direction of the organ
        h5store.save_base_tige(h5_file, i + 1, [[x0 + 3, y0 - 9], [x0 + 3, y0 + 9]])
        h5store.save_tige_name(h5_file, i + 1, str(i + 1))
    return h5_file
