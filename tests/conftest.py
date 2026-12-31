import os
import shutil
import sys

import matplotlib
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")


def process_file(h5_file):
    """Extract the skeletons of a synthetic experiment."""
    from model import Interekt
    model = Interekt()
    model.load_hdf5_file(h5_file)
    model.launch_process()
    model.processing_thread.join()
    model.process_data()
    model.load_organ_data()
    model.postprocess_data()
    return model


@pytest.fixture(scope="session")
def processed_file(tmp_path_factory):
    """HDF5 file of a synthetic experiment, already processed."""
    import synthetic
    h5_file = synthetic.create_h5_file(tmp_path_factory.mktemp("experiment"))
    process_file(h5_file)
    return h5_file


@pytest.fixture
def h5_file(processed_file, tmp_path):
    """Private copy of the processed experiment."""
    return shutil.copy(processed_file, tmp_path / "interekt_data.h5").__str__()


@pytest.fixture
def model(h5_file):
    from model import Interekt
    model = Interekt()
    model.load_hdf5_file(h5_file)
    return model
