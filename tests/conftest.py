import os
import shutil
import subprocess
import sys

import matplotlib
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]


def start_private_display():
    """Start a virtual display for this process, and return the Xvfb process.

    Programs which share a display take the keyboard focus from each other, and
    Tk sometimes crashes. Therefore each worker of pytest-xdist has its own.
    """
    read_end, write_end = os.pipe()
    server = subprocess.Popen(
        ["Xvfb", "-displayfd", str(write_end), "-screen", "0", "1280x1024x24",
         "-nolisten", "tcp"],
        pass_fds=[write_end], stderr=subprocess.DEVNULL)
    os.close(write_end)
    with os.fdopen(read_end) as pipe:
        number = pipe.readline().strip()  # empty if the server could not start
    if not number:
        server.wait()
        return None
    os.environ["DISPLAY"] = f":{number}"
    return server


private_display = None
if (os.environ.get("PYTEST_XDIST_WORKER") and shutil.which("Xvfb")
        and sys.platform.startswith("linux")):
    private_display = start_private_display()


def pytest_unconfigure():
    if private_display is not None:
        private_display.terminate()
        private_display.wait()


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
