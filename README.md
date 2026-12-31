# Interekt (INTERactive Exploration of Kinematics and Tropisms)

![logo](https://forgemia.inra.fr/felix.hartmann/interekt/-/raw/master/img/logo_Interekt.svg "Interekt logo")


The software Interekt analyses sequences of images taken during plant growth experiments. It can semi-automatically extract the skeleton of one-dimensional organs like shoots, roots, or hypocotyls. Then, the whole motion can be described quantitatively.

A few models of plant tropism (e.g. [AC](https://doi.org/10.1073/pnas.1214301109) and [ACĖ](https://doi.org/10.3389/fpls.2014.00136)) are implemented in Interekt. They can be used to estimate the graviceptive and proprioceptive sensitivities of plants from the motion tracking.

The following book chapter describes in detail how to quantify shoot gravitropism and postiure control using Interekt:

* Hartmann F.P., Chauvet-Thiry H. *et al.* (2022) Methods for a Quantitative Comparison of Gravitropism and Posture Control Over a Wide Range of Herbaceous and Woody Species. In *Plant Gravitropism*, Humana, New York. https://hal.inrae.fr/hal-03400916

![Screenshot](https://forgemia.inra.fr/felix.hartmann/interekt/-/raw/master/img/Screenshot1.png "screenshot of Interekt user interface")

# Install

Interekt is written in the Python language, with a graphical user interface in Tkinter.

For Mac and Windows users, the simplest way to get Python and all the required libraries installed is to download the Anaconda distribution of Python:
https://www.anaconda.com/products/individual

The Anaconda solution is also convenient for Linux users.

## Python libraries required

* Numpy
* Scipy
* Pandas
* Matplotlib
* Scikit-image
* h5py
* imageio
* Pillow

They can be installed with `pip install -r requirements.txt`. Tkinter is included in most Python distributions; on Debian and Ubuntu, install the package `python3-tk`.

# Run

## Windows

Double click on the `Windows_Interekt.bat` file.

## On Linux or Mac

Open a terminal, go to the Interekt directory and run `python ./interekt.py`.

## Refactored version

Interekt is being refactored. The new version is started with `python ./interekt_app.py`, or with `interekt_mvc.sh` (Linux, Mac) or `Windows_Interekt_MVC.bat` (Windows). A data file can be given as an argument: `python ./interekt_app.py interekt_data.h5`. Both versions use the same data files; only the refactored version saves the marks in them.

# Development

The refactored version follows the Model-View-Controller design pattern:

| File | Content |
| --- | --- |
| `interekt_app.py` | Start-up and language selection |
| `model.py` | Model: data of an experiment, analyses, exports. No graphical interface |
| `controller.py` | Controller: passes the requests of the view on to the model |
| `view.py` | View: main window, settings and export popups |
| `analysis_windows.py` | View: one class for each window displaying an analysis |
| `analysis.py` | Estimation of growth, β, γ, B, etc., as functions of arrays |
| `movement_fit.py` | Estimation of β, γ and B from the whole movement (AC model) |
| `new_libgravimacro.py` | Skeleton extraction, smoothing, angles and curvatures |
| `interekt_hdf5_store.py` | Reading and writing of the HDF5 files |
| `interekt.py` | Former, monolithic version |

The model can be used in a script, without the graphical interface:

```python
from model import Interekt

experiment = Interekt()
experiment.load_hdf5_file("interekt_data.h5")
series = experiment.get_organ_series(organ_index=0)
print(series.times, series.lengths, series.length_unit)
```

## Tests

The tests use synthetic images. They need the packages `pytest` and `pytest-xdist`:

    python -m pytest -n 4

They open many windows, unless they are run on a virtual display: `xvfb-run -a python -m pytest -n 4`. Without any display, the tests of the graphical interface are skipped.

`tests/test_former_program.py` checks that both versions give the same results.

## Translations

After a change in the texts of the interface, add their translations to the files `locales/*/LC_MESSAGES/interekt.po`, then run `pybabel compile -D interekt -d locales` (package `babel`).

# Acknowledgments

The Interekt logo has been artfully designed by [Kam](http://kamsblog.org/) and Marianne Lang.	