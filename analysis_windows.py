# -*- coding: utf-8 -*-
"""
Windows of the View which display the analyses of an organ.

Each window is a Matplotlib figure. All numerical results come from the Model,
through the Controller. Nothing is computed here, except for display.
"""

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import CenteredNorm, SymLogNorm
from matplotlib.ticker import MultipleLocator
from matplotlib.widgets import RectangleSelector

from numpy import (abs, exp, flatnonzero, isfinite, linspace, ma, nanmax,
                   nanquantile, rad2deg)

from analysis import AnalysisError
from Extrawidgets import DraggableLines, DraggablePoints


def error_message(code):
    """Return the title and the text to display for an 'AnalysisError' code."""
    missing_data = _("Missing data")
    messages = {
        "organ not processed": (
            missing_data, _("The images have to be processed first.")),
        "organ not detected": (
            missing_data, _("The organ was not detected on this image.")),
        "no growth rate": (
            missing_data, _("The growth rate has to be estimated first.")),
        "no growth length": (
            missing_data, _("The growth length has to be estimated first.")),
        "no growth length for this model": (
            _("Not implemented"),
            _("""The estimation of the growth length has not beem implemented """
              """for this model.""")),
        "not enough points": (
            _("Not enough points"),
            _("There are not enough valid points for this estimation.")),
        "not enough images": (
            _("Not enough images"),
            _("At least two images are needed for this analysis.")),
        "unit mismatch": (
            _("Unit mismatch"),
            _("""Units do not match, because the scale or the image times """
              """have changed. Estimate the growth rate and the growth """
              """length again.""")),
        "no steady-state image": (
            _("No steady-state image selected"),
            _("Please select first the steady-state image.")),
    }
    return messages.get(code, (_("Error"), code))


def TeX(unit):
    """Convert a unit such as "cm.h-1" into TeX."""
    return unit.replace("-1", "$^{-1}$")


class AnalysisWindow:
    """
    Base class of the windows displaying an analysis of an organ.

    Subclasses define 'get_title', 'load' (get the data from the Controller,
    before the figure is created) and 'draw'.
    """
    figsize = (12, 10)
    color = "k"

    def __init__(self, view, organ_index=None):
        self.view = view
        self.controller = view.controller
        self.strings = view.strings
        self.organ_index = organ_index
        self.time_axes = {}     # axes in which a time can be selected
        self.time_markers = []  # lines showing the selected time
        self.selected_profile = None

        # May raise an 'AnalysisError'. In this case, there is no window.
        self.load()

        title = self.get_title()
        if organ_index is not None:
            self.color = view.organ_colors[organ_index]
            title += f" {self.strings['for organ']} " \
                     f"{self.controller.get_organ_name(organ_index)}"
        plt.close(title)  # if the same analysis is already displayed
        self.figure = plt.figure(title, figsize=self.figsize)
        self.draw()

        connect = self.figure.canvas.mpl_connect
        connect('button_press_event', self.on_press)
        connect('close_event', self.on_close)
        self.connect(connect)
        self.figure.show()

    def load(self):
        """Get the data to display from the Controller."""
        self.series = self.controller.get_organ_series(self.organ_index)

    def connect(self, connect):
        """Connect other events, if any."""

    def close(self):
        plt.close(self.figure)

    def on_close(self, event):
        self.view.forget_analysis_window(self)

    ################################# Texts ###################################

    def get_time_label(self):
        """Label of a time axis."""
        if self.series.time_unit == "image":
            return self.strings["image number"]
        return f"{self.strings['time']} ({self.strings[self.series.time_unit]})"

    def get_name_of_time(self, position):
        """Text for the time at a given position in the series."""
        if self.series.time_unit == "image":
            return f"{self.strings['image']} {self.series.images[position] + 1}"
        time_unit = self.strings[self.series.time_unit]
        return f"t = {self.series.times[position]:.1f} {time_unit}"

    ############################ Selection of a time ##########################

    def get_current_position(self):
        """
        Position of the current image in the time series. None if this image
        is excluded from the series.
        """
        positions = flatnonzero(self.series.images == self.view.cur_image)
        return positions[0] if len(positions) else None

    def add_time_selector(self, ax, vertical=True):
        """
        Mark the current time in 'ax' with a dashed line, and allow to click
        for selecting another one. If 'vertical' is False, time is on the y-axis.
        """
        limits = ax.get_ylim() if vertical else ax.get_xlim()
        data = ([], []) if vertical else (limits, [None, None])
        marker, = ax.plot(*data, 'k--', lw=1.5 if vertical else 2, scalex=False,
                          scaley=False)
        self.time_markers.append((marker, limits, vertical))
        self.time_axes[ax] = vertical
        self.show_position(self.get_current_position())

    def show_position(self, position):
        """Show the selected time on all axes."""
        for marker, limits, vertical in self.time_markers:
            if position is None:
                marker.set_data([], [])
            else:
                time = [self.series.times[position]] * 2
                marker.set_data(*((time, limits) if vertical else (limits, time)))
        if self.selected_profile is not None:
            if position is None:
                self.selected_profile.set_data([], [])
            else:
                self.selected_profile.set_data(self.series.x[position],
                                               self.series.y[position])

    def on_press(self, event):
        """Select the closest image, and display it in the main window."""
        if event.inaxes not in self.time_axes or event.button != 1:
            return
        toolbar = self.figure.canvas.toolbar
        if toolbar is not None and toolbar.mode:  # zoom or pan
            return
        time = event.xdata if self.time_axes[event.inaxes] else event.ydata
        position = abs(self.series.times - time).argmin()
        self.show_position(position)
        self.figure.canvas.draw_idle()
        self.view.plot_image(self.series.images[position], keep_zoom=True)

    ################################## Plots ##################################

    def plot_profiles(self, ax, selectable=False, steady_state=True):
        """Plot the profiles of the organ, colored by time."""
        series = self.series
        profiles = LineCollection(series.lines, linewidth=(2,), cmap='viridis')
        profiles.set_array(series.times)
        ax.add_collection(profiles)
        if steady_state and series.steady_state_line is not None:
            # The steady-state profile is colored in red
            ax.plot(*series.steady_state_line, color='red', lw=2)
        if selectable:
            # The profile on the current image is black and thicker.
            self.selected_profile, = ax.plot([], [], 'k', lw=2.5)
        ax.autoscale_view()
        ax.set_xlabel(f"x - x0 ({series.length_unit})")
        ax.set_ylabel(f"y - y0 ({series.length_unit})")
        ax.axis('equal')

    def plot_series(self, ax, values, ylabel, **kwargs):
        """Plot a time series."""
        options = {"color": self.color, "lw": 2} | kwargs
        ax.plot(self.series.times, values, '+-', **options)
        ax.grid(True)
        self.set_ticks(ax)
        ax.set_ylabel(ylabel)

    def set_ticks(self, ax):
        """Set the ticks on the time axis, if they are not too many or too few."""
        duration = self.series.times[-1] - self.series.times[0]
        if 2 <= duration / self.series.graduation <= 30:
            ax.xaxis.set_major_locator(MultipleLocator(self.series.graduation))

    def plot_heatmap(self, ax, s, values, label, signed=True):
        """
        Plot a heatmap with the arc length on the x-axis, and time on the y-axis.

        If 'signed' is True, the color scale is centered on zero.
        """
        times = self.series.times
        is_root = self.view.is_root.get()
        options = {"cmap": 'PiYG' if is_root and signed else 'jet'}
        if signed:
            if self.view.spline_smoothing.get() or is_root:
                options["norm"] = CenteredNorm()
            else:
                # The color scale is linear around 0, and logarithmic above a
                # threshold, defined such that only the top percentile of values
                # fall in the logarithmic part of the scale. This way, rare
                # extreme values have little influence.
                threshold = nanquantile(abs(values), 0.99)
                if not (isfinite(threshold) and threshold > 0):
                    threshold = 1
                options["norm"] = SymLogNorm(linthresh=threshold, linscale=4)
        mesh = ax.pcolormesh(s, times, values, rasterized=True, **options)

        margin = (times[-1] - times[0]) / 50
        ax.set_xlim(-s.max() / 100, s.max() * 1.01)
        ax.set_ylim(times[0] - margin, times[-1] + margin)
        ax.set_ylabel(self.get_time_label())

        colorbar = self.figure.colorbar(mesh, ax=ax, use_gridspec=True, pad=0.01,
                                        extend='both')
        colorbar.ax.tick_params(labelsize=8)
        colorbar.ax.get_yaxis().labelpad = 15
        colorbar.ax.set_ylabel(label, rotation=270)

        if is_root:
            # y-axis with decreasing values
            ax.yaxis.set_inverted(True)
            # plot organ end as a line in spacetime
            ax.plot(self.series.s.max(axis=1), times, 'k-')


###############################################################################
#                                TIME SERIES                                  #
###############################################################################

class TwoTimeSeriesWindow(AnalysisWindow):
    """Base class for displaying two time series, beside the profiles."""
    figsize = (14, 7)

    def get_series(self):
        """Return two couples (values, label)."""
        raise NotImplementedError

    def draw(self):
        grid = plt.GridSpec(4, 3)
        self.plot_profiles(self.figure.add_subplot(grid[:, 0]), selectable=True)
        ax = None
        for rows, (values, label) in zip((slice(0, 2), slice(2, 4)), self.get_series()):
            ax = self.figure.add_subplot(grid[rows, 1:], sharex=ax)
            self.plot_series(ax, values, label)
            self.add_time_selector(ax)
        ax.set_xlabel(self.get_time_label())
        grid.tight_layout(self.figure)


class TimeSeriesWindow(TwoTimeSeriesWindow):
    """Tip angle and length over time."""

    def get_title(self):
        return _("Tip angle and length")

    def get_series(self):
        return ((self.series.tip_angles,
                 f"{self.strings['tip angle']} {self.strings['degree']}"),
                (self.series.lengths,
                 f"{self.strings['length']} ({self.series.length_unit})"))


class RadiusAndCurvatureWindow(TwoTimeSeriesWindow):
    """Mean radius and mean curvature over time."""

    def get_title(self):
        return _("Mean radius and curvature")

    def get_series(self):
        return ((self.series.radii.mean(axis=1),
                 _("mean radius") + f" ({self.series.length_unit})"),
                (self.series.curvatures.mean(axis=1),
                 _("mean curvature") + f" ({TeX(self.series.inv_length_unit)})"))


class MeanTimeSeriesWindow(AnalysisWindow):
    """Tip angle and length of all organs over time, with their means."""
    figsize = (10, 5)

    def get_title(self):
        return _("Time series with averages")

    def load(self):
        organs = self.controller.get_processed_organs()
        if not organs:
            raise AnalysisError("organ not processed")
        self.all_series = [(organ, self.controller.get_organ_series(organ))
                           for organ in organs]
        self.series = self.all_series[0][1]
        if len(self.series.times) < 2:
            raise AnalysisError("not enough images")

    def draw(self):
        grid = plt.GridSpec(2, 4)
        ax_angle = self.figure.add_subplot(grid[0, :3])
        ax_length = self.figure.add_subplot(grid[1, :3], sharex=ax_angle)
        for ax, attribute, label in (
                (ax_angle, "tip_angles",
                 f"{self.strings['tip angle']} {self.strings['degree']}"),
                (ax_length, "lengths",
                 f"{self.strings['length']} ({self.series.length_unit})")):
            all_values = [getattr(series, attribute) for _, series in self.all_series]
            for (organ, series), values in zip(self.all_series, all_values):
                self.plot_series(ax, values, label, lw=1.5,
                                 color=self.view.organ_colors[organ],
                                 label=f"{self.strings['organ']} {series.name}")
            self.plot_series(ax, ma.mean(ma.array(all_values), axis=0), label,
                             color='k', lw=3, label=self.strings["average"])
        ax_length.set_xlabel(self.get_time_label())
        ax_angle.legend(bbox_to_anchor=(1.02, 1), loc=2)
        grid.tight_layout(self.figure)


###############################################################################
#                            PROFILES AND HEATMAPS                            #
###############################################################################

class AngleAndCurvatureWindow(AnalysisWindow):
    """
    Angle and curvature along the organ, on the current image and on all images
    where the organ has a mark.
    """

    def get_title(self):
        return _("Angles and curvatures")

    def load(self):
        self.series = self.controller.get_organ_series(
            self.organ_index, keep_steady_state=True)
        self.marks = [mark for mark in self.controller.get_marks()
                      if mark["organ"] == self.organ_index]
        self.cur_image = self.view.cur_image
        if not self.marks and not ma.count(self.series.s[self.cur_image]):
            raise AnalysisError("organ not detected")

    def draw(self):
        grid = plt.GridSpec(3, 2)
        self.ax_profiles = self.figure.add_subplot(grid[0, :])
        self.ax_angle = self.figure.add_subplot(grid[1, :])
        self.ax_curvature = self.figure.add_subplot(grid[2, :], sharex=self.ax_angle)

        unit = self.series.length_unit
        self.ax_profiles.set_xlabel(f"$x - x_0$ ({unit})")
        self.ax_profiles.set_ylabel(f"$y - y_0$ ({unit})")
        self.ax_angle.set_ylabel(f"{self.strings['angle']} {self.strings['degree']}")
        self.ax_curvature.set_ylabel(
            f"{self.strings['curvature']} ({TeX(self.series.inv_length_unit)})")
        for ax in (self.ax_angle, self.ax_curvature):
            ax.set_xlabel(f"{self.strings['s']} ({unit})")
            ax.grid(True)

        for mark in self.marks:
            self.draw_image(mark["image"], mark)
        if self.cur_image not in [mark["image"] for mark in self.marks]:
            self.draw_image(self.cur_image)

        self.ax_profiles.axis('equal')
        self.ax_angle.legend()
        self.ax_curvature.legend()
        grid.tight_layout(self.figure)

    def draw_image(self, image, mark=None):
        """Plot the angle, the curvature and the shape on an image."""
        series = self.series
        x, y, s = series.x[image], series.y[image], series.s[image]
        angles, curvatures = rad2deg(series.angles[image]), series.curvatures[image]

        label = self.get_name_of_time(image)
        if mark is not None:
            label = f"{self.strings['mark']} {mark['name']} ({label})"
        line, = self.ax_angle.plot(s, angles, '-', lw=1, label=label)
        color = line.get_color()
        self.ax_curvature.plot(s, curvatures, '-' if mark is None else '--',
                               color=color, lw=1, label=label)
        self.ax_profiles.plot(x, y, '-', color=color, lw=1)

        if mark is not None:
            # Big point where the mark is
            i = mark["intersection_index"]
            self.ax_angle.plot(s[i], angles[i], 'o', color=color, ms=4)
            self.ax_curvature.plot(s[i], curvatures[i], 'o', color=color, ms=4)
            self.ax_profiles.plot(x[i], y[i], 'o', color=color, ms=4)
            # The zone used for computing the mean curvature is a thicker line
            zone = mark["averaging_zone"]
            self.ax_curvature.plot(s[zone], curvatures[zone], '-', color=color)
            self.ax_profiles.plot(x[zone], y[zone], '-', color=color, lw=2)


class HeatmapsWindow(AnalysisWindow):
    """
    Spatiotemporal variations of the curvature C, the radius R, and the
    product CR.
    """

    def get_title(self):
        return self.strings["Spatiotemporal heatmaps"]

    def load(self):
        self.series, self.s, self.C, self.R, self.dCdt = \
            self.controller.get_heatmaps(self.organ_index)

    def draw(self):
        grid = plt.GridSpec(3, 1)
        curvature, radius = self.strings["curvature"], self.strings["radius"]
        maps = ((self.C, f"{curvature} ({TeX(self.series.inv_length_unit)})", True),
                (self.R, f"{radius} ({self.series.length_unit})", False),
                (self.C * self.R, f"{curvature} × {radius}", True))
        for row, (values, label, signed) in enumerate(maps):
            ax = self.figure.add_subplot(grid[row, :])
            self.plot_heatmap(ax, self.s, values, label, signed)
            self.add_time_selector(ax, vertical=False)
        ax.set_xlabel(f"{self.strings['s']} ({self.series.length_unit})")
        grid.tight_layout(self.figure)


class CurvatureHeatmapWindow(HeatmapsWindow):
    """Curvature and curving rate, side by side."""
    figsize = (14, 8)

    def get_title(self):
        return self.strings["Curvature heatmap"]

    def draw(self):
        grid = plt.GridSpec(1, 2)
        unit = self.series.inv_length_unit
        time_unit = self.strings[self.series.time_unit]
        maps = ((self.C, f"{self.strings['curvature']} ({TeX(unit)})"),
                (self.dCdt,
                 f"{self.strings['curving']} ({TeX(f'{unit}.{time_unit}-1')})"))
        for column, (values, label) in enumerate(maps):
            ax = self.figure.add_subplot(grid[0, column])
            self.plot_heatmap(ax, self.s, values, label)
            self.add_time_selector(ax, vertical=False)
            ax.set_xlabel(f"{self.strings['s']} ({self.series.length_unit})")
        grid.tight_layout(self.figure)


###############################################################################
#                                   GROWTH                                    #
###############################################################################

class InteractiveWindow(AnalysisWindow):
    """
    Base class of the windows in which draggable objects are used for
    estimating a parameter. The estimations are saved by the Model.
    """
    draggable = None  # DraggableLines or DraggablePoints object

    def connect(self, connect):
        connect('pick_event', self.draggable.on_press)
        connect('motion_notify_event', self.draggable.on_motion)
        connect('button_release_event', self.on_release)

    def on_release(self, event):
        self.draggable.on_release(event)
        if self.draggable.changed:
            self.draggable.changed = False
            try:
                self.update()
            except AnalysisError as error:
                self.show_error(error)
            self.figure.canvas.draw_idle()

    def on_close(self, event):
        # In case the window is closed while an object is dragged
        if type(self.draggable).lock is self.draggable:
            type(self.draggable).lock = None
        super().on_close(event)

    def update(self):
        """Make a new estimation after an object has been moved."""
        raise NotImplementedError

    def show_error(self, error):
        """Tell that the new estimation has failed."""
        self.show_results(error_message(error.code)[1])

    def show_results(self, text):
        """Display a text above the profiles."""
        self.ax_profiles.set_title(text, loc='left', fontsize='medium',
                                   linespacing=1.6)

    def plot_growth_fit(self, ax, growth_data):
        """
        Plot the length over time, with its linear fit: a solid line in the
        range used for the fit, a dashed line elsewhere.
        """
        self.plot_series(ax, self.series.lengths,
                         f"{self.strings['length']} ({self.series.length_unit})")
        ax.set_xlabel(self.get_time_label())
        lengths, zone = self.controller.get_fitted_lengths(self.organ_index)
        ax.plot(self.series.times, lengths, 'k--')
        ax.plot(self.series.times[zone], lengths[zone], 'k-')
        # The scale should not exaggerate small variations.
        low, high = ax.get_ylim()
        span = 300 * (self.controller.get_scale_cmpix() or 1)
        if high - low < span:
            center = (low + high) / 2
            ax.set_ylim(center - span/2, center + span/2)


class GrowthRateWindow(InteractiveWindow):
    """Estimation of the growth rate, from two draggable points."""

    def get_title(self):
        return _("Estimation of the growth rate")

    def load(self):
        super().load()
        if len(self.series.times) < 2:
            raise AnalysisError("not enough images")
        valid = flatnonzero(~ma.getmaskarray(self.series.lengths))
        if len(valid) < 2:
            raise AnalysisError("not enough points")
        self.first_points = self.controller.get_growth_points(self.organ_index)
        if self.first_points is None:
            # By default, first and last points of the growth curve
            self.first_points = [
                (self.series.times[i], self.series.lengths[i]) for i in valid[[0, -1]]]

    def draw(self):
        grid = plt.GridSpec(3, 3)
        series = self.series
        self.ax_profiles = self.figure.add_subplot(grid[:, 0])
        self.plot_profiles(self.ax_profiles)

        length_label = f"{self.strings['length']} ({series.length_unit})"
        ax_select = self.figure.add_subplot(grid[0, 1:])
        self.ax_fit = self.figure.add_subplot(grid[1, 1:])
        for ax in (ax_select, self.ax_fit):
            self.plot_series(ax, series.lengths, length_label)
            ax.set_xlabel(self.get_time_label())

        self.ax_residuals = self.figure.add_subplot(grid[2, 1:])
        self.ax_residuals.set_xlim(series.times[0], series.times[-1])
        self.ax_residuals.set_xlabel(self.get_time_label())
        self.ax_residuals.set_ylabel(self.strings["residuals"])
        self.ax_residuals.grid(True)
        self.set_ticks(self.ax_residuals)
        self.ax_residuals.axhline(0, color='k', lw=2)
        self.residuals, = self.ax_residuals.plot([], [], 'k+')

        self.points = [self.ax_fit.plot([t], [L], 'ro', ms=12, picker=5)[0]
                       for t, L in self.first_points]
        self.draggable = DraggablePoints(self.points, linked=True)

        # A zone for fitting can be selected in the upper plot.
        limits = ax_select.get_xlim(), ax_select.get_ylim()
        self.zone_selector = RectangleSelector(
            ax_select, self.on_select, button=[1], minspanx=5, minspany=5,
            spancoords='pixels', interactive=True)
        ax_select.set(xlim=limits[0], ylim=limits[1])

        self.update()
        grid.tight_layout(self.figure)

    def update(self):
        points = [tuple(float(value[0]) for value in point.get_data())
                  for point in self.points]
        growth_data = self.controller.estimate_growth_rate(self.organ_index, *points)
        self.show_results(r"$\frac{dL}{dt} = %0.4f$ %s" % (
            growth_data["dLdt"], TeX(growth_data["dLdt_unit"])))

        lengths, zone = self.controller.get_fitted_lengths(self.organ_index)
        residuals = (self.series.lengths - lengths)[zone]
        self.residuals.set_data(self.series.times[zone], residuals)
        if ma.count(residuals):
            half_span = abs(residuals).max() * 1.05 or 1
            self.ax_residuals.set_ylim(-half_span, half_span)

    def on_select(self, press, release):
        """Zoom in on the selected zone, and bring the draggable points into it."""
        x_min, x_max, y_min, y_max = self.zone_selector.extents
        self.ax_fit.set_xlim(x_min, x_max)
        self.ax_fit.set_ylim(y_min, y_max)
        self.ax_residuals.set_xlim(x_min, x_max)

        x_shift, y_shift = (x_max - x_min) / 100, (y_max - y_min) / 100
        inside = [(x_min + x_shift, y_min + y_shift), (x_max - x_shift, y_max - y_shift)]
        moved = False
        for point, (x_new, y_new) in zip(self.points, inside):
            x, y = [values[0] for values in point.get_data()]
            if not (x_min <= x <= x_max and y_min <= y <= y_max):
                point.set_data([x_new], [y_new])
                moved = True
        if moved:
            self.draggable.draw_lines()
            self.update()
        self.figure.canvas.draw_idle()


class GrowthLengthWindow(InteractiveWindow):
    """
    Estimation of the length of the growth zone.

    The beginning of the growth zone is selected with a draggable line on the
    curvature heatmap. Another line selects the image to compare with the first
    one.
    """

    def get_title(self):
        return _("Estimation of the growth length")

    def load(self):
        self.growth_data, self.s_gz, self.lengths = \
            self.controller.estimate_growth_length(self.organ_index)
        self.series, self.s, self.C = self.controller.get_heatmaps(self.organ_index)[:3]
        x, y = self.controller.get_skeletons(self.organ_index)
        self.x, self.y = x[self.series.images], y[self.series.images]
        # Remove shifts along the y-axis due to incorrect camera angles
        self.y = self.y - (self.y[:, :1] - self.y[0, 0])
        # Angles relative to the base
        self.angles = rad2deg(self.series.angles - self.series.angles[:, :1])
        self.position = self.get_current_position()
        if self.position is None:
            # The current image is excluded: take the closest one
            self.position = abs(self.series.images - self.view.cur_image).argmin()

    def draw(self):
        grid = plt.GridSpec(2, 2)
        series, unit = self.series, self.series.length_unit

        # Skeletons on the first image
        self.ax_profiles = self.figure.add_subplot(grid[0, 1])
        image = self.controller.get_image(series.images[0], 0)
        self.ax_profiles.imshow(image, 'gray', alpha=0.7)
        self.ax_profiles.plot(self.x[0], self.y[0], 'g-', lw=2)
        self.current_profile, = self.ax_profiles.plot([], [], 'm--', lw=2)
        x_margin, y_margin = [0.1 * (v.max() - v.min()) + 10 for v in (self.x, self.y)]
        self.ax_profiles.set_xlim(max(self.x.min() - x_margin, 0),
                                  min(self.x.max() + x_margin, image.shape[1]))
        self.ax_profiles.set_ylim(min(self.y.max() + y_margin, image.shape[0]),
                                  max(self.y.min() - y_margin, 0))
        self.ax_profiles.axis('off')

        # Angles
        self.ax_angle = self.figure.add_subplot(grid[0, 0])
        self.current_angles, = self.ax_angle.plot([], [], 'm')
        self.ax_angle.plot(series.s[0], self.angles[0], 'g',
                           label=self.strings["initial"])
        s_max = series.s.max()
        self.ax_angle.set_xlim(-s_max/50, s_max*1.02)
        margin = 0.05 * (self.angles.max() - self.angles.min()) or 1
        self.ax_angle.set_ylim(self.angles.min() - margin, self.angles.max() + margin)
        self.ax_angle.set_xlabel(f"s ({unit})")
        self.ax_angle.set_ylabel(
            f"{self.strings['angle']} $A - A(s=0)$ {self.strings['degree']}")
        self.ax_angle.grid(True)

        # Big red dots at the beginning of the growth zone
        self.dots = [ax.plot([], [], 'ro', ms=8)[0]
                     for ax in (self.ax_profiles, self.ax_profiles,
                                self.ax_angle, self.ax_angle)]

        # Curvature heatmap
        ax_map = self.figure.add_subplot(grid[1, :])
        self.plot_heatmap(ax_map, self.s, self.C,
                          f"{self.strings['curvature']} ({TeX(series.inv_length_unit)})")
        ax_map.set_xlabel(f"{self.strings['s']} ({unit})")
        # Length according to the model, as a solid line in the range of the fit
        ax_map.plot(self.lengths, series.times, 'k--')
        if "dLdt" in self.growth_data and self.view.model.get() != "AC":
            zone = self.controller.get_fitted_lengths(self.organ_index)[1]
            ax_map.plot(self.lengths[zone], series.times[zone], 'k-')

        # Draggable lines for selecting the beginning of the growth zone, and
        # the current time
        self.zone_line, = ax_map.plot([], [], 'r--', lw=3, picker=10)
        self.time_line, = ax_map.plot([], [], 'm--', lw=3, picker=10)
        self.time_line_limits = ax_map.get_xlim()
        self.draggable = DraggableLines([self.zone_line, self.time_line],
                                        directions=["h", "v"])

        self.text = self.figure.text(.5, 0.01, "", fontsize=11, ha='center',
                                     color='red')
        self.show_estimation()
        # The '0.05' ensures that the text does not overlap with an axis label.
        grid.tight_layout(self.figure, rect=[0, 0.05, 1, 1])

    def update(self):
        time = self.time_line.get_ydata()[0]
        self.position = abs(self.series.times - time).argmin()
        self.growth_data, self.s_gz, self.lengths = \
            self.controller.estimate_growth_length(
                self.organ_index, self.zone_line.get_xdata()[0])
        self.show_estimation()

    def show_estimation(self):
        """Display the current estimation."""
        series, i = self.series, self.position
        self.zone_line.set_data([self.s_gz[0], self.s_gz[-1]],
                                [series.times[0], series.times[-1]])
        self.time_line.set_data(self.time_line_limits, [series.times[i]] * 2)
        self.current_profile.set_data(self.x[i], self.y[i])
        self.current_angles.set_data(series.s[i], self.angles[i])
        self.current_angles.set_label(self.get_name_of_time(i))
        self.ax_angle.legend()

        # Beginning of the growth zone, on the first and current images
        for position, on_image, on_angles in zip(
                (0, i), self.dots[:2], self.dots[2:]):
            s = series.s[position]
            after = flatnonzero(ma.filled(s >= self.s_gz[position], False))
            if len(after):
                j = after[0]
                on_image.set_data([self.x[position, j]], [self.y[position, j]])
                on_angles.set_data([s[j]], [self.angles[position, j]])
            else:  # the organ was not detected, or it is too short
                on_image.set_data([], [])
                on_angles.set_data([], [])

        unit = series.length_unit
        text = f"{self.strings['growth length']} (Lgz): {self.growth_data['Lgz']:.2f}{unit}"
        if "RER" in self.growth_data:
            text += f", RER: {self.growth_data['RER']:.4f} {TeX(series.rate_unit)}"
        self.text.set_text(text)

    def show_results(self, text):
        self.text.set_text(text)


###############################################################################
#                     PARAMETERS OF THE AC AND ACĖ MODELS                     #
###############################################################################

class FitWindow(InteractiveWindow):
    """
    Base class for the estimation of a parameter from a linear fit over a time
    range, selected with two draggable lines.
    """
    figsize = (10, 8)

    def add_fit(self, ax):
        """Add the fit and the draggable lines to 'ax'."""
        ax.set_xlim(self.series.times[0], self.series.times[-1])
        limits = ax.get_ylim()
        self.ax_fit = ax
        self.fit_line, = ax.plot([], [], 'k', lw=1)
        self.bounds = [ax.plot([t, t], limits, 'b', lw=2, picker=5)[0]
                       for t in (self.data["t1"], self.data["t2"])]
        self.draggable = DraggableLines(self.bounds, directions=["h", "h"])
        self.text_R2 = ax.text(.9, .9, '', ha='right', va='top',
                               transform=ax.transAxes)
        ax.set_ylim(limits)

    def update(self):
        bounds = [bound.get_xdata()[0] for bound in self.bounds]
        self.data, self.fit = self.estimate(*bounds)
        self.show_estimation()

    def show_estimation(self):
        zone = slice(self.data["i1"], self.data["i2"])
        times = self.series.times[zone]
        self.fit_line.set_data(times, self.fit[0] * times + self.fit[1])
        self.text_R2.set_text(f"$R^2 = {self.data['R2']:.3f}$")

    def show_error(self, error):
        super().show_error(error)
        self.fit_line.set_data([], [])
        self.text_R2.set_text("")


class BetaWindow(FitWindow):
    r"""
    Estimation of the graviceptive sensitivity β (AC model), or of the
    dimensionless graviceptive sensitivity β̃ (ACĖ model).

    The definition of β̃ ($\tilde{\beta}$) can be found in :
    Bastien, Douady and Moulia (2014), https://doi.org/10.3389/fpls.2014.00136.
    """

    def get_title(self):
        if self.with_growth:
            return _("Estimation of beta tilde")
        return _("Estimation of beta")

    def estimate(self, *bounds):
        return self.controller.estimate_beta(self.organ_index, *bounds)

    def load(self):
        super().load()
        self.with_growth = self.view.model.get() == "ACE"
        self.data, self.fit = self.estimate()
        self.growth_data = self.controller.get_growth_data(self.organ_index)

    def draw(self):
        grid = plt.GridSpec(2 if self.with_growth else 1, 3)
        self.ax_profiles = self.figure.add_subplot(grid[:, 0])
        self.plot_profiles(self.ax_profiles, steady_state=False)

        ax_angle = self.figure.add_subplot(grid[0, 1:])
        self.plot_series(ax_angle,
                         self.controller.get_reference_tip_angles(self.organ_index),
                         f"{self.strings['tip angle']} {self.strings['degree']}")
        ax_angle.set_xlabel(self.get_time_label())
        if self.with_growth:
            self.plot_growth_fit(
                self.figure.add_subplot(grid[1, 1:], sharex=ax_angle), self.growth_data)
        self.add_fit(ax_angle)
        self.show_estimation()
        grid.tight_layout(self.figure)

    def show_estimation(self):
        super().show_estimation()
        data, unit = self.data, self.series.length_unit
        angle = r"$A_{init} = %0.1f^{\circ}$" % rad2deg(data["Ainit"])
        dAdt = r"$\frac{dA}{dt} = %0.3f$ %s" % (data["dAdt"], TeX(data["dAdt_unit"]))
        if self.with_growth:
            lines = [r"$\tilde{\beta} = %0.2f$" % data["beta_tilde"],
                     r"$R = %0.2f$ %s" % (data["radius"], unit),
                     angle, dAdt,
                     r"$\frac{dL}{dt} = %0.4f$ %s.%s" % (
                         self.growth_data["dLdt"], unit, TeX(self.series.rate_unit))]
        else:
            lines = [r"$\beta = %0.5f$ %s" % (data["beta"], TeX(data["beta_unit"])),
                     r"$L_{gz} = %0.2f$ %s" % (self.growth_data["Lgz"], unit),
                     angle, dAdt]
        self.show_results("\n".join(lines))


class GammaWindow(FitWindow):
    r"""
    Estimation of the proprioceptive sensitivity γ, and of the dimensionless
    proprioceptive sensitivity γ̃ (ACĖ model).

    The definition of γ ($\gamma$) can be found in :
    Bastien, Bohr, Moulia and Douady (2013), https://doi.org/10.1073/pnas.1214301109

    See 'fit_gamma' in the module 'analysis' for the experiment needed.
    """

    def get_title(self):
        if self.with_growth:
            return _("Estimation of gamma tilde")
        return _("Estimation of gamma")

    def estimate(self, *bounds):
        return self.controller.estimate_gamma(self.organ_index, *bounds)

    def load(self):
        super().load()
        self.with_growth = self.view.model.get() == "ACE"
        self.data, self.fit = self.estimate()
        self.growth_data = self.controller.get_growth_data(self.organ_index)
        self.deviations = self.controller.get_angle_deviations(self.organ_index)
        if self.series.time_unit == "image":
            self.view.show_warning(
                _("""No times associated with photographs"""),
                _("""Without time data, the computation of gamma will be meaningless. """
                  """The computation of gamma_tilde is still possible."""))

    def draw(self):
        grid = plt.GridSpec(3 if self.with_growth else 2, 3)
        self.ax_profiles = self.figure.add_subplot(grid[:, 0])
        self.plot_profiles(self.ax_profiles, steady_state=False)

        difference = "A_{%s} - A_{%s}" % (_("tip"), _("base"))
        ax_log = self.figure.add_subplot(grid[0, 1:])
        self.plot_series(ax_log, ma.log(self.deviations), rf"$\log({difference})$")
        ax_log.set_xlabel(self.get_time_label())
        ax_angle = self.figure.add_subplot(grid[1, 1:], sharex=ax_log)
        self.plot_series(ax_angle, self.deviations, f"${difference}$ (deg)")
        ax_angle.set_xlabel(self.get_time_label())
        self.exponential, = ax_angle.plot([], [], 'k', lw=1)
        if self.with_growth:
            self.plot_growth_fit(
                self.figure.add_subplot(grid[2, 1:], sharex=ax_log), self.growth_data)
        self.add_fit(ax_log)
        self.show_estimation()
        grid.tight_layout(self.figure)

    def show_estimation(self):
        super().show_estimation()
        times = self.series.times[self.data["i1"]:]
        self.exponential.set_data(times, exp(self.fit[0] * times + self.fit[1]))
        rate_unit = TeX(self.series.rate_unit)
        lines = [r"$\gamma = %0.5f$ %s" % (self.data["gamma"], rate_unit)]
        if self.with_growth:
            lines += [r"$\tilde{\gamma} = %0.2f$" % self.data["gamma_tilde"],
                      r"$\dot{E} = %0.4f$ %s" % (self.growth_data["RER"], rate_unit)]
        self.show_results("\n".join(lines))

    def show_error(self, error):
        super().show_error(error)
        self.exponential.set_data([], [])


class MovementFitWindow(InteractiveWindow):
    """
    Estimation of β, γ, B and the growth zone of the AC model from the angles
    at all points and all times. See the module 'movement_fit'.
    """
    figsize = (12, 8)
    positions = (0.95, 0.65, 0.35)  # where angles are plotted, from base to tip

    def get_title(self):
        return _("Fit of the whole movement")

    def estimate(self, *bounds):
        self.data, self.s, self.measured, self.fitted = \
            self.controller.fit_movement(self.organ_index, *bounds)

    def load(self):
        super().load()
        if len(self.series.times) < 2:
            raise AnalysisError("not enough images")
        try:
            self.estimate()
        except AnalysisError:
            # The previous time range may be too short.
            self.estimate(self.series.times[0], self.series.times[-1])

    def draw(self):
        grid = plt.GridSpec(2, 3)
        self.ax_profiles = self.figure.add_subplot(grid[:, 0])
        self.plot_profiles(self.ax_profiles, steady_state=False)

        # Angles over time: measured (points) and fitted (lines)
        self.ax_fit = ax = self.figure.add_subplot(grid[0, 1:])
        self.lines = []
        for i, position in enumerate(self.positions):
            points, = ax.plot([], [], '.', color=f"C{i}")
            line, = ax.plot([], [], '-', color=f"C{i}", label=f"s = {position:.0%} L")
            self.lines.append((points, line))
        ax.set_xlabel(self.get_time_label())
        ax.set_ylabel(f"{self.strings['angle']} {self.strings['degree']}")
        ax.grid(True)
        self.set_ticks(ax)

        # Differences over space and time
        self.ax_residuals = self.figure.add_subplot(grid[1, 1:])
        self.ax_residuals.set_xlabel(f"s ({self.series.length_unit})")
        self.ax_residuals.set_ylabel(self.get_time_label())
        self.mesh = self.colorbar = None

        self.show_estimation()
        ax.legend(loc='best')
        limits = ax.get_ylim()
        self.bounds = [ax.plot([t, t], limits, 'b', lw=2, picker=5)[0]
                       for t in (self.data["t1"], self.data["t2"])]
        self.draggable = DraggableLines(self.bounds, directions=["h", "h"])
        ax.set_ylim(limits)
        ax.set_xlim(self.series.times[0], self.series.times[-1])
        grid.tight_layout(self.figure, rect=[0, 0, 1, 0.98])

    def update(self):
        self.estimate(*[bound.get_xdata()[0] for bound in self.bounds])
        self.show_estimation()

    def show_estimation(self):
        data = self.data
        times = self.series.times[data["i1"]:data["i2"] + 1]
        for position, (points, line) in zip(self.positions, self.lines):
            i = int(position * (len(self.s) - 1))
            points.set_data(times, rad2deg(self.measured[:, i]))
            line.set_data(times, rad2deg(self.fitted[:, i]))
        if self.mesh is None:
            self.ax_fit.relim()
            self.ax_fit.autoscale_view()
        else:
            self.mesh.remove()
        self.mesh = self.ax_residuals.pcolormesh(
            self.s, times, rad2deg(self.measured - self.fitted),
            cmap="RdBu_r", norm=CenteredNorm(), rasterized=True)
        if self.colorbar is None:
            self.colorbar = self.figure.colorbar(self.mesh, ax=self.ax_residuals, pad=0.01)
            self.colorbar.set_label(_("measured − fitted angle (deg)"))
        else:
            self.colorbar.update_normal(self.mesh)

        length_unit = data["length_unit"]
        lines = [r"$\beta = %0.5f \pm %0.5f$ %s" % (
                     data["beta"], data["beta_error"], TeX(data["beta_unit"])),
                 r"$\gamma = %0.4f \pm %0.4f$ %s" % (
                     data["gamma"], data["gamma_error"], TeX(data["gamma_unit"])),
                 r"$L_{gz} = %0.2f \pm %0.2f$ %s" % (
                     data["Lgz"], data["Lgz_error"], length_unit),
                 r"$B = %0.2f$" % data["B"],
                 _("delay at the base") + " = %0.2f %s" % (
                     data["delay"], data["delay_unit"]),
                 "RMS = %0.2f°" % data["rms"] + _(" (± are minimum errors)")]
        if data["warning"] == "misfit":
            lines.append(_("Warning: the model does not describe\nthis movement well."))
        elif data["warning"] == "undetermined":
            lines.append(_("Warning: this movement is not enough\nto determine β and γ."))
        self.show_results("\n".join(lines))

    def show_error(self, error):
        super().show_error(error)
        for points, line in self.lines:
            points.set_data([], [])
            line.set_data([], [])
        self.mesh.set_visible(False)


class BalanceNumberWindow(AnalysisWindow):
    """
    Estimation of the balance number B, as defined by the AC model of
    Bastien et al. 2013, from the shape of the organ at steady state.
    """

    def get_title(self):
        return "B"

    def load(self):
        self.data, self.s, self.angles = \
            self.controller.estimate_balance_number(self.organ_index)
        self.growth_data = self.controller.get_growth_data(self.organ_index)

    def draw(self):
        grid = plt.GridSpec(2, 2)
        unit, image = self.data["unit"], self.data["steady_state_image"]

        # Growth zone of the skeleton on the steady-state image
        ax_image = self.figure.add_subplot(grid[0, 1])
        photo = self.controller.get_image(image, 0)
        ax_image.imshow(photo, 'gray')
        x, y = [values[image] for values in
                self.controller.get_skeletons(self.organ_index)]
        i_gz = int(self.growth_data["i_gz0"])
        ax_image.plot(x[i_gz:], y[i_gz:], 'r-', lw=2)
        x_margin, y_margin = [0.1 * (v.max() - v.min()) + 10 for v in (x, y)]
        ax_image.set_xlim(max(x.min() - x_margin, 0),
                          min(x.max() + x_margin, photo.shape[1]))
        ax_image.set_ylim(min(y.max() + y_margin, photo.shape[0]),
                          max(y.min() - y_margin, 0))
        ax_image.axis('off')

        ax_angle = self.figure.add_subplot(grid[0, 0])
        ax_angle.set_xlabel(f"s ({unit})")
        ax_angle.set_ylabel(f"{self.strings['angle']} {self.strings['degree']}")
        ax_angle.grid(True)
        ax_angle.plot(self.s, rad2deg(self.angles), 'g')

        # Exponential fit
        ax_fit = self.figure.add_subplot(grid[1, :])
        ax_fit.plot(self.s, self.angles / self.angles[0], 'o')
        s = linspace(0, nanmax(self.s))
        ax_fit.plot(s, exp(-s / self.data["Lc"]), 'r--', lw=2,
                    label=f"$R^2 = {self.data['R2']:.3f}$")
        ax_fit.set_ylabel('A/A₀')
        ax_fit.set_xlabel(f"s ({unit})")
        ax_fit.grid(True)
        ax_fit.legend()

        self.figure.text(
            .5, 0.01, f"{self.strings['image']} {image + 1}, "
            f"Lgz = {self.growth_data['Lgz']:.2f}{unit}, "
            f"Lc = {self.data['Lc']:.2f}{unit}, B = {self.data['B']:.2f}",
            fontsize=11, ha='center', color='red')
        grid.tight_layout(self.figure, rect=[0, 0.03, 1, 1])
