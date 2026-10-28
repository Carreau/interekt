#!/usr/bin/python
# -*- coding: utf-8 -*-

"""
"""

import os, ast

import tkinter as Tk
from tkinter import filedialog, messagebox
from tkinter.ttk import (Style, Button, Frame, Progressbar, Label, LabelFrame, Entry,
                         Checkbutton, Radiobutton, Combobox)

import matplotlib
matplotlib.use('TkAgg')

#Remove zoom key shorcuts
matplotlib.rcParams['keymap.back'] = 'c'
matplotlib.rcParams['keymap.forward'] = 'v'

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import SymLogNorm
from matplotlib.widgets import RectangleSelector
from matplotlib.backend_bases import key_press_handler
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from numpy import (array, arange, ones, linspace, newaxis, nan, isnan,
                   ma, exp, log, arctan2, sqrt, sin, cos, pi, mean,
                   timedelta64, argmin, argsort, nonzero, flatnonzero, gradient,
                   rad2deg, deg2rad, quantile, nanquantile, sign,
                   )
from numpy.linalg import norm

from scipy.optimize import fmin
from scipy import interpolate
import pandas as pd

import re
finddigits = re.compile(r'\d+?')
from collections import OrderedDict

from new_libgravimacro import (traite_tige2,
                               moving_average, compute_moving_window_size,
                               integrate_diff_arc_length,
                               get_tige_curvatures_for_one_image,
                               plot_sequence, do_intersect)

from Extrawidgets import DraggableLines, DraggablePoints

import interekt_hdf5_store as h5store

########################## GLOBAL DATA ########################################
cur_tige = None
toptige = None  # top level window for the settings of an organ
add_tige = False
dtphoto = []
interekt = None # contains the main window
# contains the number of points which have to be removed from the end of organ skeleton
tk_nb_points_to_remove_from_end = None
PERCENT_DIAM_DEFAULT = 1.4    # default value chosen by Hugo
CURVATURE_AVERAGING_LENGTH = 2  # Length (in cm) of the zone over which the curvature is averaged

def reset_graph_data():
    """
    Reset all data related to the main Matplotlib plotting axis.

    Usually called before replotting.
    """
    #TODO
    pass

def reset_globals_data():
    """
    Reset all global variables, ala Fortran.

    Useful when loading a new file.
    """
    global cur_tige, toptige, add_tige
    global dtphoto

    # Reset all global variables
    cur_tige = None
    toptige = None
    add_tige = False
    dtphoto = []
    tiges_data = None
    tiges_names = []

###############################################################################

########################## Pour le Traitement #################################

def _export_time_series_and_skeletons_to_csv():
    """
    Export time series and organ skeletons for all images and all
    organs into a CSV file.
    """

    if len(base_tiges) > 0:
        proposed_filename = "time_series_and_skeletons.csv"
        outfileName = filedialog.asksaveasfilename(
                parent=root,
                filetypes=[("Comma Separated Value, csv","*.csv")],
                title=_("Export time series and skeletons"),
                initialfile=proposed_filename,
                initialdir=base_dir_path)

    if len(outfileName) > 0:
        # Creating a Pandas DataFrame for storing data
        data_out = pd.DataFrame(columns=[
            'organ', 'image name', 'time', 'tip angle', 'length', 'mean radius',
            'mean curvature', 'x', 'y'])

        # Retrieving organ ids from the h5 file
        hdf_organ_ids = h5store.get_tiges_indices(hdf5_file)
        organ_names = h5store.get_tiges_names(hdf5_file)
        image_names = h5store.get_images_names(hdf5_file)

        # Retrieving times
        if interekt.use_photo_times.get() and dtphoto:
            times = dtphoto
        else:
            times = arange(len(image_names))

        # Loop on organs
        for i in range(len(base_tiges)):

            hdfid = hdf_organ_ids[i]
            x, y, s, lengths, angles, tip_angles, curvatures, lines \
                    = get_postprocessed_data(hdf5_file, hdfid)
            R = tiges_data.diam[i] / 2
            organ_name = organ_names[i]

            data_tmp = pd.DataFrame(
                    {'organ': organ_name,  'image name': image_names,'time': times,
                     'tip angle': tip_angles, 'length': lengths,
                     'mean radius': R.mean(1), 'mean curvature': curvatures.mean(1),
                     'x': x.tolist(), 'y': y.tolist()})

            data_out = data_out.append(data_tmp, ignore_index=True)

        print(data_out.head())
        print("Saved in %s" % outfileName)
        data_out.to_csv(outfileName, index=False)

###############################################################################

###############################################################################
#                                                                             #
#       Windows for displaying the time series of variables of interest       #
#                                                                             #
###############################################################################

#TODO change the handling of tktigeid
tktigeid = None
def show_time_series(tige_id=None):
    global cur_tige
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    if tige_id is not None:
        cur_tige = int(tige_id)

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Retrieving useful data as time-indexed arrays
    x, y, s, lengths, angles, tip_angles, curvatures, lines = \
            get_postprocessed_data(hdf5_file, tige_hdf_id)

    # Scaling
    length_unit = "pix"
    scale_cmpix = h5store.get_pixelscale(hdf5_file)
    if scale_cmpix is not None:
        length_unit = "cm"
        x *= scale_cmpix
        y *= scale_cmpix
        s *= scale_cmpix
        lengths *= scale_cmpix
        lines *= scale_cmpix

    # if a steady-state image has been defined
    if interekt.steady_state_image is not None:
        steady_state_line = lines[interekt.steady_state_image]

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()
    cur_time = times[cur_image]

    if excluded_image is not None:  # steady-state image excluded from time series
        times = times[mask]
        lengths = lengths[mask]
        s = s[mask]
        tip_angles = tip_angles[mask]
        lines = lines[mask]

    # Create the figure with the tige name
    tige_name = h5store.get_tiges_names(hdf5_file, tige_hdf_id)
    fig_time = plt.figure(' %s — '%(tige_name) + _("Tip angle and length"), figsize=(14, 7))

    grid = plt.GridSpec(4, 3)

    # Subplot with tige profiles
    axProfiles = fig_time.add_subplot(grid[:,0])
    lcollec = LineCollection(lines, linewidth=(2,), cmap='viridis')
    lcollec.set_array(times)
    axProfiles.add_collection(lcollec)
    axProfiles.set_xlim((x.min(), x.max()))
    axProfiles.set_ylim((y.min(), y.max()))
    axProfiles.set_xlabel("x - x0 (%s)"%length_unit)
    axProfiles.set_ylabel("y - y0 (%s)"%length_unit)
    axProfiles.axis('equal')
    if interekt.steady_state_image is not None:
        # The steady-state profile is colored in red
        lcollec_ss = LineCollection([steady_state_line], linewidth=(2,), color='red')
        axProfiles.add_collection(lcollec_ss)

    axAngle = fig_time.add_subplot(grid[:2, 1:])
    axAngle.plot(times, tip_angles, '+-', color=tiges_colors[cur_tige], lw=2)
    axAngle.grid(True)
    axAngle.xaxis.set_major_locator(MultipleLocator(graduation))
    axAngle.set_ylabel(strings["tip angle"] + " " + strings["degree"], fontsize='large')

    axLength = fig_time.add_subplot(grid[2:4, 1:], sharex=axAngle)
    axLength.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
    axLength.grid(True)
    axLength.xaxis.set_major_locator(MultipleLocator(graduation))
    axLength.set_xlabel(time_label)
    axLength.set_ylabel(strings["length"] + " (%s)"%length_unit)

    if excluded_image == cur_image:
        # If the steady-state image has to be excluded from time series and is the current
        # image, just create empty Line2D.
        colortige, = axProfiles.plot([], [], 'k', lw=2.5)
        time_select_angle, = axAngle.plot([None, None], axAngle.get_ylim(), 'k--', lw=1.5)
        time_select_length, = axLength.plot([None, None], axLength.get_ylim(),
                                            'k--', lw=1.5)
    else:
        # Otherwise, make the current tige profile black and thicker...
        xt = x[cur_image, ~x[cur_image].mask]
        yt = y[cur_image, ~y[cur_image].mask]
        colortige, = axProfiles.plot(xt, yt, 'k', lw=2.5)
        # ...and mark the current time as a vertical dotted line in time series.
        time_select_angle, = axAngle.plot([cur_time, cur_time], axAngle.get_ylim(),
                                          'k--', lw=1.5)
        time_select_length, = axLength.plot([cur_time, cur_time], axLength.get_ylim(),
                                            'k--', lw=1.5)

    def on_press(event):

        if event.xdata is not None and (axAngle.contains(event)[0]
                                        or axLength.contains(event)[0]):

            # image closest to clicked point
            image = ((times - event.xdata)**2).argmin()
            xt = x[image, ~x[image].mask]
            yt = y[image, ~y[image].mask]
            try:
                colortige.set_data(xt, yt)
            except Exception as e:
                print(e)

            time_select_angle.set_xdata([times[image], times[image]])
            time_select_length.set_xdata([times[image], times[image]])

            # redraw figure
            fig_time.canvas.draw()

            # Change figure on main frame
            interekt.plot_image(image, keep_zoom=True)

    def on_close(event):
        plt.close(fig_time)

    # Add events for the figure
    fig_time.canvas.mpl_connect('button_press_event', on_press)
    fig_time.canvas.mpl_connect('close_event', on_close)

    grid.tight_layout(fig_time)

    # Show the figure
    fig_time.show()


def show_mean_radius_and_curvature():
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Retrieving useful data as time-indexed arrays
    x, y, s, lengths, angles, tip_angles, curvatures, lines = \
            get_postprocessed_data(hdf5_file, tige_hdf_id)

    # Space-average radii along the organ to have mean radii over time
    R_mean = tiges_data.diam[cur_tige].mean(axis=1) / 2

    # The same for curvatures
    C_mean = curvatures.mean(axis=1)

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    scale_cmpix = h5store.get_pixelscale(hdf5_file)
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        x *= scale_cmpix
        y *= scale_cmpix
        s *= scale_cmpix
        lengths *= scale_cmpix
        R_mean *= scale_cmpix
        C_mean /= scale_cmpix
        lines *= scale_cmpix

    # if a steady-state image has been defined
    if interekt.steady_state_image is not None:
        steady_state_line = lines[interekt.steady_state_image]

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()
    cur_time = times[cur_image]

    if excluded_image is not None:  # steady-state image excluded from time series
        times = times[mask]
        s = s[mask]
        angles = angles[mask]
        R_mean = R_mean[mask]
        C_mean = C_mean[mask]
        lines = lines[mask]

    # Create the figure with the tige name
    tige_name = h5store.get_tiges_names(hdf5_file, tige_hdf_id)
    fig_radius_curvature = plt.figure(
            ' %s — '%(tige_name) + _("Mean radius and curvature"), figsize=(14, 7))

    grid = plt.GridSpec(4, 3)

    # Subplot with tige profiles
    axProfiles = fig_radius_curvature.add_subplot(grid[:,0])
    lcollec = LineCollection(lines, linewidth=(2,), cmap='viridis')
    lcollec.set_array(times)
    axProfiles.add_collection(lcollec)
    axProfiles.set_xlim((x.min(), x.max()))
    axProfiles.set_ylim((y.min(), y.max()))
    axProfiles.set_xlabel("x - x0 (%s)"%length_unit)
    axProfiles.set_ylabel("y - y0 (%s)"%length_unit)
    axProfiles.axis('equal')
    if interekt.steady_state_image is not None:
        # The steady-state profile is colored in red
        lcollec_ss = LineCollection([steady_state_line], linewidth=(2,), color='red')
        axProfiles.add_collection(lcollec_ss)

    axRadius = fig_radius_curvature.add_subplot(grid[0:2, 1:])
    axRadius.plot(times, R_mean, '+-', color=tiges_colors[cur_tige])
    axRadius.grid(True)
    axRadius.xaxis.set_major_locator(MultipleLocator(graduation))
    axRadius.set_ylabel(_("mean radius") + " (%s)"%length_unit)

    axCurvature = fig_radius_curvature.add_subplot(grid[2:4, 1:], sharex=axRadius)
    axCurvature.plot(times, C_mean, '+-', color=tiges_colors[cur_tige])
    axCurvature.grid(True)
    axCurvature.xaxis.set_major_locator(MultipleLocator(graduation))
    axCurvature.set_xlabel(time_label)
    axCurvature.set_ylabel(_("mean curvature") + " (%s)"%inv_length_unit)

    if excluded_image == cur_image:
        # If the steady-state image has to be excluded from time series and is the current
        # image, just create empty Line2D.
        colortige, = axProfiles.plot([], [], 'k', lw=2.5)
        time_select_radius, = axRadius.plot([None, None], axRadius.get_ylim(),
                                            'k--', lw=1.5)
        time_select_curvature, = axCurvature.plot([None, None], axCurvature.get_ylim(),
                                                  'k--', lw=1.5)
    else:
        # Otherwise, make the current tige profile black and thicker...
        xt = x[cur_image, ~x[cur_image].mask]
        yt = y[cur_image, ~y[cur_image].mask]
        colortige, = axProfiles.plot(xt, yt, 'k', lw=2.5)
        # ...and mark the current time as a vertical dotted line in time series.
        time_select_radius, = axRadius.plot([cur_time, cur_time], axRadius.get_ylim(),
                                            'k--', lw=1.5)
        time_select_curvature, = axCurvature.plot(
                [cur_time, cur_time], axCurvature.get_ylim(), 'k--', lw=1.5)

    def on_press(event):

        if event.xdata is not None and (axRadius.contains(event)[0]
                                        or axCurvature.contains(event)[0]):

            # image closest to clicked point
            image = ((times - event.xdata)**2).argmin()
            xt = x[image, ~x[image].mask]
            yt = y[image, ~y[image].mask]
            try:
                colortige.set_data(xt, yt)
            except Exception as e:
                print(e)

            time_select_radius.set_xdata([times[image], times[image]])
            time_select_curvature.set_xdata([times[image], times[image]])

            # redraw figure
            fig_radius_curvature.canvas.draw()

            # Change figure on main frame
            interekt.plot_image(image, keep_zoom=True)

    def on_close(event):
        plt.close(fig_radius_curvature)

    # Add events for the figure
    fig_radius_curvature.canvas.mpl_connect('button_press_event', on_press)
    fig_radius_curvature.canvas.mpl_connect('close_event', on_close)

    grid.tight_layout(fig_radius_curvature)

    # Show the figure
    fig_radius_curvature.show()


def show_heatmaps():
    """
    Displays the spatiotemporal variations of geometric variables as heatmaps.

    These variables are:
      - the curvature C
      - the radius R
      - the product CR
    """
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Retrieving useful data as spacetime 2D-arrays
    R = tiges_data.diam[cur_tige] / 2
    s, C = get_postprocessed_data(hdf5_file, tige_hdf_id)[2::4]

    if len(s) <= 1:  # if the time series is too short, no heatmap
        msg = _("Spatiotemporal heatmaps cannot be created from a series of less then two images.")
        messagebox.showerror(_("Not enough images"), msg)
        return

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    scale_cmpix = h5store.get_pixelscale(hdf5_file)
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        s *= scale_cmpix
        R *= scale_cmpix
        C /= scale_cmpix

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()
    cur_time = times[cur_image]

    # If the steady-state image has to be excluded from time series
    # (for instance because it has been taken a very long time after other images)
    if excluded_image is not None:
        times = times[mask]
        s = s[mask]
        R = R[mask]
        C = C[mask]

    imax = flatnonzero(s[-1].mask == False).max() + 1
    s = s[:,:imax]
    C = C[:,:imax]
    R = R[:,:imax]
    CR = C * R

    # Create the figure with the tige name
    tige_name = h5store.get_tiges_names(hdf5_file, tige_hdf_id)
    start_title = strings["Spatiotemporal heatmaps"] + " " + strings["for organ"]
    fig_heatmaps = plt.figure(start_title + " %s"%(tige_name), figsize=(12, 10))

    grid = plt.GridSpec(3, 1)

    cmap = plt.get_cmap('jet')

    # Curvature heatmap
    axC = fig_heatmaps.add_subplot(grid[0,:])

    t_max, s_max = times.max(), s.max()
    axC.set_xlim([-s_max/100, s_max + s_max/100])
    axC.set_ylim([-t_max/50, t_max + t_max/50])
    axC.set_ylabel(time_label)

    if not interekt.spline_smoothing.get():
        # The scale of the curvature heatmap is linear around 0, and logarithmic above a
        # threshold value, 'linear_max'. This way, rare extreme values fall in the
        # logarithmic part of the scale, and have therefore little influence.
        # 'linear_max' is defined such that only the top percentile of curvatures fall in
        # the logarithmic part of the scale.
        linear_max = nanquantile(abs(C.filled(nan)), 0.99)
        cmeshC = axC.pcolormesh(s[-1], times, C,
                                norm=SymLogNorm(linthresh=linear_max, linscale=4),
                                cmap=cmap, rasterized=True)
    else:
        cmeshC = axC.pcolormesh(s[-1], times, C, cmap=cmap, rasterized=True)

    cbarC = plt.colorbar(cmeshC, use_gridspec=True, pad=0.01, extend='both')
    cbarC.ax.tick_params(labelsize=8)
    cbarC.ax.get_yaxis().labelpad = 15
    cbarC.ax.set_ylabel(strings["curvature"] + " (%s)"%inv_length_unit, rotation=270)

    if excluded_image == cur_image:
        # If the steady-state image has to be excluded from time series and is the current
        # image, just create empty Line2D.
        time_select, = axC.plot(axC.get_xlim(), [None, None], 'k--', lw=2)
    else:
        # Otherwise mark the current time as a horizontal dotted line.
        time_select, = axC.plot(axC.get_xlim(), [cur_time]*2, 'k--', lw=2)

    def on_press(event):
        if event.ydata is not None and axC.contains(event)[0]:
            # image closest to clicked point
            image = ((times - event.ydata)**2).argmin()
            time_select.set_ydata([times[image], times[image]])
            # redraw figure
            fig_heatmaps.canvas.draw()
            # Change figure on main frame
            interekt.plot_image(image, keep_zoom=True)

    # Radius heatmap
    axR = fig_heatmaps.add_subplot(grid[1,:])

    axR.set_xlim([-s_max/100, s_max + s_max/100])
    axR.set_ylim([-t_max/50, t_max + t_max/50])
    axR.set_ylabel(time_label)

    cmeshR = axR.pcolormesh(s[-1], times, R, cmap=cmap, rasterized=True)

    cbarR = plt.colorbar(cmeshR, use_gridspec=True, pad=0.01, extend='both')
    cbarR.ax.tick_params(labelsize=8)
    cbarR.ax.get_yaxis().labelpad = 15
    cbarR.ax.set_ylabel(strings["radius"] + " (%s)"%length_unit, rotation=270)

    # Curvature × Radius heatmap
    axCR = fig_heatmaps.add_subplot(grid[2,:])

    axCR.set_xlim([-s_max/100, s_max + s_max/100])
    axCR.set_ylim([-t_max/50, t_max + t_max/50])
    axCR.set_xlabel(strings["s"] + ' (%s)'%length_unit)
    axCR.set_ylabel(time_label)

    if not interekt.spline_smoothing.get():
        linear_max = nanquantile(abs(CR.filled(nan)), 0.99)
        cmeshCR = axCR.pcolormesh(s[-1], times, CR,
                                  norm=SymLogNorm(linthresh=linear_max, linscale=4),
                                  cmap=cmap, rasterized=True)
    else:
        cmeshCR = axCR.pcolormesh(s[-1], times, CR, cmap=cmap, rasterized=True)

    cbarCR = plt.colorbar(cmeshCR, use_gridspec=True, pad=0.01, extend='both')
    cbarCR.ax.tick_params(labelsize=8)
    cbarCR.ax.get_yaxis().labelpad = 15
    cbarCR.ax.set_ylabel(strings["curvature"] + " × " + strings["radius"], rotation=270)

    fig_heatmaps.canvas.mpl_connect('button_press_event', on_press)
    grid.tight_layout(fig_heatmaps)
    fig_heatmaps.show()


def show_angle_and_curvature():
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Retrieving useful data ('d' is for 'dummy')
    d, d, s, d, angles, d, curvatures, lines = \
            get_postprocessed_data(hdf5_file, tige_hdf_id)

    # Number of points past a mark over which the curvature is average
    nb_averaging_points = 80  # default to 80 points

    # Scaling
    scale_cmpix = h5store.get_pixelscale(hdf5_file)
    unit, inv_unit = "(pix)", r"(pix$^{-1}$)"
    if scale_cmpix is not None:
        unit, inv_unit = "(cm)", r"(cm$^{-1}$)"
        s *= scale_cmpix
        curvatures /= scale_cmpix
        lines *= scale_cmpix
        # Retrieve the detection step from the h5 file
        detection_step = h5store.get_detection_step(hdf5_file)
        # Compute the number of points along the averaging length
        nb_averaging_points = int(round(CURVATURE_AVERAGING_LENGTH
                                        / (scale_cmpix * detection_step)))

    # Time array and unit
    times, time_units = get_time_data()[:2]
    time_unit = time_units["time unit"]

    # Create the figure with the tige name
    tige_name = h5store.get_tiges_names(hdf5_file, tige_hdf_id)
    start_title = _("Angles and curvatures") + " " + strings["for organ"]
    fig_curvature = plt.figure(start_title + " %s"%(tige_name), figsize=(12, 10))

    grid = plt.GridSpec(3, 2)

    axProfiles = fig_curvature.add_subplot(grid[0,:])
    axAngle = fig_curvature.add_subplot(grid[1,:])
    axCurvature = fig_curvature.add_subplot(grid[2,:], sharex=axAngle)

    axProfiles.set_xlabel(r"$x - x_0$ %s"%unit)
    axProfiles.set_ylabel(r"$y - y_0$ %s"%unit)

    axAngle.set_xlabel(strings["s"] + " %s"%unit)
    axAngle.set_ylabel(strings["angle"] + " " + strings["degree"])
    axAngle.grid(True)

    axCurvature.set_xlabel(strings["s"] + " %s"%unit)
    axCurvature.set_ylabel(strings["curvature"] + " %s"%inv_unit)
    axCurvature.grid(True)

    for mark in self.marks:
        image, name = mark["image"], mark["name"]
        mark_index = mark["intersection_index"]
        time = times[image]
        if time_unit == strings["image"]:
            mark_label = "mark " + str(name) + " (" + strings["image"] + " %i)"%image
        else:  # if there is a proper time unit
            mark_label = "mark " + str(name) + " (t = %.1f "%time + time_unit + ")"

        s_i, angles_i, curvatures_i, lines_i = \
                s[image], angles[image], curvatures[image], lines[image]
        x, y = lines_i[:, 0], lines_i[:, 1]

        # Remove non-valid values
        imax = flatnonzero(angles_i.mask == False).max() + 1
        angles_i = angles_i[:imax]
        curvatures_i = curvatures_i[:imax]
        s_i = s_i[:imax]
        x = x[:imax]
        y = y[:imax]

        angles_i = rad2deg(angles_i)
        l, = axAngle.plot(s_i, angles_i, '-', label=mark_label)
        color = l.get_color()
        # Big point where the mark is placed
        axAngle.plot(s_i[mark_index], angles_i[mark_index], 'o', color=color, ms=4)

        axCurvature.plot(s_i, curvatures_i, '--', color=color, label=mark_label)
        # Big point where the mark is placed
        axCurvature.plot(s_i[mark_index], curvatures_i[mark_index],
                         'o', color=color, ms=4)
        # The averaging zone (used for computing mean curvature) as a continuous line
        averaging_zone = slice(mark_index, mark_index+nb_averaging_points)
        axCurvature.plot(s_i[averaging_zone], curvatures_i[averaging_zone], '-',
                         color=color)

        profile = plt.Line2D(x, y)
        profile.set_linestyle("-")
        profile.set_linewidth(1)
        profile.set_color(color)
        axProfiles.add_line(profile)
        # Big point where the mark is placed
        xy_mark = mark["intersection_point_from_base"]
        axProfiles.plot(xy_mark[0], xy_mark[1], 'o', color=color, ms=4)

        # The averaging zone (used for computing mean curvature) as a thicker line
        averaging_line = plt.Line2D(x[averaging_zone], y[averaging_zone])
        averaging_line.set_linestyle("-")
        averaging_line.set_linewidth(2)
        averaging_line.set_color(color)
        axProfiles.add_line(averaging_line)

    if cur_image not in [mark["image"] for mark in self.marks]:
        if time_unit == strings["image"]:
            name = strings["image"] + " %i"%cur_image  # image number
        else:  # if there is a proper time unit
            time = times[cur_image]
            name = "t = %.1f "%time + time_unit
        s_i, angles_i, curvatures_i, lines_i = \
                s[cur_image], angles[cur_image], curvatures[cur_image], lines[cur_image]
        x, y = lines_i[:, 0], lines_i[:, 1]
        # Remove non-valid values
        imax = flatnonzero(angles_i.mask == False).max() + 1
        angles_i = angles_i[:imax]
        curvatures_i = curvatures_i[:imax]
        s_i = s_i[:imax]
        x = x[:imax]
        y = y[:imax]
        angles_i = rad2deg(angles_i)
        l, = axAngle.plot(s_i, angles_i, '-', lw=1, label=name)
        color = l.get_color()
        axCurvature.plot(s_i, curvatures_i, '-', color=color, lw=1, label=name)
        profile = plt.Line2D(x, y)
        profile.set_linestyle("-")
        profile.set_linewidth(1)
        profile.set_color(color)
        axProfiles.add_line(profile)

    axProfiles.axis('equal')
    axAngle.legend()
    axCurvature.legend()

    def on_close(event):
        plt.close(fig_curvature)

    # Add events for the figure
    fig_curvature.canvas.mpl_connect('close_event', on_close)

    grid.tight_layout(fig_curvature)
    fig_curvature.show()


def show_growth_rate():
    """Interactive estimation of the growth rate."""
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Recup l'id de la tige dans le fichier h5
    hdf_tige_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Récuperation des données dont on a besoin
    x, y, d, lengths, d, d, d, lines = get_postprocessed_data(hdf5_file, hdf_tige_id)
    # 'd' stands for 'dummy'

    # Scaling factor (conversion from pixels to cm)
    scale_cmpix = h5store.get_pixelscale(hdf5_file)

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        x *= scale_cmpix
        y *= scale_cmpix
        lengths *= scale_cmpix
        lines *= scale_cmpix

    # if a steady-state image has been defined
    if interekt.steady_state_image is not None:
        steady_state_line = lines[interekt.steady_state_image]

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()
    cur_time = times[cur_image]

    if excluded_image is not None:  # steady-state image excluded from time series
        times = times[mask]
        lengths = lengths[mask]
        lines = lines[mask]

    t_min, t_max = times.min(), times.max()

    # Creating the figure
    start_title = _("Estimation of the growth rate for organ")
    fig_growth_rate = plt.figure(start_title + " %i"%(cur_tige+1), figsize=(12, 10))

    grid = plt.GridSpec(3, 3)

    # Subplot with tige profiles
    axProfiles = fig_growth_rate.add_subplot(grid[:, 0])
    lcollec = LineCollection(lines, linewidth=(2,), cmap='viridis')
    lcollec.set_array(times)
    axProfiles.add_collection(lcollec)
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    axProfiles.set_xlim((xmin, xmax))
    axProfiles.set_ylim((ymin, ymax))
    axProfiles.set_xlabel("x - x0 (%s)"%length_unit)
    axProfiles.set_ylabel("y - y0 (%s)"%length_unit)
    axProfiles.axis('equal')
    if interekt.steady_state_image is not None:
        # The steady-state profile is colored in red
        lcollec_ss = LineCollection([steady_state_line], linewidth=(2,), color='red')
        axProfiles.add_collection(lcollec_ss)

    text_growth = axProfiles.text(xmin + (xmax - xmin) / 20, ymax, '')

    axSelect = fig_growth_rate.add_subplot(grid[0, 1:])
    axSelect.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
    axSelect.set_xlabel(time_label)
    axSelect.set_ylabel(strings["length"] + " (%s)"%length_unit)
    axSelect.grid(True)
    axSelect.xaxis.set_major_locator(MultipleLocator(graduation))

    axFit = fig_growth_rate.add_subplot(grid[1, 1:])
    axFit.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
    axFit.set_xlabel(time_label)
    axFit.set_ylabel(strings["length"] + " (%s)"%length_unit)
    axFit.grid(True)
    axFit.xaxis.set_major_locator(MultipleLocator(graduation))

    axResiduals = fig_growth_rate.add_subplot(grid[2, 1:])
    axResiduals.set_xlim((t_min, t_max))
    axResiduals.set_xlabel(time_label)
    axResiduals.set_ylabel(strings["residuals"])
    axResiduals.grid(True)
    axResiduals.xaxis.set_major_locator(MultipleLocator(graduation))
    axResiduals.plot([times[0], times[-1]], [0, 0], 'k-', lw=2)
    residuals_plot, = axResiduals.plot([], [], 'k+')

    def compute_growth(P1, P2, plot_residuals=False):
        """Compute growth and RER from two points on the growth curve."""
        t1, L1 = P1.get_data()
        t2, L2 = P2.get_data()
        try:
            t1, t2, L1, L2 = float(t1), float(t2), float(L1), float(L2)
        except TypeError:  # if 't1, t2, L1, L2' are lists instead of numbers
            t1, t2, L1, L2 = float(*t1), float(*t2), float(*L1), float(*L2)
        if t1 > t2:  # wrong order
            t1, t2 = t2, t1
            L1, L2 = L2, L1
        if t1 == t2:
            # add a tiny difference to avoid division by zero
            t2 = t1 + (t_max - t_min) / 1000
        dLdt = (L2 - L1) / (t2 - t1)
        lengths_fitted = dLdt * (times - t1) + L1

        # create unit strings
        time_unit = time_units["time unit"]
        RER_unit, RER_unit_TeX = time_units["RER unit"], time_units["RER unit TeX"]
        dLdt_unit = "%s.%s"%(length_unit, RER_unit)
        dLdt_unit_TeX = "%s.%s"%(length_unit, RER_unit_TeX)

        if time_unit == strings["min"]:
            # The Relative Elongation Rate (RER) should be in h¯¹.
            # Hence the multiplication by 60.
            dLdt *= 60
        elif time_unit == strings["days"]:
            dLdt /= 24

        text = (r"""$\frac{dL}{dt} = %0.4f$ %s"""
                """\n"""%(dLdt, dLdt_unit_TeX))
        text_growth.set_text(text)

        # look for the indices i1 and i2 associated with time t1 and t2
        if t1 < t_min or t1 > t_max:  # out of bounds
            i1 = "out"
        else:
            i1 = flatnonzero(times >= t1)[0]
        if t2 < t_min or t2 > t_max:  # out of bounds
            i2 = "out"
        else:
            i2 = flatnonzero(times >= t2)[0]

        growth_data = {"L1": L1, "L2": L2, "t1": t1, "t2": t2, "i1": i1, "i2": i2,
                       "dLdt": dLdt, "length_unit": length_unit,
                       "dLdt_unit": dLdt_unit, "dLdt_unit_TeX": dLdt_unit_TeX,
                       "RER_unit": RER_unit, "RER_unit_TeX": RER_unit_TeX}

        # Saving growth_data in the hdf5 file
        h5store.save_tige_dict_to_hdf(hdf5_file, hdf_tige_id, {'growth_data': growth_data})

        if plot_residuals:
            if i1 == "out":
                i1 = 0
            if i2 == "out":
                i2 = -1
            residuals = lengths[i1:i2] - lengths_fitted[i1:i2]
            if len(residuals) > 0:
                y_half_span = max(abs(residuals.min()), abs(residuals.max()))
                axResiduals.set_ylim((-y_half_span, y_half_span))
                residuals_plot.set_data(times[i1:i2], residuals)

        fig_growth_rate.canvas.draw()

        return dLdt

    growth_data = h5store.get_postprocessing(hdf5_file, 'growth_data', hdf_tige_id)
    if growth_data is not None:
        t1, t2 = growth_data['t1'], growth_data['t2']
        t1, t2 = max(t1, t_min), min(t2, t_max)
        L1, L2 = growth_data['L1'], growth_data['L2']
    else:
        t1, t2 = t_min, t_max
        L1, L2 = lengths[0], lengths[-1]

    # In case there are NotANumbers in lengths
    if isnan(L1):
        L1 = min(lengths)
    if isnan(L2):
        L2 = max(lengths)

    # The fitting is manual, using draggable points
    P1, = axFit.plot(t1, L1, 'ro', ms=12, picker=5)
    P2, = axFit.plot(t2, L2, 'ro', ms=12, picker=5)
    dpoints = DraggablePoints([P1, P2], linked=True)
    compute_growth(P1, P2, plot_residuals=True)

    def on_pick(evt):
        dpoints.on_press(evt)
        zone_selector.set_visible(True)
        zone_selector.update()

    def on_motion(evt):
        if evt.inaxes == axFit:
            dpoints.on_motion(evt)

    def on_release(evt):
        if evt.inaxes == axFit:
            dpoints.on_release(evt)
            P1, P2 = dpoints.points[:2]
            compute_growth(P1, P2, plot_residuals=True)
            zone_selector.set_visible(True)
            zone_selector.update()

    def on_close(evt):
        plt.close(fig_growth_rate)

    fig_growth_rate.canvas.mpl_connect('pick_event', on_pick)
    fig_growth_rate.canvas.mpl_connect('button_release_event', on_release)
    fig_growth_rate.canvas.mpl_connect('motion_notify_event', on_motion)
    fig_growth_rate.canvas.mpl_connect('close_event', on_close)

    # A zone for fitting is selected using a RectangleSelector widget

    def on_select(eclick, erelease):
        "eclick and erelease are matplotlib events at press and release."
        zone_selector.update()
        xmin, xmax, ymin, ymax = zone_selector.extents
        # Reset axes limits (i.e. zoom in)
        axFit.set_xlim((xmin, xmax))
        axFit.set_ylim((ymin, ymax))
        axResiduals.set_xlim((xmin, xmax))
        # If a draggable point is outside the rectangle selector,
        # the point has to be moved.
        reinit = False
        P1, P2 = dpoints.points
        x_P1, y_P1 = P1.get_data()
        x_P2, y_P2 = P2.get_data()
        x_shift, y_shift = (xmax - xmin) / 100, (ymax - ymin) / 100
        if x_P1 < xmin or x_P1 > xmax or y_P1 < ymin or y_P1 > ymax:
            # move P1
            P1.set_data(xmin + x_shift, ymin + y_shift)
            reinit = True
        if x_P2 < xmin or x_P2 > xmax or y_P2 < ymin or y_P2 > ymax:
            # move P2
            P2.set_data(xmax - x_shift, ymax - y_shift)
            reinit = True
        if reinit:
            # redraw the line between P1 and P2, and recompute the growth
            dpoints.draw_lines()
            compute_growth(P1, P2, plot_residuals=True)
        fig_growth_rate.canvas.draw()

    zone_selector = RectangleSelector(axSelect, on_select,
            useblit=True, button=[1, 3],  # don't use middle button
            minspanx=5, minspany=5, spancoords='pixels', interactive=True)

    def on_draw(evt):
        zone_selector.set_visible(True)

    fig_growth_rate.canvas.mpl_connect('draw_event', on_draw)

#     fig_growth_rate.tight_layout()
    grid.tight_layout(fig_growth_rate)
    fig_growth_rate.show()


def show_growth_length():
    """Interactive estimation of the growth length.

    The user can select the point on the organ from which the growth begins.
    """
    # Close the popup menu
    interekt.floatmenuisopen = False

    model = interekt.model.get()

    if model not in ["Linear growth", "AC", "ACE"]:
        messagebox.showerror(
                _("Not implemented"),
                _("""The estimation of the growth length has not beem implemented """
"""for this model."""))
        return

    # Get the organ id from the hdf5 file
    hdf_tige_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Retrieve useful data ('d' stands for 'dummy')
    d, d, s, d, angles, d, curvatures, d = get_postprocessed_data(hdf5_file, hdf_tige_id)

    # Scaling factor (conversion from pixels to cm)
    scale_cmpix = h5store.get_pixelscale(hdf5_file)

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        s *= scale_cmpix
        curvatures /= scale_cmpix

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()

    image = cur_image
    initial_image = 0

    xc, yc = tiges_data.xc[cur_tige].copy(), tiges_data.yc[cur_tige].copy()
    # Removing shifts along the y-axis due to incorrect camera angles
    yc0_ref = yc[initial_image, 0]
    yc -= yc[:, 0, newaxis] - yc0_ref

    # If the steady-state image has to be excluded from time series
    # (for instance because it has been taken a very long time after other images)
    if excluded_image is not None:
        times = times[mask]
        xc = xc[mask]
        yc = yc[mask]
        s = s[mask]
        angles = angles[mask]
        curvatures = curvatures[mask]
        if excluded_image == cur_image:
            # If the current image is the steady-state image to exclude,
            # just take the previous image as the current image.
            image = excluded_image - 1

    imax = flatnonzero(s[-1].mask == False).max() + 1
    s = s[:,:imax]
    angles = angles[:,:imax]
    curvatures = curvatures[:,:imax]

    time = times[image]
    time_unit = time_units["time unit"]
    if time_unit == strings["image"]:
        line_label = strings["image"] + " %i"%image  # image number
    else:  # if there is a proper time unit
        line_label = "t = %.1f "%time + time_unit

    # Creating the figure
    start_title = _("Estimation of the growth length for organ")
    fig_growth_length = plt.figure(start_title + " %i"%(cur_tige+1), figsize=(12, 10))

    grid = plt.GridSpec(2, 2)

    axProfiles = fig_growth_length.add_subplot(grid[0, 1])

    xmin, xmax = xc.min(), xc.max()
    ymin, ymax = yc.min(), yc.max()

    imgxmin = int(xmin - 0.02*xmin)
    imgxmax = int(xmax + 0.02*xmax)
    imgymin = int(ymin - 0.02*ymin)
    imgymax = int(ymax + 0.02*ymax)

    t0 = h5store.open_hdf5_image(hdf5_file, initial_image, 0)
    img0 = t0[imgymin:imgymax, imgxmin:imgxmax]
    axProfiles.imshow(img0, 'gray', alpha=0.7)

    axProfiles.plot(xc[0] - imgxmin, yc[0] - imgymin, 'g-', lw=2)
    pl_profile_cur, = axProfiles.plot(xc[image] - imgxmin,
                                      yc[image] - imgymin, 'm--', lw=2)
    axProfiles.axis('equal')
    axProfiles.axis('off')

    t_min, t_max = times.min(), times.max()
    s_max = s.max()
    angle_min, angle_max = angles.min(), angles.max()
    curvature_min, curvature_max = curvatures.min(), curvatures.max()

    axAngle = fig_growth_length.add_subplot(grid[0,0])

    pl_angles_cur, = axAngle.plot(s[image], angles[image], 'm', label=line_label)
    axAngle.plot(s[initial_image], angles[initial_image], 'g', label=strings["initial"])
    axAngle.set_xlim([-s_max/50, s_max + s_max/50])
    axAngle.set_ylim([angle_min, angle_max])
    axAngle.set_xlabel('s (%s)'%length_unit)
    axAngle.set_ylabel(strings["angle"] + r" $A - A(s=0)$ " + strings["degree"])
    axAngle.grid(True)
    axAngle.legend()

    axCurvatureMap = fig_growth_length.add_subplot(grid[1,:])

    axCurvatureMap.set_xlim([-s_max/100, s_max + s_max/100])
    axCurvatureMap.set_ylim([-t_max/50, t_max + t_max/50])
    axCurvatureMap.set_xlabel(strings["s"] + ' (%s)'%length_unit)
    axCurvatureMap.set_ylabel(time_label)

    cmap = plt.get_cmap('jet')
    if not interekt.spline_smoothing.get():
        # The scale of the curvature heatmap is linear around 0, and logarithmic above a
        # threshold value, 'linear_max'. This way, rare extreme values fall in the
        # logarithmic part of the scale, and have therefore little influence.
        # 'linear_max' is defined such that only the top percentile of curvatures fall in
        # the logarithmic part of the scale.
        linear_max = quantile(abs(curvatures), 0.99)
        cmesh = axCurvatureMap.pcolormesh(
                s[-1], times, curvatures,
                norm=SymLogNorm(linthresh=linear_max, linscale=4),
                cmap=cmap, rasterized=True)
    else:
        cmesh = axCurvatureMap.pcolormesh(
                s[-1], times, curvatures, cmap=cmap, rasterized=True)

    cbar = plt.colorbar(cmesh, use_gridspec=True, pad=0.01, extend='both')
    cbar.ax.tick_params(labelsize=8)

    # The growth length will be stored in growth_data.
    growth_data = h5store.get_postprocessing(hdf5_file, 'growth_data', hdf_tige_id)
    if growth_data is None:
        growth_data = {}

    # array index for the beginning of the growth zone at initial time
    # In case it has already been estimated.
    if 'i_gz0' in growth_data:
        i_gz0 = growth_data['i_gz0']
    else:
        i_gz0 = 0

    # Check if the value of i_gz0 is possible, otherwise set it at a bound
    if i_gz0 < 0:
        i_gz0 = 0
    elif i_gz0 >= len(s[initial_image]):
        i_gz0 = len(s[0]) - 1

    # arc-length at the beginning of the growth zone at initial time, s_gz0
    s_gz0 = s[initial_image, i_gz0]

    # arc-length at the beginning of the growth zone for all times (for the AC model)
    s_gz = s_gz0 * ones(len(times), dtype=float)

    if model == "AC":
        # For the AC model, compute the median length of the organ and plot it
        maxima = ma.array([max(s_t) for s_t in s])
        L_median = ma.median(maxima)
        axCurvatureMap.plot([L_median, L_median], [times[0], times[-1]], 'k--')
    elif model in ["Linear growth", "ACE"]:
        # For these models, the growth is fitted with a linear function, and this fit
        # is displayed on the heatmap.
        # The growth rate should have been already estimated and stored in growth_data.
        try:
            dLdt = growth_data["dLdt"]
        except:
            msg = _("The growth rate has to be estimated before the growth length.")
            messagebox.showerror(strings["Missing data"], msg)
            plt.close(fig_growth_length)
            return

        t1, t2, L1 = growth_data["t1"], growth_data["t2"], growth_data["L1"]
        if time_unit == strings["min"]:
            # The growth rate (dL/dt) is in [L]h¯¹.
            # Hence the division by 60 to come back to [L]min¯¹.
            lengths_fitted = dLdt/60 * (times - t1) + L1
        elif time_unit == strings["days"]:
            # The growth rate (dL/dt) is in [L]h¯¹.
            # Hence the division by 60 to come back to [L]day¯¹.
            lengths_fitted = dLdt * 24 * (times - t1) + L1
        else:
            lengths_fitted = dLdt * (times - t1) + L1
        try:
            i1 = flatnonzero(times >= t1)[0]
        except:
            i1 = 0
        try:
            i2 = flatnonzero(times >= t2)[0]
        except:
            i2 = -1
        # plot the fitted growth on the curvature map
        axCurvatureMap.plot(lengths_fitted[i1:i2], times[i1:i2], 'k-')
        # plot the extrapolated fitted growth as a dotted line
        axCurvatureMap.plot(lengths_fitted, times, 'k--')
        # growth increments from initial length
        growth_increments = lengths_fitted - lengths_fitted[0]
        # the arc-length at the beginning of the growth zone changes as the organ grows
        s_gz += growth_increments

    # draggable line for selecting the beginning of the growth zone
    pl_s_curvaturemap, = axCurvatureMap.plot([s_gz0, s_gz[-1]],
                                             axCurvatureMap.get_ylim(),
                                             'r--', lw=3, picker=10)

    # draggable line for selecting the current time
    pl_t_curvaturemap, = axCurvatureMap.plot(axCurvatureMap.get_xlim(), [time]*2,
                                             'm--', lw=3, picker=10)

    dlines = DraggableLines([pl_s_curvaturemap, pl_t_curvaturemap], directions=["h", "v"])

    # big red dot on the tige image at s_gz0
    pl_s_gz0, = axProfiles.plot(xc[initial_image, i_gz0] - imgxmin,
                                yc[initial_image, i_gz0] - imgymin, 'ro', ms=8)

    # big red dot on the on the angle plot at s_gz0
    pl_s_angle_gz0, = axAngle.plot(s_gz0, angles[initial_image, i_gz0], 'ro', ms=8)

    # big red dots at s_gz at current time
    s_gz_cur = s_gz[image]
    i_gz_cur = flatnonzero(s[image] >= s_gz_cur)[0]
    pl_s_gz_cur, = axProfiles.plot(xc[image, i_gz_cur] - imgxmin,
                                   yc[image, i_gz_cur] - imgymin, 'ro', ms=8)
    pl_s_angle_gz_cur, = axAngle.plot(s_gz_cur, angles[image, i_gz0], 'ro', ms=8)

    growth_data["i_gz0"] = i_gz0
    growth_data["s_gz0"] = s_gz0

    if model in ["Linear growth", "ACE"]:
        # growth length at initial time
        Lgz = lengths_fitted[0] - s_gz0
        # Relative Elongation Rate
        RER = dLdt / Lgz
        growth_data["RER"] = RER
    else:
        # For the AC model, take the difference between the median length
        # and the beginning of the growth zone.
        Lgz = L_median - s_gz0

    growth_data["Lgz"] = Lgz

    # Saving growth_data in the hdf5 file
    h5store.save_tige_dict_to_hdf(
            hdf5_file, hdf_tige_id, {'growth_data': growth_data})

    text_infos = plt.figtext(
            .5, 0.01,
            strings["growth length"] + " (Lgz): %0.2f%s"%(Lgz, length_unit),
            fontsize=11, ha='center', color='Red')

    def on_pick(evt):
        dlines.on_press(evt)

    def on_motion(evt):
        dlines.on_motion(evt)

    def on_release(evt):
        dlines.on_release(evt)

        if dlines.changed:
            dlines.changed = False

            time = pl_t_curvaturemap.get_data()[1][0]
            if time < t_min:
                time = t_min
            elif time > t_max:
                time = t_max
            image = flatnonzero(times >= time)[0]
            time = times[image]
            if time_unit == strings["image"]:
                line_label = strings["image"] + " %i"%image  # image number
            else:  # if there is a proper time unit
                line_label = "t = %.1f "%time + time_unit

            # arc-length at the beginning of the growth zone
            s_gz0 = pl_s_curvaturemap.get_data()[0][0]
            if s_gz0 < 0:
                s_gz0 = 0
            elif s_gz0 > s[initial_image].max():
                s_gz0 = s[initial_image].max()

            if model in ["Linear growth", "ACE"]:
                # arc-length at the beginning of the growth zone (for all times)
                s_gz = growth_increments + s_gz0
            elif model == "AC":
                s_gz = s_gz0 * ones(len(times), dtype=float)

            # array index at the beginning of the growth zone
            i_gz0 = flatnonzero(s[initial_image] >= s_gz0)[0]

            s_gz_cur = s_gz[image]
            i_gz_cur = flatnonzero(s[image] >= s_gz_cur)[0]

            pl_profile_cur.set_data(xc[image] - imgxmin, yc[image] - imgymin)

            pl_s_gz0.set_data(xc[0, i_gz0] - imgxmin,
                              yc[0, i_gz0] - imgymin)
            pl_s_gz_cur.set_data(xc[image, i_gz_cur] - imgxmin,
                                 yc[image, i_gz_cur] - imgymin)

            pl_angles_cur.set_data(s[image], angles[image])
            pl_angles_cur.set_label(line_label)
            axAngle.legend(loc=0, prop={'size':10})

            pl_s_angle_gz0.set_data(s_gz0, angles[initial_image, i_gz0])
            pl_s_angle_gz_cur.set_data(s_gz_cur, angles[image, i_gz0])

            growth_data["i_gz0"] = i_gz0
            growth_data["s_gz0"] = s_gz0

            if model in ["Linear growth", "ACE"]:
                # growth length
                Lgz = lengths_fitted[0] - s_gz0
                # Relative Elongation Rate
                RER = dLdt / Lgz
                growth_data["RER"] = RER
            else:
                # For the AC model, take the difference between the median length
                # and the beginning of the growth zone.
                Lgz = L_median - s_gz0

            growth_data["Lgz"] = Lgz

            # Saving growth_data in the hdf5 file
            h5store.save_tige_dict_to_hdf(
                    hdf5_file, hdf_tige_id, {'growth_data': growth_data})

            text_infos.set_text(
                    strings["growth length"] + " (Lgz): %0.2f%s"%(Lgz, length_unit))

            fig_growth_length.canvas.draw()

    def on_close(evt):
        plt.close(fig_growth_length)

    fig_growth_length.canvas.mpl_connect('pick_event', on_pick)
    fig_growth_length.canvas.mpl_connect('button_release_event', on_release)
    fig_growth_length.canvas.mpl_connect('motion_notify_event', on_motion)
    fig_growth_length.canvas.mpl_connect('close_event', on_close)

#     fig_growth_length.tight_layout()
    # The '0.05' in the 'rect' keyword argument ensures that 'text_infos' does not
    # overlap with an axis label at the bottom of the figure.
    grid.tight_layout(fig_growth_length, rect=[0, 0.05, 1, 1])
    fig_growth_length.show()


def show_beta():
    r"""Interactive estimation of the dimensionless graviceptive sensitivity β̃.

    The definition of β̃ ($\tilde{\beta}$) can be found in :
    Bastien, Douady and Moulia (2014), https://doi.org/10.3389/fpls.2014.00136.
    """
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    hdf_tige_id = get_hdf5_organ_id(hdf5_file, cur_tige)
    # Tige name
    tige_name = h5store.get_tiges_names(hdf5_file, hdf_tige_id)
    # Retrieving scaling data from the hdf5 file
    scale_cmpix = h5store.get_pixelscale(hdf5_file)

    # Retrieving useful data
    radius = tiges_data.diam[cur_tige].mean() / 2.   # tige radius
    x, y, s, lengths, angles, tip_angles, dummy, lines =\
            get_postprocessed_data(hdf5_file, hdf_tige_id)

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        radius *= scale_cmpix
        x *= scale_cmpix
        y *= scale_cmpix
        s *= scale_cmpix
        lengths *= scale_cmpix

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()

    if len(times) <= 1:
        return

    # If the steady-state image has to be excluded from time series
    # (for instance because it has been taken a very long time after other images)
    if excluded_image is not None:
        times = times[mask]
        s = s[mask]
        lines = lines[mask]
        lengths = lengths[mask]
        angles = angles[mask]
        tip_angles = tip_angles[mask]

    # The angles and tip angles depend on the global orientation of the plant.
    # Our reference orientation is a plant oriented toward the right: A(s = 0) = -90°.
    # If the plant is oriented toward the left, A(s = 0) = 90°, we inverse the sign
    # of the angles and tip angles to come back to the reference configuration:
    orientation = sign(angles[0].mean())
    angles *= -orientation
    tip_angles *= -orientation

    # create unit strings
    time_unit = time_units["time unit"]
    inv_time_unit_TeX = time_unit + r"$^{-1}$"
    beta_unit = length_unit + "-1" + "." + time_unit + "-1"
    beta_unit_TeX = inv_length_unit + "." + inv_time_unit_TeX
    dAdt_unit = time_units["dAdt unit"]
    dAdt_unit_TeX = time_units["dAdt unit TeX"]

    # If the selected model is ACĖ, beta tilde will be also estimated
    model = interekt.model.get()

    if model == "AC":
        start_title = _("Estimation of beta for organ")
        figsize = (10, 6)
        grid = plt.GridSpec(1, 3)
    elif model == "ACE":
        start_title = _("Estimation of beta tilde for organ")
        figsize = (10, 8)
        grid = plt.GridSpec(2, 3)

    fig_beta = plt.figure(start_title + ' %s'%str(tige_name), figsize=figsize)

    # Displaying tige profiles
    axProfiles = fig_beta.add_subplot(grid[:,0])
    lcollec = LineCollection(lines, linewidth=(2,), cmap='viridis')
    lcollec.set_array(times)
    axProfiles.add_collection(lcollec)
    axProfiles.set_xlim((x.min(), x.max()))
    axProfiles.set_ylim((y.min(), y.max()))
    axProfiles.set_xlabel("x - x0 (%s)"%length_unit)
    axProfiles.set_ylabel("y - y0 (%s)"%length_unit)
    axProfiles.axis('equal')

    axAngle = fig_beta.add_subplot(grid[0, 1:])
    xlims = (times[0], times[-1])
    axAngle.set_xlim(xlims)
    axAngle.grid(True)
    axAngle.xaxis.set_major_locator(MultipleLocator(graduation))
    axAngle.plot(times, tip_angles, '+-', color=tiges_colors[cur_tige], lw=2)
    axAngle.set_ylabel(strings["tip angle"] + " " + strings["degree"])
    axAngle.set_xlabel(time_label)

    # Taquets mobiles pour définir la plage de fit
    try:
        select_start, = axAngle.plot([times[5]] * 2, axAngle.get_ylim(),
                                     'b', lw=2, picker=5)
        select_end, = axAngle.plot([times[-5]] * 2, axAngle.get_ylim(),
                                   'b', lw=2, picker=5)
    except:
        print('Not enough images for estimation of beta.')
        select_start, = axAngle.plot([times[0]] * 2, axAngle.get_ylim(), 'b',
                                     lw=2, picker=5)
        select_end, = axAngle.plot([times[0]] * 2, axAngle.get_ylim(), 'b',
                                   lw=2, picker=5)

    plfit_angles, = axAngle.plot([], [], 'k', lw=1)
    dlines = DraggableLines([select_start, select_end])
    xmin, xmax = axProfiles.get_xlim()
    text_beta = axProfiles.text(xmin + (xmax - xmin) / 10,
                                axProfiles.get_ylim()[-1], '')
    text_R2 = axAngle.text(.9, .9, '', ha='right', va='top', transform=axAngle.transAxes)

    growth_data = h5store.get_postprocessing(hdf5_file, 'growth_data', hdf_tige_id)

    if model == "AC":
        # The growth length should have been alreedy estimated and stored in growth_data.
        try:
            Lgz = growth_data["Lgz"]
        except:
            msg = _("The growth length has to be estimated before beta.")
            messagebox.showerror(strings["Missing data"], msg)
            plt.close(fig_beta)
            return
    elif model == "ACE":
        axLength = fig_beta.add_subplot(grid[1, 1:], sharex=axAngle)
        axLength.grid(True)

        # Les tailles min et max sont resp. le min/max sur les 5 premiers/derniers points.
        length_min = min(lengths[:5])
        length_max = max(lengths[-5:])

        # Tracé de la taille en fonction du temps
        length_mean = (length_min + length_max) / 2
        span = 300    # ask Jérôme for details
        if scale_cmpix is not None:
            span *= scale_cmpix
        axLength.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
        axLength.set_ylim((length_mean - span/2, length_mean + span/2))
        axLength.set_xlabel(time_label)
        axLength.set_ylabel(strings["length"] + " (%s)"%length_unit)

        # The growth rate should have been alreedy estimated and stored in growth_data.
        growth_data = h5store.get_postprocessing(hdf5_file, 'growth_data', hdf_tige_id)
        try:
            dLdt = growth_data["dLdt"]
            dLdt_unit_TeX = growth_data["dLdt_unit_TeX"].astype(str)
        except:
            msg = _("The growth rate has to be estimated before beta.")
            messagebox.showerror(strings["Missing data"], msg)
            plt.close(fig_beta)
            return

        t1, t2, L1 = growth_data["t1"], growth_data["t2"], growth_data["L1"]
        if time_unit == strings["min"]:
            # The growth rate (dL/dt) is in [L]h¯¹.
            # Hence the division by 60 to come back to [L]min¯¹.
            lengths_fitted = dLdt/60 * (times - t1) + L1
        elif time_unit == strings["days"]:
            # The growth rate (dL/dt) is in [L]h¯¹.
            # Hence the division by 60 to come back to [L]day¯¹.
            lengths_fitted = dLdt * 24 * (times - t1) + L1
        else:
            lengths_fitted = dLdt * (times - t1) + L1
        axLength.plot(times, lengths_fitted, 'k--')
        try:
            i1 = flatnonzero(times >= t1)[0]
        except:
            ii = 0
        try:
            i2 = flatnonzero(times >= t2)[0]
        except:
            i2 = -1
        axLength.plot(times[i1:i2], lengths_fitted[i1:i2], 'k-')

    def fit_beta():
        ta = select_start.get_xdata()[0]
        tb = select_end.get_xdata()[0]
        # Reorder the boundaries
        t1 = min(ta, tb)
        t2 = max(ta, tb)
        # Find indices
        i1 = flatnonzero(times >= t1)[0]
        i2 = flatnonzero(times >= t2)[0]

        fit_zone = slice(i1, i2)
        # 'd' is for 'dummy'
        fit_tip_angles, res, d, d, d = ma.polyfit(times[fit_zone], tip_angles[fit_zone],
                                                  1, full=True)
        dAdt, intercept = fit_tip_angles[0], fit_tip_angles[1]
        plfit_angles.set_data(times[fit_zone], dAdt * times[fit_zone] + intercept)

        S_res = res[0]
        S_tot = ma.sum((tip_angles[fit_zone] - mean(tip_angles[fit_zone]))**2)
        R2 = 1 - S_res / S_tot

        dAdt = abs(deg2rad(dAdt))
        # If photo timestamps are given, the Relative Elongation Rate (RER) is in h¯¹.
        # We want dAdt in the same unit.
        if time_unit == strings["min"]:
            dAdt *= 60
        elif time_unit == strings["days"]:
            dAdt /= 24

        angle_init = abs(angles[0].mean()) #Angle moyen de la tige au temps 0 (deja en radians)

        if model == "AC":
            beta = 1 / (Lgz * sin(angle_init)) * dAdt
            text_beta.set_text(r"""$\beta = %0.5f$ %s"""
                               """\n"""
                               r"""$L_{gz} = %0.2f$ %s"""
                               """\n"""
                               r"""$A_{init} = %0.1f^{\circ}$"""
                               """\n"""
                               r"""$\frac{dA}{dt} = %0.3f$ %s"""
                               """\n""" %(beta, beta_unit_TeX, Lgz, length_unit,
                                          angle_init*180/pi, dAdt, dAdt_unit_TeX))
            beta_data = {"t1":t1, "t2":t2, 'i1':i1, 'i2':i2, 'beta':beta,
                         'beta_unit':beta_unit, "Ainit":angle_init, "dAdt":dAdt, 'R2':R2,
                         "dAdt_unit":dAdt_unit}
        elif model == "ACE":
            beta_tilde = radius / sin(angle_init) * (dAdt / dLdt)
            text_beta.set_text(r"""$\tilde{\beta} = %0.2f$"""
                               """\n"""
                               r"""$R = %0.2f$ %s"""
                               """\n"""
                               r"""$A_{init} = %0.1f^{\circ}$"""
                               """\n"""
                               r"""$\frac{dA}{dt} = %0.2f$ %s"""
                               """\n"""
                               r"""$\frac{dL}{dt} = %0.4f$ %s"""
                               """\n""" %(beta_tilde, radius, length_unit,
                                          angle_init*180/pi, dAdt, dAdt_unit_TeX,
                                          dLdt, dLdt_unit_TeX))
            beta_data = {"t1":t1, "t2":t2, 'i1':i1, 'i2':i2, 'beta_tilde':beta_tilde,
                         "radius":radius, "Ainit":angle_init, "dAdt":dAdt, 'R2':R2,
                         "dAdt_unit":dAdt_unit}


        text_R2.set_text(r"$R^2 = %0.3f$"%R2)

        fig_beta.canvas.draw_idle()

        # Sauvegarde des données dans le fichier hdf5
        h5store.save_tige_dict_to_hdf(hdf5_file, hdf_tige_id, {'beta_data': beta_data})

    def init_fit():
        # Retrieving beta_data in the hdfR file
        tigeid = get_hdf5_organ_id(hdf5_file, cur_tige)
        beta_data = h5store.get_postprocessing(hdf5_file, 'beta_data', tigeid)
        if beta_data is not None:
            t1, t2 = beta_data['t1'], beta_data['t2']
            if "Ainit(rad)" in beta_data:
                # Data from outdated version, should be deleted.
                h5store.save_tige_dict_to_hdf(hdf5_file, hdf_tige_id, {'beta_data':None})
        else:
            # Automatic setting of the boundaries for the fit
            i2 = tip_angles.argmax() - 2
            i1 = tip_angles[:i2].argmin()
            t1, t2 = times[i1], times[i2]
        try:
            select_start.set_xdata((t1, t1))
            select_end.set_xdata((t2, t2))
            fit_beta()
        except:
            print("Error while initiating the fit for beta.")
            print(t1, t2)
            # Automatic setting of the boundaries for the fit
            i2 = tip_angles.argmax() - 2
            i1 = tip_angles[:i2].argmin()
            t1, t2 = times[i1], times[i2]
            select_start.set_xdata((t1, t1))
            select_end.set_xdata((t2, t2))
            fit_beta()

    init_fit()

    def on_pick(e):
        dlines.on_press(e)

    def on_motion(e):
        dlines.on_motion(e)

    def on_release(e):
        dlines.on_release(e)
        if axAngle.contains(e)[0]:
            fit_beta()

    def on_close(event):
        plt.close(fig_beta)   # faut-il changer ça ?

    # Add click event for the figure
    fig_beta.canvas.mpl_connect('close_event', on_close)
    fig_beta.canvas.mpl_connect('pick_event', on_pick)
    fig_beta.canvas.mpl_connect('button_release_event', on_release)
    fig_beta.canvas.mpl_connect('motion_notify_event', on_motion)

    grid.tight_layout(fig_beta)

    # Show the figure
    fig_beta.show()


def show_gamma():
    r"""Interactive estimation of the proprioceptive sensitivity γ.

    The definition of γ ($\gamma$) can be found in :
    Bastien, Bohr, Moulia and Douady (2013), https://doi.org/10.1073/pnas.1214301109

    Ce code s'applique aux résultats issus du protocole expérimental suivant :
        1. La plante est initialement à l'horizontal, clinostat éteint.
        2. Elle se redresse progressivement pour se rapprocher de la verticale. Durant
           cette phase, la graviception est dominante.
        3. Le clinostat est mis en route. La plante ne réagit plus qu'à sa courbure et se
           rectifie donc progressivement. C'est la phase de proprioception pure.

    Durant la phase de proprioception pure, la tige relaxe exponentiellement vers une
    forme rectiligne. Si on fait l'hypothèse simplificatrice que la courbure est uniforme
    le long de la tige, alors l'écart entre l'angle au bout et l'angle à la base relaxe
    exponentiellement vers 0, avec le temps caractéristique 1/gamma :
    A_bout - A_base = A0.exp(-gamma*t)

    On estime gamma en ajustant cette exponentielle. La sélection de la plage
    exponentielle (phase de graviception pure) est semi-manuelle. Une plage est inférée
    automatiquement et peut être affinée manuellement à l'aide de taquets mobiles.

    Pour obtenir gamma_tilde, issu du modèle ACĖ (Bastien et al. 2014 Frontiers), il faut
    le taux relatif d'élongation (Relative Elongation Rate, RER). Il est obtenu à partir
    de la courbe de croissance.
    """
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    hdf_tige_id = get_hdf5_organ_id(hdf5_file, cur_tige)
    # Tige name
    tige_name = h5store.get_tiges_names(hdf5_file, hdf_tige_id)
    # Retrieving scaling data from the hdf5 file
    scale_cmpix = h5store.get_pixelscale(hdf5_file)

    # Retrieving useful data
    x, y, s, lengths, angles, tip_angles, d, lines =\
            get_postprocessed_data(hdf5_file, hdf_tige_id)

    # Scaling
    length_unit = "pix"
    if scale_cmpix is not None:
        length_unit = "cm"
        x *= scale_cmpix
        y *= scale_cmpix
        s *= scale_cmpix
        lengths *= scale_cmpix

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()

    # If the steady-state image has to be excluded from time series
    # (for instance because it has been taken a very long time after other images)
    if excluded_image is not None:
        times = times[mask]
        s = s[mask]
        lines = lines[mask]
        lengths = lengths[mask]
        angles = angles[mask]
        tip_angles = tip_angles[mask]

    if len(times) <= 1:
        return

    tmin, tmax = min(times), max(times)

    # create unit strings
    time_unit = time_units["time unit"]
    gamma_unit = time_units["RER unit"]
    gamma_unit_TeX = time_units["RER unit TeX"]

    if time_unit == strings["image"]:
        messagebox.showerror(
                _("""No times associated with photographs"""),
                _("""Without time data, the computation of gamma will be meaningless. """
"""The computation of gamma_tilde is still possible."""))

    # If the selected model is ACĖ, gammaa tilde will be also estimated
    model = interekt.model.get()

    if model == "AC":
        start_title = _("Estimation of gamma for organ")
        figsize = (10, 6)
        grid = plt.GridSpec(4, 3)
    elif model == "ACE":
        start_title = _("Estimation of gamma tilde for organ")
        figsize = (10, 8)
        grid = plt.GridSpec(6, 3)

    fig_gamma = plt.figure(start_title + ' %s'%str(tige_name), figsize=figsize)

    # Displaying tige profiles
    axProfiles = fig_gamma.add_subplot(grid[:,0])
    lcollec = LineCollection(lines, linewidth=(2,), cmap='viridis')
    lcollec.set_array(times)
    axProfiles.add_collection(lcollec)
    axProfiles.set_xlim((x.min(), x.max()))
    axProfiles.set_ylim((y.min(), y.max()))
    axProfiles.set_xlabel("x - x0 (%s)"%length_unit)
    axProfiles.set_ylabel("y - y0 (%s)"%length_unit)
    axProfiles.axis('equal')

    # Displaying the zones on which the mean angle is computed
    for t in [0]:
        xt = x[t, ~x[t].mask]
        yt = y[t, ~y[t].mask]
        try:
            xlims = [xt[tige_measure_zone[t][0]],
                     xt[tige_measure_zone[t][1]]]
            ylims = [yt[tige_measure_zone[t][0]],
                     yt[tige_measure_zone[t][1]]]
            colortige, = axProfiles.plot(xt, yt, 'k', lw=2.5)
            lims, = axProfiles.plot(xlims, ylims, 'o', color='m', ms=10)
        except:
            pass

    axLogAngle = fig_gamma.add_subplot(grid[0:2, 1:])
    axAngle = fig_gamma.add_subplot(grid[2:4, 1:], sharex=axLogAngle)

    xlims = (times[0], times[-1])
    axLogAngle.set_xlim(xlims)
    axLogAngle.grid(True)
    axLogAngle.xaxis.set_major_locator(MultipleLocator(graduation))
    axAngle.grid(True)
    # axAngle.set_ylim((-30, 100))

    if model == "ACE":
        axLength = fig_gamma.add_subplot(grid[4:, 1:], sharex=axLogAngle)
        axLength.grid(True)
        # Les tailles min et max sont resp. le min/max sur les 5 premiers/derniers points.
        length_min = min(lengths[:5])
        length_max = max(lengths[-5:])

        # Tracé de la taille en fonction du temps
        length_mean = (length_min + length_max) / 2
        span = 300    # ask Jérôme for details
        if length_unit == "cm":
            span *= scale_cmpix
        axLength.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
        axLength.set_ylim((length_mean - span/2, length_mean + span/2))
        axLength.set_xlabel(time_label)
        axLength.set_ylabel(strings["length"] + " (%s)"%length_unit)

        # The Relative Elongation Rate (RER) should have been alreedy estimated
        # through the estimation of the growth rate and the growth length.
        growth_data = h5store.get_postprocessing(hdf5_file, 'growth_data', hdf_tige_id)
        try:
            RER = growth_data["RER"]
        except:
            msg = _("The growth length has to be estimated before gamma.")
            messagebox.showerror(strings["Missing data"], msg)
            plt.close(fig_gamma)
            return

        # Check whether time units are consistent
        if time_units["RER unit"] != growth_data["RER_unit"].astype(str):
            msg = _("""Time units do not match. """
    """Compute the growth rate and growth length again.""")
            messagebox.showerror(strings["Unit mismatch"], msg)
            return

        # Plot linearized growth
        dLdt = growth_data["dLdt"]
        t1, t2, L1 = growth_data["t1"], growth_data["t2"], growth_data["L1"]
        if time_unit == strings["min"]:
            # The growth rate (dL/dt) is in [L]h¯¹.
            # Hence the division by 60 to come back to [L]min¯¹.
            lengths_fitted = dLdt/60 * (times - t1) + L1
        elif time_unit == strings["days"]:
            # The growth rate (dL/dt) is in [L]h¯¹.
            # Hence the division by 60 to come back to [L]day¯¹.
            lengths_fitted = dLdt * 24 * (times - t1) + L1
        else:
            lengths_fitted = dLdt * (times - t1) + L1
        axLength.plot(times, lengths_fitted, 'k--')

        # make sure t1, t2 are whithin [tmin, tmax]
        if t1 < tmin:
            t1 = tmin
        if t1 > tmax:
            t1 = tmax
        if t2 < tmin:
            t2 = tmin
        if t2 > tmax:
            t2 = tmax

        if t1 == t2:  # if they are equal, set maximum separation
            t1, t2 = tmin, tmax

        # get corresponding indices
        i1 = flatnonzero(times >= t1)[0]
        i2 = flatnonzero(times >= t2)[0]
        axLength.plot(times[i1:i2], lengths_fitted[i1:i2], 'k-')

    angles = rad2deg(angles)

    # We need to susbtract the angle at the stem base A(s = 0)
    angle_mean = angles.mean(axis=0)   # temporal mean
    angle_mean_s0 = ma.mean(angle_mean[:10])    # spatial mean at the base of the stem
    angle_deviations = tip_angles - angle_mean_s0   # angle deviation from base to tip

    # The angle deviations depend on the global orientation of the plant.
    # Our reference orientation is a plant oriented toward the right: A(s = 0) = -90°.
    # If the plant is oriented toward the left, A(s = 0) = 90°, we inverse the sign
    # of the angle deviations to come back to the reference configuration:
    angle_deviations *= -sign(angle_mean_s0)

    log_A_dev = log(angle_deviations)
    axLogAngle.plot(times, log_A_dev, '+-', color=tiges_colors[cur_tige], lw=2)
    axLogAngle.set_ylabel(r"$\log(A_{" + _("tip") + r"} - A_{" + _("base") + r"})$")
    axLogAngle.set_xlabel(time_label)

    axAngle.plot(times, angle_deviations, '+-', color=tiges_colors[cur_tige], lw=2)
    axAngle.set_ylabel(r"$A_{" + _("tip") + r"} - A_{" + _("base") + r"}$ (deg)")
    axAngle.set_xlabel(time_label)

    def fit_gamma():
        global gamma_data   # is it necessary?

        start = select_start.get_xdata()
        stop = select_end.get_xdata()

        ta = select_start.get_xdata()[0]
        tb = select_end.get_xdata()[0]
        t1 = min(ta, tb)
        t2 = max(ta, tb)

        # Indices de début et fin de la plage de fit
        i1 = flatnonzero(times >= t1)[0]
        i2 = flatnonzero(times >= t2)[0]

        # Tableaux pour le fit de la différence d'angle
        time_range = times[i1:i2]
        A_dev_range = angle_deviations[i1:i2]
        log_A_dev_range = log_A_dev[i1:i2]

        # La stratégie consiste à passer au log pour se ramener à une régression
        # linéaire. Ce passage pose cependabt un problème du point de vue de la théorie
        # de la régression linéaire. Il y a un biais en faveur des petites valeurs de
        # angle_deviation. Le moyen propre d'y remédier est d'ajouter une pondération
        # sous la forme de l'argument 'w=ma.sqrt(A_ecart_plage)' dans l'appel à polyfit.
        # Sources :
        #   - http://mathworld.wolfram.com/LeastSquaresFittingExponential.html
        #   - https://stackoverflow.com/questions/3433486/how-to-do-exponential-and-logarithmic-curve-fitting-in-python-i-found-only-poly
        weights = ma.sqrt(A_dev_range)
        # 'd' is for 'dummy'
        fit_log_A_dev, res, d, d, d = ma.polyfit(time_range, log_A_dev_range, 1,
                                                 w=weights, full=True)

        weighted_mean = mean(weights * log_A_dev_range)
        S_res, S_tot = res[0], ma.sum((weights * log_A_dev_range - weighted_mean)**2)
        R2 = 1 - S_res / S_tot

        slope, intercept = fit_log_A_dev[0], fit_log_A_dev[1]
        log_A_dev_fitted = slope * times + intercept
        plfit_log_A_dev.set_data(time_range, log_A_dev_fitted[i1:i2])
        plfit_A_dev.set_data(times[i1:], exp(log_A_dev_fitted[i1:]))

        # gamma is the opposite of the slope of log_A(t):
        gamma = -slope
        # If photo timestamps are given, we want gamma in the same unit as
        # the Relative Elongation Rate (RER), which is in h¯¹.
        if time_unit == strings["min"]:
            gamma *= 60
        elif time_unit == strings["days"]:
            gamma /= 24

        text = (r"""$\gamma = %0.5f$ %s"""
                """\n"""%(gamma, gamma_unit_TeX))

        if model == "ACE":
            gamma_tilde = gamma / RER
            RER_unit_TeX = growth_data["RER_unit_TeX"].astype(str)
            text += (r"""$\tilde{\gamma} = %0.2f$"""
                     """\n"""
                     r"""$\dot{E} = %0.4f$ %s"""
                     """\n"""%(gamma_tilde, RER, RER_unit_TeX))

        text_gamma.set_text(text)
        text_R2.set_text(r"$R^2 = %0.3f$"%R2)

        fig_gamma.canvas.draw_idle()

        gamma_data = {"t1":t1, "t2":t2, 'i1':i1, 'i2':i2,
                      "gamma":gamma, 'R2':R2, "gamma_unit":gamma_unit}

        if model == "ACE":
            gamma_data["gamma_tilde"] = gamma_tilde

        # Saving gamma_data in the hdf5 file
        h5store.save_tige_dict_to_hdf(hdf5_file, hdf_tige_id, {'gamma_data': gamma_data})

    def init_fit():
        # Récupération de gamma_data dans le fichier hdf5
        tigeid = get_hdf5_organ_id(hdf5_file, cur_tige)
        gamma_data = h5store.get_postprocessing(hdf5_file, 'gamma_data', tigeid)
        if gamma_data is not None:
            if "ideb" in gamma_data:
                t1, t2 = times[gamma_data['ideb']], times[gamma_data['ifin']]
                # Data from outdated version, should be deleted.
                h5store.save_tige_dict_to_hdf(hdf5_file, hdf_tige_id, {'gamma_data':None})
            else:
                t1, t2 = gamma_data['t1'], gamma_data['t2']
            # make sure t1, t2 are whithin [tmin, tmax]
            if t1 < tmin:
                t1 = tmin
            if t1 > tmax:
                t1 = tmax
            if t2 < tmin:
                t2 = tmin
            if t2 > tmax:
                t2 = tmax
            if t1 == t2:  # if they are equal, set maximum separation
                t1, t2 = tmin, tmax
        else:
            # Automatic setting of the boundaries for the fit
            try:
                i1 = angle_deviations.argmax() + 2
                if any(angle_deviations[i1:] <= 0):
                    i2 = i1 + nonzero(angle_deviations[i1:] <= 0)[0][0] - 3
                else:
                    i2 = -5
                t1, t2 = times[i1], times[i2]
            except:
                print("""The automatic fitting failed.\nSelect the bounds manually.""")
                t1, t2 = times[0], times[-1]
        try:
            select_start.set_xdata((t1, t1))
            select_end.set_xdata((t2, t2))
            fit_gamma()
        except:
            print("Error when initiating the fit for gamma.")
            print(t1, t2)

    # Taquets mobiles pour définir la plage de fit
    try:
        select_start, = axLogAngle.plot([times[5]] * 2, axLogAngle.get_ylim(), 'b',
                                         lw=2, picker=5)
        select_end, = axLogAngle.plot([times[-5]] * 2, axLogAngle.get_ylim(), 'b',
                                       lw=2, picker=5)
    except:
        print('Not enough images for estimation of gamma.')
        select_start, = axLogAngle.plot([times[0]] * 2, axLogAngle.get_ylim(), 'b',
                                        lw=2, picker=5)
        select_end, = axLogAngle.plot([times[0]] * 2, axLogAngle.get_ylim(), 'b',
                                      lw=2, picker=5)

    plfit_A_dev, = axAngle.plot([], [], 'k', lw=1)
    plfit_log_A_dev, = axLogAngle.plot([], [], 'k', lw=1)
    dlines = DraggableLines([select_start, select_end])
    xmin, xmax = axProfiles.get_xlim()
    text_gamma = axProfiles.text(xmin + (xmax - xmin) / 10,
                                 axProfiles.get_ylim()[-1], '')
    text_R2 = axLogAngle.text(0.9, 0.9, '',
                              ha='right', va='top', transform=axLogAngle.transAxes)
    init_fit()

    def on_pick(e):
        dlines.on_press(e)

    def on_motion(e):
        dlines.on_motion(e)

    def on_release(e):
        dlines.on_release(e)
        if axLogAngle.contains(e)[0]:
            # Ajustement pour trouver gamma puis calcul du RER pour obtenir gamma_tilde
            fit_gamma()

    def on_close(event):
        plt.close(fig_gamma)   # faut-il changer ça ?

    #Add click event for the figure
    fig_gamma.canvas.mpl_connect('close_event', on_close)
    fig_gamma.canvas.mpl_connect('pick_event', on_pick)
    fig_gamma.canvas.mpl_connect('button_release_event', on_release)
    fig_gamma.canvas.mpl_connect('motion_notify_event', on_motion)

#     fig_gamma.tight_layout()
    grid.tight_layout(fig_gamma)

    #Show the figure
    fig_gamma.show()


def show_B(tige_id=None):
    """
    Estimate the balance number B as defined by the AC model of
    Bastien et al. 2013.
    """
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Recup l'id de la tige dans le fichier h5
    hdf_tige_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Data will be stored in B_data
    B_data = h5store.get_postprocessing(hdf5_file, 'B_data', hdf_tige_id)

    ss_image = interekt.steady_state_image
    if ss_image is None:
        if B_data is not None and 'num_img_fit' in B_data:
            # maybe the steady-state image has been selected in a previous analysis
            ss_image = B_data['num_img_fit']
        else:
            messagebox.showerror(
                    _("No steady-state image selected"),
                    _("Please select first the steady-state image."))
            return

    # Scaling factor (conversion from pixels to cm)
    scale_cmpix = h5store.get_pixelscale(hdf5_file)

    # Récuperation des données dont on a besoin
    d, d, s, d, angles, d, d, d = get_postprocessed_data(hdf5_file, hdf_tige_id)
    # 'd' is for 'dummy'

    # We just need the steady state
    s = s[ss_image]
    angles = angles[ss_image]

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        s *= scale_cmpix

    # Remove non-valid values
    imax = flatnonzero(angles.mask == False).max() + 1
    angles = angles[:imax]
    s = s[:imax]

    # Size of the averaging window
    W = compute_moving_window_size(tiges_data, cur_tige, hdf5_file)

    smooth_angles = moving_average(angles, window_width=W)
    smooth_angles_deg = rad2deg(smooth_angles)

    # The growth length is stored in growth_data
    growth_data = h5store.get_postprocessing(hdf5_file, 'growth_data', hdf_tige_id)
    try:
        Lgz = growth_data["Lgz"]
        i_gz = growth_data["i_gz0"]
    except:
        messagebox.showerror(
                strings["Missing data"],
                _("The growth length has to be estimated before B."))
        return

    # Check if the value of i_gz is possible, otherwise set it at a bound
    if i_gz < 0:
        i_gz = 0
    elif i_gz >= len(s):
        i_gz = len(s) - 1

    # keep the growth zone only
    s_gz = s[i_gz:] - s[i_gz]
    angles_gz = angles[i_gz:]
    smooth_angles_gz = smooth_angles[i_gz:]
    smooth_angles_deg_gz = smooth_angles_deg[i_gz:]

    start_title = _("B for organ")
    fig_B = plt.figure(start_title + ' %i'%(cur_tige), figsize=(12,10))

    grid = plt.GridSpec(2,2)

    axProfiles = fig_B.add_subplot(grid[0,1])

    # Need organ skeleton at initial time
    ti_xc, ti_yc = tiges_data.xc[cur_tige, 0], tiges_data.yc[cur_tige, 0]

    # Need organ skeleton at final time
    tf_xc, tf_yc = tiges_data.xc[cur_tige, -1], tiges_data.yc[cur_tige, -1]

    xmax = max((ti_xc.max(), tf_xc.max()))
    xmin = min((ti_xc.min(), tf_xc.min()))
    ymax = max((ti_yc.max(), tf_yc.max()))
    ymin = min((ti_yc.min(), tf_yc.min()))

    imgxma = int(xmax + 0.02*xmax)
    imgxmi = int(xmin - 0.02*xmin)
    imgyma = int(ymax + 0.02*ymax)
    imgymi = int(ymin - 0.02*ymin)

    ss_photo = h5store.open_hdf5_image(hdf5_file, ss_image, 0)
    ss_photo_cropped = ss_photo[imgymi:imgyma, imgxmi:imgxma]
    axProfiles.imshow(ss_photo_cropped, 'gray')

    # Plot the skeleton of the tige, from i_gz (i.e. only the growing zone)
    axProfiles.plot(tiges_data.xc[cur_tige, ss_image, i_gz:] - imgxmi,
                    tiges_data.yc[cur_tige, ss_image, i_gz:] - imgymi, 'r-', lw=2)

    axProfiles.axis('equal')
    axProfiles.axis('off')

    axAngle = fig_B.add_subplot(grid[0,0])
    axAngle.set_xlabel("s (%s)"%length_unit)
    axAngle.set_ylabel(strings["angle"] + " " + strings["degree"])
    axAngle.grid(True)

    axAngle.plot(s_gz, smooth_angles_deg_gz, 'g')

    angles_normalized = smooth_angles_gz / smooth_angles_gz[0]
    log_angles = ma.log(angles_normalized)

    #Fits sur A/A₀ et log(A/A₀)
    ax_Afit = fig_B.add_subplot(grid[1,:])
    ax_Afit.set_xlim(0, s_gz.max())
    ax_Afit.set_ylim(angles_normalized.min(), angles_normalized.max())
    ax_Afit.set_ylabel('A/A₀')
    ax_Afit.set_xlabel('s (%s)'%length_unit)
    ax_Afit.grid(True)

    pl_A, = ax_Afit.plot(s_gz, angles_normalized, 'o')
    #pl_Afit, = ax_Afit.plot([], [], 'r', lw=2, label='R')
    pl_logAfit_exp, = ax_Afit.plot([], [], 'r--', lw=2, label='R')

#    ax_logAfit = fig_B.add_subplot(grid[1,1])
#    ax_logAfit.set_ylabel("log(A/A₀)")
#    ax_logAfit.set_xlabel('s growth zone (%s)'%length_unit)
#    ax_logAfit.set_xlim(0, s_gz.max())
#    ax_logAfit.set_ylim(log_angles.min(), log_angles.max())
#    ax_logAfit.grid(True)

#    pl_logA, = ax_logAfit.plot(s_gz, log_angles, 'o')
#    pl_logAfit, = ax_logAfit.plot([], [], 'g', lw=2, label='R')

    text_infos = plt.figtext(.5, 0.01,'', fontsize=11, ha='center', color='Red')

    def compute_R(model, data):
        sstot = ma.sum( (data - data.mean())**2 )
        ssres = ma.sum( (model - data)**2 )
        R = 1 - ssres/sstot
        return R

    def Curve_zone(ds_start, Arad, cur_tps):
        s = integrate_diff_arc_length(sdx, sdy, cur_tps, scale=scale_cmpix)
        s_gz = s[ds_start:] - s[ds_start]  # s from the beginning of the growth zone
        AA0 = Arad[cur_tps, ds_start:] / Arad[cur_tps, ds_start]
        #Prise en compte des données non masquées
        s_gz = Sc[~AA0.mask]
        signal = ma.log(AA0[:len(s_gz)])
        pl_A.set_data(s_gz, AA0[:len(Sc)])
        pl_logA.set_data(s_gz, signal)

        try:
            ax_Afit.set_xlim(0, s_gz.max())
            ax_Afit.set_ylim(AA0.min(), AA0.max())
            ax_logAfit.set_xlim(0, s_gz.max())
            ax_logAfit.set_ylim(signal.min(), signal.max())
        except:
            pass

        return s_gz, AA0, signal

    def fit_angles(s_gz, log_angles):
        min_func = lambda p, x, y: sum( sqrt( (x*p[0] - y)**2 ) )
        min_func_exp = lambda p, x, y: sum( sqrt( (ma.exp(-x/p[0]) - y)**2 ) )

        #p0 = signal.std()/s_gz[~signal.mask].std()
#         opt_params = fmin(min_func, [1.0],
#                           args=(s_gz[~log_angles.mask], log_angles[~log_angles.mask]))

        opt_params_exp = fmin(
                min_func_exp, [1.0],
                args=(s_gz[~log_angles.mask], ma.exp(log_angles[~log_angles.mask])))

        #fitA = poly1d( ma.polyfit(s_gz, log(AA0), 1) )
        #print(opt_params)
        #print(opt_params_exp)
        #print(fitA)
#         Lc = -1/opt_params[0]
        #Lgz = s_gz.max()
        #Si = sinit-sinit[0]
        #Lo = Si.max()
        #GoodL = min((Lgz,Lo))
        #B = GoodL/Lc
#         B = Lgz/Lc
        Lc_exp = opt_params_exp[0]
        #Bexp = GoodL/Lcexp
        Bexp = Lgz/Lc_exp
#         if cur_tps == -1:
#             print_tps = sdx.shape[0]
#         else:
#             print_tps = cur_tps

#         text_infos.set_text("Img: %i, unit: %s, Lgz=%0.2f || fit (A/A0): Lc=%0.2f, B=%0.2f || fit log(A/A0): Lc=%0.2f, B=%0.2f"%(
#             ss_image, length_unit, Lgz, Lc_exp, Bexp, Lc, B))
        text_infos.set_text(
                strings["image"] + " %i, Lgz = %0.2f%s, "%(ss_image+1, Lgz, length_unit)
                + "Lc = %0.2f%s, B=%0.2f"%(Lc_exp, length_unit, Bexp))

        xtmp = linspace(0, max(plt.gca(). get_xlim()))
        #pl_Afit.set_data(xtmp, exp(-xtmp/Lc))
        pl_logAfit_exp.set_data(xtmp, exp(-xtmp/Lc_exp))

        #Rlogexp = compute_R(ma.exp(-s_gz[~log_angles.mask]/Lc),
        #                    ma.exp(log_angles[~log_angles.mask]))
        Rexp = compute_R(ma.exp(-s_gz[~log_angles.mask]/Lc_exp),
                         ma.exp(log_angles[~log_angles.mask]))
        #pl_Afit.set_label(r'$R^2 = %0.3f$'%Rlogexp)
        pl_logAfit_exp.set_label(r'$R^2 = %0.3f$'%Rexp)
        ax_Afit.legend(loc=0,prop={'size':10})

        #xtmp = linspace(0, max(plt.gca().get_xlim()))
        #pl_logAfit.set_data(xtmp, -xtmp/Lc)

        #Rlog = compute_R(-s_gz[~log_angles.mask]/Lc, log_angles[~log_angles.mask])
        #pl_logAfit.set_label(r'$R^2 = %0.3f$'%Rlog)
        #ax_logAfit.legend(loc=0, prop={'size':10})

        B_data = {'steady_state_image': ss_image, 'Lc': Lc_exp, 'unit': length_unit,
                  'B': Bexp}

        # Sauvegarde dans le fichier h5
        h5store.save_tige_dict_to_hdf(hdf5_file, hdf_tige_id, {'B_data': B_data})

    fit_angles(s_gz, log_angles)

#     plt.tight_layout()
    grid.tight_layout(fig_B, rect=[0, 0.03, 1, 1])

    # Show the figure
    fig_B.show()


def show_Delta_alpha():
    """
    """
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Retrieving useful data as spacetime 2D-arrays
    R = tiges_data.diam[cur_tige] / 2
    s, angles, C = get_postprocessed_data(hdf5_file, tige_hdf_id)[2:7:2]

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    scale_cmpix = h5store.get_pixelscale(hdf5_file)
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        s *= scale_cmpix
        R *= scale_cmpix
        C /= scale_cmpix

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()

    # We want times in days.
    if time_units["time unit"] == strings["min"]:
        times /= 60 * 24
    elif time_units["time unit"] == strings["hours"]:
        times /= 24

    cur_time = times[cur_image]
    time_unit = strings["days"]
    inv_time_unit = time_unit + "¯¹"
    inv_time_unit_TeX = time_unit + r"$^{-1}$"
    dRdt_unit = "%s.%s"%(length_unit, inv_time_unit)
    dRdt_unit_TeX = "%s.%s"%(length_unit, inv_time_unit_TeX)
    dCdt_unit = "%s.%s"%(inv_length_unit, inv_time_unit)
    dCdt_unit_TeX = "%s.%s"%(inv_length_unit, inv_time_unit_TeX)

    # If the steady-state image has to be excluded from time series
    # (for instance because it has been taken a very long time after other images)
    if excluded_image is not None:
        times = times[mask]
        s = s[mask]
        R = R[mask]
        C = C[mask]
        angles = angles[mask]

    R_mean, C_mean = R.mean(axis=1), C.mean(axis=1)  # space average

    ########################################
    # Curve smoothing with rolling average #
    ########################################

    # The Numpy 1D-arrays 'C_mean' and 'R_mean' are converted into Pandas time series
    # in order to apply a rolling average with a fixed time window.

    # choosing the right Pandas time alias for the size the rolling window
    if time_units["time unit"] == strings["min"]:
        win_size = '6min'  # 6-minute time window
    elif time_units["time unit"] == strings["hours"]:
        win_size = 'H'     # one-hour window
    elif time_units["time unit"] == strings["days"]:
        win_size = '3D'    # three-days window
    else:           # no time unit
        win_size = None

    if win_size is not None:
        # conversion into Pandas Series
        time_index = pd.to_datetime(times, unit='D')
        R_mean_series = pd.Series(R_mean, index=time_index)
        C_mean_series = pd.Series(C_mean, index=time_index)

        # rolling means
        R_mean_smooth = R_mean_series.rolling(
                win_size, min_periods=1, center=True).mean().to_numpy()
        C_mean_smooth = C_mean_series.rolling(
                win_size, min_periods=1, center=True).mean().to_numpy()

        # time derivatives
        dRdt = gradient(R_mean_smooth, times)
        dCdt = gradient(C_mean_smooth, times)

    ################################
    # Curve smoothing with splines #
    ################################

    # retrieve the number of inner knots in the splines
    nb_knots = h5store.get_number_of_knots_in_time_splines(hdf5_file, tige_hdf_id)

    # spacing of inner knots
    inner_knots_on_unit_segment = linspace(0, 1, nb_knots+2)[1:-1]
    inner_knots = quantile(times, inner_knots_on_unit_segment)

    # compute spline parameters
    tck_R = interpolate.splrep(times, R_mean, t=inner_knots, k=3)
    tck_C = interpolate.splrep(times, C_mean, t=inner_knots, k=3)

    # new evenly-spaced time array
    times_resampled = linspace(times[0], times[-1], 200)

    # spline-smoothed radius and curvatures
    R_mean_smooth_spline = interpolate.splev(times_resampled, tck_R)
    C_mean_smooth_spline = interpolate.splev(times_resampled, tck_C)

    # time derivatives
    dRdt_spline = gradient(R_mean_smooth_spline, times_resampled)
    dCdt_spline = gradient(C_mean_smooth_spline, times_resampled)

    if win_size is not None:
        Delta_alpha = -1/2 * R_mean_smooth**2 * dCdt / dRdt
        Delta_alpha_over_CR = Delta_alpha / (C_mean_smooth * R_mean_smooth)

    Delta_alpha_spline = -1/2 * R_mean_smooth_spline**2 * dCdt_spline / dRdt_spline
    Delta_alpha_over_CR_spline = Delta_alpha_spline / (C_mean_smooth_spline *
                                                       R_mean_smooth_spline)

    # Create the figure with a title
    organ_name = h5store.get_tiges_names(hdf5_file, tige_hdf_id)
    start_title = "Differential maturation strains" + " " + strings["for organ"]
    fig_strains = plt.figure(start_title + " %s"%(organ_name), figsize=(12, 10))

    grid = plt.GridSpec(5, 1)

    axdR = fig_strains.add_subplot(grid[0, 0])
    if win_size is not None:
        axdR.plot(times, dRdt, 'b-', lw=2, label="rolling mean")
    axdR.plot(times_resampled, dRdt_spline, 'k-', lw=2, label="spline smoothing")
    axdR.legend()
    axdR.grid(True)
    axdR.xaxis.set_major_locator(MultipleLocator(graduation))
    axdR.set_ylabel("dR/dt " + r"(%s)"%dRdt_unit_TeX)

    axdC = fig_strains.add_subplot(grid[1, 0], sharex=axdR)
    if win_size is not None:
        axdC.plot(times, dCdt, 'b-', lw=2, label="rolling mean")
    axdC.plot(times_resampled, dCdt_spline, 'k-', lw=2, label="spline smoothing")
    axdC.legend()
    axdC.grid(True)
    axdC.xaxis.set_major_locator(MultipleLocator(graduation))
    axdC.set_ylabel("dC/dt " + r"(%s)"%dCdt_unit_TeX)

    axDalpha = fig_strains.add_subplot(grid[2, 0], sharex=axdR)
    if win_size is not None:
        axDalpha.plot(times, Delta_alpha, 'b-', lw=2, label="rolling mean")
    axDalpha.plot(times_resampled, Delta_alpha_spline, 'k-',
                  lw=2, label="spline smoothing")
    axDalpha.legend()
    axDalpha.grid(True)
    axDalpha.xaxis.set_major_locator(MultipleLocator(graduation))
    axDalpha.set_ylabel(r"$\Delta\alpha$")

    axCR = fig_strains.add_subplot(grid[3, 0], sharex=axdR)
    if win_size is not None:
        axCR.plot(times, C_mean_smooth * R_mean_smooth, 'b-',
                  lw=2, label="rolling mean")
    axCR.plot(times_resampled, C_mean_smooth_spline * R_mean_smooth_spline, 'k-',
              lw=2, label="spline smoothing")
    axCR.legend()
    axCR.grid(True)
    axCR.xaxis.set_major_locator(MultipleLocator(graduation))
    axCR.set_ylabel(r"$CR$")

    axDalphaCR = fig_strains.add_subplot(grid[4, 0], sharex=axdR)
    if win_size is not None:
        axDalphaCR.plot(times, Delta_alpha_over_CR, 'b-',
                        lw=2, label="rolling mean")
    axDalphaCR.plot(times_resampled, Delta_alpha_over_CR_spline, 'k-',
                    lw=2, label="spline smoothing")
    axDalphaCR.legend()
    axDalphaCR.grid(True)
    axDalphaCR.xaxis.set_major_locator(MultipleLocator(graduation))
    axDalphaCR.set_xlabel(time_label)
    axDalphaCR.set_ylabel(r"$\Delta\alpha/CR$")

    grid.tight_layout(fig_strains)

    # Show the figure
    fig_strains.show()


def plot_moyenne():
    """
    Trace l'ensemble des courbes angles/tailles vs temps pour toutes
    les tiges ainsi que la courbe moyenne
    """
    if len(base_tiges) > 1:

        # Creation du tableau Pandas pour stocquer les données
        data_out = pd.DataFrame(columns=['tige', 'angle', 'temps',
                                         'taille', 'rayon', 'sequence'])

        # Récupérations des id des tiges dans le fichier h5
        hdf_tiges_id = h5store.get_tiges_indices(hdf5_file)
        tiges_names = h5store.get_tiges_names(hdf5_file)
        pictures_names = h5store.get_images_names(hdf5_file)
        scale_cmpix = h5store.get_pixelscale(hdf5_file)

        # Récupère le temps
        if interekt.use_photo_times.get() and dtphoto != []:
            tps = dtphoto
        else:
            tps = arange(len(pictures_names))

        # Boucle sur les tiges
        data_tmp = [None] * len(base_tiges)
        for i in range(len(base_tiges)):

            hdfid = hdf_tiges_id[i]
            tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle, curvatures, \
                    dummy = get_postprocessed_data(hdf5_file, hdfid)
            tige_R = tiges_data.diam[i] / 2
            tige_name = tiges_names[i]

            data_tmp[i] = pd.DataFrame({'tige': tige_name, 'angle': tige_tip_angle,
                                        'temps': tps, 'taille': tige_taille,
                                        'rayon': tige_R.mean(1),
                                        'sequence': 0})

        data_out = pd.concat(data_tmp, ignore_index=True)


        # La figure
        legendtige=["tige %s"%str(i) for i in tiges_names]
        fig = plt.figure(u'Série temporelles avec moyenne',figsize=(10,5))
        grid = plt.GridSpec(2,4)
        ax1 = plt.subplot(grid[0,:3])
        plot_sequence(data_out, tige_color=tiges_colors, show_lims=False,
                      ydata="angle", tige_alpha=1.0)
        if not interekt.use_photo_times.get():
            plt.xlabel("Number of images")
        plt.grid()

        plt.subplot(grid[1,:3], sharex=ax1)
        yplot = 'taille'
        if scale_cmpix is not None:
            data_out['taille(cm)'] = data_out['taille'] * scale_cmpix
            yplot = 'taille(cm)'

        plot_sequence(data_out, tige_color=tiges_colors, show_lims=False,
                      ydata=yplot, tige_alpha=1)
        ylims = plt.ylim()
        plt.ylim(ylims[0]-20, ylims[1]+20)
        if not interekt.use_photo_times.get():
            plt.xlabel("Number of images")
        plt.grid()

        ax1.legend(legendtige+["Moyenne"], bbox_to_anchor=(1.02, 1), loc=2)

        fig.tight_layout()
        fig.show()

    else:
        print("Pas de serie temporelle, une seule photo traitée")


def remove_points():
    """
    Called by 'choose_points_to_remove' when the number of points to
    remove from the end of an organ skeleton has been chosen.
    Then the plot is updated with the newly trimmed skeleton, and
    organ data are recomputed.
    """
    tige_name = tiges_names[cur_tige]
    hdf5_tigeid = get_hdf5_organ_id(hdf5_file, cur_tige)
    nb_points = tk_nb_points_to_remove_from_end.get()
    h5store.save_number_of_points_to_remove_from_organ_end(
            hdf5_file, hdf5_tigeid, nb_points)
    # Replot the main image
    interekt.plot_image(cur_image, keep_zoom=True)
    # Recompute data
    Traite_data(save_to_hdf5=True)

def choose_points_to_remove():
    """
    Interactive top level window for setting the number of points to
    remove from the end of an organ skeleton.
    """
    global tk_nb_points_to_remove_from_end

    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving from hdf5 file the organ name and the number of points to remove
    tige_name = tiges_names[cur_tige]
    hdf5_tigeid = get_hdf5_organ_id(hdf5_file, cur_tige)
    nb_points = \
            h5store.get_number_of_points_to_remove_from_organ_end(hdf5_file, hdf5_tigeid)

    tk_nb_points_to_remove_from_end = Tk.IntVar()
    tk_nb_points_to_remove_from_end.set(nb_points)

    window_points_to_remove = Tk.Toplevel(master=root)
    window_points_to_remove.title(_("Points to remove from organ") + " %s"%tige_name)

    points_frame = Frame(window_points_to_remove)

    w1 = Label(
            points_frame,
            text=_("Number of points to remove from the end of the organ:"))
    w1.pack(side=Tk.LEFT)

    w2 = Entry(points_frame, width=5, textvariable=tk_nb_points_to_remove_from_end)
    w2.pack(side=Tk.LEFT, fill=Tk.X, expand=True)

    Tk.Button(points_frame, text=_("Apply"),
              command=remove_points).pack(fill=Tk.X, expand=True)

    points_frame.pack()


def select_steady_state_image():
    """Top window for selecting the steady-state image.

    The steady-state image is selected from the image liste.

    In addition, there is a checkbox for removing this image from times
    series, which can be useful when the steady-state image has been taken
    a long time after other images.
    """
    # Create Tkinter top window
    top_steadystate = Tk.Toplevel(master=root)
    top_steadystate.title(_("Steady-state image"))

    list_frame = Frame(top_steadystate)
    topsbar = Tk.Scrollbar(list_frame, orient=Tk.VERTICAL)
    listbox = Tk.Listbox(master=list_frame, yscrollcommand=topsbar.set)
    topsbar.config(command=listbox.yview)
    topsbar.pack(side=Tk.RIGHT, fill=Tk.BOTH)

    images_names = h5store.get_images_names(hdf5_file)
    for image_name in images_names:
        listbox.insert(Tk.END, image_name)

    # If a steady-state image has already been selected
    if interekt.steady_state_image is not None:
        listbox.selection_set(interekt.steady_state_image)
        listbox.see(interekt.steady_state_image)

    # Function to call when an image has been selected
    listbox.bind("<<ListboxSelect>>", on_select_steady_state_image)

    listbox.pack(side=Tk.LEFT, fill=Tk.BOTH, expand=1)
    list_frame.pack(fill=Tk.BOTH, expand=1)

    # Choose whether the steady-state image should be excluded from time series.
    # This can be useful when the steady-state image has been taken a long time after
    # other images.
    check_frame = Frame(top_steadystate)
    rm_from_time_series_checkbox = Checkbutton(
            check_frame, width=30,
            text=_("Exclude image from time series"),
            variable=interekt.exclude_steady_state_from_time_series,
            onvalue=True, offvalue=False)
    rm_from_time_series_checkbox.pack()
    check_frame.pack(fill=Tk.X, side=Tk.BOTTOM)

    Tk.Button(check_frame, text=_("Save"),
              command=save_steady_state).pack(fill=Tk.X, side=Tk.BOTTOM, expand=True)


def on_select_steady_state_image(event):
    """Called when an image has been selected from the list as the
    steady-state image."""
    sender = event.widget
    try:
        idx = sender.curselection()[0]
    except:
        idx = sender.curselection()
    if idx == interekt.steady_state_image:
        sender.selection_clear(idx)
        interekt.steady_state_image = None
    else:
        interekt.steady_state_image = idx
        try:
            interekt.plot_image(interekt.steady_state_image, keep_zoom=True)
        except Exception as e:
            print("Image loading error!!!")
            print(e)


def save_steady_state():
    """Save the selected steady-state image in the h5 file.

    Save also whether the steady-state image has to be excluded from
    time series.
    """
    print("Save ss image ", interekt.steady_state_image, \
            interekt.exclude_steady_state_from_time_series)
    h5store.save_steady_state(
            hdf5_file,
            interekt.steady_state_image,
            interekt.exclude_steady_state_from_time_series)


def choose_number_of_knots_for_time_splines():
    """
    Floating window for interactively choosing the right number of inner knots
    in the splines smoothing the time series of mean radius and curvature.
    """
    # Force la fermeture du menu popup dans tk
    interekt.floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_organ_id(hdf5_file, cur_tige)

    # Retrieving useful data as spacetime 2D-arrays
    R = tiges_data.diam[cur_tige] / 2
    s, angles, C = get_postprocessed_data(hdf5_file, tige_hdf_id)[2:7:2]

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    scale_cmpix = h5store.get_pixelscale(hdf5_file)
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        s *= scale_cmpix
        R *= scale_cmpix
        C /= scale_cmpix

    times, time_units, time_label, graduation, excluded_image, mask = get_time_data()

    cur_time = times[cur_image]
    time_unit = time_units["time unit"]
    inv_time_unit = time_unit + "¯¹"
    inv_time_unit_TeX = time_unit + r"$^{-1}$"
    dRdt_unit = "%s.%s"%(length_unit, inv_time_unit)
    dRdt_unit_TeX = "%s.%s"%(length_unit, inv_time_unit_TeX)
    dCdt_unit = "%s.%s"%(inv_length_unit, inv_time_unit)
    dCdt_unit_TeX = "%s.%s"%(inv_length_unit, inv_time_unit_TeX)

    # If the steady-state image has to be excluded from time series
    # (for instance because it has been taken a very long time after other images)
    if excluded_image is not None:
        times = times[mask]
        s = s[mask]
        C = C[mask]
        R = R[mask]
        angles = angles[mask]

    times_resampled = linspace(times[0], times[-1], 200)

    C_mean, R_mean = C.mean(axis=1), R.mean(axis=1)  # space average

    # Create Tkinter top window
    top_knots = Tk.Toplevel(master=root)
    organ_name = h5store.get_tiges_names(hdf5_file, tige_hdf_id)
    start_title = _("Choose the number of knots in splines") + " " + strings["for organ"]
    top_knots.title(start_title + " %s"%(organ_name))

    # Create the figure
    fig_knots = plt.figure(figsize=(8, 7))

    # a tk.DrawingArea
    canvas = FigureCanvasTkAgg(fig_knots, master=top_knots)

    try:
        canvas.draw()  # Python 3
    except:
        canvas.show()  # Python 2

    canvas.get_tk_widget().grid(row=0, column=0, sticky=Tk.W+Tk.E+Tk.N+Tk.S)

    toolbar_frame = Tk.Frame(top_knots)
    toolbar_frame.grid(row=1, column=0, sticky=Tk.W+Tk.E)
    toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
    toolbar.update()

    grid = plt.GridSpec(4, 1)

    axR = fig_knots.add_subplot(grid[0, 0])
    axR.plot(times, R_mean, 'b+', lw=2, label="raw data")
    plot_R_spline, = axR.plot([], [], 'k-', lw=2, label="spline smoothing")
    axR.legend()
    axR.grid(True)
    axR.xaxis.set_major_locator(MultipleLocator(graduation))
    axR.set_ylabel(strings["radius"] + r" (%s)"%length_unit)

    axdR = fig_knots.add_subplot(grid[1, 0], sharex=axR)
    plot_dRdt, = axdR.plot([], [], 'k-', lw=2, label="spline derivative")
    axdR.legend()
    axdR.grid(True)
    axdR.xaxis.set_major_locator(MultipleLocator(graduation))
    axdR.set_ylabel("dR/dt " + r"(%s)"%dRdt_unit_TeX)

    axC = fig_knots.add_subplot(grid[2, 0], sharex=axR)
    axC.plot(times, C_mean, 'b+', lw=2, label="raw data")
    plot_C_spline, = axC.plot([], [], 'k-', lw=2, label="spline smoothing")
    axC.legend()
    axC.grid(True)
    axC.xaxis.set_major_locator(MultipleLocator(graduation))
    axC.set_ylabel(strings["curvature"] + r" (%s)"%inv_length_unit)

    axdC = fig_knots.add_subplot(grid[3, 0], sharex=axR)
    plot_dCdt, = axdC.plot([], [], 'k-', lw=2, label="spline derivative")
    axdC.legend()
    axdC.grid(True)
    axdC.xaxis.set_major_locator(MultipleLocator(graduation))
    axdC.set_ylabel("dC/dt " + r"(%s)"%dCdt_unit_TeX)

    grid.tight_layout(fig_knots)

    def on_nb_knots_changed(var_name, var_index, operation):
        nb_knots = tk_nb_knots.get()
        inner_knots_on_unit_segment = linspace(0, 1, nb_knots+2)[1:-1]
        inner_knots = quantile(times, inner_knots_on_unit_segment)
        # compute spline parameters
        tck_R = interpolate.splrep(times, R_mean, t=inner_knots, k=3)
        tck_C = interpolate.splrep(times, C_mean, t=inner_knots, k=3)

        # compute and draw splinea
        R_mean_fitted = interpolate.splev(times_resampled, tck_R)
        plot_R_spline.set_data(times_resampled, R_mean_fitted)
        C_mean_fitted = interpolate.splev(times_resampled, tck_C)
        plot_C_spline.set_data(times_resampled, C_mean_fitted)

        # time derivatives
        dRdt = gradient(R_mean_fitted, times_resampled)
        plot_dRdt.set_data(times_resampled, dRdt)
        dCdt = gradient(C_mean_fitted, times_resampled)
        plot_dCdt.set_data(times_resampled, dCdt)

        axdR.relim()
        axdR.autoscale_view(True, True, True)
        axdC.relim()
        axdC.autoscale_view(True, True, True)

        fig_knots.canvas.draw()

    def save_and_close():
        h5store.save_number_of_knots_in_time_splines(
                hdf5_file, tige_hdf_id, tk_nb_knots.get())
        top_knots.destroy()
        top_knots.update()
        plt.close(fig_knots)

    button_frame = Tk.Frame(top_knots)
    button_frame.grid(row=2, column=0, sticky=Tk.W+Tk.E)

    tk_nb_knots = Tk.IntVar()
    nb_knots = h5store.get_number_of_knots_in_time_splines(hdf5_file, tige_hdf_id)
    tk_nb_knots.set(nb_knots)
    tk_nb_knots.trace_add('write', on_nb_knots_changed)

    on_nb_knots_changed(None, None, None)

    label_knots = Label(
            button_frame,
            text=_("Number of inner knots in splines used for smoothing time series:"))
    label_knots.pack(fill='x', expand=True)

    scale_nb_knots = Tk.Scale(button_frame, from_=0, to=50, resolution=1,
                              variable=tk_nb_knots, orient=Tk.HORIZONTAL)
    scale_nb_knots.pack(fill='x', expand=True)

    button_knots = Tk.Button(button_frame, text="Save and close", command=save_and_close)
    button_knots.pack(fill='x', expand=True)


def find_dict_subkeys(input_dict):
    """"Find keys of a dictionary nested in another dictionary.

    Example
    -------
    data = {"0": {"a":0, "b":1},
            "1": {"a": 10, "b": 12}}

    find_dict_subkeys(data)

    Returns: ["a", "b"]
    """
    dict_keys = []
    for key in list(input_dict):
        if input_dict[key] is not None:
            dict_keys = input_dict[key].keys()
            break

    return dict_keys


def _export_tige_id_mapper_to_csv(summary=True):
    """Export phenotyping data into CSV file."""

    proposed_filename = "Phenotype_gravi_proprio.csv"
    outfileName = filedialog.asksaveasfilename(
            parent=root,
            filetypes=[("Comma Separated Value, csv","*.csv")],
            title=_("Export phenotyping data"),
            initialfile=proposed_filename,
            initialdir=base_dir_path)

    if len(outfileName) > 0:

        # On récupère les données dans le fichier hdf5
        growth_data = h5store.get_postprocessing(hdf5_file, 'growth_data')
        beta_data = h5store.get_postprocessing(hdf5_file, 'beta_data')
        gamma_data = h5store.get_postprocessing(hdf5_file, 'gamma_data')
        B_data = h5store.get_postprocessing(hdf5_file, 'B_data')
        tiges_names = h5store.get_tiges_names(hdf5_file)
        hdf_tiges_id = h5store.get_tiges_indices(hdf5_file)

        # Il faut trouver les clés des données standards pour chaque dico
        growth_keys = find_dict_subkeys(growth_data)
        beta_keys = find_dict_subkeys(beta_data)
        gamma_keys = find_dict_subkeys(gamma_data)
        B_keys = find_dict_subkeys(B_data)

        scale_cmpix = h5store.get_pixelscale(hdf5_file)

        model = interekt.model.get()

        ntiges = len(base_tiges)
        output = pd.DataFrame()
        column_names = []  # to keep column name order
        if summary:
            for i in range(ntiges):
                output_i = OrderedDict()
                output_i['organ_name'] = tiges_names[i]

                hdf_id = hdf_tiges_id[i]

                growth_dict = growth_data.get(hdf_id)
                beta_dict = beta_data.get(hdf_id)
                gamma_dict = gamma_data.get(hdf_id)
                B_dict = B_data.get(hdf_id)

                if model == "AC":
                    if beta_dict is not None and "beta" in beta_dict:
                        beta_unit = str(beta_dict["beta_unit"], "utf8")
                        output_i["beta (%s)"%beta_unit] = beta_dict["beta"]
                        output_i["beta_fit_R2"] = beta_dict["R2"]

                    if gamma_dict is not None and "gamma" in gamma_dict:
                        gamma_unit = str(gamma_dict["gamma_unit"], "utf8")
                        output_i["gamma_(%s)"%gamma_unit] = gamma_dict["gamma"]
                        output_i["gamma_fit_R2"] = gamma_dict["R2"]

                    if growth_dict is not None and "Lgz" in growth_dict:
                        length_unit = str(growth_dict["length_unit"], "utf8")
                        output_i["Lgz (%s)"%length_unit] = growth_dict["Lgz"]

                    if beta_dict is not None and "beta" in beta_dict:
                        output_i["Ainit_(rad)"] = beta_dict["Ainit"]
                        dAdt_unit = str(beta_dict["dAdt_unit"], "utf8")
                        output_i["dAdt_(%s)"%dAdt_unit] = beta_dict["dAdt"]

                if model == "ACE":
                    if beta_dict is not None and "beta_tilde" in beta_dict:
                        output_i["beta_tilde"] = beta_dict["beta_tilde"]
                        output_i["beta_fit_R2"] = beta_dict["R2"]

                    if gamma_dict is not None and "gamma" in gamma_dict:
                        gamma_unit = str(gamma_dict["gamma_unit"], "utf8")
                        output_i["gamma_(%s)"%gamma_unit] = gamma_dict["gamma"]
                        output_i["gamma_fit_R2"] = gamma_dict["R2"]
                        gamma_tilde = gamma_dict.get("gamma_tilde")
                        if gamma_tilde is not None:
                            output_i["gamma_tilde"] = gamma_tilde

                    if B_dict is not None and 'B' in B_dict:
                        B = B_dict["B"]
                        output_i["B"] = B
                        if gamma_dict is None or "gamma_tilde" not in gamma_dict:
                            # Try computing gamma_tilde from B and beta_tilde
                            if beta_dict is not None and "beta_tilde" in beta_dict:
                                beta_tilde = beta_dict["beta_tilde"]
                                radius = beta_dict["radius"]
                                Lgz = growth_dict["Lgz"]
                                output_i["gamma_tilde"] = beta_tilde * Lgz / (B * radius)
                        output_i["Lc"] = B_dict["Lc"]

                    if growth_dict is not None and "dLdt" in growth_dict:
                        dLdt_unit = str(growth_dict["dLdt_unit"], "utf8")
                        output_i["dLdt_(%s)"%dLdt_unit] = growth_dict["dLdt"]
                        if "Lgz" in growth_dict:
                            length_unit = str(growth_dict["length_unit"], "utf8")
                            RER_unit = str(growth_dict["RER_unit"], "utf8")
                            output_i["Lgz_(%s)"%length_unit] = growth_dict["Lgz"]
                            output_i["RER_(%s)"%RER_unit] = growth_dict["RER"]

                    if beta_dict is not None and "beta_tilde" in beta_dict:
                        output_i["radius_(%s)"%length_unit] = beta_dict["radius"]
                        output_i["Ainit_(rad)"] = beta_dict["Ainit"]
                        dAdt_unit = str(beta_dict["dAdt_unit"], "utf8")
                        output_i["dAdt_(%s)"%dAdt_unit] = beta_dict["dAdt"]

                output_i['scale (cm/pix)'] = scale_cmpix

                new_column_names = list(output_i.keys())
                if len(new_column_names) > len(column_names):
                    column_names = new_column_names

                output = output.append(output_i, ignore_index=True)
        else:
            try:
                for i in range(ntiges):
                    output_i = OrderedDict()
                    output_i['scale (cm/pix)'] = scale_cmpix
                    output_i['id_tige'] = hdf_tiges_id[i]
                    output_i['organ_name'] = tiges_names[i]

                    hdf_id = hdf_tiges_id[i]

                    if hdf_id in growth_data:
                        for key in growth_keys:
                            if growth_data[hdf_id] is None:
                                output_i["growth_%s" % key] = None
                            else:
                                output_i["growth_%s" % key] = growth_data[hdf_id][key]

                    if hdf_id in beta_data:
                        for key in beta_keys:
                            if beta_data[hdf_id] is None:
                                output_i["beta_%s" % key] = None
                            else:
                                output_i["beta_%s" % key] = beta_data[hdf_id][key]

                    if hdf_id in gamma_data:
                        for key in gamma_keys:
                            if gamma_data[hdf_id] is None:
                                output_i["gamma_%s" % key] = None
                            else:
                                output_i["gamma_%s" % key] = gamma_data[hdf_id][key]

                    if hdf_id in B_data:
                        for key in B_keys:
                            if B_data[hdf_id] is None:
                                output_i["B_%s" % key] = None
                            else:
                                output_i["B_%s" % key] = B_data[hdf_id][key]

                    new_column_names = list(output_i.keys())
                    if len(new_column_names) > len(column_names):
                        column_names = new_column_names

                    output = output.append(output_i, ignore_index=True)
            except Exception as e:
                    print("Error during data export.\nError (organ %i): %s"%(i, e))

        output = output.reindex(columns=column_names)
        output.to_csv(outfileName, index=False)
        print("Saved to %s"%outfileName)


###############################################################################


class OrganSettingsPopup(Tk.Toplevel):
    """Popup window to display and change the settings of an organ."""
    def __init__(self, parent, controller, organ_index):
        Tk.Toplevel.__init__(self, master=parent)
        self.controller = controller
        self.organ_index = organ_index

        # Inform the view when closed
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # Retrieve current data
        organ_name = self.controller.get_organ_name(self.organ_index)
        offset = self.controller.get_postprocessed_dict('Tiges_seuil_offset',
                                                        organ_index=self.organ_index)
        percent_diam = self.controller.get_postprocessed_dict('Tiges_percent_diam',
                                                              organ_index=self.organ_index)

        start_title = _("Settings for organ")
        self.title(f"{start_title} {organ_name}")

        tk_frame_settings = Tk.Frame(self)

        # Field for changing the name
        Tk.Label(tk_frame_settings, text=_("Organ name:")).pack(fill='x', expand=True)
        self.tk_name = Tk.Entry(tk_frame_settings)
        self.tk_name.insert(0, str(organ_name))
        self.tk_name.pack(fill='x', expand=True)

        # Field for changing the sensitivity threshold offset
        Tk.Label(tk_frame_settings,
                 text=_("Threshold sensitivity:")).pack(fill='x', expand=True)

        self.tk_offset = Tk.DoubleVar()
        if offset is not None:
            self.tk_offset.set(offset)

        tk_scale_offset = Tk.Scale(tk_frame_settings,
                                   from_=-5, to=5, resolution=0.1,
                                   variable=self.tk_offset, orient=Tk.HORIZONTAL)
        tk_scale_offset.pack(fill='x', expand=True)

        # Field for changing the diameter detection range
        Tk.Label(tk_frame_settings,
                 text=_("Diameter detection range:")).pack(fill='x', expand=True)

        self.tk_percent_diam = Tk.DoubleVar()
        if percent_diam is not None:
            self.tk_percent_diam.set(percent_diam)
        else:
            self.tk_percent_diam.set(PERCENT_DIAM_DEFAULT)

        tk_scale_percent_diam = Tk.Scale(tk_frame_settings,
                                         from_=0, to=10, resolution=0.1,
                                         orient=Tk.HORIZONTAL,
                                         variable=self.tk_percent_diam)
        tk_scale_percent_diam.pack(fill='x', expand=True)

        tk_frame_settings.pack(fill='x', expand=True)

        Tk.Button(tk_frame_settings, text=_("Save"),
                  command=self.save_organ_settings).pack(side=Tk.BOTTOM)

    def save_organ_settings(self):
        """Save the new settings in the Model."""
        new_offset = self.tk_offset.get()
        new_percent_diam = self.tk_percent_diam.get()
        try:
            # Save new organ settings
            new_data_dict = {"Tiges_seuil_offset": new_offset,
                             'Tiges_percent_diam': new_percent_diam}
            self.controller.save_organ_data_dict(new_data_dict, self.organ_index)
        except Exception as e:
            print("Failed to update organ settings")
            print(e)

        old_organ_name = self.controller.get_organ_name(self.organ_index)
        new_organ_name = self.tk_name.get()
        if new_organ_name != old_organ_name:
            # Save the new name
            self.controller.save_organ_name(new_organ_name, self.organ_index)
            # Replot organ bases
            self.controller.view.plot_bases(force_redraw=True)

    def on_close(self):
        """Inform the View that the settings popup has been closed."""
        self.controller.view.tk_toplevel_organ_settings = None
        self.destroy()


class TimeSettingsPopup(Tk.Toplevel):
    """Popup window to display and change how image times are defined."""
    def __init__(self, parent, controller):
        Tk.Toplevel.__init__(self, master=parent)
        self.controller = controller

        # Inform the view when closed
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.title(_("Time settings"))

        tk_frame_settings = Tk.Frame(self)

        # The user can choose whether image creation timestamps should be used
        # for setting a time to each image.

        self.tk_use_timestamps = Tk.BooleanVar()
        if self.controller.view.use_photo_times.get():
            self.tk_use_timestamps.set(True)
        else:
            self.tk_use_timestamps.set(False)

        def on_change_use_timestamps(*args):
            """Called when 'tk_use_timestamps' is toggled."""
            use_timestamps = self.tk_use_timestamps.get()
            if use_timestamps:
                if not self.controller.all_images_have_timestamp():
                    # If the user asks to use creation timestamps but not all images
                    # have a creation timestamp, open a warning popup and uncheck the box.
                    messagebox.showerror(
                            _("Timestamps not found"),
                            _("The creation timestmp can not be extracted for all images."))
                    self.tk_use_timestamps.set(False)
                else:
                    # If image timestamps can be used, clear the 'image_time_interval'
                    # entry field.
                    self.entry_image_time_interval.insert(0, '')

        Tk.Checkbutton(
                tk_frame_settings, width=30,
                text=_("Use image creation timestamps"),
                variable=self.tk_use_timestamps,
                command=on_change_use_timestamps,
                onvalue=True, offvalue=False).pack(pady=10)

        # If image creation timestamps are not used or do not exist,
        # the user can enter a fixed time interval between successive images
        # in a dedicated entry field.
        label_text = \
                _("Otherwise, you can enter a fixed time interval between images") \
                + " (" + _("in minutes") + ")"
        Tk.Label(tk_frame_settings, text=label_text).pack()
        self.entry_image_time_interval = Tk.Entry(tk_frame_settings, width=5)
        self.entry_image_time_interval.pack()

        # If possible, fill the field with the image time interval previously entered.
        current_image_time_interval = self.controller.get_image_time_interval()
        if current_image_time_interval is not None:
            self.entry_image_time_interval.insert(0, str(current_image_time_interval))

        tk_frame_settings.pack(fill='x', expand=True)

        # Button for saving the time settings and cloosing the popup window.
        Tk.Button(tk_frame_settings, text=_("Save and close"),
                  command=self.save_time_settings).pack(side=Tk.BOTTOM)

    def save_time_settings(self):
        """Save the new time settings in the Model and close the popup."""

        use_timestamps = self.tk_use_timestamps.get()
        self.controller.view.use_photo_times.set(use_timestamps)

        if use_timestamps:
            # It image timestamps are used, set image time interval to None.
            self.controller.set_image_time_interval(None)
        else:
            # Use the image time interval entered.
            interval = self.entry_image_time_interval.get()
#            print(f"The time interval is {interval}")
            interval = self.controller.make_image_time_interval_valid_or_None(interval)
            if interval is None:  # if the value entered is not an empty string
                # If the user entered an invalid interval, open a warning popup.
                messagebox.showerror(
                        _("Invalid interval"),
                        _("Please enter a valid number for the image time interval."))
                return
            else:
                try:
                    # Save new image time interval
                    self.controller.set_image_time_interval(interval)
                except Exception as e:
                    print("Failed to update time settings")
                    print(e)

        self.on_close()

    def on_close(self):
        """Inform the View that the settings popup has been closed."""
        self.controller.view.tk_toplevel_time_settings = None
        self.destroy()


class TimeSeriesExportPopUp(Tk.Toplevel):
    """
    Popup window to choose how to export the time series of an organ.
    """
    def __init__(self, parent, controller):
        Tk.Toplevel.__init__(self, master=parent)
        self.parent = parent
        self.controller = controller

        # Inform the view when closed
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.title(_("Export average curvature"))
        self.resizable(False, False)

        # ==============================================================
        # 1. Choosing the organ
        # ==============================================================

        organ_frame = LabelFrame(
            self,
            text=self.controller.view.strings["Organ"],
            padding=10
        )
        organ_frame.pack(padx=15, pady=(15, 10), fill="x")

        organ_names = self.controller.get_organ_names()

        # List of organ names, plus the "all organs" option
        self.organ_list = organ_names + [_("all organs")]

        self.organ_var = Tk.StringVar()
        self.organ_var.set(self.organ_list[0])

        organ_combobox = Combobox(
            organ_frame,
            textvariable=self.organ_var,
            values=self.organ_list,
            state="readonly",
            width=30
        )
        organ_combobox.pack(fill="x")

        # ==============================================================
        # 2. Choosing which time series to export
        # ==============================================================

        series_frame = LabelFrame(
            self,
            text=_("Time series to export"),
            padding=10
        )
        series_frame.pack(padx=15, pady=10, fill="x")

        # Variables associated to checkboxes
        self.timestamps = Tk.BooleanVar(value=False)
        self.time = Tk.BooleanVar(value=True)
        self.length = Tk.BooleanVar(value=True)
        self.tip_angle = Tk.BooleanVar(value=True)
        self.mean_radius = Tk.BooleanVar(value=False)
        self.mean_curvature = Tk.BooleanVar(value=False)

        # List of possible time series as checkboxes

        Checkbutton(series_frame,
                    text=_("Photo timestamps"),
                    variable=self.timestamps
                    ).pack(anchor="w")

        Checkbutton(series_frame,
                    text=_("Time since the first image"),
                    variable=self.time
                    ).pack(anchor="w")

        Checkbutton(series_frame,
                    text=_("Organ length"),
                    variable=self.length
                    ).pack(anchor="w")

        Checkbutton(series_frame,
                    text=_("Tip angle"),
                    variable=self.tip_angle
                    ).pack(anchor="w")

        Checkbutton(series_frame,
                    text=_("Mean radius"),
                    variable=self.mean_radius
                    ).pack(anchor="w")

        Checkbutton(series_frame,
                    text=_("Mean curvature"),
                    variable=self.mean_curvature
                    ).pack(anchor="w")

        # ==============================================================
        # 3. Buttons
        # ==============================================================

        buttons_frame = Frame(self)
        buttons_frame.pack(
            padx=15,
            pady=(5, 15),
            fill="x"
        )

        Button(
            buttons_frame,
            text=_("Close"),
            command=self.on_close
        ).pack(side="right")

        Button(
            buttons_frame,
            text=_("Export"),
            command=self.export
        ).pack(side="right", padx=(0, 8))

    # ==============================================================
    # Export method
    # ==============================================================

    def export(self):
        """
        Call the Model's 'export_time_series' method with the
        adequate arguments.
        """
        #print("'export' called")
        organ_name = self.organ_var.get()
        if organ_name == self.organ_list[-1]:
            # If the user chose "all organs"
            organ_names = self.controller.get_organ_names()
        else:
            # If a specific organ was selected
            organ_names = [organ_name]

        series_list = []

        if self.timestamps.get():
            series_list.append("timestamp")
        if self.time.get():
            series_list.append("time")
        if self.length.get():
            series_list.append("length")
        if self.tip_angle.get():
            series_list.append("tip_angle")
        if self.mean_radius.get():
            series_list.append("mean_radius")
        if self.mean_curvature.get():
            series_list.append("mean_curvature")

        if not series_list:
            messagebox.showerror(
                _("No series selected"),
                _("Please select at least one time series."))
            return

        if len(organ_names) == 1:
            # if there is only one organ to export, the user chooses a fike

            organ_name = organ_names[0]
            proposed_file_name = f"time_series_for_organ_{organ_name}.csv"

            file_name = filedialog.asksaveasfilename(
                parent=self.parent,
                filetypes=[("Comma Separated Value, csv","*.csv")],
                title=_("Export time series") + " " + _("for organ") + f" {organ_name}",
                initialfile=proposed_file_name,
                initialdir=self.controller.view.default_export_folder
            )

            self.lift()

            if not file_name:
                return

            self.controller.view.default_export_folder = os.path.dirname(file_name)

            self.controller.export_time_series(
                file_name=file_name,
                organ_name=organ_name,
                series_list=series_list
            )

        elif len(organ_names) > 1:
            # if there are several organs to export, the user chooses a directory
            # in which files will be saved (one file per organ)

            # Ask for a directory where to save all files
            dir_name = filedialog.askdirectory(
                parent=self.parent,
                title=_("Choose a directory for exporting time series"),
                initialdir=self.controller.view.default_export_folder
                )

            self.lift()

            if not dir_name:
                return

            self.controller.view.default_export_folder = dir_name

            for organ_name in organ_names:

                file_name = dir_name + f"/time_series_for_organ_{organ_name}.csv"
                self.controller.export_time_series(
                    file_name=file_name,
                    organ_name=organ_name,
                    series_list=series_list
                )

    def on_close(self):
        """Inform the View that the export popup has been closed."""
        self.controller.view.tk_toplevel_export_time_series = None
        self.destroy()

class AverageCurvatureExportPopup(Tk.Toplevel):
    """
    Popup window to choose how to export the average curvature of an
    organ, over time and over a given zone.
    """
    def __init__(self, parent, controller):
        Tk.Toplevel.__init__(self, master=parent)
        self.parent = parent
        self.controller = controller

        # Inform the view when closed
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.title(_("Export average curvature"))
        self.resizable(False, False)

        # ==============================================================
        # 1. Choosing the organ
        # ==============================================================

        organ_frame = LabelFrame(
            self,
            text=self.controller.view.strings["Organ"],
            padding=10
        )
        organ_frame.pack(padx=15, pady=(15, 10), fill="x")

        organ_names = self.controller.get_organ_names()

        # List of organ names, plus the "all organs" option
        self.organ_list = organ_names + [_("all organs")]

        self.organ_var = Tk.StringVar()
        self.organ_var.set(self.organ_list[0])

        organ_combobox = Combobox(
            organ_frame,
            textvariable=self.organ_var,
            values=self.organ_list,
            state="readonly",
            width=30
        )
        organ_combobox.pack(fill="x")

        # ==============================================================
        # 2. Choosing the domain over which the curvature is averaged
        #
        # There are three valid options:
        #     * 'whole_organ'
        #     * 'growth_zone'
        #     * 'manually_defined'
        # ==============================================================

        options_frame = LabelFrame(
            self,
            text=_("Averaging zone"),
            padding=10
        )
        options_frame.pack(padx=15, pady=10, fill="x")

        self.averaging_option = Tk.StringVar(value="whole_organ")
        # If possible, set the option previously selected.
        current_option = self.controller.get_curvature_averaging_zone_option()
        if current_option is not None:
            self.averaging_option.set(current_option)

        Radiobutton(
            options_frame,
            text=_("Whole organ"),
            variable=self.averaging_option,
            value="whole_organ"
        ).pack(anchor="w", pady=3)

        Radiobutton(
            options_frame,
            text=_("Growth zone"),
            variable=self.averaging_option,
            value="growth_zone"
        ).pack(anchor="w", pady=3)

        Radiobutton(
            options_frame,
            text=_("Manually defined"),
            variable=self.averaging_option,
            value="manually_defined"
        ).pack(anchor="w", pady=3)

        # ==============================================================
        # 3. Limits of the manually-defined averaging zone
        # ==============================================================

        length_unit = _("pixels")
        scale_cmpix = self.controller.get_scale_cmpix()
        if scale_cmpix is not None:
            length_unit = "cm"

        values_frame = Frame(options_frame)
        values_frame.pack(fill="x", padx=20, pady=(8, 0))

        Label(
            values_frame,
            text=_("Start") + " (" + _("distance from tip, in") + f" {length_unit})"
        ).grid(row=0, column=0, sticky="w", padx=(0, 5), pady=3)

        self.start, self.end = Tk.StringVar(), Tk.StringVar()

        # If possible, set the bounds previously entered.
        current_start, current_end = self.controller.get_curvature_averaging_zone_bounds()
        if current_start is not None and current_end is not None:
            self.start.set(current_start)
            self.end.set(current_end)

        start_entry = Entry(
            values_frame,
            textvariable=self.start,
            width=12,
            state="disabled"
        )
        start_entry.grid(row=0, column=1, pady=3)

        Label(
            values_frame,
            text=_("End") + " (" + _("distance from tip, in") + f" {length_unit})"
        ).grid(row=1, column=0, sticky="w", padx=(0, 5), pady=3)

        end_entry = Entry(
            values_frame,
            textvariable=self.end,
            width=12,
            state="disabled"
        )
        end_entry.grid(row=1, column=1, pady=3)

        # ==============================================================
        # 4. Activation/deactivation of numerical entries
        # ==============================================================

        def update_entries(*args):
            option = self.averaging_option.get()
            try:
                option = ast.literal_eval(option).decode("utf-8")
            except ValueError:
                # print("ValueError when decoding option.")
                pass
            if option == "manually_defined":
                start_entry.config(state="normal")
                end_entry.config(state="normal")
            else:
                start_entry.config(state="disabled")
                end_entry.config(state="disabled")

        self.averaging_option.trace_add("write", update_entries)

        # Initialize the entry state
        update_entries()

        # ==============================================================
        # 5. Buttons
        # ==============================================================

        buttons_frame = Frame(self)
        buttons_frame.pack(
            padx=15,
            pady=(5, 15),
            fill="x"
        )

        Button(
            buttons_frame,
            text=_("Close"),
            command=self.on_close
        ).pack(side="right")

        Button(
            buttons_frame,
            text=_("Export"),
            command=self.export
        ).pack(side="right", padx=(0, 8))

    # ==============================================================
    # Export method
    # ==============================================================

    def export(self):
        """
        Call the Model's 'export_average_curvature' method with the
        adequate arguments.
        """
        #print("'export' called")
        organ_name = self.organ_var.get()
        if organ_name == self.organ_list[-1]:
            # If the user chose "all organs"
            organ_names = self.controller.get_organ_names()
        else:
            # If a specific organ was selected
            organ_names = [organ_name]

        option = self.averaging_option.get()

        try:
            option = ast.literal_eval(option).decode("utf-8")
        except ValueError:
            pass

        # Save option
        self.controller.set_curvature_averaging_zone_option(option)

        start, end = None, None
        if option == "growth_zone":
            # Check whether the length of the growth zone
            # has been estimated for all organs to export.
            for organ_name in organ_names:
                growth_data = self.controller.get_postprocessed_dict(
                    'growth_data', organ_name=organ_name)
                try:
                    Lgz = growth_data["Lgz"]
                except:
                    msg = _("The growth length has not been estimated") + " " \
                        + _("for organ") + f" {organ_name}."
                    messagebox.showerror(
                        self.controller.view.strings["Missing data"], msg)
                    return

        elif option == "manually_defined":
            try:
                start = float(self.start.get().replace(',', '.'))
                end = float(self.end.get().replace(',', '.'))
            except ValueError:
                messagebox.showerror(
                    _("Error"),
                    _("Please enter numerical values.")
                )
                return

            if start >= end:
                messagebox.showerror(
                    _("Error"),
                    _("The start value has to be greater than the end value.")
                )
                return

            # Save bounds
            self.controller.set_curvature_averaging_zone_bounds(start, end)

        proposed_file_name = "average_curvature_for_organ"
        for organ_name in organ_names:
            proposed_file_name += "_" + organ_name
        proposed_file_name += ".csv"

        file_name = filedialog.asksaveasfilename(
                parent=self.parent,
                filetypes=[("Comma Separated Value, csv","*.csv")],
                title=_("Export average curvature"),
                initialfile=proposed_file_name,
                initialdir=self.controller.view.default_export_folder)

        self.lift()

        if not file_name:
            return

        self.controller.view.default_export_folder = os.path.dirname(file_name)

        self.controller.export_average_curvature(
            file_name=file_name,
            organ_names=organ_names,
            option=option,
            start=start,
            end=end
        )

    def on_close(self):
        """Inform the View that the export popup has been closed."""
        self.controller.view.tk_toplevel_export_average_curvature = None
        self.destroy()


###############################################################################

################################# View class ##################################

class View():

    def __init__(self, parent, version=None):
        self.parent = parent
        self.parent.style = Style()
        self.parent.style.theme_use("clam")
        title = "Interekt — " + _("version") + " %s"%(version)
        self.parent.wm_title(title)
        print(title)

        self.controller = None

        self.strings = dict()  # strings for the user interface, with gettext
        self.set_string_variables()

        self.cur_image = None  # index of the currently displayed image
        self.cur_organ = None  # index of the currently selected organ

        # Default folder from which data should be loaded
        self.default_data_folder = None

        # Default folder in which data should be exported
        self.default_export_folder = None

        ####### Attributes for handling click and key events #######

        self.nb_clicks = 0      # number of clicks alread done
        self.add_base = False   # in the process of adding a base
        self.add_mark = False   # in the process of adding a mark

        self.new_base = None    # organ base which is currently defined
        self.new_mark = None    # organ mark which is currently defined
        self.marks = []         # list of marks

        ############################################################

        ###### Attributes for setting the scale (pixel-to-cm) ######

        self.pixel_distance = None
        self.cm_distance = None
        self.add_dist_draw = False
        self.plt_measure = None

        ############################################################

        ########## Objects and texts related to the plot ###########

        self.image_object = None

        self.organ_plot_objects = []
        self.organ_spline_plot_objects = []

        self.organ_colors = []

        # Organ bases
        self.base_plot_objects = []
        self.base_arrows = []
        self.base_texts = []

        # Marks on organs
        self.mark_plot_objects = []
        self.mark_texts = []

        # Current scale factor to know which image resolution is currently used
        # and set the image xlims and ylims accordingly.
        self.current_scale_factor = 1

        #############################################################
        ####################### Export menu #########################
        #############################################################

        #TOP MENU BAR
        menubar = Tk.Menu(self.parent)

        # Export menu
        exportmenu = Tk.Menu(menubar, tearoff=0)

        exportmenu.add_command(
                label=_("Average time series"),
                command=self.show_export_time_series)

        # Tkinter top-level windows for exporting time series
        self.tk_toplevel_export_time_series = None

        exportmenu.add_command(
                label=_("Global time series + skeletons"),
                command=_export_time_series_and_skeletons_to_csv)

        exportmenu.add_command(
                label=_("Average curvature"),
                command=self.show_export_average_curvature)

        # Tkinter top-level windows for exporting average curvature
        self.tk_toplevel_export_average_curvature = None

        exportmenu.add_command(
                label=_("Curvature heatmaps"),
                command=self.export_curvature_heatmaps)

        exportmenu.add_command(
                label=_("Phenotype (graviception, proprioception)"),
                command=_export_tige_id_mapper_to_csv)

        menubar.add_cascade(label=_("Export"), menu=exportmenu)

        # Plot menu
        plotmenu = Tk.Menu(menubar, tearoff=0)
        plotmenu.add_command(label=_("Time series"), command=plot_moyenne)
        menubar.add_cascade(label=_("Plots"), menu=plotmenu)

        # Options menu
        options_menu = Tk.Menu(menubar)

        # Tkinter objects for handling the image list
        self.tk_image_list = None
        self.tk_toplevel_image_list = None

        # Tkinter top-level windows
        self.tk_toplevel_time_settings = None
        self.tk_toplevel_scale_settings = None
        self.tk_toplevel_organ_settings = None  #TODO  one window per organ
        self.tk_toplevel_detection_step_setting = None

        # Menu item to open a popup window for time settings
        options_menu.add_command(label=_("Time settings"),
                                 command=self.show_time_settings)

        # If photo creation times (possibly) extracted from EXIFS data
        # should be used
        self.use_photo_times = Tk.BooleanVar()
        self.use_photo_times.set(True)
#        options_menu.add_checkbutton(label=_("Use photo timestamp"),
#                onvalue=True, offvalue=False, variable=self.use_photo_times)

        # If we want to keep angles between 0 and 360 degrees
        self.angle_0_360 = Tk.BooleanVar()
        self.angle_0_360.set(False)

        def on_change_angle_0_360(*args):
            """Called when 'angle_0_360' is toggled.

            Recompute data based on the new setting.
            """
            # The Controller will set the new value in the Model,
            # and all organ data will be recomputed.
            self.controller.set_angle_0_360(self.angle_0_360.get())

        # Tkinter callback for 'angle_0_360'
        self.angle_0_360.trace_add('write', on_change_angle_0_360)

        # In the GUI, add a clickable toggle button for changing the value of
        # 'angle_0_360'
        options_menu.add_checkbutton(label=_("Angle modulo 360 (0->360)"),
                onvalue=True, offvalue=False, variable=self.angle_0_360)

        #check_black = Tk.BooleanVar()
        #check_black.set(False)
        #options_menu.add_checkbutton(label="Photos noires (<5Mo)", onvalue=True, offvalue=False, variable=check_black)
        # options_menu.add_command(label="Test detection", command=test_detection) # TODO: BUG WITH THREAD

        # If we want to smooth skeletons with splines
        self.spline_smoothing = Tk.BooleanVar()
        self.spline_smoothing.set(False)

        def on_change_spline_smoothing(*args):
            """Called when 'spline_smoothing' is toggled.

            Recompute data based on the new setting, then add or remove the splines from
            the axis.
            """
            # The Controller will set the new value in the Model,
            # and all organ data will be recomputed.
            self.controller.set_spline_smoothing(self.spline_smoothing.get())
            if any(self.organ_spline_plot_objects):  # if splines were plotted
                # Loop over plotted splines te remove them from the axis
                for i, obj in enumerate(self.organ_spline_plot_objects):
                    if obj is not None:
                        self.organ_spline_plot_objects[i] = None
                        obj.remove()
                # Update the canvas
                self.canvas.draw()
            else:  # if no spline was plotted, plot them
                self.plot_image(self.cur_image, keep_zoom=True)

        # Tkinter callback for 'spline_smoothing'
        self.spline_smoothing.trace_add('write', on_change_spline_smoothing)

        # In the GUI, add a clickable toggle button for changing the value of
        # 'spline_smoothing'
        options_menu.add_checkbutton(label=_("Smooth skeletons with splines"),
                onvalue=True, offvalue=False, variable=self.spline_smoothing)

        # If the organs are roots
        self.is_root = Tk.BooleanVar()
        self.is_root.set(False)

        def on_change_is_root(*args):
            """Called when 'is_root' is toggled."""
            # The Controller will set the new value in the Model,
            # and all organ data will be recomputed.
            self.controller.set_is_root(self.is_root.get())

        # Tkinter callback for 'is_root'
        self.is_root.trace_add('write', on_change_spline_smoothing)

        # In the GUI, add a clickable toggle button for changing the value of
        # 'is_root'
        options_menu.add_checkbutton(label=_("Root"),
                onvalue=True, offvalue=False, variable=self.is_root)

        # Set the scale
        options_menu.add_command(label=_("Scale"),
                                 command=self.show_interactive_scale_settings)

        # Set the space step for skeleton detection process
        # TODO create the popupo window for setting the detection step
        options_menu.add_command(label=_("Stepsize for skeleton detection"),
                                 command=self.show_detection_step_setting)

        # If we want to select an image as steady state
        self.steady_state_image = None  # number of the image at steady state
        self.exclude_steady_state_from_time_series = Tk.BooleanVar()
        self.exclude_steady_state_from_time_series.set(False)
        options_menu.add_command(
                label=_("Select steady-state image"),
                command=select_steady_state_image)

        #TODO: Pour trier ou non les photos
        #sort_photo_num = Tk.BooleanVar()
        #sort_photo_num.set(True)
        #options_menu.add_checkbutton(label="Sort pictures", onvalue=True, offvalue=False, variable=sort_photo_num)

        menubar.add_cascade(label=_('Options'), menu=options_menu)

        # Menu for choosing the model to use
        model_menu = Tk.Menu(menubar)
        self.model = Tk.StringVar()
        self.model.set("No model")

        model_menu.add_radiobutton(label=_('No model'), variable=self.model,
                                   value="No model")

        model_menu.add_radiobutton(label=_('Linear growth'), variable=self.model,
                                   value="Linear growth")

        model_menu.add_radiobutton(label='AC', variable=self.model,
                                   value="AC")

        model_menu.add_radiobutton(label='ACĖ', variable=self.model,
                                   value="ACE")

#         model_menu.add_radiobutton(label='ACα', variable=self.model,
#                                    value="ACalpha")

        menubar.add_cascade(label=_('Model'), menu=model_menu)

        #Display the menu
        self.parent.config(menu=menubar)
        self.parent.columnconfigure(1, weight=1, minsize=600)
        self.parent.rowconfigure(1, weight=1)

        # Menu bar
        buttonFrame = Frame(master=self.parent)
        buttonFrame.grid(row=0, column=0, sticky=Tk.W)
        self.button_ouvrir = Button(
                master=buttonFrame, text=_("Open"), command=self.open_files)
        self.button_listimages = Button(
                master=buttonFrame, text=_("Image list"),
                command=self.show_image_list, state=Tk.DISABLED)
        self.button_add_base = Button(
                master=buttonFrame, text=_("Add a base"),
                command=self.on_add_base_clicked, state=Tk.DISABLED)
        self.button_suppr_all_tiges = Button(
                master=buttonFrame, text=_("Suppress all bases"),
                command=self.remove_all_organs, state=Tk.DISABLED)
        self.button_traiter = Button(
                master=buttonFrame, text=_('Process'),
                command=self.launch_process, state=Tk.DISABLED)
        self.button_addmark = Button(
                master=buttonFrame, text=_("Add a mark"),
                command=self._addmark, state=Tk.DISABLED)
        self.button_suppr_all_marks = Button(
                master=buttonFrame, text=_("Suppress all marks"),
                command=self._suppr_all_marks, state=Tk.DISABLED)

        # Place buttons on the upper part of the main window, using a grid
        self.button_ouvrir.grid(row=0, column=0)
        self.button_listimages.grid(row=0, column=1)
        self.button_add_base.grid(row=0, column=2)
        self.button_suppr_all_tiges.grid(row=0, column=3)
        self.button_traiter.grid(row=0, column=4)
        self.button_addmark.grid(row=0, column=5)
        self.button_suppr_all_marks.grid(row=0, column=6)

        # Progress bar for showing progress of data processing
        self.progress_bar = Progressbar(master=self.parent, mode='determinate')

        # The previous step in image processing has to be store for updating the progress
        # bar
        self.previous_step = 0

        # Place the progress bar at the bottom of the main window
        self.progress_bar.grid(row=2, columnspan=2, sticky=Tk.E+Tk.W)

        #Floating menu (pour afficher des infos pour une tige)
        self.floatmenu = Tk.Menu(self.parent, tearoff=0)

        #floatmenu.add_command(label="Inverser la base", command=_reverse_tige)

        self.floatmenu.add_command(label=_("Time series") + " — " +
                                          _("Tip angle and length"),
                                   command=show_time_series)

        self.floatmenu.add_command(label=_("Time series") + " — " +
                                          _("Mean radius and curvature"),
                                   command=show_mean_radius_and_curvature)

        self.floatmenu.add_command(label=self.strings["Spatiotemporal heatmaps"],
                                   command=show_heatmaps)

        self.floatmenu.add_command(label=_("Angles and curvatures"),
                                   command=show_angle_and_curvature)

        self.floatmenu.add_separator()

        self.floatmenu.add_command(label=_("Settings"),
                                   command=self.show_organ_settings)

        self.floatmenu.add_command(label=_("Suppress the base"),
                                   command=self.remove_organ)

        self.floatmenuisopen = False

        #button_export.pack(side=Tk.LEFT)
        #figsize=(10,8)
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)

        # a tk.DrawingArea
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.parent)
        try:
            self.canvas.draw()  # Python 3
        except:
            self.canvas.show()  # Python 2
        #canvas.get_tk_widget().pack(side=Tk.BOTTOM, fill=Tk.BOTH, expand=1)
        self.canvas.get_tk_widget().grid(row=1, columnspan=2, sticky=Tk.W+Tk.E+Tk.N+Tk.S)
        tbar_frame = Tk.Frame(self.parent)
        tbar_frame.grid(row=0, column=1, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, tbar_frame)
        self.toolbar.update()
        #canvas._tkcanvas.pack(side=Tk.BOTTOM, fill=Tk.BOTH, expand=1)

        # La variable globale update_imgid permet de stocker le after de
        # tkinter qui met a jour la figure en fullresolution et de pouvoir
        # l'annuler si on change l'image trop vite.
        self.update_imgid = None

        # Connxion de fonctions retours au canvas matplotlib
        cidkey = self.canvas.mpl_connect('key_press_event', self.on_key_event)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('pick_event', self.on_pick)
        self.canvas.mpl_connect("motion_notify_event", self.on_mousemove)


    def set_controller(self, controller):
        """
        Set the Controller of the Model-View-Controller design pattern.
        """
        self.controller = controller
        # Set up the plotting zone
        self.plot_image(self.cur_image)
        self.canvas._tkcanvas.config(cursor='cross')


    def set_string_variables(self):
        # Text strings to be translated
        self.strings["organ"] = _("organ")
        self.strings["Organ"] = _("Organ")
        self.strings["for organ"] = _("for organ")
        self.strings["image"] = _("image")
        self.strings["The image"] = _("The image")
        self.strings["image number"] = _("image number")
        self.strings["photo"] = _("photo")
        self.strings["photo number"] = _("photo number")
        self.strings["time"] = _("time")
        self.strings["Time"] = _("Time")
        self.strings["min"] = _("min")
        self.strings["days"] = _("days")
        self.strings["hours"] = _("hours")
        self.strings["mark"] = _("mark")
        self.strings["length"] = _("length")
        self.strings["s"] = _("curvilinear abscissa")
        self.strings["radius"] = _("radius")
        self.strings["angle"] = _("angle")
        self.strings["tip angle"] = _("tip angle")
        self.strings["degree"] = _("(deg)")
        self.strings["curvature"] = _("curvature")
        self.strings["Spatiotemporal heatmaps"] = _("Spatiotemporal heatmaps")
        self.strings["growth length"] = _("growth length")
        self.strings["residuals"] = _("residuals")
        self.strings["initial"] = _("initial")
        self.strings["Missing data"] = _("Missing data")
        self.strings["Unit mismatch"] = _("Unit mismatch")


    def update_button_states(self):
        """ Change the state of buttons in the GUI based on the current data."""

        if self.controller.get_number_of_marks() > 0:
            self.button_suppr_all_marks.config(state=Tk.NORMAL)
        else:
            self.button_suppr_all_marks.config(state=Tk.DISABLED)

        if self.controller.get_number_of_organs() > 0:
            for bt in [self.button_suppr_all_tiges,
                       self.button_traiter,
                       self.button_addmark]:
                bt.config(state=Tk.NORMAL)
        else:
            for bt in [self.button_suppr_all_tiges,
                       self.button_traiter,
                       self.button_addmark]:
                bt.config(state=Tk.DISABLED)

        if self.controller.get_number_of_images() > 0:
            for bt in [self.button_add_base, self.button_listimages]:
                bt.config(state=Tk.NORMAL)
        else:
            for bt in [self.button_add_base,
                       self.button_suppr_all_tiges,
                       self.button_traiter,
                       self.button_addmark,
                       self.button_listimages]:
                bt.config(state=Tk.DISABLED)


    def update_floatmenu(self, line_type):
        """Set the available items in floatmenu depending on the context.

        The method is called when a tige or a base has been picked, just before the
        floating menu pops up. It populates the floating menu associated with a tige with
        the actions which are possible given the model chosen and the values already
        estimated.

        Parameter:
        - line_type: type of the clicked line ('skeleton' or 'base')
        """
        self.floatmenu.delete(0, "end")  # reset the floating menu
        if line_type == "skeleton":
            self.floatmenu.add_command(label=_("Time series") + " — " +
                                              _("Tip angle and length"),
                                       command=show_time_series)
            self.floatmenu.add_command(label=_("Time series") + " — " +
                                              _("Mean radius and curvature"),
                                       command=show_mean_radius_and_curvature)
            self.floatmenu.add_command(label=self.strings["Spatiotemporal heatmaps"],
                                       command=show_heatmaps)
            self.floatmenu.add_command(label=_("Angles and curvatures"),
                                       command=show_angle_and_curvature)
            self.floatmenu.add_separator()

            growth_data = self.controller.get_postprocessed_dict(
                    'growth_data', organ_index=self.cur_organ)

            model = self.model.get()

            if model == "AC":
                self.floatmenu.add_command(label=_("Estimate growth length"),
                                           command=show_growth_length)
                # Estimation of beta and gamma according to the AC model
                if growth_data is not None and growth_data.get("Lgz") is not None:
                    self.floatmenu.add_command(label=_("Estimate β (beta)"),
                                               command=show_beta)
                self.floatmenu.add_command(label=_("Estimate γ (gamma)"),
                                           command=show_gamma)
                if growth_data is not None and growth_data.get("Lgz") is not None:
                    self.floatmenu.add_command(label=_("Estimate B"),
                                               command=show_B)
                self.floatmenu.add_separator()

            if model == "Linear growth" or model == "ACE":
                # Estimation of the growth rate and the growth length
                self.floatmenu.add_command(label=_("Estimate growth rate"),
                                           command=show_growth_rate)
                if growth_data is not None and growth_data.get("dLdt") is not None:
                    # The growth rate has to be estimated before the growth length
                    self.floatmenu.add_command(label=_("Estimate growth length"),
                                               command=show_growth_length)
                self.floatmenu.add_separator()

            if (model == "ACE" and growth_data is not None
                    and growth_data.get("dLdt") is not None):
                # Estimation of beta tilde and gamma tilde
                # The growth rate has to be estimated before beta tilde
                self.floatmenu.add_command(label=_("Estimate β̃ (beta tilde)"),
                                           command=show_beta)
                if growth_data.get("Lgz") is not None:
                    # The growth length has to be estimated before gammatilde
                    self.floatmenu.add_command(label=_("Estimate γ̃ (gamma tilde)"),
                                               command=show_gamma)
                    self.floatmenu.add_command(label=_("Estimate B"),
                                               command=show_B)
                self.floatmenu.add_separator()

            if model == "ACalpha":
                # Choose the number of inner knots for spline smoothing of mean radius and
                # curvature
                self.floatmenu.add_command(label=_("Number of knots for time splines"),
                                           command=choose_number_of_knots_for_time_splines)
                # Estimation of the differential maturation strains Delta alpha(t)
                self.floatmenu.add_command(label=_("Estimate Δα(t) (Delta alpha)"),
                                           command=show_Delta_alpha)
                self.floatmenu.add_separator()

            # Add the command for removing points from the end of the skeleton
            self.floatmenu.add_command(label=_("Remove end points"),
                                       command=choose_points_to_remove)

        # In all cases, add the base commands
        self.floatmenu.add_command(label=_("Settings"),
                                   command=self.show_organ_settings)
        self.floatmenu.add_command(label=_("Suppress the base"),
                                   command=self.remove_organ)


    def popup(self):
        """Display the popup menu."""
        try:
            self.floatmenu.tk_popup(int(self.parent.winfo_pointerx()),
                                    int(self.parent.winfo_pointery()))
            self.floatmenuisopen = True
        finally:
            # make sure to release the grab (Tk 8.0a1 only)
            self.floatmenu.grab_release()


    def on_key_event(self, event):
        print('you pressed %s'%event.key)
        key_press_handler(event, self.canvas, self.toolbar)

        if event.key == '+':
            self.add_base = True
            self.nb_clicks = 0

        if event.key == 'right':
            if self.cur_image + 1 < self.controller.get_number_of_images():
                self.plot_image(self.cur_image + 1, keep_zoom=True)

        if event.key == 'left':
            if self.cur_image > 0:
                self.plot_image(self.cur_image - 1, keep_zoom=True)

        if event.key == 'escape':
            # Cancel add_base
            if self.add_base:
                self.add_base = False
                if self.nb_clicks == 1:
                    self.nb_clicks = 0
                    self.new_base = None
                self.plot_image(self.cur_image, keep_zoom=True)
                self.update_button_states()
            # Cancel add_mark
            elif self.add_mark:
                self.add_mark = False
                if self.nb_clicks == 1:
                    self.nb_clicks = 0
                    self.new_mark = None
                self.plot_image(self.cur_image, keep_zoom=True)
                self.update_button_states()


    def on_add_base_clicked(self):
        """Activates the creation of a new organ by defining a base."""
        self.add_base = True
        self.nb_clicks = 0
        self.update_button_states()


    def on_click(self, event):
        # Restore focus on the current canvas
        self.restore_focus()

        if event.button == 1:
            # Manage how to add an organ
            if self.add_base:
                x, y = event.xdata, event.ydata
                if x != None and y != None:
                    # Retrieve the current image resolution
                    scale = self.current_scale_factor
                    xy_scaled = [x*scale, y*scale]
                    if self.nb_clicks == 0:
                        # Create the first end of the new base
                        self.new_base = [xy_scaled]
                        self.nb_clicks += 1
                        self.ax.plot(x, y, 'r+')
                        self.canvas.draw()
                    else:
                        # Create the second end of the new base
                        self.new_base.append(xy_scaled)

                        # Create and store the new organ
                        self.controller.create_new_organ(self.new_base)

                        # Reset attributes
                        self.new_base = None
                        self.add_base = False
                        self.nb_clicks = 0

                        # Reset plot-related objects
                        self.set_plot_objects()

                        # Plot the bases
                        self.plot_bases(force_redraw=True)

                    self.update_button_states()

            elif self.add_mark:
                x, y = event.xdata, event.ydata
                if x != None and y != None:
                    # On récupère la résolution de l'image affiché
                    xy_scaled = self.current_scale_factor * array([x, y])
                    if self.nb_clicks == 0:
                        mark = {"name": len(self.marks) + 1,
                                "image": self.cur_image,
                                "start": xy_scaled}
                        if self.use_photo_times.get() and dtphoto != []:
                            # Time in minutes
                            t = int((dtphoto[self.cur_image] - dtphoto[0]).total_seconds()
                                    / 60.)
                            mark["time"] = t
                        self.marks.append(mark)
                        self.nb_clicks += 1
                        self.ax.plot(x, y, 'b+')
                        self.canvas.draw()
                    else:
                        mark = self.marks[-1]
                        mark["end"] = xy_scaled
                        self.nb_clicks = 0
                        self.add_mark = False
                        if not self.find_mark_organ_intersection(mark):
                            self.marks.pop()
                        else:
                            # TODO: Création de la marque dans le fichier hdf5.
                            # Tracé des marques
                            self.plot_marks(force_redraw=True)

                    self.update_button_states()

            if self.add_dist_draw:
                if self.dist_measure_pts == []:
                    self.plt_measure, = self.ax.plot(event.xdata,event.ydata, 'yo-',
                                                     label='measure', zorder=10)
                    self.dist_measure_pts += [event.xdata, event.ydata]
                    self.canvas.draw_idle()
                else:
                    self.plt_measure.set_data((self.dist_measure_pts[0], event.xdata),
                                              (self.dist_measure_pts[1], event.ydata))
                    self.canvas.draw_idle()
                    if self.pixel_distance is not None:
                        tmpd = sqrt((self.dist_measure_pts[0] - event.xdata)**2
                                    + (self.dist_measure_pts[1] - event.ydata)**2)
                        self.pixel_distance.delete(0, Tk.END)
                        self.pixel_distance.insert(0, str('%0.2f'%tmpd))

                    self.dist_measure_pts = []
                    self.add_dist_draw = False

            #Close floatmenu
            if self.floatmenuisopen:
                self.floatmenu.unpost()
                self.floatmenuisopen = False

        if event.button == 3:

            # Cancel base creation
            if self.add_base:
                self.add_base = False
                if self.nb_clicks == 1:
                    self.nb_clicks = 0
                    self.new.base = None
                self.plot_image(self.cur_image, keep_zoom=True, force_clear=False)
                self.update_button_states()

            # Cancel mark creation
            elif self.add_mark:
                self.add_mark = False
                if self.nb_clicks == 1:
                    self.nb_clicks = 0
                    self.marks.pop(-1)
                self.plot_image(self.cur_image, keep_zoom=True, force_clear=False)
                self.update_button_states()


    def on_pick(self, event):

        if isinstance(event.artist, plt.Line2D):
            thisline = event.artist
            label = thisline.get_label()

            # Besoin de savoir si c'est la base ou la tige qui a été pickée
            # pour éviter les ouvertures à répétition de la même fenêtre.
            # Si c'est une marque, on arrête tout.

            if 'mark_' in label:
                line_type = "mark"
            elif 'base ' in label:
                line_type = "base"
                label = label.replace('base ', '')
            else:
                line_type = "skeleton"

            if line_type == "base" or line_type == "skeleton":
                self.cur_organ = int(label)

            if event.mouseevent.button == 1:  # left click
                if line_type == "skeleton":
                    self.show_time_series()
                elif line_type == "mark":
                    mark_number = int(label.split("_")[-1])
                    # no action for now

            if event.mouseevent.button == 3:  # right click
                if not self.floatmenuisopen and (line_type == "skeleton"
                                                 or line_type == "base"):
                    self.update_floatmenu(line_type)
                    self.popup()


    def on_mousemove(self, event):
        """
        Method called each time the mouse moves within the Matplotlib canvas.
        It changes the mouse pointer icon depending on the current mode.
        """
        # for Interekt-specific actions
        if not self.toolbar.mode:  # no zoom nor span
            if self.add_base:
                self.canvas._tkcanvas.config(cursor='crosshair')
            else:
                self.canvas._tkcanvas.config(cursor='arrow')

        # if zoom button pressed, set a 'resize' icon
        elif self.toolbar.mode == 'zoom rect':
            self.canvas._tkcanvas.config(cursor='sizing')

        # if pan button pressed, set a hand icon
        elif self.toolbar.mode == 'pan/zoom':
            self.canvas._tkcanvas.config(cursor='hand2')


    def display_message(self, message, msg_color='red'):
        """Display a message in the center of the Matplotlib canvas.

        Parameters
        ----------

        message, unicode:
            Message a afficher

        msg_color, string optional:
            Permet de définir la couleur du message affiché
        """
        self.ax.clear()
        self.ax.text(0.5, 0.5, message,
                    ha='center', va='center', color=msg_color,
                    transform=self.ax.transAxes)
        self.canvas.draw()


    def show_organ_settings(self):
        """
        Launch a popup window to display and change the settings
        of the current organ.
        """
        # Force the popup organ menu to close
        self.floatmenuisopen = False

        print(f"Toplevel settings: {self.tk_toplevel_organ_settings}")
        if self.tk_toplevel_organ_settings is not None:
            self.tk_toplevel_organ_settings.lift()
            print("The organ settings window is already open.")
            return

        # Create and open a popup window
        self.tk_toplevel_organ_settings = OrganSettingsPopup(
                self.parent, self.controller, self.cur_organ)
        self.tk_toplevel_organ_settings.lift()

    def show_time_settings(self):
        """
        Launch a popup window to display and change the time settings.
        """
        print(f"Toplevel settings: {self.tk_toplevel_time_settings}")
        if self.tk_toplevel_time_settings is not None:
            self.tk_toplevel_time_settings.lift()
            print("The time settings window is already open.")
            return

        # Create and open a popup window
        self.tk_toplevel_time_settings = TimeSettingsPopup(
                self.parent, self.controller)
        self.tk_toplevel_time_settings.lift()

    ###########################################################################

    ##################### INTERACTIVE SCALE SETTTINGS #########################

    def show_interactive_scale_settings(self):
        """
        Launch a popup window to display and change the scale settings.
        """
        # print(f"Toplevel scale settings: {self.tk_toplevel_scale_settings}")
        if self.tk_toplevel_scale_settings is not None:
            # If the window already exists but is hidden, lift it on the foreground
            self.tk_toplevel_scale_settings.lift()
            print("The scale settings window is already open.")
            return

        self.tk_toplevel_scale_settings = Tk.Toplevel(master=self.parent)
        self.tk_toplevel_scale_settings.title(_("Scale settings"))
        self.tk_toplevel_scale_settings.resizable(False, False)

        # ==============================================================
        # Unit conversion
        # ==============================================================

        distance_frame = LabelFrame(
            self.tk_toplevel_scale_settings,
            text=_("Pixel-to-centimeter conversion"),
            padding=10
        )
        distance_frame.pack(
            padx=15,
            pady=15,
            fill="x"
        )

        Label(
            distance_frame,
            text=_("Distance") + " " + _("in pixels")
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 10),
            pady=5
        )

        self.pixel_distance = Entry(
            distance_frame,
            width=15
        )
        self.pixel_distance.grid(
            row=0,
            column=1,
            pady=5
        )

        Label(
            distance_frame,
            text=_("Distance") + " " + _("in cm")
        ).grid(
            row=1,
            column=0,
            sticky="w",
            padx=(0, 10),
            pady=5
        )

        self.cm_distance = Entry(
            distance_frame,
            width=15
        )
        self.cm_distance.grid(
            row=1,
            column=1,
            pady=5
        )

        scale_cmpix = self.controller.get_scale_cmpix()
        if scale_cmpix is not None:
            self.pixel_distance.insert(0, "1.0")
            self.cm_distance.insert(0, str('%0.4f'%scale_cmpix))

        # ==============================================================
        # Buttons
        # ==============================================================

        buttons_frame = Frame(self.tk_toplevel_scale_settings)
        buttons_frame.pack(
            padx=15,
            pady=(0, 15),
            fill="x"
        )

        update_scale_button = Button(
            buttons_frame,
            text=_("Update scale"),
            command=self.update_scale_pixel_to_cm
        ).pack(side="right")

        measure_button = Button(
            buttons_frame,
            text=_("Measure distance"),
            command=self.measure_pixels
        ).pack(
            side="right",
            padx=(0, 8)
        )

        # Signal for calling the method which safely closes the scale settings window
        # and safely resets the attributes.
        self.tk_toplevel_scale_settings.protocol("WM_DELETE_WINDOW",
                                                 self.destroy_scale_settings_window)

    def destroy_scale_settings_window(self):
        """Safely close the scale settings window and reset related attributes."""
        # Let's destroy the window
        self.tk_toplevel_scale_settings.destroy()
        # Reset attributes to None
        self.tk_toplevel_scale_settings = None

    def update_scale_pixel_to_cm(self):
        """Update the pixel-to-cm image scale from entered values."""
        done = False
        try:
            px = float(self.pixel_distance.get())
            cm = float(self.cm_distance.get())
            print("scale %0.4f cm/pix"%(cm/px))
            scale_cmpix = cm/px
            done = True
        except:
            print('Error in scale')
            scale_cmpix = None #reset scale to none

        if done:
            self.pixel_distance.delete(0, Tk.END)
            self.cm_distance.delete(0, Tk.END)
            self.pixel_distance.insert(0, '1.0')
            self.cm_distance.insert(0, '%0.4f'%scale_cmpix)

            # Set the scale in the Model
            self.controller.set_scale_pixel_to_cm(scale_cmpix)

            # Delete the measuring line segment on the plot
            try:
                self.plt_measure.set_data([],[])
                self.canvas.draw()
            except:
                pass

    def measure_pixels(self):
        """Measure a reference length in pixels by drawing two points."""
        if not self.add_dist_draw:
            self.add_dist_draw = True
            self.dist_measure_pts = [] # empty points list to store them
            try:
                self.plt_measure.set_data([],[])
                self.canvas.draw()
            except:
                pass

    ###########################################################################

    ########## SETTING THE SPACE STEP FOR ORGAN SKELETON DETECTION ############

    def show_detection_step_setting(self):
        """
        Interactive top level window for setting the space step for organ
        skeleton detection.
        """
        if self.tk_toplevel_detection_step_setting is not None:
            # If the window already exists but is hidden, lift it on the foreground
            self.tk_toplevel_detection_step_setting.lift()
            print("The detection step setting window is already open.")
            return

        self.tk_toplevel_detection_step_setting = Tk.Toplevel(master=self.parent)
        self.tk_toplevel_detection_step_setting.title(_("Step detection setting"))
        self.tk_toplevel_detection_step_setting.resizable(False, False)

        Label(
            self.tk_toplevel_detection_step_setting,
            text=_("Detection step") + _(":")
        ).pack(padx=15, pady=(15, 5))

        entry = Entry(self.tk_toplevel_detection_step_setting, width=20)

        # Initioalize the value
        initial_detection_step = self.controller.get_detection_step()
        entry.insert(0, str(initial_detection_step))
        entry.pack(padx=15, pady=5)
        entry.focus_set()

        # Explanatory text
        Label(
            self.tk_toplevel_detection_step_setting,
            text=(
                _("The detection of the organ skeleton is a step-by-step process, "
                  "starting from the base and progressing toward the tip.\n"
                  "The detection step is the length of a single step, in pixels.")
            ),
            wraplength=320,
            justify="left"
        ).pack(padx=15, pady=10)

        def validate_and_close():
            """Validate the entered value and close the popup window."""
            try:
                detection_step = float(entry.get().replace(",", "."))
            except ValueError:
                messagebox.showerror(
                    _("Invalid value"),
                    _("Please enter a valid floating-point number."),
                    parent=self.tk_toplevel_detection_step_setting
                )
                return

            # Set the value of the detection step in the Model.
            # The new value will not be saved in the HDF5 file
            # until a processing will be performed with this value.
            self.controller.set_detection_step(detection_step)

            # Let's destroy the popup window
            self.tk_toplevel_detection_step_setting.destroy()
            self.tk_toplevel_detection_step_setting = None

        # Validation button
        Button(
            self.tk_toplevel_detection_step_setting,
            text=_("Validate and close"),
            command=validate_and_close
        ).pack(pady=(0, 15))

        # Validation with the Entry key
        self.tk_toplevel_detection_step_setting.bind("<Return>",
                                                     lambda event: validate_and_close())

        def destroy_window():
            """Safely close the window and reset related attributes."""
            # Let's destroy the window
            self.tk_toplevel_detection_step_setting.destroy()
            # Reset attributes to None
            self.tk_toplevel_detection_step_setting = None

        # Signal for calling the method which safely closes the popup window
        # and safely resets the attributes.
        self.tk_toplevel_detection_step_setting.protocol(
            "WM_DELETE_WINDOW",
            destroy_window)

    ###########################################################################

    ##################### HANDLING OF THE IMAGE LIST ###########################

    def show_image_list(self):
        """"""

        if self.tk_toplevel_image_list is None:
            self.tk_toplevel_image_list = Tk.Toplevel(master=self.parent)
            self.tk_toplevel_image_list.title(_("List of open images"))

            topsbar = Tk.Scrollbar(self.tk_toplevel_image_list, orient=Tk.VERTICAL)
            listbox = Tk.Listbox(master=self.tk_toplevel_image_list,
                                 yscrollcommand=topsbar.set)
            topsbar.config(command=listbox.yview)
            topsbar.pack(side=Tk.RIGHT, fill=Tk.Y)

            for image_name in self.controller.get_image_names():
                listbox.insert(Tk.END, image_name)

            # Select the image currently displayed
            if self.cur_image is not None:
                listbox.selection_set(self.cur_image)
                listbox.see(self.cur_image)
            else:
                listbox.selection_set(0)
                listbox.see(0)

            listbox.bind("<<ListboxSelect>>", self.on_change_image)
            listbox.pack(side=Tk.LEFT, fill=Tk.BOTH, expand=1)
            self.tk_image_list = listbox

            # Signal for calling the method which safely closes the image list window
            # and safely resets the attributes.
            self.tk_toplevel_image_list.protocol("WM_DELETE_WINDOW",
                                                 self.destroy_image_list)

        else:
            # If the window already exists but hidden, lift it on the foreground
            self.tk_toplevel_image_list.lift()

    def destroy_image_list(self):
        """Safely close the image list window and reset related attributes."""

        # Let's destroy the window
        self.tk_toplevel_image_list.destroy()

        # Reset attributes to None
        self.tk_image_list = None
        self.tk_toplevel_image_list = None

    def on_change_image(self, event):
        """Called when the user changes the current image from the image list."""
        try:
            sender = event.widget
            idx = sender.curselection()
            self.plot_image(idx[0], keep_zoom=True)
        except Exception as e:
            print("Loading error when trying to change image!!!")
            print(e)

    ###########################################################################

    ########################### IMAGE PLOTTING ################################

    def set_plot_objects(self):
        """Set objects containing plotted data and the color list."""
        nb_organs = self.controller.get_number_of_organs()
        self.organ_plot_objects = [None] * nb_organs
        self.organ_spline_plot_objects = [None] * nb_organs
        self.base_plot_objects = [None] * nb_organs
        self.base_texts = [None] * nb_organs

        self.image_object = None

        # Set the list of colors used for plotting organ skeletons
        if nb_organs > 20:
            s = nb_organs + 1
        else:
            s = 20
        try:
            self.organ_colors = plt.cm.tab20(linspace(0, 1, s))
        except Exception as e:
            print(e, "Update Matplotlib!")
            self.organ_colors = plt.cm.hsv(linspace(0, 1, s))


    def plot_image_fullres(self):
        """
        Affiche l'image en pleine résolution. Cette fonction est lancée par
        la méthode after de tkinter pour améliorer la résolution de l'image
        quand on reste dessus.
        """
        # On charge l'image en basse résolution
        if self.cur_image is not None:
            self.plot_image(self.cur_image, keep_zoom=True, image_resolution=0)

        # Remet l'id pour tk after a None
        self.update_imgid = None


    def plot_image(self, image_number,
                   force_clear=False, keep_zoom=False, image_resolution=1):
        """Plot image and other objects on the main Matplotlib axis.

        Parameters
        ----------
        - image_number : int
            Number of the image to plot.
        - force_clear : Bool, default: False
            If True, all previously plotted objects (bases, marks and texts)
            are cleared.
        - keep_zoom : Bool, default: False
            If True, the x and y limits (zoom) are kept unchanged.
        - image_resolution : int (0 or 1), default: 1
            0: full resolution
            1: low resolution
        """

        # Should we cancel the update of the full-resolution image?
        if self.update_imgid is not None:
            self.parent.after_cancel(self.update_imgid)
            self.update_imgid = None

        # Should we keep track of the zoom to restore it at the end?
        if keep_zoom:
            oldxlims = self.ax.get_xlim()
            oldylims = self.ax.get_ylim()

        # Should we clean up everything?
        if force_clear:
            self.ax.clear()

            nb_organs = self.controller.get_number_of_organs()

            # Reset organ bases
            self.base_plot_objects = [None] * nb_organs
            self.base_texts = [None] * nb_organs

            # Reset marks on organs
            self.mark_plot_objects = [None] * nb_organs
            self.mark_texts = [None] * nb_organs

        if image_number is None:
            self.ax.axis('off')
            self.ax.set_xlim(0, 1)
            self.ax.set_ylim(0, 1)
            self.display_message(_("Load images or result file"))

        else:
            self.ax.axis('on')

            # Update the attribute cur_image
            self.cur_image = int(image_number)

            # Let's load the image at low resolution
            image_tmp = self.controller.get_image(self.cur_image, image_resolution)

            scale_factors = self.controller.get_image_scale_factors(image_resolution)

            # Change the title of the main window to mention the image name
            try:
                self.parent.wm_title(
                        "Interekt | %s"%(self.controller.get_image_name(self.cur_image)))
            except Exception as e:
                print("""Error when changing window title""")
                print(e)

            # Update the selected item in the image list if it exists
            # (i.e. if the "tk_toplevel_image_list" window is open).
            if self.tk_image_list:
                self.tk_image_list.selection_clear(0, Tk.END)
                self.tk_image_list.selection_set(self.cur_image)
                self.tk_image_list.see(self.cur_image)

            if self.image_object is None:
                if len(image_tmp.shape) < 3 or image_tmp.shape[2] < 3:
                    # no color
                    self.image_object = self.ax.imshow(image_tmp, cmap=plt.cm.gray)
                else:
                    self.image_object = self.ax.imshow(image_tmp)
            else:
                self.image_object.set_data(image_tmp)
                self.image_object.set_extent(
                        (0, image_tmp.shape[1], image_tmp.shape[0], 0))

            image_scale = 1 / float(scale_factors[0])

            # Plot organ bases and Lagrangian marks
            self.plot_bases(ratio=image_scale)
            self.plot_marks(ratio=image_scale)

            if image_resolution > 0:
                # The number of points on the organ skeleton is decimated
                # to reduce the display time.
                organ_plot_decimation = 100
            else:
                # In full resolution, skeletons are less decimated.
                organ_plot_decimation = 1 # 10

            organ_data = self.controller.get_organ_data()
            if organ_data is not None:
                # Plotting processed organs
                for organ_index, organ_xyplot in enumerate(self.organ_plot_objects):

                    # First check whether data exist
                    if self.controller.is_data('xc', organ_index):

                        xc = organ_data.xc[organ_index, self.cur_image].copy()
                        yc = organ_data.yc[organ_index, self.cur_image].copy()
                        xc, yc = xc[~xc.mask], yc[~yc.mask]

                        # If points have to be removed from the skeleton end
                        nb_points_to_remove = \
                                self.controller.get_number_of_points_to_remove_from_organ_end(
                                        organ_index=organ_index)
                        stop = max(len(xc) - nb_points_to_remove, 0)
                        xc = xc[:stop:organ_plot_decimation]
                        yc = yc[:stop:organ_plot_decimation]

                        # If organs are not already plotted, create the line objects
                        if organ_xyplot is None:
                            # Organs are plotted with a decimation defined
                            # using the scale factor.
                            try:
                                tmp, = self.ax.plot(xc * image_scale, yc * image_scale,
                                                    lw=3, picker=5,
                                                    label="%i"%(organ_index),
                                                    color=self.organ_colors[organ_index])
                                self.organ_plot_objects[organ_index] = tmp
                            except Exception as e:
                                print("""Error while loading data for organ %s at"""
                                      """position %i in the GUI."""%(
                                          self.controller.get_organ_name(organ_index),
                                          organ_index))
                                print(e)

                        # If organ line objects already exist, update them
                        else:
                            try:
                                self.organ_plot_objects[organ_index].set_data(
                                        xc * image_scale, yc * image_scale)
                            except Exception as e:
                                print("""Error while updating data for organ %s at"""
                                      """position %i in the GUI."""%(
                                          self.controller.get_organ_name(organ_index),
                                          organ_index))
                                print(e)

                        if self.spline_smoothing.get():
                            lines = self.controller.get_postprocessed_data(organ_index)[-1]
                            lines = lines[self.cur_image]
                            lines_x = lines[:,0] \
                                      + organ_data.xc[organ_index, self.cur_image, 0]
                            lines_y = -lines[:,1] \
                                      + organ_data.yc[organ_index, self.cur_image, 0]
                            x_spline = lines_x[::organ_plot_decimation] * image_scale
                            y_spline = lines_y[::organ_plot_decimation] * image_scale
                            if self.organ_spline_plot_objects[organ_index] is None:
                                tmp, = self.ax.plot(x_spline, y_spline, 'r-')
                                self.organ_spline_plot_objects[organ_index] = tmp
                            else:
                                self.organ_spline_plot_objects[organ_index].set_data(
                                        x_spline, y_spline)

            if keep_zoom:
                # If it's an enlargement
                if self.current_scale_factor > scale_factors[0]:
                    oldxlims = [l*self.current_scale_factor for l in oldxlims]
                    oldylims = [l*self.current_scale_factor for l in oldylims]

                # If it's a shrinkage
                if self.current_scale_factor < scale_factors[0]:
                    oldxlims = [l/float(scale_factors[0]) for l in oldxlims]
                    oldylims = [l/float(scale_factors[0]) for l in oldylims]

                self.ax.set_xlim(oldxlims)
                self.ax.set_ylim(oldylims)

        self.canvas.draw()

        # Updating the memory of the resolution which was used
        if image_number is not None:
            self.current_scale_factor = scale_factors[0]

        # If the image number has not changed and the resolution is lower than
        # the resolution of the original image, launch an "after".
        if image_number is not None and image_resolution > 0:
            self.update_imgid = self.parent.after(350, self.plot_image_fullres)


    def replot_everything(self, image=None, force_clear=True, keep_zoom=True):
        """Reset all plot-related objects and replot the image.

        Parameters
        ----------
        - image_number : int, default: None
            Number of the image to plot. If None, the current image is plotted.
        - force_clear : Bool, default: False
            If True, all previously plotted objects (bases, marks and texts)
            are cleared.
        - keep_zoom : Bool, default: False
            If True, the x and y limits (zoom) are kept unchanged.
        - image_resolution : int (0 or 1), default: 1
            0: full resolution
            1: low resolution
        """
        # Reset plot-related objects
        self.set_plot_objects()

        if image is None:
            image = self.cur_image

        # Replot the image
        self.plot_image(image, force_clear=force_clear, keep_zoom=keep_zoom)


    def restore_focus(self):
        """Restore the focus on the current canvas."""
        self.canvas.get_tk_widget().focus_force()

    ############################################################################

    ############################# ORGAN HANDLING ###############################

    def remove_organ(self, organ_index=None):
        """Remove a given organ and update display.

        If no organ index is given, remove the current organ.
        """
        # Force la fermeture du menu popup dans tk
        self.floatmenuisopen = False

        if organ_index is None:
            organ_index = self.cur_organ

        # Transmit organ removal to the Controller
        self.controller.remove_organ(organ_index)

        # Update button states (in case there is no organ left)
        self.update_button_states()

        # Replot
        self.replot_everything()


    def remove_all_organs(self):
        """Remove all organs and update display."""
        self.controller.remove_all_organs()

        # Update button states
        self.update_button_states()

        # Replot
        self.replot_everything()


    def plot_bases(self, force_redraw=False, ratio=1):
        """
        Trace les bases des tiges sur le graphique avec la ligne du centre
        de la tige si le traitement a été effectué.

        force_redraw: Si True, On force matplotlib a retracer la figure
        ratio: avec quelle ratio d'image doit on dessiner les tiges
               (permet de tracer avec des images dont la résolution a été
               diminuée)
        """
        oldxlims = self.ax.get_xlim()
        oldylims = self.ax.get_ylim()

        # Let's remove the arrows on the bases
        for a in self.base_arrows:
            try:
                a.remove()
            except NotImplementedError as e:
                #TODO
                # Understand why this exception is raised
                print('Error while removing an organ base arrow')
                print(e)
                del a
        # Reinitialize the base arrow list
        self.base_arrows = []

        organ_bases = self.controller.get_organ_bases()
        organ_names = self.controller.get_organ_names()
        for i, base in enumerate(organ_bases):
            try:
                organ_name = organ_names[i]
            except:
                print(f"No base data for organ {i}")
                base = []

            if len(base) > 1:
                if base[0][0] < base[1][0]:
                    # Upward
                    symb = 'r-'
                else:
                    symb = 'm-'

                if len(self.base_plot_objects) <= i:
                    self.base_plot_objects += [None]
                if len(self.base_texts) <= i:
                    self.base_texts += [None]

                if self.base_plot_objects[i] is None:
                    self.base_plot_objects[i], = self.ax.plot(
                            [base[0][0] * ratio, base[1][0] * ratio],
                            [base[0][1] * ratio, base[1][1] * ratio],
                            symb, label=f"base {i}", lw=1.1, picker=5)
                else:
                    self.base_plot_objects[i].set_data(
                            [base[0][0] * ratio, base[1][0] * ratio],
                            [base[0][1] * ratio, base[1][1] * ratio])

                # Draw the normal
                theta = arctan2(base[1][1] - base[0][1], base[1][0] - base[0][0])
                L = 0.25 * sqrt((base[1][1] - base[0][1])**2
                                + (base[1][0]-base[0][0])**2
                               ) * ratio     # Taille en pixel de la normale
                xc = 0.5 * (base[1][0] + base[0][0]) * ratio
                yc = 0.5 * (base[1][1] + base[0][1]) * ratio
                xn = L * cos(theta-pi/2.)
                yn = L * sin(theta-pi/2.)
                ar = self.ax.arrow(xc, yc, xn, yn,
                                   color=symb[0], length_includes_head=True, head_width=2)
                self.base_arrows += [ar]

                if self.base_texts[i] is None:
                    self.base_texts[i] = self.ax.text(
                            base[0][0] * ratio, base[0][1] * ratio,
                            f"{organ_name}", color='r')
                else:
                    self.base_texts[i].set_text(f"{organ_name}")
                    self.base_texts[i].set_x(base[0][0] * ratio)
                    self.base_texts[i].set_y(base[0][1] * ratio)

            self.ax.set_xlim(oldxlims)
            self.ax.set_ylim(oldylims)

        if force_redraw:
            self.canvas.draw()

    ###########################################################################

    ############## GRAPHICAL HANDLING OF LAGRANGIAN MARKS #####################

    def _addmark(self):
        """Activates the interactive addition of a mark.

        See below the handling if click events.
        """
        self.add_mark = True
        self.nb_clicks = 0
        self.update_button_states()


    def _suppr_all_marks(self):
        """Suppress all marks"""
        self.marks = []
        #TODO: update the hdf5 file
#     marks_ids_hdf = h5store.get_marks_indices(hdf5_file)

#     for idt in marks_ids_hdf:
#         h5store.delete_mark(hdf5_file, idt)

        # Recharge les données depuis le fichier hdf
        # load_hdf5_tiges(hdf5_file)

        # Replot the current image
        self.plot_image(self.cur_image, force_clear=True)

        self.update_button_states()


    def find_mark_organ_intersection(self, mark):
        """Find whether the mark intersects an organ.

        If an intersection is found, returns True, else returns False.

        In case of intersection, the mark dictionary is completed
        with the intersected organ and the arc length of the closest
        organ point toward the base,
        """
        if not self.organ_plot_objects or None in self.organ_plot_objects:
            # If there is no organ, or if not all have been plotted
            return False

        image = mark['image']
        A, B = mark["start"], mark["end"]
        mark_center = (A + B) / 2

        # Retrieve usefuu;l data
        detection_step = self.controller.get_detection_step()
        scale_cmpix = self.controller.get_scale_cmpix()
        organ_data = self.controller.get_organ_data()

        # First, the organs are sorted according to their distance to the midpoint of the mark,
        # so that organs more likely to intersect the mark are checked first.

        organ_midpoints = []
        for organ in range(len(organ_data.xc)):
            xc, yc = organ_data.xc[organ, image], organ_data.yc[organ, image]
            middle = len(xc) // 2
            organ_midpoints.append(array([xc[middle], yc[middle]]))

        distances = [norm(organ_midpoint - mark_center) for organ_midpoint in organ_midpoints]
        organ_order = argsort(distances)

        # Second, organ-mark intersection is actually checked for.

        for organ in organ_order:
            xc, yc = organ_data.xc[organ, image], organ_data.yc[organ, image]
            organ_points = [array([x, y]) for x, y in zip(xc, yc)]
            for i, (C, D) in enumerate(zip(organ_points, organ_points[1:])):
                if any(isnan(C)) or any(isnan(D)):
                    continue
                if do_intersect(A, B, C, D):
                    mark["organ"] = organ
                    mark["intersection_index"] = i
                    # 'd' is for 'dummy'
                    smoothed_x, smoothed_y, s, d, angles, d, curvatures, d, d = \
                            self.controller.get_postprocessed_data(organ_index=organ)
                    s, angles, curvatures = s[image], angles[image], curvatures[image]
                    # Remove non-valid values
                    imax = flatnonzero(s.mask == False).max() + 1
                    s = s[:imax]
                    angles = angles[:imax]
                    # mark-organ intersection coordinates
                    intersection_point = array([smoothed_x[image, i],
                                                smoothed_y[image, i]])
                    base_point = array([smoothed_x[image, 0], smoothed_y[image, 0]])
                    intersection_point_from_base = intersection_point - base_point
                    averaging_zone = 80  # in pixels
                    if scale_cmpix is not None:
                        s *= scale_cmpix
                        averaging_zone = int(round(CURVATURE_AVERAGING_LENGTH
                                                   / scale_cmpix))
                        intersection_point *= scale_cmpix
                        intersection_point_from_base *= scale_cmpix
                        curvatures /= scale_cmpix
                    mark["s"] = s[i]
                    mark["intersection_point"] = intersection_point
                    mark["intersection_point_from_base"] = intersection_point_from_base
                    mark["curvature"] = curvatures[i]
                    averaging_points = int(round(averaging_zone / detection_step))
                    if i + averaging_points <= len(curvatures):
                        mean_curvature = mean(curvatures[i:i+averaging_points])
                        mark["mean_curvature"] = mean_curvature
                    print("""Mark {} intersects organ {} between {} and {}, at """
                          """arc length {}, curvature {} and mean curvature {}.""".format(
                              mark["name"], self.controller.get_organ_name(organ),
                              C, D, mark.get("s"),
                              mark.get("curvature"), mark.get("mean_curvature")))
                    return True

        return False


    def plot_marks(self, force_redraw=False, ratio=1):
        """Plot Lagrangian marks on the canvas.

        force_redraw: If True, forces Matplotlib to redraw the figure
        ratio: Image ratio used when plotting tiges
               (for decreased image resolution)
        """
        # Scaling factor (conversion from pixels to cm)
        scale_cmpix = self.controller.get_scale_cmpix()

        times, time_units = self.controller.get_time_data()[:2]
        time_unit = time_units["time unit"]

        for i, mark in enumerate(self.marks):
            name = mark["name"]
            tige = mark["organ"]
            image = mark["image"]
            time = times[image]
            start, end = mark["start"], mark["end"]

            if len(self.mark_plot_objects) <= i:
                self.mark_plot_objects += [None]
            if len(self.mark_texts) <= i:
                self.mark_texts += [None]

            color = 'blue'
            if self.mark_plot_objects[i] is None:
                self.mark_plot_objects[i], = self.ax.plot(
                        [start[0] * ratio, end[0] * ratio],
                        [start[1] * ratio, end[1] * ratio],
                        color=color, linestyle='-', lw=1.1,
                        label=self.strings["mark"] + f" {name}",
                        picker=5)
            else:
                self.mark_plot_objects[i].set_data([start[0] * ratio, end[0] * ratio],
                                                   [start[1] * ratio, end[1] * ratio])

            text = f"{name}\n"
            if time_unit == "image":
                text += f"{self.strings["image"]} {time}"
            else:  # if there is a proper time unit
                text += f"{time:.1f} {self.strings[time_unit]}"

            # Arc length of the mark along the tige
            s = mark["s"]
            # Local curvature at the mark
            curvature = mark.get("curvature")
            # Mean curvature in a zone after the mark
            mean_curvature = mark.get("mean_curvature")

            length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
            if self.controller.get_scale_cmpix() is not None:
                length_unit, inv_length_unit = "cm", r"cm$^{-1}$"

            text += "\n{:.2f}{}".format(s, length_unit)
#         text += "\n{:.2e}{}".format(curvature, inv_length_unit)
            if mean_curvature is not None:
                text += "\n{:.2e}{}".format(mean_curvature, inv_length_unit)

            if self.mark_texts[i] is None:
                self.mark_texts[i] = self.ax.text(start[0] * ratio,
                                                  start[1] * ratio,
                                                  text,
                                                  color=color)
            else:
                self.mark_texts[i].set_text(text)
                self.mark_texts[i].set_x(start[0] * ratio)
                self.mark_texts[i].set_y(start[1] * ratio)

        if force_redraw:
            self.canvas.draw()

    ###########################################################################

    ########################## EXPORT METHODS #################################

    def show_export_time_series(self):
        """
        Launch a popup window for choosing how to export time series.
        """
        if self.tk_toplevel_export_time_series is not None:
            self.tk_toplevel_export_time_series.lift()
            print("The time series export window is already open.")
            return

        # Create and open a popup window
        self.tk_toplevel_export_time_series = TimeSeriesExportPopUp(
                self.parent, self.controller)
        self.tk_toplevel_export_time_series.lift()

    def show_export_average_curvature(self):
        """
        Launch a popup window for choosing how to export average curvature.
        """
        if self.tk_toplevel_export_average_curvature is not None:
            self.tk_toplevel_export_average_curvature.lift()
            print("The curvature export window is already open.")
            return

        # Create and open a popup window
        self.tk_toplevel_export_average_curvature = AverageCurvatureExportPopup(
                self.parent, self.controller)
        self.tk_toplevel_export_average_curvature.lift()

    def export_curvature_heatmaps(self):
        """
        For each organ, export the curvature heatmap C(s, t) into a CSV separate file.

        The values of C(s, t) will be stored in the following format:

            s1          s2          s3          ...
        t1  C(s1, t1)   C(s2, t1)   C(s3, t1)   ...
        t2  C(s1, t2)   C(s2, t2)   C(s3, t2)   ...
        .   .           .           .           .
        .   .           .           .           .
        .   .           .           .           .

        """
        if self.controller.get_number_of_images() <= 1:
            # if the time series is too short, no heatmap
            msg = _("Spatiotemporal heatmaps cannot be created from a series of less then two images.")
            messagebox.showerror(_("Not enough images"), msg)
            return

        for organ_index, organ_name in enumerate(self.controller.get_organ_names()):

            # interactively select a file name for the organ heatmap
            proposed_file_name = "curvature_heatmap_for_organ_" + organ_name + ".csv"
            dialog_title = _("Export curvature heatmap") + " " \
                + self.strings["for organ"] + " " + organ_name
            file_name = filedialog.asksaveasfilename(
                    parent=self.parent,
                    filetypes=[("Comma Separated Value, csv","*.csv")],
                    title=dialog_title,
                    initialfile=proposed_file_name,
                    initialdir=self.default_export_folder)

            if file_name:
                self.controller.export_curvature_heatmap(
                    file_name, organ_index=organ_index)
                self.default_export_folder = os.path.dirname(file_name)

    ###########################################################################

    ########################## LOAD FILES #####################################

    def open_files(self):
        """Load images or an hdf5 file into the GUI.

        If a list of images is loaded, a new hdf5 file will be created.
        """
        #TODO  filetypes=ftypes
        files = filedialog.askopenfilenames(parent=self.parent,
                                            title=_("Select images or result (.h5) file"),
                                            initialdir=self.default_data_folder)

        if not files:
            # If no file has been selected,
            # restore focus on the current canvas.
            self.restore_focus()
            return

        first_file = files[0]
        base_dir_path = os.path.dirname(first_file) + '/'

        # Check whether a data file or images have been loaded
        if first_file.endswith('.h5'):  # regular hdf5 data file

            # Check whether the hdf5 file contains images
            if h5store.get_number_of_images(first_file) == 0:
                msg = _("The data file") + " " + first_file + " " \
                        + _("contains no image") + "."
                messagebox.showerror(_("No image"), msg)
                # Restore focus on the current canvas
                self.restore_focus()
                return

            reset_graph_data()

            # Reset all glabal variables in Interekt
            reset_globals_data()
            self.pixel_distance = None
            self.cm_distance = None
            self.add_dist_draw = False
            self.plt_measure = None

            # Load data from the file
            self.controller.load_data_from_hdf5_file(first_file)

            # If a valid image time interval has been set, or if not all
            # images have a timestamp, do not use image timestamps.
            if (self.controller.get_image_time_interval() is not None
                    or not self.controller.all_images_have_timestamp()):
                self.use_photo_times.set(False)

            # Postprocess the data
            self.controller.postprocess_data()

        elif first_file.endswith('.pkl'):  # outdated cPickle data file

            messagebox.showerror(_("""The file can not be open"""),
                    _("""In Python 3, Interekt does not read pkl """
                        """files. If no corresponding h5 file exists, """
                        """use a Python 2 version of Interekt to """
                        """convert the pkl file into hdf5."""))

            # Restore focus on the current canvas
            self.restore_focus()

            return

        else:  # hopefuly, a list of images

            # An hdf5 file will be creatged
            hdf5_file = base_dir_path + 'interekt_data.h5'

            # Does the h5 file already exist?
            if os.path.exists(hdf5_file):
                # Does the user want remove the file and go on?
                resp = messagebox.askokcancel(
                    _("""A file 'interekt_data.h5' already exists"""),
                    _("""The file 'interekt_data.h5' already exists. Do you """
                      """want to replace it?"""))
                if resp:
                    # if the 'Ok' button has been clicked, remove the existing
                    # file and go on
                    os.remove(hdf5_file)
                else:
                    # if the 'Cancel' button has been clicked, abort opening and
                    # restore focus on the current canvas
                    self.restore_focus()
                    return

            # Start the opening process by resetting graph data
            reset_graph_data()

            # Sort image files before processing them
            files_to_process = h5store.sort_list_of_image_files(
                    files, use_timestamp=self.use_photo_times.get())

            # Loop over the photo files for adding them to a new HDF file
            nb_images = len(files_to_process)
            for i, f in enumerate(files_to_process):
                # On affiche l'état d'avancement
                msg1 = _("""Creating the file interekt_data.h5\nin the folder""")
                msg2 = _("""\nConverting images...""")
                self.display_message(msg1 + " %s"%base_dir_path + msg2
                                          + " (%i/%i)"%(i, nb_images))

                # Let's increase the progress bar of the GUI
                dstep = 1/nb_images * 100
                self.progress_bar.step(dstep)
                self.progress_bar.update_idletasks()
                self.parent.update()

                # Save the resolution pyramid only for the last time step
                store_resolutions = False
                if i == nb_images-1:
                    store_resolutions = True

                try:
                    h5store.image_to_hdf(hdf5_file, f, i,
                                         max_pyramid_layers=2,
                                         save_resolutions=store_resolutions,
                                         selected_resolutions=[0,2])
                except Exception as e:
                    messagebox.showerror(_("""Image can not be saved"""),
                            self.strings["The image"] + f" {f} " +
                                _("can not be saved in the h5 file") + ". ")
                    # Restore focus on the current canvas
                    self.restore_focus()
                    self.display_message(_("Load images or result file"))
                    return

            self.default_data_folder = base_dir_path

            self.controller.set_hdf5_file(hdf5_file)

            # Load data from the file
            self.controller.load_data_from_hdf5_file(hdf5_file)

            # If a valid image time interval has been set, or if not all
            # images have a timestamp, do not use image timestamps.
            if (self.controller.get_image_time_interval is not None
                    or not self.controller.all_images_have_timestamp()):
                self.use_photo_times.set(False)

        self.update_button_states()

        self.set_plot_objects()
        self.plot_image(0, force_clear=True)

        # Restore focus on the current canvas
        self.restore_focus()

    ###########################################################################

    ########################## IMAGE PROCESSING ###############################

    def launch_process(self):
        """Launch the skeleton extraction process and data processing."""
        self.controller.launch_process()


    def update_progress_bar(self, processing_info=None):
        """Update the state of the progress bar in the main window.

        This method is called during the image processing for extracting skeletons.

        - processing_info : dictionary, default: None
            Information on the ongoing image processing.
        """
        if processing_info is not None:

            image_number = int(processing_info['inum'])
            previous_number = int(processing_info['old_inum'])
            total = int(processing_info['tot'])
            start_msg = _("Image processing")
            msg = start_msg + f" {image_number} / {total}"
            self.parent.wm_title("Interekt | %s"%msg)
            self.parent.update_idletasks()

            if image_number != self.previous_step and total > 1:
                self.previous_step = image_number
                dstep = (image_number - previous_number) / (total - 1) * 100
                self.progress_bar.step(dstep)
                self.progress_bar.update_idletasks()
                self.parent.update()

        else:
            self.progress_bar.stop()
            self.previous_step = 0
