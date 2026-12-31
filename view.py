#!/usr/bin/python
# -*- coding: utf-8 -*-

"""
View of the Model-View-Controller design pattern.

The class View is the main window of Interekt. This module also contains the
popup windows for settings and exports. The windows displaying the analyses of
an organ are in 'analysis_windows.py'.
"""

import os

import tkinter as Tk
from tkinter import filedialog, messagebox
from tkinter.ttk import (Style, Button, Frame, Progressbar, Label, LabelFrame, Entry,
                         Checkbutton, Radiobutton, Combobox)

import matplotlib

#Remove zoom key shorcuts
matplotlib.rcParams['keymap.back'] = 'c'
matplotlib.rcParams['keymap.forward'] = 'v'

import matplotlib.pyplot as plt
from matplotlib.backend_bases import key_press_handler
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from numpy import array, linspace, arctan2, sqrt, sin, cos, pi

import analysis_windows as windows
from analysis import AnalysisError

PERCENT_DIAM_DEFAULT = 1.4    # default value chosen by Hugo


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
        new_data_dict = {"Tiges_seuil_offset": new_offset,
                         'Tiges_percent_diam': new_percent_diam}
        self.controller.save_organ_data_dict(new_data_dict, self.organ_index)

        old_organ_name = self.controller.get_organ_name(self.organ_index)
        new_organ_name = self.tk_name.get().strip()
        if new_organ_name != old_organ_name:
            # Save the new name
            try:
                self.controller.save_organ_name(new_organ_name, self.organ_index)
            except ValueError:
                messagebox.showerror(
                    _("Invalid name"),
                    _("The name is empty, or already used by another organ."),
                    parent=self)
                return
            self.title(f"{_('Settings for organ')} {new_organ_name}")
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
        self.tk_use_timestamps.set(self.controller.view.use_photo_times.get())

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
                    self.entry_image_time_interval.delete(0, Tk.END)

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

        if use_timestamps:
            # It image timestamps are used, set image time interval to None.
            self.controller.set_image_time_interval(None)
        else:
            # Use the image time interval entered. Without interval, there will
            # be no image time.
            entered = self.entry_image_time_interval.get().strip()
            interval = self.controller.make_image_time_interval_valid_or_None(entered)
            if interval is None and entered:
                # If the user entered an invalid interval, open a warning popup.
                messagebox.showerror(
                        _("Invalid interval"),
                        _("Please enter a valid number for the image time interval."))
                return
            self.controller.set_image_time_interval(interval)

        self.controller.view.use_photo_times.set(use_timestamps)
        # The times are displayed beside the marks
        self.controller.view.plot_marks(force_redraw=True)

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

        self.title(_("Export time series"))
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

        self.organ_names = self.controller.get_processed_organ_names()
        organ_names = self.organ_names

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
            organ_names = self.organ_names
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

            self.controller.view.run_export(
                self.controller.export_time_series,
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
                self.controller.view.run_export(
                    self.controller.export_time_series,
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

        self.organ_names = self.controller.get_processed_organ_names()
        organ_names = self.organ_names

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
            organ_names = self.organ_names
        else:
            # If a specific organ was selected
            organ_names = [organ_name]

        option = self.averaging_option.get()

        # Save option
        self.controller.set_curvature_averaging_zone_option(option)

        start, end = None, None
        if option == "growth_zone":
            # Check whether the length of the growth zone
            # has been estimated for all organs to export.
            for organ_name in organ_names:
                growth_data = self.controller.get_postprocessed_dict(
                    'growth_data', organ_name=organ_name)
                if not growth_data or "Lgz" not in growth_data:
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
                    _("The end value has to be greater than the start value.")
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

        self.controller.view.run_export(
            self.controller.export_average_curvature,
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


class PointsToRemovePopup(Tk.Toplevel):
    """
    Popup window for setting the number of points to remove from the end of an
    organ skeleton.
    """
    def __init__(self, parent, controller, organ_index):
        Tk.Toplevel.__init__(self, master=parent)
        self.controller = controller
        self.organ_index = organ_index
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        organ_name = self.controller.get_organ_name(organ_index)
        self.title(_("Points to remove from organ") + f" {organ_name}")

        frame = Frame(self, padding=10)
        frame.pack(fill='x', expand=True)
        Label(frame, text=_("Number of points to remove from the end of the organ:")
              ).pack(side=Tk.LEFT)
        self.nb_points = Entry(frame, width=5)
        self.nb_points.insert(
            0, str(self.controller.get_number_of_points_to_remove_from_organ_end(
                organ_index=organ_index)))
        self.nb_points.pack(side=Tk.LEFT, fill='x', expand=True, padx=8)
        Button(frame, text=_("Apply"), command=self.apply).pack(side=Tk.LEFT)
        self.bind("<Return>", lambda event: self.apply())

    def apply(self):
        """Save the number of points, and update the data and the plot."""
        try:
            nb_points = int(self.nb_points.get())
            if nb_points < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                _("Invalid value"), _("Please enter a positive integer."), parent=self)
            return
        self.controller.set_number_of_points_to_remove_from_organ_end(
            nb_points, self.organ_index)
        view = self.controller.view
        view.plot_image(view.cur_image, keep_zoom=True)

    def on_close(self):
        """Inform the View that the popup has been closed."""
        self.controller.view.tk_toplevel_points_to_remove = None
        self.destroy()


class SteadyStatePopup(Tk.Toplevel):
    """
    Popup window for selecting the steady-state image.

    In addition, there is a checkbox for removing this image from times series,
    which can be useful when it has been taken a long time after other images.
    """
    def __init__(self, parent, controller):
        Tk.Toplevel.__init__(self, master=parent)
        self.controller = controller
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.title(_("Steady-state image"))

        self.image, exclude = self.controller.get_steady_state()

        list_frame = Frame(self)
        scrollbar = Tk.Scrollbar(list_frame, orient=Tk.VERTICAL)
        # With 'exportselection', the selection would be lost when something is
        # selected in another list.
        self.listbox = Tk.Listbox(list_frame, yscrollcommand=scrollbar.set,
                                  exportselection=False)
        scrollbar.config(command=self.listbox.yview)
        scrollbar.pack(side=Tk.RIGHT, fill=Tk.Y)
        for image_name in self.controller.get_image_names():
            self.listbox.insert(Tk.END, image_name)
        if self.image is not None:
            self.listbox.selection_set(self.image)
            self.listbox.see(self.image)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)
        self.listbox.pack(side=Tk.LEFT, fill=Tk.BOTH, expand=1)
        list_frame.pack(fill=Tk.BOTH, expand=1)

        self.exclude = Tk.BooleanVar(self, value=exclude)
        Checkbutton(self, text=_("Exclude image from time series"),
                    variable=self.exclude, onvalue=True, offvalue=False
                    ).pack(padx=10, pady=5)
        Button(self, text=_("Save"), command=self.save).pack(fill='x')

    def on_select(self, event):
        """Called when an image is clicked. A second click deselects it."""
        selection = self.listbox.curselection()
        if not selection:
            return
        if selection[0] == self.image:
            self.listbox.selection_clear(self.image)
            self.image = None
        else:
            self.image = selection[0]
            self.controller.view.plot_image(self.image, keep_zoom=True)

    def save(self):
        """Save the steady-state image in the Model, and close the window."""
        self.controller.set_steady_state(self.image, self.exclude.get())
        self.on_close()

    def on_close(self):
        """Inform the View that the popup has been closed."""
        self.controller.view.tk_toplevel_steady_state = None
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

        self.nb_clicks = 0      # number of clicks already done
        self.add_base = False   # in the process of adding a base
        self.add_mark = False   # in the process of adding a mark

        self.new_base = None    # organ base which is currently defined
        self.new_mark = None    # first point of the mark which is currently defined

        ############################################################

        ###### Attributes for setting the scale (pixel-to-cm) ######

        self.pixel_distance = None
        self.cm_distance = None
        self.add_dist_draw = False
        self.dist_measure_pts = []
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
                label=_("Global time series (tip angle and length)"),
                command=self.export_global_time_series)

        exportmenu.add_command(
                label=_("Global time series + skeletons"),
                command=lambda: self.export_global_time_series(with_skeletons=True))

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
                command=self.export_phenotypes)

        menubar.add_cascade(label=_("Export"), menu=exportmenu)

        # Plot menu
        plotmenu = Tk.Menu(menubar, tearoff=0)
        plotmenu.add_command(label=_("Time series"), 
                             command=lambda: self.open_analysis(
                                 windows.MeanTimeSeriesWindow, None))
        menubar.add_cascade(label=_("Plots"), menu=plotmenu)

        # Options menu
        options_menu = Tk.Menu(menubar)

        # Tkinter objects for handling the image list
        self.tk_image_list = None
        self.tk_toplevel_image_list = None

        # Tkinter top-level windows
        self.tk_toplevel_time_settings = None
        self.tk_toplevel_scale_settings = None
        self.tk_toplevel_organ_settings = None
        self.tk_toplevel_detection_step_setting = None
        self.tk_toplevel_steady_state = None
        self.tk_toplevel_points_to_remove = None

        # Windows displaying the analyses of organs
        self.analysis_windows = []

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
            # Loop over plotted splines te remove them from the axis
            for i, obj in enumerate(self.organ_spline_plot_objects):
                if obj is not None:
                    self.organ_spline_plot_objects[i] = None
                    obj.remove()
            # Plot the new splines, and update the marks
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
            self.plot_image(self.cur_image, keep_zoom=True)

        # Tkinter callback for 'is_root'
        self.is_root.trace_add('write', on_change_is_root)

        # In the GUI, add a clickable toggle button for changing the value of
        # 'is_root'
        options_menu.add_checkbutton(label=_("Root"),
                onvalue=True, offvalue=False, variable=self.is_root)

        # Set the scale
        options_menu.add_command(label=_("Scale"),
                                 command=self.show_interactive_scale_settings)

        # Set the space step for skeleton detection process
        options_menu.add_command(label=_("Stepsize for skeleton detection"),
                                 command=self.show_detection_step_setting)

        # If we want to select an image as steady state
        options_menu.add_command(
                label=_("Select steady-state image"),
                command=self.show_steady_state_selection)

        #TODO: Pour trier ou non les photos
        #sort_photo_num = Tk.BooleanVar()
        #sort_photo_num.set(True)
        #options_menu.add_checkbutton(label="Sort pictures", onvalue=True, offvalue=False, variable=sort_photo_num)

        menubar.add_cascade(label=_('Options'), menu=options_menu)

        # Menu for choosing the model to use
        model_menu = Tk.Menu(menubar)
        self.model = Tk.StringVar()
        self.model.set("No model")

        # Tkinter callback for 'model'
        self.model.trace_add(
            'write',
            lambda *args: self.controller.set_growth_model(self.model.get()))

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
                command=self.on_add_mark_clicked, state=Tk.DISABLED)
        self.button_suppr_all_marks = Button(
                master=buttonFrame, text=_("Suppress all marks"),
                command=self.remove_all_marks, state=Tk.DISABLED)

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

        # Its items are set by 'update_floatmenu' each time it is opened.
        self.floatmenuisopen = False

        #button_export.pack(side=Tk.LEFT)
        #figsize=(10,8)
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)

        # a tk.DrawingArea
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.parent)
        self.canvas.draw()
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
        self.canvas.mpl_connect('key_press_event', self.on_key_event)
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
        self.strings["curving"] = _("curving")
        self.strings["Curvature heatmap"] = _("Curvature heatmap")
        self.strings["average"] = _("average")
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
            for bt in [self.button_suppr_all_tiges, self.button_traiter]:
                bt.config(state=Tk.NORMAL)
            # Marks can only be added to processed organs
            processed = bool(self.controller.get_processed_organs())
            self.button_addmark.config(state=Tk.NORMAL if processed else Tk.DISABLED)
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
                                       command=self.opener(windows.TimeSeriesWindow))
            self.floatmenu.add_command(label=_("Time series") + " — " +
                                              _("Mean radius and curvature"),
                                       command=self.opener(windows.RadiusAndCurvatureWindow))
            self.floatmenu.add_command(label=self.strings["Spatiotemporal heatmaps"],
                                       command=self.opener(windows.HeatmapsWindow))
            self.floatmenu.add_command(label=self.strings["Curvature heatmap"],
                                       command=self.opener(
                                           windows.CurvatureHeatmapWindow))
            self.floatmenu.add_command(label=_("Angles and curvatures"),
                                       command=self.opener(windows.AngleAndCurvatureWindow))
            self.floatmenu.add_separator()

            growth_data = self.controller.get_postprocessed_dict(
                    'growth_data', organ_index=self.cur_organ)

            model = self.model.get()

            if model == "AC":
                self.floatmenu.add_command(label=_("Estimate growth length"),
                                           command=self.opener(windows.GrowthLengthWindow))
                # Estimation of beta and gamma according to the AC model
                if growth_data is not None and growth_data.get("Lgz") is not None:
                    self.floatmenu.add_command(label=_("Estimate β (beta)"),
                                               command=self.opener(windows.BetaWindow))
                self.floatmenu.add_command(label=_("Estimate γ (gamma)"),
                                           command=self.opener(windows.GammaWindow))
                if growth_data is not None and growth_data.get("Lgz") is not None:
                    self.floatmenu.add_command(label=_("Estimate B"),
                                               command=self.opener(windows.BalanceNumberWindow))
                self.floatmenu.add_separator()

            if model == "Linear growth" or model == "ACE":
                # Estimation of the growth rate and the growth length
                self.floatmenu.add_command(label=_("Estimate growth rate"),
                                           command=self.opener(windows.GrowthRateWindow))
                if growth_data is not None and growth_data.get("dLdt") is not None:
                    # The growth rate has to be estimated before the growth length
                    self.floatmenu.add_command(label=_("Estimate growth length"),
                                               command=self.opener(windows.GrowthLengthWindow))
                self.floatmenu.add_separator()

            if (model == "ACE" and growth_data is not None
                    and growth_data.get("dLdt") is not None):
                # Estimation of beta tilde and gamma tilde
                # The growth rate has to be estimated before beta tilde
                self.floatmenu.add_command(label=_("Estimate β̃ (beta tilde)"),
                                           command=self.opener(windows.BetaWindow))
                if growth_data.get("Lgz") is not None:
                    # The growth length has to be estimated before gammatilde
                    self.floatmenu.add_command(label=_("Estimate γ̃ (gamma tilde)"),
                                               command=self.opener(windows.GammaWindow))
                    self.floatmenu.add_command(label=_("Estimate B"),
                                               command=self.opener(windows.BalanceNumberWindow))
                self.floatmenu.add_separator()

            # Export the profile of the organ on the current image
            self.floatmenu.add_command(label=_("Export organ on this image"),
                                       command=self.export_profile)

            # Add the command for removing points from the end of the skeleton
            self.floatmenu.add_command(label=_("Remove end points"),
                                       command=self.show_points_to_remove)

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
        key_press_handler(event, self.canvas, self.toolbar)

        if self.cur_image is None:  # no file is open
            return

        if event.key == '+':
            self.on_add_base_clicked()

        if event.key == 'right':
            if self.cur_image + 1 < self.controller.get_number_of_images():
                self.plot_image(self.cur_image + 1, keep_zoom=True)

        if event.key == 'left':
            if self.cur_image > 0:
                self.plot_image(self.cur_image - 1, keep_zoom=True)

        if event.key == 'escape':
            self.cancel_drawing()


    def cancel_drawing(self):
        """Cancel the creation of a base or a mark."""
        if self.add_base or self.add_mark:
            self.add_base = self.add_mark = False
            self.new_base = self.new_mark = None
            self.nb_clicks = 0
            # Remove the point which was drawn
            self.replot_everything()
            self.update_button_states()


    def on_add_base_clicked(self):
        """Activates the creation of a new organ by defining a base."""
        self.add_base = True
        self.add_mark = False
        self.nb_clicks = 0
        self.update_button_states()


    def on_click(self, event):
        # Restore focus on the current canvas
        self.restore_focus()

        if self.toolbar.mode:  # zooming or panning
            return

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

                        # Replot the image with the new base
                        self.replot_everything()

                    self.update_button_states()

            elif self.add_mark:
                x, y = event.xdata, event.ydata
                if x != None and y != None:
                    # On récupère la résolution de l'image affiché
                    xy_scaled = self.current_scale_factor * array([x, y])
                    if self.nb_clicks == 0:
                        self.new_mark = xy_scaled
                        self.nb_clicks += 1
                        self.ax.plot(x, y, 'b+')
                        self.canvas.draw()
                    else:
                        found = self.controller.add_mark(
                            self.cur_image, self.new_mark, xy_scaled)
                        self.nb_clicks = 0
                        self.new_mark = None
                        self.add_mark = False
                        # Remove the point which was drawn, and plot the mark
                        self.replot_everything()
                        if not found:
                            self.show_warning(
                                _("No organ found"),
                                _("The mark has to cross a processed organ."))

                    self.update_button_states()

            if self.add_dist_draw and event.xdata is not None:
                if self.dist_measure_pts == []:
                    self.plt_measure, = self.ax.plot(event.xdata,event.ydata, 'yo-',
                                                     label='measure', zorder=10)
                    self.dist_measure_pts += [event.xdata, event.ydata]
                    self.canvas.draw_idle()
                else:
                    self.plt_measure.set_data((self.dist_measure_pts[0], event.xdata),
                                              (self.dist_measure_pts[1], event.ydata))
                    self.canvas.draw_idle()
                    if self.tk_toplevel_scale_settings is not None:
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

            # Cancel the creation of a base or a mark
            self.cancel_drawing()


    def on_pick(self, event):

        if self.toolbar.mode or self.add_base or self.add_mark or self.add_dist_draw:
            # The click has another purpose
            return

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
                    self.open_analysis(windows.TimeSeriesWindow)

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
            if self.add_base or self.add_mark or self.add_dist_draw:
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

        popup = self.tk_toplevel_organ_settings
        if popup is not None:
            if popup.organ_index == self.cur_organ:
                popup.lift()
                return
            popup.on_close()  # popup for another organ

        # Create and open a popup window
        self.tk_toplevel_organ_settings = OrganSettingsPopup(
                self.parent, self.controller, self.cur_organ)
        self.tk_toplevel_organ_settings.lift()

    def show_time_settings(self):
        """
        Launch a popup window to display and change the time settings.
        """
        if self.no_file():
            return
        if self.tk_toplevel_time_settings is not None:
            self.tk_toplevel_time_settings.lift()
            return

        # Create and open a popup window
        self.tk_toplevel_time_settings = TimeSettingsPopup(
                self.parent, self.controller)
        self.tk_toplevel_time_settings.lift()

    def show_points_to_remove(self):
        """
        Launch a popup window for choosing the number of points to remove from
        the end of the current organ.
        """
        self.floatmenuisopen = False
        if self.tk_toplevel_points_to_remove is not None:
            self.tk_toplevel_points_to_remove.on_close()
        self.tk_toplevel_points_to_remove = PointsToRemovePopup(
                self.parent, self.controller, self.cur_organ)

    def show_steady_state_selection(self):
        """Launch a popup window for selecting the steady-state image."""
        if self.no_file():
            return
        if self.tk_toplevel_steady_state is not None:
            self.tk_toplevel_steady_state.lift()
            return
        self.tk_toplevel_steady_state = SteadyStatePopup(
                self.parent, self.controller)

    ###########################################################################

    ##################### INTERACTIVE SCALE SETTTINGS #########################

    def show_interactive_scale_settings(self):
        """
        Launch a popup window to display and change the scale settings.
        """
        if self.no_file():
            return
        if self.tk_toplevel_scale_settings is not None:
            # If the window already exists but is hidden, lift it on the foreground
            self.tk_toplevel_scale_settings.lift()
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
            self.cm_distance.insert(0, f'{scale_cmpix:.6g}')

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
        # Stop measuring
        self.add_dist_draw = False
        # Let's destroy the window
        self.tk_toplevel_scale_settings.destroy()
        # Reset attributes to None
        self.tk_toplevel_scale_settings = None

    def update_scale_pixel_to_cm(self):
        """Update the pixel-to-cm image scale from entered values."""
        try:
            px = float(self.pixel_distance.get().replace(',', '.'))
            cm = float(self.cm_distance.get().replace(',', '.'))
            if px <= 0 or cm <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                _("Invalid value"),
                _("Please enter two positive distances."),
                parent=self.tk_toplevel_scale_settings)
            return
        scale_cmpix = cm/px

        self.pixel_distance.delete(0, Tk.END)
        self.cm_distance.delete(0, Tk.END)
        self.pixel_distance.insert(0, '1.0')
        self.cm_distance.insert(0, f'{scale_cmpix:.6g}')

        # Set the scale in the Model
        self.controller.set_scale_pixel_to_cm(scale_cmpix)

        # Delete the measuring line segment on the plot
        self.remove_measuring_line()
        # The unit of the marks may have changed
        self.plot_marks(force_redraw=True)

    def remove_measuring_line(self):
        """Delete the measuring line segment on the plot, if there is one."""
        if self.plt_measure is not None:
            self.plt_measure.set_data([], [])
            self.canvas.draw()

    def measure_pixels(self):
        """Measure a reference length in pixels by drawing two points."""
        if not self.add_dist_draw:
            self.add_dist_draw = True
            self.dist_measure_pts = [] # empty points list to store them
            self.remove_measuring_line()

    ###########################################################################

    ########## SETTING THE SPACE STEP FOR ORGAN SKELETON DETECTION ############

    def show_detection_step_setting(self):
        """
        Interactive top level window for setting the space step for organ
        skeleton detection.
        """
        if self.no_file():
            return
        if self.tk_toplevel_detection_step_setting is not None:
            # If the window already exists but is hidden, lift it on the foreground
            self.tk_toplevel_detection_step_setting.lift()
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
                if not 0 < detection_step <= 10:
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    _("Invalid value"),
                    _("Please enter a number between 0 and 10."),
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

        self.base_arrows = []
        self.mark_plot_objects = []
        self.mark_texts = []

        self.image_object = None

        # Set the list of colors used for plotting organ skeletons
        if nb_organs > 20:
            s = nb_organs + 1
        else:
            s = 20
        self.organ_colors = plt.cm.tab20(linspace(0, 1, s))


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
            self.set_plot_objects()
            self.plt_measure = None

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
        self.close_analysis_windows()
        self.close_organ_popups()
        self.controller.remove_organ(organ_index)

        # Update button states (in case there is no organ left)
        self.update_button_states()

        # Replot
        self.replot_everything()


    def remove_all_organs(self):
        """Remove all organs and update display."""
        self.close_analysis_windows()
        self.close_organ_popups()
        self.controller.remove_all_organs()

        # Update button states
        self.update_button_states()

        # Replot
        self.replot_everything()


    def plot_bases(self, force_redraw=False, ratio=None):
        """
        Trace les bases des tiges sur le graphique avec la ligne du centre
        de la tige si le traitement a été effectué.

        force_redraw: Si True, On force matplotlib a retracer la figure
        ratio: avec quelle ratio d'image doit on dessiner les tiges
               (permet de tracer avec des images dont la résolution a été
               diminuée). Par défaut, celui de l'image affichée.
        """
        if ratio is None:
            ratio = 1 / float(self.current_scale_factor)

        oldxlims = self.ax.get_xlim()
        oldylims = self.ax.get_ylim()

        # Let's remove the arrows on the bases
        for a in self.base_arrows:
            a.remove()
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

    def on_add_mark_clicked(self):
        """Activates the interactive addition of a mark.

        See 'on_click' for the handling of click events.
        """
        self.add_mark = True
        self.add_base = False
        self.nb_clicks = 0
        self.update_button_states()


    def remove_all_marks(self):
        """Suppress all marks"""
        self.controller.remove_all_marks()
        self.replot_everything()
        self.update_button_states()


    def plot_marks(self, force_redraw=False, ratio=None):
        """Plot Lagrangian marks on the canvas.

        force_redraw: If True, forces Matplotlib to redraw the figure
        ratio: Image ratio used when plotting tiges
               (for decreased image resolution). If None, use the resolution
               of the displayed image.
        """
        if ratio is None:
            ratio = 1 / float(self.current_scale_factor)

        times, time_units = self.controller.get_time_data()[:2]
        time_unit = time_units["time unit"]

        for i, mark in enumerate(self.controller.get_marks()):
            name = mark["name"]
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
                        label=f"mark_{name}",
                        picker=5)
            else:
                self.mark_plot_objects[i].set_data([start[0] * ratio, end[0] * ratio],
                                                   [start[1] * ratio, end[1] * ratio])

            text = f"{name}\n"
            if time_unit == "image":
                text += f"{self.strings['image']} {time}"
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
        if self.no_processed_organ():
            return
        if self.tk_toplevel_export_time_series is not None:
            self.tk_toplevel_export_time_series.lift()
            return

        # Create and open a popup window
        self.tk_toplevel_export_time_series = TimeSeriesExportPopUp(
                self.parent, self.controller)
        self.tk_toplevel_export_time_series.lift()

    def show_export_average_curvature(self):
        """
        Launch a popup window for choosing how to export average curvature.
        """
        if self.no_processed_organ():
            return
        if self.tk_toplevel_export_average_curvature is not None:
            self.tk_toplevel_export_average_curvature.lift()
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
        if self.no_processed_organ():
            return
        if self.controller.get_number_of_images() <= 1:
            # if the time series is too short, no heatmap
            msg = _("Spatiotemporal heatmaps cannot be created from a series of less then two images.")
            messagebox.showerror(_("Not enough images"), msg)
            return

        for organ_index, organ_name in [
                (i, self.controller.get_organ_name(i))
                for i in self.controller.get_processed_organs()]:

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
                self.run_export(
                    self.controller.export_curvature_heatmap,
                    file_name, organ_index=organ_index)
                self.default_export_folder = os.path.dirname(file_name)

    def ask_csv_file(self, title, proposed_file_name):
        """Ask for a file name. Return an empty string if the user cancels."""
        file_name = filedialog.asksaveasfilename(
                parent=self.parent,
                filetypes=[("Comma Separated Value, csv", "*.csv")],
                defaultextension=".csv",
                title=title,
                initialfile=proposed_file_name,
                initialdir=self.default_export_folder)
        if file_name:
            self.default_export_folder = os.path.dirname(file_name)
        return file_name

    def run_export(self, export, *args, **kwargs):
        """Call an export function, and tell the user if it fails."""
        try:
            export(*args, **kwargs)
        except AnalysisError as error:
            self.show_analysis_error(error)
        except OSError as error:
            # for instance, the file is open in a spreadsheet
            messagebox.showerror(_("The file can not be saved"), str(error))

    def export_global_time_series(self, with_skeletons=False):
        """Export the time series of all organs into a single CSV file."""
        if self.no_processed_organ():
            return
        file_name = self.ask_csv_file(_("Export time series"), "time_series.csv")
        if file_name:
            self.run_export(self.controller.export_global_time_series,
                            file_name, with_skeletons)

    def export_phenotypes(self):
        """Export the parameters estimated with the current model."""
        if self.no_processed_organ():
            return
        if self.model.get() == "No model":
            self.show_warning(_("No model"), _("Please select first a model."))
            return
        file_name = self.ask_csv_file(_("Export phenotype"), "phenotypes.csv")
        if file_name:
            self.run_export(self.controller.export_phenotypes, file_name)

    def export_profile(self):
        """Export the profile of the current organ on the current image."""
        self.floatmenuisopen = False
        organ_name = self.controller.get_organ_name(self.cur_organ)
        file_name = self.ask_csv_file(
            _("Export organ on this image"),
            f"organ_{organ_name}_image_{self.cur_image + 1}.csv")
        if file_name:
            self.run_export(self.controller.export_profile,
                            file_name, self.cur_organ, self.cur_image)

    ###########################################################################

    ################ MESSAGES, AND WINDOWS FOR ANALYSING ORGANS ###############

    def show_warning(self, title, message):
        """Display a warning in a popup window."""
        messagebox.showwarning(title, message)

    def show_analysis_error(self, error):
        """Tell the user why an analysis is not possible."""
        messagebox.showerror(*windows.error_message(error.code))

    def no_file(self):
        """If no file is open, warn the user and return True."""
        if self.cur_image is None:
            self.show_warning(self.strings["Missing data"],
                              _("Load images or result file"))
            return True
        return False

    def no_processed_organ(self):
        """If there is no processed organ, warn the user and return True."""
        if self.no_file():
            return True
        if not self.controller.get_processed_organs():
            self.show_analysis_error(AnalysisError("organ not processed"))
            return True
        return False

    def opener(self, window_class):
        """Return a function which opens an analysis window for the current organ."""
        return lambda: self.open_analysis(window_class)

    def open_analysis(self, window_class, *args):
        """
        Open an analysis window for the current organ (or for all organs if
        the optional argument is None).
        """
        self.floatmenuisopen = False
        if self.no_processed_organ():
            return
        organ_index = args[0] if args else self.cur_organ
        try:
            window = window_class(self, organ_index)
        except AnalysisError as error:
            self.show_analysis_error(error)
        else:
            # Without this reference, the window would not react any more
            self.analysis_windows.append(window)

    def forget_analysis_window(self, window):
        """Called when an analysis window is closed."""
        if window in self.analysis_windows:
            self.analysis_windows.remove(window)

    def close_analysis_windows(self):
        """Close all analysis windows, because their data are outdated."""
        for window in list(self.analysis_windows):
            window.close()
        self.analysis_windows = []

    def close_organ_popups(self):
        """Close the popup windows related to organs."""
        for popup in (self.tk_toplevel_organ_settings,
                      self.tk_toplevel_points_to_remove,
                      self.tk_toplevel_export_time_series,
                      self.tk_toplevel_export_average_curvature):
            if popup is not None:
                popup.on_close()

    def reset(self):
        """Forget everything about the current file, before opening another one."""
        self.close_analysis_windows()
        self.close_organ_popups()
        for popup in (self.tk_toplevel_time_settings, self.tk_toplevel_steady_state):
            if popup is not None:
                popup.on_close()
        if self.tk_toplevel_scale_settings is not None:
            self.destroy_scale_settings_window()
        if self.tk_toplevel_image_list is not None:
            self.destroy_image_list()
        if self.tk_toplevel_detection_step_setting is not None:
            self.tk_toplevel_detection_step_setting.destroy()
            self.tk_toplevel_detection_step_setting = None
        if self.update_imgid is not None:
            self.parent.after_cancel(self.update_imgid)
            self.update_imgid = None

        self.cur_image = None
        self.cur_organ = None
        self.nb_clicks = 0
        self.add_base = self.add_mark = self.add_dist_draw = False
        self.new_base = self.new_mark = None
        self.plt_measure = None

    ###########################################################################

    ########################## LOAD FILES #####################################

    def open_files(self):
        """Load images or an hdf5 file into the GUI.

        If a list of images is loaded, a new hdf5 file will be created.
        """
        if self.controller.is_processing():
            return

        files = filedialog.askopenfilenames(parent=self.parent,
                                            title=_("Select images or result (.h5) file"),
                                            initialdir=self.default_data_folder)

        if files:
            if files[0].endswith('.h5'):  # regular hdf5 data file
                self.open_hdf5_file(files[0])
            elif files[0].endswith('.pkl'):  # outdated cPickle data file
                messagebox.showerror(_("""The file can not be open"""),
                    _("""In Python 3, Interekt does not read pkl """
                        """files. If no corresponding h5 file exists, """
                        """use a Python 2 version of Interekt to """
                        """convert the pkl file into hdf5."""))
            else:  # hopefuly, a list of images
                self.open_images(files)

        # Restore focus on the current canvas
        self.restore_focus()

    def open_hdf5_file(self, hdf5_file):
        """Open a hdf5 file, created by Interekt."""
        # Check whether the hdf5 file contains images
        try:
            nb_images = self.controller.count_images_in_hdf5_file(hdf5_file)
        except OSError as error:
            messagebox.showerror(_("The file can not be open"), str(error))
            return
        if nb_images == 0:
            messagebox.showerror(
                _("No image"),
                f"{_('The data file')} {hdf5_file} {_('contains no image')}.")
            return

        self.reset()
        self.default_data_folder = os.path.dirname(hdf5_file)
        self.controller.load_data_from_hdf5_file(hdf5_file)
        # Postprocess the data, with the current options
        self.controller.postprocess_data()
        self.display_new_file()

    def open_images(self, files):
        """Store images in a new hdf5 file, and open it."""
        folder = os.path.dirname(files[0])
        hdf5_file = os.path.join(folder, 'interekt_data.h5')

        # Does the h5 file already exist?
        if os.path.exists(hdf5_file):
            # Does the user want remove the file and go on?
            if not messagebox.askokcancel(
                    _("""A file 'interekt_data.h5' already exists"""),
                    _("""The file 'interekt_data.h5' already exists. Do you """
                      """want to replace it?""")):
                return

        self.reset()

        def show_progress(nb_imported, nb_images):
            """Tell how many images have been stored."""
            msg1 = _("""Creating the file interekt_data.h5\nin the folder""")
            msg2 = _("""\nConverting images...""")
            self.display_message(f"{msg1} {folder}{msg2} ({nb_imported}/{nb_images})")
            self.progress_bar['value'] = 100 * nb_imported / nb_images
            self.parent.update_idletasks()

        try:
            self.controller.import_images(files, hdf5_file, progress=show_progress)
        except Exception as error:
            # The former file, if any, has been left untouched.
            print(f"Error during image import: {error!r}")
            messagebox.showerror(
                _("""Image can not be saved"""),
                f"{_('The images can not be saved in the h5 file')}.\n{error}")
            self.controller.close_hdf5_file()
            self.update_button_states()
            self.plot_image(None, force_clear=True)
            return
        finally:
            self.progress_bar['value'] = 0

        self.default_data_folder = folder
        self.display_new_file()

    def display_new_file(self):
        """Update the interface after a file has been opened."""
        # If a valid image time interval has been set, or if not all
        # images have a timestamp, do not use image timestamps.
        self.use_photo_times.set(
            self.controller.get_image_time_interval() is None
            and self.controller.all_images_have_timestamp())
        self.update_button_states()
        self.plot_image(0, force_clear=True)

    ###########################################################################

    ########################## IMAGE PROCESSING ###############################

    def launch_process(self):
        """Launch the skeleton extraction process and data processing."""
        if self.controller.is_processing():
            return
        self.close_analysis_windows()
        # Nothing should change during the process.
        for button in (self.button_ouvrir, self.button_add_base,
                       self.button_suppr_all_tiges, self.button_traiter,
                       self.button_addmark, self.button_suppr_all_marks):
            button.config(state=Tk.DISABLED)
        self.controller.launch_process()

    def on_process_completed(self, error=None):
        """
        Called by the Controller after the processing, with an exception if it
        has failed.
        """
        self.update_progress_bar()
        self.button_ouvrir.config(state=Tk.NORMAL)
        self.update_button_states()
        # Replot the current image, with the organ skeletons
        self.replot_everything()
        self.restore_focus()
        if error is not None:
            messagebox.showerror(
                _("Error"), f"{_('The image processing has failed')}.\n{error}")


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
