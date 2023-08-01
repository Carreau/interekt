#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
Created on 2023/03/24.
"""

import os
import queue

from numpy import (array, arange, zeros_like, zeros, ones, linspace, newaxis, NaN, isnan,
                   hstack, ma, exp, log, arctan2, sqrt, sin, cos, pi, mean,
                   timedelta64, argmin, argsort, nonzero, flatnonzero, diff, gradient,
                   rad2deg, deg2rad, quantile, nanquantile, sign,
                   )
from numpy.linalg import norm

from scipy.optimize import fmin
from scipy import interpolate
import pandas as pd

import re
finddigits = re.compile(r'\d+?')
from threading import Thread
from collections import OrderedDict

import gettext  # internationalization

from new_libgravimacro import (ProcessImages, traite_tiges2, traite_tige2,
                               moving_average, compute_moving_window_size,
                               integrate_diff_arc_length,
                               get_tige_curvatures, get_tige_curvatures_for_one_image,
                               plot_sequence,
                               do_intersect,
                               load_results) # 'load_results' is old method for pkl files

import interekt_hdf5_store as h5store

########################## GLOBAL DATA ########################################
strings = dict()  # strings for the user interface, with gettext
tiges_data = None
tiges_names = []
img_object = None
text_object = None
tiges_plot_object = []
tiges_spline_plot_object = []
base_pts_out = None
base_dir_path = None
cur_image = None
cur_tige = None
toptige = None  # top level window for the settings of an organ
add_tige = False
nbclick = 0
base_tiges = []
btige_plt = []
btige_text = []
btige_arrow = []
tiges_colors = None
add_mark = False
marks = []
mark_plt = []
mark_text = []
dtphoto = []
thread_process = None  # To store the thread that run image processing
infos_traitement = None
old_step = 0
add_dist_draw = False
dist_measure_pts = []
pixel_distance = None
cm_distance = None
interekt = None # contains the main window
hdf5file = None # path to hdf5 data file
tk_list_images = None # Tk listbox object which contain the list of images
tk_toplevel_listimages = None # Tk window which displays the list of images
# contains the number of points which have to be removed from the end of organ skeleton
tk_nb_points_to_remove_from_end = None
tk_tige_offset = None # contains the offset for tige skeleton detection
tk_tige_percent_diam = None # contains the diameter multplier for the transverse range of tige skeleton detection
PERCENT_DIAM_DEFAULT = 1.4    # default value chosen by Hugo
CURVATURE_AVERAGING_LENGTH = 2  # Length (in cm) of the zone over which the curvature is averaged

def reset_graph_data():
    """
    Reset all data related to the main Matplotlib plotting axis.

    Usually called before replotting.
    """
    global img_object, text_object, tiges_plot_object, tiges_spline_plot_object
    global btige_plt, btige_text, btige_arrow
    global mark_plt, mark_text

    img_object = None
    text_object = None
    tiges_plot_object = []
    tiges_spline_plot_object = []
    btige_plt = []
    btige_text = []
    btige_arrow = []
    mark_plt = []
    mark_text = []


def reset_globals_data():
    """
    Reset all global variables, ala Fortran.

    Useful when loading a new file.
    """
    print("Reset all variables and data.")

    global data_out, text_object, tige_plot_object, base_pts_out, base_dir_path
    global cur_image, cur_tige, toptige, add_tige, btige_arrow
    global nbclick, base_tiges, btige_plt, btige_text, tiges_colors
    global marks, mark_plt, mark_text
    global dtphoto, local_photo_path, thread_process, infos_traitement
    global old_step, add_dist_draw, dist_measure_pts, pixel_distance, cm_distance
    global tk_list_images, tk_toplevel_listimages
    global tk_tige_offset, tk_tige_percent_diam
    global hdf5file, tiges_data, tiges_names

    # Reset all global variables
    data_out = None
    img_object = None
    text_object = None
    tige_plot_object = None
    base_pts_out = None
    base_dir_path = None
    cur_image = None
    cur_tige = None
    toptige = None
    add_tige = False
    nbclick = 0
    base_tiges = []
    btige_plt = []
    btige_text = []
    btige_arrow = []
    tiges_colors = None
    add_mark = False
    marks = []
    mark_plt = []
    mark_text = []
    photo_datetimes = []
    local_photo_path = False  # If true the photo path is removed
    thread_process = None  # To store the thread that run image processing
    infos_traitement = None
    old_step = 0
    add_dist_draw = False
    dist_measure_pts = []
    pixel_distance = None
    cm_distance = None
    tk_list_images = None
    tk_tige_offset = None
    tk_tige_percent_diam = None
    hdf5file = None
    tiges_data = None
    tiges_names = []

    # If the image list window is open, close it
    if tk_toplevel_listimages:
        tk_toplevel_listimages.destroy()
        tk_toplevel_listimages = None

###############################################################################

class Interekt:

    def __init__(self):

        # Path to the HDF5 file where date are stored
        self.hdf5file = None

        self.infos_traitement = None

        self.photo_datetimes = None

        self.data_out = None
        self.tiges_data = None
        self.tiges_names = None

        # If photo time has to be extracted from EXIFS data
        self.extract_photo_datetime = True

        # If we want to keep angles between 0 and 360 degrees
        self.angle_0_360 = False

        # Set the space step for skeleton detection process
        self.detection_step = None

        # If we want to smooth skeletons with splines
        self.spline_smoothing = False

        # If we want to select an image as steady state
        self.steady_state_image = None  # number of the image at steady state
        # If that steady-state image should be taken into account when
        # plotting time series
        self.exclude_steady_state_from_time_series = False

        # Image scale, i.e. conversion factor from pixel to centimmeters
        self.scale_cmpix = None

        # Theoretical model used for interpreting data
        self.model = "No model"

        # La variable globale update_imgid permet de stocker le after de
        # tkinter qui met a jour la figure en fullresolution et de pouvoir
        # l'annuler si on change l'image trop vite.
        self.update_imgid = None

    @property
    def detection_step(self):
        """
        Return 'detection_step' value. If no value is given, default to 0.3.
        """
        DEFAULT = 0.3
        if self._detection_step is None:
            if self.hdf5file is None:
                self.detection_step = DEFAULT
            else:
                # Look in the h5 file for a stored value.
                # If no value is stored, h5store.get_detection_step
                # will return the default value 0.3
                step = h5store.get_detection_step(self.hdf5file)
                if step is None or not step:
                    step = DEFAULT
                self.detection_step = step
        return self._detection_step

    @detection_step.setter
    def detection_step(self, value):
        """Set 'detection_step' value."""
        self._detection_step = value

    @property
    def scale_cmpix(self):
        """Return the value of the pixel to centimeter conversion."""
        if self.hdf5file is not None:
            self.scale_cmpix = h5store.get_pixelscale(self.hdf5file)
        else:
            self.scale_cmpix = None
        return self._scale_cmpix

    @scale_cmpix.setter
    def scale_cmpix(self, value):
        """Set the value of the pixel to centimeter conversion."""
        self._scale_cmpix = value

    @property
    def spline_smoothing(self):
        return self._spline_smoothing

    @spline_smoothing.setter
    def spline_smoothing(self, value):
        """
        Set 'spline_smoothing' value and recompute data based on the new
        setting.
        """
        self._spline_smoothing = bool(value)
        if self.hdf5file is not None:
            self.Traite_data(save_to_hdf5=True)

#    def set_tiges_colormap(self):
#        """
#        Set the global variable tiges_colors, which is the list of colors used
#        for plotting organ skeletons.
#        """
#        global tiges_colors
#        if len(base_tiges) > 20:
#            s = len(base_tiges)+1
#        else:
#            s = 20
#        try:
#            tiges_colors = mpl.cm.tab20(linspace(0, 1, s))
#        except Exception as e:
#            print(e, "Update Matplotlib!")
#            tiges_colors = mpl.cm.hsv(linspace(0, 1, s))

    def get_hdf5_tigeid(self, gui_tige_id):
        """Returns the id under which the organ is saved in the hdf5 file."""
        tiges_ids = h5store.get_tiges_indices(self.hdf5file)
        tigeid = tiges_ids[gui_tige_id]
        return tigeid

    def load_hdf5_tiges(self):
        """Loads organ data from the hdf5 file and set global variables."""
        global base_tiges, btige_plt, btige_text
        global tiges_plot_object, tiges_spline_plot_object

        # How many organs have been precessed
        Ntiges = h5store.get_number_of_tiges(self.hdf5file)

        # Let's create lists for storing texts and plots for the organs
        btige_plt = [None]*Ntiges
        btige_text = [None]*Ntiges
        tiges_plot_object = [None]*Ntiges
        tiges_spline_plot_object = [None]*Ntiges

        # Loading organ names
        self.tiges_names = h5store.get_tiges_names(self.hdf5file)
        base_tiges = h5store.get_tiges_bases(self.hdf5file)

        # Reloading colormap for the organs to display
#        self.set_tiges_colormap()

        # Get a TigesManager object the hdf5 file data
        self.tiges_data = h5store.get_tigesmanager(self.hdf5file)

    def load_hdf5_file(self, hdf5file):
        """Loads a hdf5 file into Interekt."""
        self.hdf5file = hdf5file

        # Load organ data
        self.load_hdf5_tiges()

        self.extract_photo_datetime = True

        photo_datetimes = h5store.get_images_datetimes(self.hdf5file)

        # Check whether all elements in photo_datetimes are not None.
        # Otherwise, reduce photo_datetimes to an empty list.
        for t in photo_datetimes:
            if t is None:
                print("Error: No timestamp for all photos; photo numbers are used instead.")
                photo_datetimes = []
                break

        # If photo_datetimes is empty, set 'extract_photo_datetime' to False in the GUI.
        if not photo_datetimes:
            self.extract_photo_datetime = False

        self.photo_datetimes = photo_datetimes

        # Retrieve the space step for organ skeleton detection from the hdf5 file
        # self.detection_step = h5store.get_detection_step(self.hdf5file)

        # Retrieve the data on the steady state from the h5 file
        steady_state, exclude_steady_state = h5store.get_steady_state(self.hdf5file)
        self.steady_state_image = steady_state
        self.exclude_steady_state_from_time_series = exclude_steady_state

    ########################## HANDLING OF TIMES ##################################

    def get_time_data(self, unit=None):
        """Returns useful variables for plotting time series.

        'unit' can 'minute', 'hour', our 'day'. If 'unit' is not given,
        the time unit is chosen based on the total duration of the experiment.

        Returns:
        --------
        - times: 1D array of photo times
        - time_units: dictionary with time-related units
        - time_label: label for the time axis in plots (str)
        - graduation: on the time axis of a plot, a tick will be placed
          at each multiple of 'graduation'
        - excluded_image: index of the image to be excluded from time
          series (otberwise, 'None')
        - mask: a mask array for excluding the above-mentioned image
        """

        nb_images = h5store.get_number_of_images(self.hdf5file)

        # We define a mask which will be useful if the steady-state image
        # has to be excluded from time series.
        mask = ones(nb_images, dtype=bool)
        if (self.steady_state_image is not None
                and self.exclude_steady_state_from_time_series):
            excluded_image = self.steady_state_image
            mask[excluded_image] = False
        else:
            excluded_image = None

        if self.extract_photo_datetime and self.photo_datetimes:
            # photos have timestamps

            # time in minutes
            times = array([(t - self.photo_datetimes[0]).total_seconds()
                           for t in self.photo_datetimes]) / 60

            # total duration of the experiment in minutes
            total_minutes = times[mask].max()

            if unit is None:
                # choose time unit and graduation for the graphs,
                # based on the total duration
                if total_minutes < 12 * 60:  # less than 12 hours
                    time_unit = strings["min"]
                    graduation = 60   # a graduation every hour
                elif total_minutes < 24 * 60:  # between 12 and 24 hours
                    times /= 60  # time in hours
                    time_unit = strings["hours"]
                    graduation = 1   # a graduation every hour
                elif total_minutes < 7 * 24 * 60:  # between one day and one week
                    times /= 60  # time in hours
                    time_unit = strings["hours"]
                    graduation = 24   # a graduation every day
                elif total_minutes < 30 * 24 * 60:  # between one week and one month
                    times /= 24 * 60  # time in days
                    time_unit = strings["days"]
                    graduation = 1   # a graduation every day
                elif total_minutes < 3 * 30 * 24 * 60:  # between one month and three month
                    times /= 24 * 60  # time in days
                    time_unit = strings["days"]
                    graduation = 7   # a graduation every week
                elif total_minutes >= 3 * 30 * 24 * 60:  # more than three month
                    times /= 24 * 60  # time in days
                    time_unit = strings["days"]
                    graduation = 30   # a graduation every 30 days
            else:
                if unit == 'min' or 'minute' in unit:
                    time_unit = strings["min"]
                    graduation = 60   # a graduation every hour
                elif 'hour' in unit and total_minutes < 24 * 60:  # between 12 and 24 hours
                    times /= 60  # time in hours
                    time_unit = strings["hours"]
                    graduation = 1   # a graduation every hour
                elif 'hour' in unit and total_minutes >= 24 * 60:  # more than one day
                    times /= 60  # time in hours
                    time_unit = strings["hours"]
                    graduation = 24   # a graduation every day
                elif 'day' in unit and total_minutes < 30 * 24 * 60:  # between one week and one month
                    times /= 24 * 60  # time in days
                    time_unit = strings["days"]
                    graduation = 1   # a graduation every day
                elif 'day' in unit and total_minutes < 3 * 30 * 24 * 60:  # between one month and three month
                    times /= 24 * 60  # time in days
                    time_unit = strings["days"]
                    graduation = 7   # a graduation every week
                elif 'day' in unit and total_minutes >= 3 * 30 * 24 * 60:  # more than three month
                    times /= 24 * 60  # time in days
                    time_unit = strings["days"]
                    graduation = 30   # a graduation every 30 days
                else:
                    raise ValueError("Non-valid 'unit' given.")

            time_label = strings["time"] + " (%s)"%time_unit
            time_units = {"time unit": time_unit,
                          "RER unit": "h-1",
                          "RER unit TeX": r"h$^{-1}$",
                          "dAdt unit": "rad.h-1",
                          "dAdt unit TeX": r"rad.h$^{-1}$"}

        else:
            times = arange(1, nb_images+1)  # time = image number

            # one tick every 60 minutes if photos taken every 6 minutes
            # (this is a legacy from the Murinas project)
            graduation = 10

            time_label = strings["image number"]
            RER_unit = strings["image"] + "-1"
            RER_unit_TeX = strings["image"] + r"$^{-1}$"
            time_units = {"time unit": strings["image"],
                          "RER unit": RER_unit,
                          "RER unit TeX": RER_unit_TeX,
                          "dAdt unit": "rad." + RER_unit,
                          "dAdt unit TeX": r"rad." + RER_unit_TeX}

        return times, time_units, time_label, graduation, excluded_image, mask


    ###############################################################################

    def plot_progress(self, **kwargs):
        self.infos_traitement = kwargs

    def none_print(self, **kwargs):
        output = kwargs

    def check_process(self):
        if thread_process.is_alive():
            sleep(0.02)
            self.check_process()

        else:
            thread_process.join()
            self.infos_traitement = None
            try:
                self.process_data()
            except Exception as e:
                print('Failed to process data')
                print(e)

    def process_data(self):
        """Process the raw skeleton and store data into the hdf5 file."""
        # Get queue result
        self.data_out = self.data_out.get()

        # When it's done get the tiges_data from the data from data_out
        self.tiges_data = self.data_out['data']['tiges_data']

        print("Saving data into the .h5 file")
        for idt in range(len(base_tiges)):
            idhdf = self.get_hdf5_tigeid(idt)
            tige_name = h5store.get_tiges_names(self.hdf5file, idhdf)
            h5store.tige_to_hdf5(self.hdf5file, idhdf, tige_name, base_tiges[idt],
                                 self.tiges_data.xc[idt], self.tiges_data.yc[idt],
                                 self.tiges_data.theta[idt], self.tiges_data.diam[idt],
                                 self.tiges_data.xb1[idt], self.tiges_data.yb1[idt],
                                 self.tiges_data.xb2[idt], self.tiges_data.yb2[idt])

        # Launch processing and save it into the hdf5 file
        print("Processing extracted data")
        self.Traite_data(save_to_hdf5=True)

        # Reload organ data from the hdf5 file
        self.load_hdf5_tiges()

    def launch_process(self):
        """
        Fonction pour lancer le traitement des images chargées dans
        Interekt pour les tiges tracées.
        """
        global old_step, thread_process, Crops_data

        Crops_data = []
        #Windows OK in thread now
        is_thread = True

        if len(base_tiges) > 0:

            #Create a process to start process image (that can into all processors)
            #is_thread = False
            reset_graph_data()
            self.data_out = queue.Queue()

            # On regarde le nombre d'image que l'on a
            Nimgs = h5store.get_number_of_images(self.hdf5file)

#            # Retrieve the detection step from the Tkinter DoubleVar
#            detection_step = self.detection_step
#            if not detection_step:
#                # Look in the h5 file for a stored value.
#                # If no value is stored, h5store.get_detection_step
#                # will return the default value 0.3
#                self.detection_step = h5store.get_detection_step(self.hdf5file)

            # Save the value of detection step into the hdf5 file
            try:
                h5store.save_detection_step(self.hdf5file, self.detection_step)
            except Exception as e:
                print("Failure to update the detection step")
                print(e)

            # Récup les options pour les tiges (seuil de coupure et percent_diam)
            # Attention cela retourne un dictionnaire avec aa['hdf5_id'] = value
            hdf_tiges_seuil_offset = h5store.get_postprocessing(self.hdf5file, 'Tiges_seuil_offset')
            hdf_tiges_percent_diam = h5store.get_postprocessing(self.hdf5file, 'Tiges_percent_diam')

            # Il faut convertir les id hdf en position des tiges qui correspondent a base_tiges
            Tiges_seuil_offset = {}
            Tiges_percent_diam = {}
            for i in range(len(base_tiges)):

                hdf5_tigeid = self.get_hdf5_tigeid(i)

                # Delete all organ-related dictionaries in the hdf5 file
                for dict_name in ('growth_data', 'B_data', 'beta_data', 'gamma_data'):
                    h5store.delete_tige_dict_in_hdf(self.hdf5file, hdf5_tigeid, dict_name)

                if hdf5_tigeid in hdf_tiges_seuil_offset:
                    # On regarde si la valeur enregistrée est pas None et
                    # si c'est le cas on met la valeur de l'offset à 0
                    tmp_offset = hdf_tiges_seuil_offset[hdf5_tigeid]
                    if tmp_offset is None:
                        tmp_offset = 0
                    Tiges_seuil_offset[i] = tmp_offset
                else:
                    Tiges_seuil_offset[i] = 0
                    try:
                        # Mise a jour des données de la tiges dans le fichier hdf5
                        new_data_tige = {"Tiges_seuil_offset": Tiges_seuil_offset[i]}
                        h5store.save_tige_dict_to_hdf(self.hdf5file, hdf5_tigeid, new_data_tige)
                    except Exception as e:
                        print("Failed to update options")
                        print(e)

                if hdf5_tigeid in hdf_tiges_percent_diam:
                    # On regarde si la valeur enregistrée est pas None et
                    # si c'est le cas on met la valeur par défault de percent_diam
                    tmp_percent_diam = hdf_tiges_percent_diam[hdf5_tigeid]
                    if tmp_percent_diam is None:
                        tmp_percent_diam = PERCENT_DIAM_DEFAULT
                    Tiges_percent_diam[i] = tmp_percent_diam
                else:
                    Tiges_percent_diam[i] = PERCENT_DIAM_DEFAULT
                    try:
                        # Mise a jour des données de la tiges dans le fichier hdf5
                        new_data_tige = {'Tiges_percent_diam': Tiges_percent_diam[i]}
                        h5store.save_tige_dict_to_hdf(self.hdf5file, hdf5_tigeid, new_data_tige)
                    except Exception as e:
                        print("Failed to update options")
                        print(e)

            if Nimgs > 0:

                # Doit on faire un pre-processing pour estimer la taille max (en faisant la détection sur la dernière image)
                if Nimgs > 5:
                    # Preprocessing to guess the max size of the objects and set the crop zone for each of them
                    # print('Pre-processing last image (to get maximum plant size)')
                    pre_data = {}

                    pre_data = ProcessImages(file_names=self.hdf5file,
                                             num_images=[Nimgs-1, Nimgs],
                                             num_tiges=len(base_tiges),
                                             base_points=base_tiges, thread=is_thread,
                                             step=self.detection_step,
                                             tiges_seuil_offset=Tiges_seuil_offset,
                                             tiges_percent_diam=Tiges_percent_diam,
                                             output_function=self.none_print)

                    tiges_x = traite_tiges2(pre_data[0]['tiges_data'],
                                            step=self.detection_step,
                                            angle_0_360=self.angle_0_360.get())[0]
                    max_array_size = tiges_x.shape[2] + 100
                    # print("Maximum size for iterations: %i" % max_array_size)

                else:
                    max_array_size = 10000

                # Creation du thread principal qui va traiter toutes les images
                thread_process = Thread(name="ImageProcessing",
                                        target=ProcessImages,
                                        kwargs={'file_names':self.hdf5file,
                                                'num_images':'all',
                                                'num_tiges':len(base_tiges),
                                                'base_points':base_tiges,
                                                'output_function':self.plot_progress,
                                                #'output_function_args': {'root':root},
                                                'thread':is_thread,
                                                'step': self.detection_step,
                                                'outputdata':self.data_out,
                                                'tiges_seuil_offset': Tiges_seuil_offset,
                                                'tiges_percent_diam': Tiges_percent_diam,
                                                'memory_size': max_array_size,
                                                'crops':Crops_data})

                # On lance le thread
                thread_process.setDaemon(True)
                thread_process.start()

                # Lance la fonction qui va surveiller l'avancement du traitement des images
                self.check_process()


    def Traite_data(self, save_to_hdf5=False, causette=True):
        """Fonction qui lance le post processing pour sortir les variation
        temporelles des données issues du traitement des tiges. Elle
        utilise la fonction traite_tiges2 de new_libgravimacro qui permet
        de lisser les squelettes et renvoie les séries temporelles pour
        l'angle au bout (moyennée sur un certain nombre de points le long
        de la tige) "tiges_tip_angles" (dimension Ntiges x Nimages), la taille
        "tiges_lengths" (dimension Ntiges x Nimages), le squelette (x
        centre et y centre) de la tige lissé ("tiges_x", "tige_y",
        dimension Ntiges x Nimages x abscisse curv), un zip(x,y) contenant
        les squelette ("tiges_lines") et la délimitation de la zone le
        long du profil de la tige ou l'on fait la moyenne de l'angle au
        bout ("tiges_measure_zone", dimension Ntiges x Nimages)
        """
        if not self.tiges_data:  # if no tige has been processed
            return

#        # Retrieve the detection step from the h5 file
#        self.detection_step = h5store.get_detection_step(self.hdf5file)

        cutoffs = h5store.get_number_of_points_to_remove_from_organ_end(self.hdf5file)

        tiges_x, tiges_y, tiges_s, tiges_lengths, tiges_angles, tiges_tip_angles, \
                tiges_curvatures, tiges_lines, tiges_measure_zone = traite_tiges2(
                        self.tiges_data, step=self.detection_step, cutoffs=cutoffs,
                        spline_smoothing=self.spline_smoothing,
                        angle_0_360=self.angle_0_360,
                        return_measure_zone=True,
                        causette=causette)

        if save_to_hdf5:
            for id_tige in range(len(tiges_x)):
                data_tmp = {"smooth_xc": tiges_x[id_tige],
                            "smooth_yc": tiges_y[id_tige],
                            "smooth_s": tiges_s[id_tige],
                            "taille": tiges_lengths[id_tige],
                            "angle": tiges_angles[id_tige],
                            "angle_au_bout": tiges_tip_angles[id_tige],
                            "curvatures": tiges_curvatures[id_tige],
                            "angle_zone_de_mesure": tiges_measure_zone[id_tige]}

                tigeidhdf = self.get_hdf5_tigeid(id_tige)
                h5store.save_tige_dict_to_hdf(self.hdf5file, tigeidhdf, data_tmp)
        else:
            return (tiges_x, tiges_y, tiges_s, tiges_lengths, tiges_angles,
                    tiges_tip_angles, tiges_curvatures, tiges_lines, tiges_measure_zone)


    def load_postprocessed_data(self, hdf_tige_id, return_measure_zone=False):
        """
        Fonction pour charger les données issue de traite_tiges2 et
        enregistrées dans le fichier hdf5 pour la tige définit par son
        identifiant dans le fichier hdf.

        Voir la fonction Traite_data()
        """

        # Recuperation des données dont on a besoin
        tiges_x = h5store.get_postprocessing(self.hdf5file, 'smooth_xc', hdf_tige_id)
        tiges_y = h5store.get_postprocessing(self.hdf5file, 'smooth_yc', hdf_tige_id)
        tiges_s = h5store.get_postprocessing(self.hdf5file, 'smooth_s', hdf_tige_id)
        tiges_lengths = h5store.get_postprocessing(self.hdf5file, 'taille', hdf_tige_id)
        tiges_angles = h5store.get_postprocessing(self.hdf5file, 'angle', hdf_tige_id)
        tiges_tip_angles = h5store.get_postprocessing(self.hdf5file, 'angle_au_bout', hdf_tige_id)
        tiges_curvatures = h5store.get_postprocessing(self.hdf5file, 'curvatures', hdf_tige_id)
        if return_measure_zone:
            tiges_measure_zone = h5store.get_postprocessing(self.hdf5file, 'angle_zone_de_mesure',
                                                            hdf_tige_id).tolist()

        # Masque les données invalide qui ont une valeur de -30000
        badval = -30000
        tiges_x = ma.masked_equal(tiges_x, badval)
        tiges_y = ma.masked_equal(tiges_y, badval)
        tiges_s = ma.masked_equal(tiges_s, badval)
        tiges_lengths = ma.masked_equal(tiges_lengths, badval)
        tiges_angles = ma.masked_equal(tiges_angles, badval)
        tiges_tip_angles = ma.masked_equal(tiges_tip_angles, badval)
        tiges_curvatures = ma.masked_equal(tiges_curvatures, badval)

        tiges_lines = ma.dstack((tiges_x, tiges_y))

        if return_measure_zone:
            return (tiges_x, tiges_y, tiges_s, tiges_lengths, tiges_angles,
                    tiges_tip_angles, tiges_curvatures, tiges_lines, tiges_measure_zone)
        else:
            return (tiges_x, tiges_y, tiges_s, tiges_lengths, tiges_angles,
                    tiges_tip_angles, tiges_curvatures, tiges_lines)

    ################################ EXPORT METHODS ###############################


    def export_curvature_heatmaps(self, file_name, time_unit=None):
        """
        For each organ, export the curvature heatmap C(s, t) into a CSV separate file.

        The values of C(s, t) will be stored in the following format:

            s1          s2          s3          ...
        t1  C(s1, t1)   C(s2, t1)   C(s2, t1)   ...
        t2  C(s1, t2)   C(s2, t2)   C(s2, t2)   ...
        .   .           .           .           .
        .   .           .           .           .
        .   .           .           .           .

        """
        times, time_units, time_label, graduation, excluded_image, mask \
                = self.get_time_data(unit=time_unit)

        if len(times) <= 1:  # if the time series is too short, no heatmap
            print(_("Spatiotemporal heatmaps cannot be created from a series of less then two images."))
            return

        nb_organs = len(base_tiges)

        name, ext = os.path.splitext(file_name)
        if ext == '.csv':
            file_name = name

        for i in range(nb_organs):

            # Retrieving the organ id from the hdf5 file
            organ_id = self.get_hdf5_tigeid(i)
            organ_name = h5store.get_tiges_names(self.hdf5file, organ_id)

            if nb_organs > 1:
                file_name_i = file_name + '_' + organ_name + '.csv'
            else:
                file_name_i = file_name + '.csv'

            # Retrieving useful data as spacetime 2D-arrays
            s, C = self.load_postprocessed_data(organ_id)[2::4]

            # Scaling
            if self.scale_cmpix is not None:
                s *= self.scale_cmpix
                C /= self.scale_cmpix

            # If the steady-state image has to be excluded from time series
            # (for instance because it has been taken a very long time after other images)
            if excluded_image is not None:
                times = times[mask]
                s = s[mask]
                C = C[mask]

            last_row = -1
            while isinstance(s[last_row].max(), ma.core.MaskedConstant) and last_row >= -len(s):
                last_row -= 1
            last_row += len(s)
            s = s[:last_row + 1]
            C = C[:last_row + 1]
            imax = flatnonzero(s[last_row].mask == False).max() + 1
            s = s[:,:imax]
            C = C[:,:imax]

            # Convertion into Pandas DataFrame
            df = pd.DataFrame(C, columns=s[last_row], index=times[:last_row+1])

            # Export to CSV file
            df.to_csv(file_name_i)


########################### Language stuff ################################

def set_string_variables():
    # Text strings to be translated
    global strings
    strings["organ"] = _("organ")
    strings["Organ"] = _("Organ")
    strings["for organ"] = _("for organ")
    strings["image"] = _("image")
    strings["image number"] = _("image number")
    strings["photo"] = _("photo")
    strings["photo number"] = _("photo number")
    strings["time"] = _("time")
    strings["Time"] = _("Time")
    strings["min"] = _("min")
    strings["days"] = _("days")
    strings["hours"] = _("hours")
    strings["length"] = _("length")
    strings["s"] = _("curvilinear abscissa")
    strings["radius"] = _("radius")
    strings["angle"] = _("angle")
    strings["tip angle"] = _("tip angle")
    strings["degree"] = _("(deg)")
    strings["curvature"] = _("curvature")
    strings["Spatiotemporal heatmaps"] = _("Spatiotemporal heatmaps")
    strings["growth length"] = _("growth length")
    strings["residuals"] = _("residuals")
    strings["initial"] = _("initial")
    strings["Missing data"] = _("Missing data")
    strings["Unit mismatch"] = _("Unit mismatch")

# Set the local directory
localedir = 'locales'

gettext_lang = gettext.translation(
    'interekt',
    localedir=os.path.normpath(
        os.path.join(os.path.dirname(__file__), localedir)
    ),
    languages=["en"],
    fallback=True,
)
gettext_lang.install()
set_string_variables()

