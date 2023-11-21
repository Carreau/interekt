#!/usr/bin/python
# -*- coding: utf-8 -*-

"""
Created on Mon May 18 14:14:54 2015

Interekt: INTERactive Exploration of Kinematics and Tropisms

Graphical user interface for analyzing plant organ movements from sequences of
photographs.

@authors: Hugo Chauvet and Félix Hartmann

Changes:
16/01/2023: [Félix] Change the way photo creation time is imported, to allow for photo
                    edition before import into Interekt.
03/01/2023: [Félix] Function for exporting curvature heatmaps to CSV file.
01/08/2022: [Félix] Implementation of the AC model.
24/06/2022: [Félix] Option for smoothing skeletons with splines.
04/02/2022: [Félix] More versatile version, which deals with poplar stems and has a
                    contextual organ menu based on the conceptual model chosen.
09/04/2021: [Félix] Multilingual support for English, Esperanto and French + bugfixes.
05/10/2020: [Félix] A lot of changes: bugfixes for Py2/3 compatibility
                    + multilingual support with gettext (English-only for now)
                    + partial refactoring, for the multilingual support
                    + new ways of estimating the growth length
                    + new estimation of B, with the selection of a steady-state image
04/06/2020: [Félix] Transition to Python3, while maintaining compatibility with Python2.
29/05/2020: [Félix] Adding growth rate estimation for computing beta_tilde and beta_tilde
                    + improved export of phenotyping data to CSV file.
20/01/2020: [Félix] Adding Lagrangian marks
                    + popup window for manualy estimating the growth length using curvature heatmap
06/09/2019: [Hugo] Fin de la première version compatible HDF5
19/07/2019: [Félix] Ajout du calcul de gamma pour expérience sous clinostat, Hugo ajout de la fonction reset_globals_data
04/05/2019: [Hugo] Correct bugs on export when tige_id_mapper was defined with string names for bases. Allow float in the slide to select sensitivity.
24/09/2018: [Hugo] Remove test dectection (ne marche pas en Thread avec matplotlib!) + Correction bug pour traiter une seule image.
08/06/2018: [Hugo] Correct queue.qsize() bug in osX (car marche pas sur cette plateforme
18/04/2018: [Hugo] correct datetime bug. Set percent_diam to 1.4 in MethodOlivier (previous 0.9). Windows system can now use thread
22/10/2017: [Hugo] Optimisation du positionnement du GUI, utilisation de Tk.grid a la place de Tk.pack
16/10/2015: [Hugo] Ajout de divers options pour la tige (suppression etc..) avec menu click droit
                   +Refactorisation de plot_image et de la gestion du global_tige_id_mapper (pour gerer les suppressions)

30/07/2015: [Hugo] Correction bugs pour les racines dans libgravimacro + Ajout visu position de la moyenne de l'ange + Ajout d'options pour le temps des photos
25/05/2015: [Hugo] Ajout des menus pour l'export des moyennes par tiges et pour toutes les tiges + figures
20/05/2015: [Hugo] Première version
"""

__version__ = '2023-08-03'

import sys, os
import time
import queue

import tkinter as Tk

from numpy import (array, arange, zeros_like, zeros, ones, linspace, newaxis, NaN, isnan,
                   hstack, ma, exp, log, arctan2, sqrt, sin, cos, pi, mean,
                   timedelta64, argmin, argsort, nonzero, flatnonzero, diff, gradient,
                   rad2deg, deg2rad, quantile, nanquantile, sign,
                   )

import pandas as pd

from threading import Thread
from collections import OrderedDict

import gettext  # internationalization

from new_libgravimacro import (ProcessImages, traite_tiges2,
                               moving_average, compute_moving_window_size,
                               integrate_diff_arc_length,
                               get_tige_curvatures, get_tige_curvatures_for_one_image,
                               plot_sequence, do_intersect)

import interekt_hdf5_store as h5store

########################## GLOBAL DATA ########################################
hdf5_file = None
PERCENT_DIAM_DEFAULT = 1.4    # default value chosen by Hugo
###############################################################################

class Interekt:

    def __init__(self):

        # Store the thread that runs image processing
        self.processing_thread = None

        # Data on the image-processing thread
        self.data_out = None
        self.processing_infos = None

        # Path to the HDF5 file where data are stored
        self.hdf5_file = None

        # Number of images which have been loaded as a sequence
        self.nb_images = 0

        # Photo creation datetimes extracted from EXIF data, if available
        self.photo_times = None

        # Processed organs
        self.nb_organs = None
        self.organ_names = None
        self.organ_bases = None
        self.organ_data = None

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

    @property
    def detection_step(self):
        """
        Return 'detection_step' value. If no value is given, default to 0.3.
        """
        DEFAULT = 0.3
        if self._detection_step is None:
            if self.hdf5_file is None:
                self.detection_step = DEFAULT
            else:
                # Look in the h5 file for a stored value.
                # If no value is stored, h5store.get_detection_step
                # will return the default value 0.3
                step = h5store.get_detection_step(self.hdf5_file)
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
        if self.hdf5_file is not None:
            self.scale_cmpix = h5store.get_pixelscale(self.hdf5_file)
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
        if self.hdf5_file is not None:
            self.postprocess_data(save_to_hdf5=True)

    @property
    def angle_0_360(self):
        return self._angle_0_360

    @angle_0_360.setter
    def angle_0_360(self, value):
        """
        Set 'angle_0_360' value and recompute data based on the new
        setting.
        """
        self._angle_0_360 = bool(value)
        if self.hdf5_file is not None:
            self.postprocess_data(save_to_hdf5=True)

    ###########################################################################

    ############################# DATA LOADING ################################

    def load_organ_data(self):
        """Load organ data from the HDF5 data file."""

        # How many organs have been precessed
        self.nb_organs = h5store.get_number_of_tiges(self.hdf5_file)

        # Loading organ names
        self.organ_names = h5store.get_tiges_names(self.hdf5_file)

        # Load organ bases coordinates
        self.organ_bases = h5store.get_tiges_bases(self.hdf5_file)

        # Get a TigesManager object the hdf5 file data
        self.organ_data = h5store.get_tigesmanager(self.hdf5_file)

    def load_hdf5_file(self, hdf5_file):
        """Load data from a HDF5 file into Interekt.

        Returns True if photo datetime extraction succeeded. False otherwise.
        """
        self.hdf5_file = hdf5_file

        # Set the number of images
        self.nb_images = h5store.get_number_of_images(self.hdf5_file)

        # Load organ data
        self.load_organ_data()

        photo_times = h5store.get_images_datetimes(self.hdf5_file)

        # Check whether all elements in photo_times are not None.
        # Otherwise, reduce photo_times to an empty list.
        for t in photo_times:
            if t is None:
                print("Error: No timestamp for all photos; photo numbers are used instead.")
                photo_times = []
                break

        self.photo_times = photo_times

        # Retrieve the space step for organ skeleton detection from the hdf5 file
        self.detection_step = h5store.get_detection_step(self.hdf5_file)

        # Retrieve the data on the steady state from the h5 file
        steady_state, exclude_steady_state = h5store.get_steady_state(self.hdf5_file)
        self.steady_state_image = steady_state
        self.exclude_steady_state_from_time_series = exclude_steady_state

        if self.photo_times:
            return True
        else:
            return False

    ###############################################################################

    ############################## DATA PROCESSING ################################

    def plot_progress(self, **kwargs):
        self.processing_infos = kwargs

    def none_print(self, **kwargs):
        output = kwargs

    def check_process(self):
        if self.processing_thread.is_alive():
            time.sleep(0.02)
            self.check_process()

        else:
            self.processing_thread.join()
            self.processing_infos = None
            try:
                self.process_data()
            except Exception as e:
                print('Failed to process data')
                print(e)

    def process_data(self):
        """Process the raw skeleton and store data into the hdf5 file."""
        # Get queue result
        self.data_out = self.data_out.get()

        # When it's done get the organ_data from data_out
        self.organ_data = self.data_out['data']['tiges_data']

        print("Saving data into the .h5 file")
        for idx in range(self.nb_organs):
            organ_name = self.organ_names[idx]
            hdf5_idx = self.get_hdf5_organ_index(idx)
            h5store.tige_to_hdf5(self.hdf5_file, hdf5_idx, organ_name,
                                 self.organ_bases[idx],
                                 self.organ_data.xc[idx], self.organ_data.yc[idx],
                                 self.organ_data.theta[idx], self.organ_data.diam[idx],
                                 self.organ_data.xb1[idx], self.organ_data.yb1[idx],
                                 self.organ_data.xb2[idx], self.organ_data.yb2[idx])

        # Launch processing and save it into the hdf5 file
        print("Processing extracted data")
        self.postprocess_data(save_to_hdf5=True)

        # Reload organ data from the hdf5 file
        self.load_organ_data()

    def launch_process(self):
        """Launch the skeleton extraction process.

        The process is launched on each organ base given by the user.
        """
        Crops_data = []
        is_thread = True

        if self.nb_organs > 0:

            # Create a process to start image processing
            # is_thread = False
            self.data_out = queue.Queue()

            # Save the value of detection step into the hdf5 file
            try:
                h5store.save_detection_step(self.hdf5_file, self.detection_step)
            except Exception as e:
                print("Failure to update the detection step")
                print(e)

            # Retrieve organ options (sensitivity threshold offsets and diameter ranges
            # for organ detection) as dictionaries whose keys are HDF5 indices.
            hdf5_threshold_offsets = self.get_postprocessed_dict('Tiges_seuil_offset')
            hdf5_diameter_ranges = self.get_postprocessed_dict('Tiges_percent_diam')

            # We need to create new dictionaries, whose keys are simple organ indices
            # instead of HDF5 organ indices.
            threshold_offsets = {}
            diameter_ranges = {}
            for organ_index in range(self.nb_organs):

                # Delete all organ-related dictionaries in the HDF5 file
                for dict_name in ('growth_data', 'B_data', 'beta_data', 'gamma_data'):
                    self.delete_organ_data_dict(dict_name, organ_index)

                hdf5_organ_index = self.get_hdf5_organ_index(organ_index)

                if hdf5_organ_index in hdf5_threshold_offsets:
                    # Check whether the saved value of the offset is None.
                    # In this case, set the offset to 0.
                    tmp_offset = hdf5_threshold_offsets[hdf5_organ_index]
                    if tmp_offset is None:
                        tmp_offset = 0
                    threshold_offsets[organ_index] = tmp_offset
                else:
                    threshold_offsets[organ_index] = 0
                    try:
                        # Update organ data in the HDF5 file.
                        new_organ_dict = {"Tiges_seuil_offset":
                                          threshold_offsets[organ_index]}
                        self.save_organ_data_dict(new_organ_dict, organ_index)
                    except Exception as e:
                        print("Failed to update the sensitivity threshold offset")
                        print(e)

                if hdf5_organ_index in hdf5_diameter_ranges:
                    # Check whether the saved value of the diameter range is None.
                    # In this case, set the diameter range to its default value.
                    tmp_diameter_range = hdf5_diameter_ranges[hdf5_organ_index]
                    if tmp_diameter_range is None:
                        tmp_diameter_range = PERCENT_DIAM_DEFAULT
                    diameter_ranges[organ_index] = tmp_diameter_range
                else:
                    diameter_ranges[organ_index] = PERCENT_DIAM_DEFAULT
                    try:
                        # Update organ data in the HDF5 file.
                        new_organ_dict = {'Tiges_percent_diam':
                                          diameter_ranges[organ_index]}
                        self.save_organ_data_dict(new_organ_dict, organ_index)
                    except Exception as e:
                        print("Failed to update the diameter detection range")
                        print(e)

            if self.nb_images > 0:

                if self.nb_images > 5:
                    # Preprocessing to guess the max size of the objects and set the crop
                    # zone for each of them.
                    pre_data = ProcessImages(file_names=self.hdf5_file,
                                             num_images=[self.nb_images-1, self.nb_images],
                                             num_tiges=self.nb_organs,
                                             base_points=self.organ_bases,
                                             thread=is_thread,
                                             step=self.detection_step,
                                             tiges_seuil_offset=threshold_offsets,
                                             tiges_percent_diam=diameter_ranges,
                                             output_function=self.none_print)

                    organs_x = traite_tiges2(pre_data[0]['tiges_data'],
                                             step=self.detection_step,
                                             angle_0_360=self.angle_0_360)[0]
                    max_array_size = organs_x.shape[2] + 100

                else:
                    max_array_size = 10000

                # Create the main thread, which will process the whole image sequence
                self.processing_thread = Thread(
                        name="ImageProcessing",
                        target=ProcessImages,
                        kwargs={'file_names':self.hdf5_file,
                                'num_images':'all',
                                'num_tiges':self.nb_organs,
                                'base_points':self.organ_bases,
                                'output_function':self.plot_progress,
                                #'output_function_args': {'root':root},
                                'thread':is_thread,
                                'step': self.detection_step,
                                'outputdata':self.data_out,
                                'tiges_seuil_offset': threshold_offsets,
                                'tiges_percent_diam': diameter_ranges,
                                'memory_size': max_array_size,
                                'crops': Crops_data})

                # Launch the thread
                self.processing_thread.setDaemon(True)
                self.processing_thread.start()

                # Launch the method which will monitor how image processing is proceeding
                self.check_process()


    def postprocess_data(self, save_to_hdf5=False, causette=True):
        """Launch postprocessing to compute useful spatiotemporal data.

        This method calls 'traite_tiges2' from 'new_libgravimacro' to smooth the extracted
        skeletons and compute lengths, angles and curvatures.
        """
        if not self.organ_data:  # if no organ has been processed
            return

        cutoffs = self.get_number_of_points_to_remove_from_organ_end()

        organs_x, organs_y, organs_s, organs_lengths, organs_angles, organs_tip_angles, \
                organs_curvatures, organs_lines, organs_measure_zone = traite_tiges2(
                        self.organ_data, step=self.detection_step, cutoffs=cutoffs,
                        spline_smoothing=self.spline_smoothing,
                        angle_0_360=self.angle_0_360,
                        return_measure_zone=True,
                        causette=causette)

        if save_to_hdf5:
            for organ_index in range(len(organs_x)):
                data_tmp = {"smooth_xc": organs_x[organ_index],
                            "smooth_yc": organs_y[organ_index],
                            "smooth_s": organs_s[organ_index],
                            "taille": organs_lengths[organ_index],
                            "angle": organs_angles[organ_index],
                            "angle_au_bout": organs_tip_angles[organ_index],
                            "curvatures": organs_curvatures[organ_index],
                            "angle_zone_de_mesure": organs_measure_zone[organ_index]}

                self.save_organ_data_dict(data_tmp, organ_index)
        else:
            return (organs_x, organs_y, organs_s, organs_lengths, organs_angles,
                    organs_tip_angles, organs_curvatures, organs_lines,
                    organs_measure_zone)

    ###############################################################################

    ############################ DATA HANDLING ####################################

    def get_hdf5_organ_indices(self):
        """
        Return the list of indices under which the organs are saved
        in the HDF5 file.
        """
        return h5store.get_tiges_indices(self.hdf5_file)

    def get_hdf5_organ_index(self, organ_index):
        """Return the index under which the organ is saved in the HDF5 file."""
        return self.get_hdf5_organ_indices()[organ_index]

    def create_new_organ(self, base):
        """Create and store a new organ given its base."""
        # The new organ index should be higher than the highest already existing index
        organ_indices = self.get_hdf5_organ_indices()
        if not organ_indices:
            # it's the first organ
            new_organ_index = 1
        else:
            # add 1 to the highest index
            new_organ_index = max(organ_indices) + 1

        h5store.create_tige_in_hdf(self.hdf5_file, new_organ_index)

        # The base points of the new organ have to be saved
        h5store.save_base_tige(self.hdf5_file, new_organ_index, base)

        # Create a name for the new organ, actually its index
        h5store.save_tige_name(self.hdf5_file, new_organ_index, str(new_organ_index))

        # Load organ data from the HDF5 file into the model
        self.load_organ_data()

    def remove_organ(self, organ_index):
        """Remove a given organ (or only base)."""
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
        h5store.delete_tige(self.hdf5_file, hdf5_organ_id)
        # Load organ data from the HDF5 file into the model
        self.load_organ_data()

    def remove_all_organs(self):
        """Remove all organs / bases."""
        hdf5_organ_indices = self.get_hdf5_organ_indices()
        for hdf5_organ_id in hdf5_organ_indices:
            h5store.delete_tige(self.hdf5_file, hdf5_organ_id)
        # Load organ data from the HDF5 file into the model
        self.load_organ_data()

    def is_data(self, data_name, organ_index):
        """Return True if the given data exist for the given organ."""
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
        return h5store.is_data(self.hdf5_file, data_name, hdf5_organ_id)

    def get_postprocessed_dict(self, dict_name, organ_index=None):
        """Get selected data from postprocessing as a dictionnary.

        Parameters
        ----------
        dict_name, str:
            Name of the dictionary containing the data to retrieve.
            This name should match a group or a variable in the group
            "data/tige{tige_num}/postprocessing" of HDF5 file.

        organ_index, None or int:
            Organ index from which we want to retrieve data.
            If None, return a dictionary whose keys are organ indexes and
            values are the required postprocessed dictionary.
        """
        if organ_index is not None:
            hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
            return h5store.get_postprocessing(self.hdf5_file, dict_name,
                                              organ_index=hdf5_organ_id)
        else:
            return h5store.get_postprocessing(self.hdf5_file, dict_name)

    def get_postprocessed_data(self, organ_index, return_measure_zone=False):
        """
        Fonction pour charger les données issue de traite_tiges2 et
        enregistrées dans le fichier hdf5 pour la tige définit par son
        identifiant dans le fichier hdf.

        Voir la fonction postprocess_data()
        """
        h5_file = self.hdf5_file
        h5_id = self.get_hdf5_organ_index(organ_index)

        # Recuperation des données dont on a besoin
        organ_x = self.get_postprocessed_dict(h5_file, 'smooth_xc', h5_id)
        organ_y = h5store.get_postprocessing(h5_file, 'smooth_yc', h5_id)
        organ_s = h5store.get_postprocessing(h5_file, 'smooth_s', h5_id)
        organ_lengths = h5store.get_postprocessing(h5_file, 'taille', h5_id)
        organ_angles = h5store.get_postprocessing(h5_file, 'angle', h5_id)
        organ_tip_angles = self.get_postprocessed_dict(h5_file, 'angle_au_bout', h5_id)
        organ_curvatures = h5store.get_postprocessing(h5_file, 'curvatures', h5_id)
        if return_measure_zone:
            organ_measure_zone = h5store.get_postprocessing(
                    h5_file, 'angle_zone_de_mesure', h5_id).tolist()

        # Masque les données invalide qui ont une valeur de -30000
        badval = -30000
        organ_x = ma.masked_equal(organ_x, badval)
        organ_y = ma.masked_equal(organ_y, badval)
        organ_s = ma.masked_equal(organ_s, badval)
        organ_lengths = ma.masked_equal(organ_lengths, badval)
        organ_angles = ma.masked_equal(organ_angles, badval)
        organ_tip_angles = ma.masked_equal(organ_tip_angles, badval)
        organ_curvatures = ma.masked_equal(organ_curvatures, badval)

        organ_lines = ma.dstack((organ_x, organ_y))

        if return_measure_zone:
            return (organ_x, organ_y, organ_s, organ_lengths, organ_angles,
                    organ_tip_angles, organ_curvatures, organ_lines, organ_measure_zone)
        else:
            return (organ_x, organ_y, organ_s, organ_lengths, organ_angles,
                    organ_tip_angles, organ_curvatures, organ_lines)

    def get_number_of_points_to_remove_from_organ_end(self, organ_index=None):
        """
        Return the number of points to remove from the end of organ skeletons.

        If an 'organ_index' is given, return the number of points only for
        this organ. Otherwise, return a list.
        """
        hdf5_organ_id = None
        if organ_index is not None:
            hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
        return h5store.get_number_of_points_to_remove_from_organ_end(
                self.hdf5_file, tige_id=hdf5_organ_id)

    def save_organ_name(self, organ_name, organ_index):
        """Save the name of a given organ."""
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
        h5store.save_tige_name(self.hdf5_file, hdf5_organ_id, organ_name)
        self.load_organ_data()

    def save_organ_data_dict(self, dictionary, organ_index):
        """Save a dictionary of data for a given organ."""
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
        h5store.save_tige_dict_to_hdf(self.hdf5_file, hdf5_organ_id, dictionary)

    def delete_organ_data_dict(self, dict_name, organ_index=None):
        """Delete a dictionary of data for a given organ in the HDF5 file.

        If 'organ_index' is None, the dictionary is deleted for all organs.
        """
        if organ_index is not None:
            hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
            h5store.delete_tige_dict_in_hdf(self.hdf5_file, hdf5_organ_id, dict_name)
        else:
            # iterate over all organs
            for organ_index in range(self.nb_organs):
                hdf5_organ_id = self.get_hdf5_organ_index(organ_index)
                h5store.delete_tige_dict_in_hdf(self.hdf5_file, hdf5_organ_id, dict_name)

    ###############################################################################

    ########################## IMAGE-RELATED METHODS ##############################

    def get_image(self, image_index, resolution):
        """Return an image from the HDF5 file at a given resolution."""
        return h5store.open_hdf5_image(self.hdf5_file, image_index, resolution)

    def get_image_name(self, image_index):
        """Return the name of a given image from the HDF5 file."""
        return h5store.get_images_names(self.hdf5_file, img_pos=image_index)

    def get_image_names(self):
        """Return the list of image names from the HDF5 file."""
        return h5store.get_images_names(self.hdf5_file)

    def get_image_scale_factors(self, resolution):
        """Return the scale factors of the images for a given resolution."""
        return h5store.get_image_scale(self.hdf5_file, resolution)

    ###############################################################################

    ########################## HANDLING OF TIMES ##################################

    def get_time_data(self, unit=None):
        """Return useful variables for plotting time series.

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

        # We define a mask which will be useful if the steady-state image
        # has to be excluded from time series.
        mask = ones(self.nb_images, dtype=bool)
        if (self.steady_state_image is not None
                and self.exclude_steady_state_from_time_series):
            excluded_image = self.steady_state_image
            mask[excluded_image] = False
        else:
            excluded_image = None

        if self.photo_times:
            # photos have timestamps

            # time in minutes
            times = array([(t - self.photo_times[0]).total_seconds()
                           for t in self.photo_times]) / 60

            # total duration of the experiment in minutes
            total_minutes = times[mask].max()

            if unit is None:
                # choose time unit and graduation for the graphs,
                # based on the total duration
                if total_minutes < 12 * 60:  # less than 12 hours
                    time_unit = "min"
                    graduation = 60   # a graduation every hour
                elif total_minutes < 24 * 60:  # between 12 and 24 hours
                    times /= 60  # time in hours
                    time_unit = "hours"
                    graduation = 1   # a graduation every hour
                elif total_minutes < 7 * 24 * 60:  # between one day and one week
                    times /= 60  # time in hours
                    time_unit = "hours"
                    graduation = 24   # a graduation every day
                elif total_minutes < 30 * 24 * 60:  # between one week and one month
                    times /= 24 * 60  # time in days
                    time_unit = "days"
                    graduation = 1   # a graduation every day
                elif total_minutes < 3 * 30 * 24 * 60:  # between one month and three month
                    times /= 24 * 60  # time in days
                    time_unit = "days"
                    graduation = 7   # a graduation every week
                elif total_minutes >= 3 * 30 * 24 * 60:  # more than three month
                    times /= 24 * 60  # time in days
                    time_unit = "days"
                    graduation = 30   # a graduation every 30 days
            else:
                if unit == 'min' or 'minute' in unit:
                    time_unit = "min"
                    graduation = 60   # a graduation every hour
                elif 'hour' in unit and total_minutes < 24 * 60:  # between 12 and 24 hours
                    times /= 60  # time in hours
                    time_unit = "hours"
                    graduation = 1   # a graduation every hour
                elif 'hour' in unit and total_minutes >= 24 * 60:  # more than one day
                    times /= 60  # time in hours
                    time_unit = "hours"
                    graduation = 24   # a graduation every day
                elif 'day' in unit and total_minutes < 30 * 24 * 60:  # between one week and one month
                    times /= 24 * 60  # time in days
                    time_unit = "days"
                    graduation = 1   # a graduation every day
                elif 'day' in unit and total_minutes < 3 * 30 * 24 * 60:  # between one month and three month
                    times /= 24 * 60  # time in days
                    time_unit = "days"
                    graduation = 7   # a graduation every week
                elif 'day' in unit and total_minutes >= 3 * 30 * 24 * 60:  # more than three month
                    times /= 24 * 60  # time in days
                    time_unit = "days"
                    graduation = 30   # a graduation every 30 days
                else:
                    raise ValueError("Non-valid 'unit' given.")

            time_label = "time" + " (%s)"%time_unit
            time_units = {"time unit": time_unit,
                          "RER unit": "h-1",
                          "RER unit TeX": r"h$^{-1}$",
                          "dAdt unit": "rad.h-1",
                          "dAdt unit TeX": r"rad.h$^{-1}$"}

        else:
            times = arange(1, self.nb_images+1)  # time = image number

            # one tick every 60 minutes if photos taken every 6 minutes
            # (this is a legacy from the Murinas project)
            graduation = 10

            time_label = "image number"
            RER_unit = "image" + "-1"
            RER_unit_TeX = "image" + r"$^{-1}$"
            time_units = {"time unit": "image",
                          "RER unit": RER_unit,
                          "RER unit TeX": RER_unit_TeX,
                          "dAdt unit": "rad." + RER_unit,
                          "dAdt unit TeX": r"rad." + RER_unit_TeX}

        return times, time_units, time_label, graduation, excluded_image, mask

    ###############################################################################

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

        name, ext = os.path.splitext(file_name)
        if ext == '.csv':
            file_name = name

        for i in range(self.nb_organs):

            # Retrieving the organ id from the hdf5 file
            organ_id = self.get_hdf5_organ_index(i)
            organ_name = h5store.get_tiges_names(self.hdf5_file, organ_id)

            if self.nb_organs > 1:
                file_name_i = file_name + '_' + organ_name + '.csv'
            else:
                file_name_i = file_name + '.csv'

            # Retrieving useful data as spacetime 2D-arrays
            s, C = self.get_postprocessed_data(organ_id)[2::4]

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


########################### Language selection ################################

# Set the local directory
localedir = 'locales'

LANGUAGES = OrderedDict({
    "English":"en",
    "Esperanto":"eo",
    "Français":"fr",
})

def set_lang(lang):
    gettext_lang = gettext.translation(
        'interekt',
        localedir=os.path.normpath(
            os.path.join(os.path.dirname(__file__), localedir)
        ),
        languages=[lang],
        fallback=True,
    )
    gettext_lang.install()


class LanguageSelector:

    def __init__(self, parent):
        self.parent = parent
        self.tk_lang = Tk.StringVar()
        self.language_selector = Tk.Toplevel(self.parent, takefocus=True)
        self.language_selector.transient(self.parent)
        self.language_selector.title("Language")
        for lang, lang_code in LANGUAGES.items():
            Tk.Radiobutton(self.language_selector,
                           text=lang,
                           indicatoron=0,  # clickable text instead of circular holes
                           value=lang_code,
                           width=20,
                           padx=20,
                           variable=self.tk_lang,
                           command=self.launch,
                          ).pack(anchor=Tk.W)

    def launch(self):
        global hdf5_file

        lang = self.tk_lang.get()
        set_lang(lang)

        self.language_selector.destroy()

        interekt = Interekt()

        view = View(self.parent, version=__version__)

        controller = Controller(interekt, view)

        view.set_controller(controller)

        # If a data file has been given in command line, load it now
        if hdf5_file is not None:
            interekt.load_hdf5_file(hdf5_file)
            interekt.postprocess_data(save_to_hdf5=True)
            view.set_plot_objects()
            view.plot_image(0, force_clear=True)
            view.update_button_states()
            # restore focus on the current canvas
            view.canvas.get_tk_widget().focus_force()


###############################################################################

################################ Main windows #################################
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from view import View
    from controller import Controller

    root = Tk.Tk()

    ls = LanguageSelector(root)

    # If a data file has been given in command line
    if len(sys.argv) > 1 and '.h5' in sys.argv[1]:
        hdf5_file = sys.argv[1]
        base_dir = os.path.dirname(hdf5_file)
        if base_dir:
            os.chdir(base_dir)

    def onclose():
        root.destroy()
        plt.close('all')
        #sys.exit(0)

    root.protocol('WM_DELETE_WINDOW', onclose)

    root.mainloop()
