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

__version__ = '2026-10-19'

import sys, os
import datetime
import gettext  # internationalization
from collections import OrderedDict

import tkinter as Tk

from numpy import (array, arange, ones, zeros_like, ma, flatnonzero, nanmean)

import pandas as pd

import queue
from threading import Thread

from new_libgravimacro import (ProcessImages, traite_tiges2,
                               moving_average, compute_moving_window_size,
                               integrate_diff_arc_length,
                               get_tige_curvatures, get_tige_curvatures_for_one_image,
                               interpolate_on_regularly_spaced_grid,
                               plot_sequence, do_intersect, nearest_index)

import interekt_hdf5_store as h5store

########################## GLOBAL DATA ########################################
hdf5_file = None
PERCENT_DIAM_DEFAULT = 1.4    # default value chosen by Hugo
###############################################################################

class Interekt:

    def __init__(self):

        # Path to the HDF5 file where data are stored
        self.hdf5_file = None

        # Number of images which have been loaded as a sequence
        self.nb_images = 0

        # Photo creation datestamps are extracted from EXIF data, if available.
        # Otherwise, it is possible to manually specify a fixed time interval
        # beteen images.
        self.photo_times = None

        # Processed organs
        self.nb_organs = 0
        self.organ_names = None
        self.organ_bases = None
        self.organ_data = None

        # If we want to keep angles between 0 and 360 degrees
        self.angle_0_360 = False

        # Set the space step for skeleton detection process
        self.detection_step = None

        # If we want to smooth skeletons with splines
        self.spline_smoothing = False
        self.smoothness_tuning_factor = 1  # for tuning the level of smoothing

        # If the organs are roots
        self.is_root = False

        # If we want to select an image as steady state
        self.steady_state_image = None  # number of the image at steady state
        # If that steady-state image should be taken into account when
        # plotting time series
        self.exclude_steady_state_from_time_series = False

        # Image scale, i.e. conversion factor from pixel to centimeters
        self.scale_cmpix = None

        # Theoretical model used for interpreting data
        self.model = "No model"

        # Store the thread that runs image processing
        self.processing_thread = None

        # Data on the image-processing thread
        self.data_out = None
        self.processing_info = None

    def get_image_time_interval(self):
        """Return the time interval between successive images.

        Photo creation datestamps are extracted from EXIF data, if available.
        Otherwise, it is possible to manually specify a fixed time interval
        between images.

        This interval is stored in the HDF5 file.
        """
        return self.get_value_from_hdf5_file("image_time_interval")

    def set_image_time_interval(self, value):
        """Return the time interval between successive images.

        Photo creation datestamps are extracted from EXIF data, if available.
        Otherwise, it is possible to manually specify a fixed time interval
        between images.

        This interval is stored in the HDF5 file. When a new interval is set,
        image times are reset.
        """
        image_time_interval = self.make_image_time_interval_valid_or_None(value)
        self.save_value_to_hdf5_file(image_time_interval, "image_time_interval")
        self.set_image_times()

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
        if self.hdf5_file is not None:
            h5store.save_pixelscale(self.hdf5_file, value)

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
            self.postprocess_data(save=True)

    @property
    def smoothness_tuning_factor(self):
        return self._smoothness_tuning_factor

    @smoothness_tuning_factor.setter
    def smoothness_tuning_factor(self, value):
        """
        Set 'smoothness_tuning_factor' value and, if 'spline_smoothing' is
        True, recompute data based on the new setting.
        """
        if value is not None:
            self._smoothness_tuning_factor = float(value)
        if self.spline_smoothing and self.hdf5_file is not None:
            self.postprocess_data(save=True)

    @property
    def is_root(self):
        return self._is_root

    @is_root.setter
    def is_root(self, value):
        """
        Set 'is_root' value and recompute data based on the new setting.
        """
        self._is_root = bool(value)
        if self.hdf5_file is not None:
            self.postprocess_data(save=True)

    @property
    def angle_0_360(self):
        return self._angle_0_360

    @angle_0_360.setter
    def angle_0_360(self, value):
        """
        Set 'angle_0_360' value and recompute data based on the new setting.
        """
        self._angle_0_360 = bool(value)
        if self.hdf5_file is not None:
            self.postprocess_data(save=True)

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
        """Load data from a HDF5 file into Interekt."""
        self.hdf5_file = hdf5_file

        # Set the number of images
        self.nb_images = h5store.get_number_of_images(self.hdf5_file)

        # Set image times
        self.set_image_times()

        # Retrieve the space step for organ skeleton detection from the hdf5 file
        self.detection_step = h5store.get_detection_step(self.hdf5_file)

        # Retrieve the data on the steady state from the h5 file
        steady_state, exclude_steady_state = h5store.get_steady_state(self.hdf5_file)
        self.steady_state_image = steady_state
        self.exclude_steady_state_from_time_series = exclude_steady_state

        # Load organ data
        self.load_organ_data()

    ###############################################################################

    ############################## DATA PROCESSING ################################

    def update_processing_info(self, **kwargs):
        """Called by the image-processing thread to update informations."""
        self.processing_info = kwargs

    def none_print(self, **kwargs):
        output = kwargs

    def launch_process(self):
        """Launch the skeleton extraction process.

        The process is launched on each organ base given by the user.
        """
        is_thread = True
        Crops_data = []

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

                hdf5_organ_index = self.get_hdf5_organ_index(organ_index=organ_index)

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
                                'output_function':self.update_processing_info,
                                #'output_function_args': {'root':root},
                                'thread':is_thread,
                                'step': self.detection_step,
                                'outputdata':self.data_out,
                                'tiges_seuil_offset': threshold_offsets,
                                'tiges_percent_diam': diameter_ranges,
                                'memory_size': max_array_size,
                                'crops': Crops_data})

                # Launch the thread
                self.processing_thread.daemon = True
                self.processing_thread.start()

    def process_data(self):
        """Process the raw skeleton and store data into the hdf5 file."""
        # Get queue result
        self.data_out = self.data_out.get()

        # When it's done get the organ_data from data_out
        self.organ_data = self.data_out['data']['tiges_data']

        print("Saving data into the .h5 file")
        for idx in range(self.nb_organs):
            organ_name = self.organ_names[idx]
            hdf5_idx = self.get_hdf5_organ_index(organ_index=idx)
            h5store.tige_to_hdf5(self.hdf5_file, hdf5_idx, organ_name,
                                 self.organ_bases[idx],
                                 self.organ_data.xc[idx], self.organ_data.yc[idx],
                                 self.organ_data.theta[idx], self.organ_data.diam[idx],
                                 self.organ_data.xb1[idx], self.organ_data.yb1[idx],
                                 self.organ_data.xb2[idx], self.organ_data.yb2[idx])

    def postprocess_data(self, save=True, causette=True):
        """Launch postprocessing to compute useful spatiotemporal data.

        This method calls 'traite_tiges2' from 'new_libgravimacro' to smooth the extracted
        skeletons and compute lengths, angles, curvatures and radii.
        """
        if not self.organ_data:  # if no organ has been processed
            return

        cutoffs = self.get_number_of_points_to_remove_from_organ_end()

        organs_x, organs_y, organs_s, organs_lengths, organs_angles, organs_tip_angles, \
                organs_curvatures, organs_radii, organs_lines, organs_measure_zone \
                = traite_tiges2(
                        self.organ_data, step=self.detection_step, cutoffs=cutoffs,
                        spline_smoothing=self.spline_smoothing,
                        smoothness_tuning_factor=self.smoothness_tuning_factor,
                        angle_0_360=self.angle_0_360,
                        is_root=self.is_root,
                        return_measure_zone=True,
                        causette=causette)

        if save:
            for organ_index in range(len(organs_x)):
                data_tmp = {"smooth_xc": organs_x[organ_index],
                            "smooth_yc": organs_y[organ_index],
                            "smooth_s": organs_s[organ_index],
                            "taille": organs_lengths[organ_index],
                            "angle": organs_angles[organ_index],
                            "angle_au_bout": organs_tip_angles[organ_index],
                            "curvatures": organs_curvatures[organ_index],
                            "radii": organs_radii[organ_index],
                            "angle_zone_de_mesure": organs_measure_zone[organ_index]}

                self.save_organ_data_dict(data_tmp, organ_index)
        else:
            return (organs_x, organs_y, organs_s, organs_lengths, organs_angles,
                    organs_tip_angles, organs_curvatures, organs_radii, organs_lines,
                    organs_measure_zone)

    ###############################################################################

    ############################ DATA HANDLING ####################################

    def save_value_to_hdf5_file(
            self,
            value,
            key,
            hdf5_organ_index=None,
            organ_name=None,
            type_converter=None):
        """Save a value in the HDF5 file.

        If the value is common to all organs, it is stored at the root '/' of the HDF5.

        If the value is specific to organ i, it is stored in '/data/organi'.

        Parameters
        ----------
        value : str (but can be of another type)
            Value to store.
        key : str
            Name of the key associated with the value in the HDF5 file.
        hdf5_organ_index : int, default is None
            Index of the organ with which the value is associated
            in the HDF5 file.
        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the organ index; otherwise the index is used.
            If both are None, the value is considered common to all organs.
        type_converter : function, default is None
            Function for converting the value to the desired type.
        """
        if organ_name is not None:
            if self.organ_names is None:
                return None
            try:
                hdf5_organ_index = self.get_hdf5_organ_index(organ_name=organ_name)
            except ValueError:
                return None
        if self.hdf5_file is not None:
            h5store.save_value(self.hdf5_file, value, key,
                               organ_index=hdf5_organ_index,
                               type_converter=type_converter)

    def get_value_from_hdf5_file(self, key, hdf5_organ_index=None, organ_name=None):
        """Return a requested value from the HDF5 file.

        If the value is not found, return None.

        Parameters
        ----------
        key : str
            Name of the key associated with the value in the HDF5 file.
        hdf5_organ_index : int, default is None
            Index of the organ with which the value is associated
            in the HDF5 file.
        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the organ index; otherwise the index is used.
            If both are None, the value is considered common to all organs.
        """
        if organ_name is not None:
            if self.organ_names is None:
                return None
            try:
                hdf5_organ_index = self.get_hdf5_organ_index(organ_name=organ_name)
            except ValueError:
                return None
        if self.hdf5_file is not None:
            return h5store.get_value(
                self.hdf5_file, key, organ_index=hdf5_organ_index)
        else:
            return None

    def get_hdf5_organ_indices(self):
        """
        Return the list of indices under which the organs are saved
        in the HDF5 file.
        """
        return h5store.get_tiges_indices(self.hdf5_file)

    def get_hdf5_organ_index(self, organ_index=None, organ_name=None):
        """
        Return the index under which the organ is saved in the HDF5 file.

        Parameters
        ----------
        organ_index : int, optional
            Organ index from which we want to retrieve data.

        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the organ index; otherwise the index is used.
        """
        if organ_name is not None:
            if self.organ_names is None:
                return None
            else:
                return h5store.get_organ_index_from_name(self.hdf5_file, organ_name)
        elif organ_index is not None:
            return self.get_hdf5_organ_indices()[organ_index]
        else:
            return None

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
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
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
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
        return h5store.is_data(self.hdf5_file, data_name, hdf5_organ_id)

    def get_postprocessed_dict(
            self,
            dict_name,
            organ_index=None,
            organ_name=None):
        """Get selected data from postprocessing as a dictionnary.

        Parameters
        ----------
        dict_name : str
            Name of the dictionary containing the data to retrieve.
            This name should match a group or a variable in the group
            "data/tige{tige_num}/postprocessing" of HDF5 file.

        organ_index : int, optional
            Organ index from which we want to retrieve data.
            If None, return a dictionary whose keys are organ indexes and
            values are the required postprocessed dictionary.

        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the organ index; otherwise the index is used.
            If both are None, the value is considered common to all organs.
        """
        if organ_name is not None:
            if self.organ_names is None:
                return None
            try:
                hdf5_organ_index = self.get_hdf5_organ_index(organ_name=organ_name)
            except ValueError:
                return None
        elif organ_index is not None:
            hdf5_organ_index = self.get_hdf5_organ_index(organ_index=organ_index)
        else:
            hdf5_organ_index = None

        return h5store.get_postprocessing(self.hdf5_file, dict_name,
                                          organ_index=hdf5_organ_index)

    def get_postprocessed_data(
            self,
            organ_index=None,
            organ_name=None,
            return_measure_zone=False):
        """
        Return organ data computed during postprocessing.

        Parameters
        ----------
        organ_index : int, optional
            Organ index from which we want to retrieve data.
            If None, return a dictionary whose keys are organ indexes and
            values are the required postprocessed dictionary.

        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the organ index; otherwise the index is used.
            If both are None, the value is considered common to all organs.
        """
        if organ_name is not None:
            try:
                h5_id = self.get_hdf5_organ_index(organ_name=organ_name)
            except ValueError:
                h5_id = None
        elif organ_index is not None:
            h5_id = self.get_hdf5_organ_index(organ_index=organ_index)
        else:
            h5_id = None

        h5_file = self.hdf5_file

        # Recuperation des données dont on a besoin
        organ_x = h5store.get_postprocessing(h5_file, 'smooth_xc', h5_id)
        organ_y = h5store.get_postprocessing(h5_file, 'smooth_yc', h5_id)
        organ_s = h5store.get_postprocessing(h5_file, 'smooth_s', h5_id)
        organ_lengths = h5store.get_postprocessing(h5_file, 'taille', h5_id)
        organ_angles = h5store.get_postprocessing(h5_file, 'angle', h5_id)
        organ_tip_angles = h5store.get_postprocessing(h5_file, 'angle_au_bout', h5_id)
        organ_curvatures = h5store.get_postprocessing(h5_file, 'curvatures', h5_id)
        organ_radii = h5store.get_postprocessing(h5_file, 'radii', h5_id)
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
        organ_radii = ma.masked_equal(organ_radii, badval)

        organ_lines = ma.dstack((organ_x, organ_y))

        if return_measure_zone:
            return (organ_x, organ_y, organ_s, organ_lengths, organ_angles,
                    organ_tip_angles, organ_curvatures, organ_radii, organ_lines,
                    organ_measure_zone)
        else:
            return (organ_x, organ_y, organ_s, organ_lengths, organ_angles,
                    organ_tip_angles, organ_curvatures, organ_radii, organ_lines)

    def get_number_of_points_to_remove_from_organ_end(self, organ_index=None):
        """
        Return the number of points to remove from the end of organ skeletons.

        If an 'organ_index' is given, return the number of points only for
        this organ. Otherwise, return a list.
        """
        hdf5_organ_id = None
        if organ_index is not None:
            hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
        return h5store.get_number_of_points_to_remove_from_organ_end(
                self.hdf5_file, tige_id=hdf5_organ_id)

    def save_organ_name(self, organ_name, organ_index):
        """Save the name of a given organ."""
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
        h5store.save_tige_name(self.hdf5_file, hdf5_organ_id, organ_name)
        self.load_organ_data()

    def save_organ_data_dict(self, dictionary, organ_index):
        """Save a dictionary of data for a given organ."""
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
        h5store.save_tige_dict_to_hdf(self.hdf5_file, hdf5_organ_id, dictionary)

    def delete_organ_data_dict(self, dict_name, organ_index=None):
        """Delete a dictionary of data for a given organ in the HDF5 file.

        If 'organ_index' is None, the dictionary is deleted for all organs.
        """
        if organ_index is not None:
            hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
            h5store.delete_tige_dict_in_hdf(self.hdf5_file, hdf5_organ_id, dict_name)
        else:
            # iterate over all organs
            for organ_index in range(self.nb_organs):
                hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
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

    def all_images_have_timestamp(self):
        """
        Return True if all images in the HDF5 file have a creation timestamp.
        """
        image_timestamps = h5store.get_images_datetimes(self.hdf5_file)
        if None in image_timestamps:
            # if not all images have a creation timestamp
            return False
        else:  # if all images have a creation timestamp
            return True

    ###############################################################################

    ########################## HANDLING OF TIMES ##################################

    def make_image_time_interval_valid_or_None(self, image_time_interval):
        """
        Try to convert the input into a valid image time interval.
        If this is not possible, return None
        """
        if image_time_interval is None:
            return None
        else:
            if isinstance(image_time_interval, str):
                # In case a comma is used as a decimal seperator,
                # replace it with a period.
                image_time_interval = image_time_interval.replace(',', '.')
            try:
                image_time_interval = float(image_time_interval)
#                print(f"The time interval is {image_time_interval:.1f}")
            except ValueError:
#                print(f"Incorrect time interval given: {image_time_interval}")
                return None
            if image_time_interval >= 0:
                return image_time_interval
            else:
                return None

    def set_image_times(self):
        """
        Create the sequence of times associated to images and set it as an attribute.

        If a constant time interval between successive images was manually entered,
        it is used for generating a sequence of time points.

        Otherwise, we try to extract and use image creation timestamps.

        If nothing works, or the image time interval is 0, set an empty list of image
        times.
        """
        if self.nb_images > 0:
            # Check whether a valid time interval between successive images was given.
            # If yes, use it to generate a sequence of image times.
            interval = self.get_image_time_interval()
            if interval is not None and interval > 0:
                # Image times are multiples of the time interval
                # between two successive images.
                # To do this, we choose an arbitrary initial time t0,
                # and we add multiples of the time interval delta_t.
                t0 = datetime.datetime(year=1, month=1, day=1)
                delta_t = datetime.timedelta(minutes=interval)
                self.photo_times = [t0 + i*delta_t for i in range(self.nb_images)]
            elif interval == 0:
                self.photo_times = []
            else:
                # If no valid time interval was given, try to use image creation
                # timestamps to generate a sequence of image times.
                image_timestamps = h5store.get_images_datetimes(self.hdf5_file)
                if None in image_timestamps:
                    # if not all images have a creation timestamp
                    self.photo_times = []
                else:
                    self.photo_times = image_timestamps
        else:  # no images
            self.photo_times = []

    def get_time_data(self, unit=None):
        """Return useful variables for plotting time series.

        'unit' can be 'minute', 'hours', or 'days'. If 'unit' is not given,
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

        if self.photo_times:  # image times were generated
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

    def export_time_series(
            self,
            file_name,
            organ_name,
            series_list
    ):
        """
        Export time series of variables for an organ into a csv file.

        Parameters
        ----------
        file_name : str
            Full path of the output file.
        organ_name : str
            Name of the organ whose time series will be exported.
        series_list : list of str
            Names of the time series to export.
        """
        # Time and space scales
        times, time_units, _, _, excluded_image, mask = self.get_time_data()
        if self.scale_cmpix is not None:
            length_unit, inv_length_unit = "cm", "cm-1"
            space_scaling = self.scale_cmpix
        else:
            length_unit, inv_length_unit = "pix", "pix-1}$"
            space_scaling = 1

        #TODO improve way to retrieve arrays
        _, _, s, L, _, tip_angle, C, R, _ = self.get_postprocessed_data(
            organ_name=organ_name)

        # Scaling
        s *= space_scaling
        L *= space_scaling
        R *= space_scaling
        C /= space_scaling

        # If the steady-state image has to be excluded from time series
        # (for instance because it has been taken a very long time after other images)
        if excluded_image is not None:
            times = times[mask]
            s = s[mask]
            L = L[mask]
            tip_angle = tip_angle[mask]
            R = L[mask]
            C = C[mask]

        # Create regularly-spaced grids, not masked
        s_reg, C_reg, R_reg = interpolate_on_regularly_spaced_grid(s, C, R)

        df_time_series = pd.DataFrame()

        for series in series_list:
            if series == "timestamp":
                image_timestamps = h5store.get_images_datetimes(self.hdf5_file)
                df_time_series["image timestamp"] = image_timestamps
            elif series == "time":
                time_column_name = f"time ({time_units['time unit']})"
                df_time_series[time_column_name] = times
            elif series == "length":
                df_time_series[f"length ({length_unit})"] = L
            elif series == "tip_angle":
                df_time_series["tip angle (rad)"] = tip_angle
            elif series == "mean_radius":
                df_time_series[f"mean radius ({length_unit})"] = nanmean(R_reg, axis=1)
            elif series == "mean_curvature":
                df_time_series[f"mean curvature ({inv_length_unit})"] = \
                    nanmean(C_reg, axis=1)

        df_time_series.to_csv(file_name, index=False)

    def export_curvature_heatmap(
            self,
            file,
            organ_index=None,
            organ_name=None,
            time_unit=None
    ):
        """
        Export the curvature heatmap C(s, t) of a given organ into a CSV file.

        The values of C(s, t) will be stored in the following format:

            s1          s2          s3          ...
        t1  C(s1, t1)   C(s2, t1)   C(s3, t1)   ...
        t2  C(s1, t2)   C(s2, t2)   C(s3, t2)   ...
        .   .           .           .           .
        .   .           .           .           .
        .   .           .           .           .

        Parameters
        ----------
        file : str
            Full path of the in file in which the heatmap will be exported.
        organ_index : int, optional
            Index of the organ (0‑based) as used internally.
        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the HDF5 organ index; otherwise the index is used.
        time_unit, str, default is None:
            'time_unit' can be 'minute', 'hours', or 'days'.
            If 'time_unit' is not given, the time unit is chosen based on the total
            duration of the experiment.
        """

        #TODO use the time_unit parameter

        times, time_units, time_label, graduation, excluded_image, mask \
                = self.get_time_data(unit=time_unit)

        _, _, s, _, _, _, C, _, _ = self.get_postprocessed_data(
            organ_index=organ_index, organ_name=organ_name)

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

        # Create regularly-spaced grids, not masked
        s_reg, C_reg = interpolate_on_regularly_spaced_grid(s, C)

        # Convertion into Pandas DataFrame
        df = pd.DataFrame(C_reg, columns=s_reg, index=times)

        # Export to CSV file
        df.to_csv(file)

    def get_curvature_averaging_zone_option(self):
        """
        Return the previously chosen option for the curvature averaging zone.

        There are three valid options:
            * 'whole_organ'
            * 'growth_zone'
            * 'manually_defined'
        """
        option = None

        if self.hdf5_file is not None:
            option = self.get_value_from_hdf5_file("curvature_averaging_zone_option")

        return option

    def set_curvature_averaging_zone_option(self, value):
        """
        Save in the HDF5 file the option chosen for averaging the curvature.
        """
        if self.hdf5_file is not None:
            self.save_value_to_hdf5_file(value, "curvature_averaging_zone_option")

    def get_curvature_averaging_zone_bounds(self):
        """
        Return the previously chosen bounds the curvature averaging zone.
        """
        start, end = None, None

        if self.hdf5_file is not None:
            start = self.get_value_from_hdf5_file("curvature_averaging_zone_start")
            end = self.get_value_from_hdf5_file("curvature_averaging_zone_end")

        return start, end

    def set_curvature_averaging_zone_bounds(self, start, end):
        """
        Save in the HDF5 file the bounds of the curvature averaging zone.
        """
        if self.hdf5_file is not None:
            self.save_value_to_hdf5_file(start, "curvature_averaging_zone_start")
            self.save_value_to_hdf5_file(end, "curvature_averaging_zone_end")

    def export_average_curvature(
            self,
            file,
            organ_names,
            option='whole organ',
            start=None,
            end=None):
        """
        Export the average curvature of organs over time into a csv file.

        Parameters
        ----------
        file : str
            Full path of the output file.
        organ_names : list of str
            Names of the organs, as they appear in the graphical interface.
        option : str
            Option chosen for the averaging zone.
            There are three valid options:
                * 'whole_organ' (default)
                * 'growth_zone'
                * 'manually_defined'
        start and end : float, default is None
            Distances (in cm) of the start and end of the averaging zone,
            measured from the tip.
        """
        # Time and space scales
        times, time_units, time_label, d, excluded_image, mask = self.get_time_data()
        if self.scale_cmpix is not None:
            length_unit, inv_length_unit = "cm", "cm-1"
            space_scaling = self.scale_cmpix
        else:
            length_unit, inv_length_unit = "pix", "pix-1}$"
            space_scaling = 1

        # We will create and populate a dictionary 'average_curvature_dict',
        # with the following structure:
        # {"time": times,
        #  organ_1_name: average curvature array for organ 1,
        #  organ_2_name: average curvature array for organ 2,
        #  …,
        # }
        average_curvature_dict = {}  # list of curvature average arrays ({organ name: array})
        time_index_name = f"time ({time_units['time unit']})"
        average_curvature_dict[time_index_name] = times

        for organ_name in organ_names:

            #TODO improve way to retrieve arrays
            _, _, s, L, _, _, C, _, _ = self.get_postprocessed_data(organ_name=organ_name)

            # Scaling
            s *= space_scaling
            L *= space_scaling
            C /= space_scaling

            # If the steady-state image has to be excluded from time series
            # (for instance because it has been taken a very long time after other images)
            if excluded_image is not None:
                times = times[mask]
                s = s[mask]
                L = L[mask]
                C = C[mask]

            # Create regularly-spaced grids, not masked
            s_reg, C_reg = interpolate_on_regularly_spaced_grid(s, C)

            # curvature column name for the output csv file
            curvature_column_name = f"{organ_name} average curvature ({inv_length_unit})"

            if option ==  "whole_organ":
                # print("In whole organ")
                C_average = nanmean(C_reg, axis=1)
                # complements curvature column name
                curvature_column_name += " for the whole organ"

            elif option == "growth_zone":
                # print("In growth zone")
                # complements curvature column name
                curvature_column_name += " in the growth zone"
                growth_data = self.get_postprocessed_dict(
                    'growth_data', organ_name=organ_name)
                if growth_data is not None and 'Lgz' in growth_data:
                    Lgz = growth_data['Lgz']
                else:
                    print("Error: can not export average curvature over the growth zone.")
                    print(f"The growth zone has not been estimated for organ {organ_name}.")
                    continue
                C_average = zeros_like(times)
                for t_i, L_i in enumerate(L):
                    i_gz = nearest_index(s_reg, L_i-Lgz)
                    C_average[t_i] = nanmean(C_reg[t_i,i_gz:])

            elif option == "manually_defined":
                # Complement curvature column name
                curvature_column_name += f" between {start} {length_unit} and {end} {length_unit} from the tip"
                C_average = zeros_like(times)
                for t_i, L_i in enumerate(L):
                    i_start = nearest_index(s_reg, L_i-end)
                    i_end = nearest_index(s_reg, L_i-start)
                    C_average[t_i] = nanmean(C_reg[t_i,i_start:i_end+1])

            average_curvature_dict[curvature_column_name] = C_average

        # Create a Pandas DataFrame from average_curvature_dict
        df_average_curvature = pd.DataFrame(average_curvature_dict)
        df_average_curvature.set_index(time_index_name, inplace=True)

        # Export to CSV file
        df_average_curvature.to_csv(file)

    ###########################################################################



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
            if (controller.get_image_time_interval() is not None
                    or not controller.all_images_have_timestamp()):
                view.use_photo_times.set(False)
            interekt.postprocess_data(save=True)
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
        if not base_dir:  # if base_dir is the current working directory
            base_dir = './'
        os.chdir(base_dir)

    def on_close():
        """Close the main GUI and all Matplotlib windows."""
        root.destroy()
        plt.close('all')
        #sys.exit(0)

    root.protocol('WM_DELETE_WINDOW', on_close)

    root.mainloop()
