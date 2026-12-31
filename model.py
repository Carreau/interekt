# -*- coding: utf-8 -*-
"""
Model of the Model-View-Controller design pattern.

The class Interekt gives access to the data of an experiment, stored in a HDF5
file, and to all computations. It does not depend on the graphical interface.
"""

import datetime
import os
import queue
from dataclasses import dataclass
from threading import Thread

from numpy import (array, arange, ones, full, ma, nan, nanmean, isnan,
                   flatnonzero, ndarray)

import pandas as pd

import analysis
import movement_fit
from analysis import AnalysisError
from new_libgravimacro import (ProcessImages, traite_tiges2,
                               compute_moving_window_size,
                               interpolate_on_regularly_spaced_grid,
                               nearest_index)

import interekt_hdf5_store as h5store

PERCENT_DIAM_DEFAULT = 1.4    # default value chosen by Hugo
CURVATURE_AVERAGING_LENGTH = 2  # length (in cm) of the zone over which the curvature
                                # is averaged after a mark
CURVATURE_AVERAGING_PIXELS = 80 # the same in pixels, when the image scale is unknown


def as_text(value):
    """Convert a string read in a HDF5 file into a 'str'."""
    if isinstance(value, ndarray):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return None if value is None else str(value)


@dataclass
class OrganSeries:
    """Scaled time series and profiles of an organ.

    Arrays have the shape (nb_times,) or (nb_times × nb_points), and lengths are
    in cm if the image scale is known, in pixels otherwise. Invalid values are
    masked. If the steady-state image is excluded from time series, it is
    absent from all these arrays.
    """
    name: str
    images: ndarray      # indices of the images
    times: ndarray
    time_unit: str       # "min", "hours", "days" or "image"
    rate_unit: str       # "h-1" or "image-1"
    graduation: float    # step between ticks on the time axis
    length_unit: str     # "cm" or "pix"
    x: ma.MaskedArray
    y: ma.MaskedArray
    s: ma.MaskedArray
    lengths: ma.MaskedArray
    angles: ma.MaskedArray      # radians
    tip_angles: ma.MaskedArray  # degrees
    curvatures: ma.MaskedArray
    radii: ma.MaskedArray
    steady_state_line: tuple = None  # (x, y) at steady state, if there is one

    @property
    def inv_length_unit(self):
        return self.length_unit + "-1"

    @property
    def lines(self):
        return ma.dstack((self.x, self.y))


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
        self._scale_cmpix = None

        # Theoretical model used for interpreting data
        # ("No model", "Linear growth", "AC" or "ACE")
        self.model = "No model"

        # Data read in the HDF5 file, kept in memory
        self._postprocessed_data = {}
        self._hdf5_organ_indices = None
        self._cutoffs = None
        self._marks = None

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
        return self._scale_cmpix

    @scale_cmpix.setter
    def scale_cmpix(self, value):
        """Set the value of the pixel to centimeter conversion."""
        self._scale_cmpix = value
        self._marks = None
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

    def forget_data(self):
        """Forget the data kept in memory, because they changed in the file."""
        self._postprocessed_data = {}
        self._hdf5_organ_indices = None
        self._cutoffs = None
        self._marks = None

    def load_organ_data(self):
        """Load organ data from the HDF5 data file."""
        self.forget_data()

        # How many organs have been precessed
        self.nb_organs = h5store.get_number_of_tiges(self.hdf5_file)

        # Loading organ names
        self.organ_names = h5store.get_tiges_names(self.hdf5_file)

        # Load organ bases coordinates
        self.organ_bases = h5store.get_tiges_bases(self.hdf5_file)

        # Get a TigesManager object the hdf5 file data
        self.organ_data = h5store.get_tigesmanager(self.hdf5_file)


    @staticmethod
    def count_images_in_hdf5_file(hdf5_file):
        """Return the number of images in a file, without loading it."""
        return h5store.get_number_of_images(hdf5_file)

    def close_hdf5_file(self):
        """Forget the current file."""
        self.hdf5_file = None
        self.forget_data()
        self.nb_images = 0
        self.nb_organs = 0
        self.organ_names = self.organ_bases = self.organ_data = None
        self.photo_times = None
        self.steady_state_image = None

    def load_hdf5_file(self, hdf5_file):
        """Load data from a HDF5 file into Interekt."""
        self.hdf5_file = hdf5_file
        self.forget_data()
        self._scale_cmpix = h5store.get_pixelscale(hdf5_file)

        # Set the number of images
        self.nb_images = h5store.get_number_of_images(self.hdf5_file)

        # Set image times
        self.set_image_times()

        # Retrieve the space step for organ skeleton detection from the hdf5 file
        self.detection_step = h5store.get_detection_step(self.hdf5_file)

        # Retrieve the data on the steady state from the h5 file
        steady_state, exclude_steady_state = h5store.get_steady_state(self.hdf5_file)
        self.steady_state_image = steady_state
        self.exclude_steady_state_from_time_series = bool(exclude_steady_state)

        # Load organ data
        self.load_organ_data()

    ###############################################################################

    ############################## DATA PROCESSING ################################

    def update_processing_info(self, **kwargs):
        """Called by the image-processing thread to update informations."""
        self.processing_info = kwargs

    def launch_process(self):
        """Launch the skeleton extraction process.

        The process is launched on each organ base given by the user.
        """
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
                for dict_name in ('growth_data', 'B_data', 'beta_data', 'gamma_data',
                                  'movement_data'):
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

                def detect_skeletons(**kwargs):
                    """Process all images, or report why it failed."""
                    try:
                        ProcessImages(**kwargs)
                    except Exception as error:
                        self.data_out.put(error)

                # Create the main thread, which will process the whole image sequence
                self.processing_thread = Thread(
                        name="ImageProcessing",
                        target=detect_skeletons,
                        kwargs={'file_names':self.hdf5_file,
                                'num_images':'all',
                                'num_tiges':self.nb_organs,
                                'base_points':self.organ_bases,
                                'output_function':self.update_processing_info,
                                'output_function_args': {},
                                'thread':is_thread,
                                'step': self.detection_step,
                                'outputdata':self.data_out,
                                'tiges_seuil_offset': threshold_offsets,
                                'tiges_percent_diam': diameter_ranges})

                # Launch the thread
                self.processing_thread.daemon = True
                self.processing_thread.start()

    def process_data(self):
        """Process the raw skeleton and store data into the hdf5 file."""
        # Get queue result
        result = self.data_out.get()
        self.data_out = None
        if isinstance(result, Exception):
            raise result

        # When it's done get the organ data
        self.organ_data = result['data']['tiges_data']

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

        # A new detection step may have been chosen since the skeletons were
        # detected. The step to use is the one saved during the detection.
        detection_step = h5store.get_detection_step(self.hdf5_file)

        cutoffs = self.get_number_of_points_to_remove_from_organ_end()

        organs_x, organs_y, organs_s, organs_lengths, organs_angles, organs_tip_angles, \
                organs_curvatures, organs_radii, organs_lines, organs_measure_zone \
                = traite_tiges2(
                        self.organ_data, step=detection_step, cutoffs=cutoffs,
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
            self._postprocessed_data = {}
            self._marks = None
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
        if self._hdf5_organ_indices is None:
            self._hdf5_organ_indices = h5store.get_tiges_indices(self.hdf5_file)
        return self._hdf5_organ_indices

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

        Raise a ValueError if there is no organ with this name.
        """
        if organ_name is not None:
            # raises a ValueError if the name does not exist
            organ_index = list(self.organ_names or []).index(organ_name)
            return self.get_hdf5_organ_indices()[organ_index]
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
        name = str(new_organ_index)
        while name in (self.organ_names or []):
            name += "'"
        h5store.save_tige_name(self.hdf5_file, new_organ_index, name)

        # Load organ data from the HDF5 file into the model
        self.load_organ_data()

    def remove_organ(self, organ_index):
        """Remove a given organ (or only base)."""
        hdf5_organ_id = self.get_hdf5_organ_index(organ_index=organ_index)
        h5store.delete_tige(self.hdf5_file, hdf5_organ_id)
        self.save_marks([mark for mark in h5store.get_marks(self.hdf5_file)
                         if mark["organ"] != hdf5_organ_id])
        # Load organ data from the HDF5 file into the model
        self.load_organ_data()

    def remove_all_organs(self):
        """Remove all organs / bases."""
        hdf5_organ_indices = self.get_hdf5_organ_indices()
        for hdf5_organ_id in hdf5_organ_indices:
            h5store.delete_tige(self.hdf5_file, hdf5_organ_id)
        self.save_marks([])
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
            h5_id = self.get_hdf5_organ_index(organ_name=organ_name)
        elif organ_index is not None:
            h5_id = self.get_hdf5_organ_index(organ_index=organ_index)
        else:
            h5_id = None

        if h5_id not in self._postprocessed_data:
            self._postprocessed_data[h5_id] = self._read_postprocessed_data(h5_id)
        data, organ_measure_zone = self._postprocessed_data[h5_id]
        # Return copies, because they are often scaled in place
        data = tuple(values.copy() for values in data)

        if return_measure_zone:
            return data + (organ_measure_zone,)
        else:
            return data

    def _read_postprocessed_data(self, h5_id):
        """Read in the HDF5 file the data computed during postprocessing."""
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
        if organ_x is None:
            raise AnalysisError("organ not processed")
        organ_measure_zone = h5store.get_postprocessing(
                h5_file, 'angle_zone_de_mesure', h5_id)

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

        return (organ_x, organ_y, organ_s, organ_lengths, organ_angles,
                organ_tip_angles, organ_curvatures, organ_radii,
                organ_lines), organ_measure_zone

    def get_number_of_points_to_remove_from_organ_end(self, organ_index=None):
        """
        Return the number of points to remove from the end of organ skeletons.

        If an 'organ_index' is given, return the number of points only for
        this organ. Otherwise, return a list.
        """
        if self._cutoffs is None:
            self._cutoffs = \
                    h5store.get_number_of_points_to_remove_from_organ_end(self.hdf5_file)
        if organ_index is not None:
            return self._cutoffs[organ_index]
        return self._cutoffs

    def set_number_of_points_to_remove_from_organ_end(self, nb_points, organ_index):
        """
        Set the number of points to remove from the end of the skeletons of an
        organ, and recompute data.
        """
        nb_points = int(nb_points)
        if nb_points < 0:
            raise ValueError("The number of points can not be negative.")
        h5store.save_number_of_points_to_remove_from_organ_end(
                self.hdf5_file, self.get_hdf5_organ_index(organ_index), nb_points)
        self._cutoffs = None
        self.postprocess_data(save=True)

    def set_steady_state(self, image, exclude_from_time_series):
        """
        Choose the steady-state image (or None), and whether it has to be
        excluded from time series.
        """
        self.steady_state_image = None if image is None else int(image)
        self.exclude_steady_state_from_time_series = bool(exclude_from_time_series)
        h5store.save_steady_state(self.hdf5_file, self.steady_state_image,
                                  self.exclude_steady_state_from_time_series)

    def save_organ_name(self, organ_name, organ_index):
        """Save the name of a given organ.

        Organs are exported by name, so that two organs can not share a name.
        """
        other_names = [name for i, name in enumerate(self.organ_names)
                       if i != organ_index]
        if organ_name in other_names:
            raise ValueError(f"There is already an organ named {organ_name}.")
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

    ############################## IMAGE IMPORT ###################################

    def import_images(self, image_paths, hdf5_file, use_timestamps=True,
                      progress=None):
        """
        Create a HDF5 file from image files, and load it.

        The images are sorted by timestamp if 'use_timestamps' is True and if
        they all have one, otherwise by the numbers in their names.

        If the import fails, an already existing HDF5 file is left untouched.

        Parameters
        ----------
        image_paths : list of str
        hdf5_file : str
            Path to the HDF5 file. If it already exists, it is replaced.
        use_timestamps : bool
        progress : function, default is None
            Called after each image as progress(nb_imported, nb_images).
        """
        image_paths = h5store.sort_list_of_image_files(
            image_paths, use_timestamp=use_timestamps)
        temporary_file = hdf5_file + ".tmp"
        if os.path.exists(temporary_file):
            os.remove(temporary_file)
        try:
            h5store.store_images_in_hdf(image_paths, temporary_file, progress=progress)
            os.replace(temporary_file, hdf5_file)
        finally:
            if os.path.exists(temporary_file):
                os.remove(temporary_file)
        self.load_hdf5_file(hdf5_file)

    ###############################################################################

    ################################ ANALYSES #####################################

    def get_organ_series(self, organ_index=None, organ_name=None,
                         keep_steady_state=False):
        """
        Return the scaled time series and profiles of an organ.

        Parameters
        ----------
        organ_index : int
        organ_name : str
            Alternative to 'organ_index'.
        keep_steady_state : bool
            If True, the steady-state image is present even if it has to be
            excluded from time series.

        Returns
        -------
        series : OrganSeries
        """
        if organ_name is not None:
            organ_index = self.organ_names.index(organ_name)
        x, y, s, lengths, angles, tip_angles, curvatures, radii, _ = \
            self.get_postprocessed_data(organ_index=organ_index)

        scale, length_unit = 1, "pix"
        if self.scale_cmpix is not None:
            scale, length_unit = self.scale_cmpix, "cm"

        times, time_units, _, graduation, _, mask = self.get_time_data()
        if keep_steady_state:
            mask = ones(len(times), dtype=bool)

        steady_state_line = None
        if self.steady_state_image is not None:
            image = self.steady_state_image
            steady_state_line = (x[image] * scale, y[image] * scale)

        return OrganSeries(
            name=self.organ_names[organ_index],
            images=flatnonzero(mask),
            times=times[mask],
            time_unit=time_units["time unit"],
            rate_unit=time_units["RER unit"],
            graduation=graduation,
            length_unit=length_unit,
            x=x[mask] * scale,
            y=y[mask] * scale,
            s=s[mask] * scale,
            lengths=lengths[mask] * scale,
            angles=angles[mask],
            tip_angles=tip_angles[mask],
            curvatures=curvatures[mask] / scale,
            radii=radii[mask] * scale,
            steady_state_line=steady_state_line)

    def get_heatmaps(self, organ_index):
        """
        Return the series of an organ, and its heatmaps on a regular grid.

        Returns
        -------
        series : OrganSeries
        s_reg : 1-D array, regularly-spaced arc lengths
        C, R, dCdt : 2-D arrays (nb_times × nb_points)
            Curvature, radius, and curving rate (per time unit)
        """
        series = self.get_organ_series(organ_index)
        if len(series.times) < 2:
            raise AnalysisError("not enough images")
        s_reg, C, R = interpolate_on_regularly_spaced_grid(
            series.s, series.curvatures, series.radii)
        return series, s_reg, C, R, analysis.curving_rate(series.times, C)

    def get_growth_data(self, organ_index):
        """Return previous estimations of growth, as a (possibly empty) dictionary."""
        return self.get_postprocessed_dict('growth_data', organ_index=organ_index) or {}

    def replace_organ_data_dict(self, dict_name, dictionary, organ_index):
        """Save a dictionary of data, instead of merging it with the former one."""
        self.delete_organ_data_dict(dict_name, organ_index)
        self.save_organ_data_dict({dict_name: dictionary}, organ_index)

    def estimate_growth_rate(self, organ_index, point_1, point_2):
        """
        Estimate and save the growth rate of an organ, from two points
        (time, length) on the growth curve.
        """
        series = self.get_organ_series(organ_index)
        growth_data = self.get_growth_data(organ_index)
        growth_data.update(analysis.growth_rate(
            series.times, point_1, point_2, series.time_unit))
        growth_data.update({
            "length_unit": series.length_unit,
            "dLdt_unit": f"{series.length_unit}.{series.rate_unit}",
            "dLdt_unit_TeX": f"{series.length_unit}.{unit_to_TeX(series.rate_unit)}",
            "RER_unit": series.rate_unit,
            "RER_unit_TeX": unit_to_TeX(series.rate_unit)})
        if "RER" in growth_data:
            # The growth zone was estimated with the former growth rate.
            zone = analysis.growth_zone(
                series.times, series.s, growth_data, series.time_unit,
                "Linear growth", s_gz0=growth_data["s_gz0"])[0]
            growth_data.update(zone)
        self.replace_organ_data_dict("growth_data", growth_data, organ_index)
        return growth_data

    def get_growth_points(self, organ_index):
        """
        Return the two points (time, length) previously used for estimating the
        growth rate, within the available times. None if there are not any, or
        if they are not in the current units.
        """
        growth_data = self.get_growth_data(organ_index)
        if not all(key in growth_data for key in ("t1", "t2", "L1", "L2")):
            return None
        series = self.get_organ_series(organ_index)
        try:
            self._check_units(growth_data, series)
        except AnalysisError:
            return None
        t_min, t_max = series.times[0], series.times[-1]
        points = [(min(max(float(growth_data[f"t{i}"]), t_min), t_max),
                   float(growth_data[f"L{i}"])) for i in (1, 2)]
        if isnan(array(points)).any() or points[0][0] == points[1][0]:
            return None
        return points

    def get_fitted_lengths(self, organ_index):
        """
        Return the lengths over time according to the growth rate, and the range
        of images (slice) in which it was estimated.
        """
        series = self.get_organ_series(organ_index)
        growth_data = self.get_growth_data(organ_index)
        if "dLdt" not in growth_data:
            raise AnalysisError("no growth rate")
        i1, i2 = analysis.fit_range(
            series.times, growth_data["t1"], growth_data["t2"])[2:]
        return (analysis.fitted_lengths(series.times, growth_data, series.time_unit),
                slice(i1, i2 + 1))

    def estimate_growth_length(self, organ_index, s_gz0=None):
        """
        Estimate and save the length of the growth zone of an organ.

        Parameters
        ----------
        organ_index : int
        s_gz0 : float
            Arc length at the beginning of the growth zone, at initial time.
            If None, use the previous estimation.

        Returns
        -------
        growth_data : dict
        s_gz : 1-D array
            Beginning of the growth zone at all times.
        L : 1-D array
            Length of the organ at all times, according to the model.
        """
        if self.model not in ("Linear growth", "AC", "ACE"):
            raise AnalysisError("no growth length for this model")
        series = self.get_organ_series(organ_index)
        growth_data = self.get_growth_data(organ_index)
        zone, s_gz, L = analysis.growth_zone(
            series.times, series.s, growth_data, series.time_unit, self.model,
            s_gz0=s_gz0)
        # The RER is meaningless for the AC model, and a value estimated with
        # another growth length must not remain.
        growth_data.pop("RER", None)
        growth_data.update(zone)
        growth_data["length_unit"] = series.length_unit
        self.replace_organ_data_dict("growth_data", growth_data, organ_index)
        return growth_data, s_gz, L

    def estimate_beta(self, organ_index, t1=None, t2=None):
        """
        Estimate and save the graviceptive sensitivity of an organ: β for the
        AC model, β̃ for the ACĖ model.

        't1' and 't2' are the boundaries of the fit. If they are None, use the
        previous ones, or choose them automatically.

        Returns
        -------
        beta_data : dict
        line : (slope, intercept) of the fitted tip angle over time
        """
        series = self.get_organ_series(organ_index)
        if len(series.times) < 2:
            raise AnalysisError("not enough images")
        growth_data = self.get_growth_data(organ_index)
        if self.model == "AC" and "Lgz" not in growth_data:
            raise AnalysisError("no growth length")
        if self.model == "ACE" and "dLdt" not in growth_data:
            raise AnalysisError("no growth rate")
        self._check_units(growth_data, series)

        angles, tip_angles = analysis.reference_orientation(
            series.angles, series.tip_angles)
        # The mean radius takes all images into account.
        mean_radius = self.get_organ_series(
            organ_index, keep_steady_state=True).radii.mean()

        def fit(t1, t2):
            return analysis.fit_beta(
                series.times, angles, tip_angles, series.time_unit, self.model,
                t1, t2, Lgz=growth_data.get("Lgz"), dLdt=growth_data.get("dLdt"),
                mean_radius=mean_radius)

        beta_data, line = self._fit_with_default_range(
            fit, t1, t2, self.get_postprocessed_dict("beta_data", organ_index),
            analysis.default_beta_range(series.times, tip_angles), series.times)
        beta_data["dAdt_unit"] = "rad." + series.rate_unit
        beta_data["length_unit"] = series.length_unit
        if self.model == "AC":
            beta_data["beta_unit"] = f"{series.inv_length_unit}.{series.rate_unit}"
        self.save_organ_data_dict({"beta_data": beta_data}, organ_index)
        return beta_data, line

    def get_reference_tip_angles(self, organ_index):
        """Return tip angles (degrees) as if the organ was oriented to the right."""
        series = self.get_organ_series(organ_index)
        return analysis.reference_orientation(series.angles, series.tip_angles)[1]

    def get_angle_deviations(self, organ_index):
        """Return the angle deviations between the tip and the base (degrees)."""
        series = self.get_organ_series(organ_index)
        return analysis.angle_deviations_from_base(
            series.angles, series.tip_angles)

    def estimate_gamma(self, organ_index, t1=None, t2=None):
        """
        Estimate and save the proprioceptive sensitivity γ of an organ, and also
        γ̃ for the ACĖ model.

        't1' and 't2' are the boundaries of the fit. If they are None, use the
        previous ones, or choose them automatically.

        Returns
        -------
        gamma_data : dict
        line : (slope, intercept) of the logarithm of the angle deviation
        """
        series = self.get_organ_series(organ_index)
        if len(series.times) < 2:
            raise AnalysisError("not enough images")
        RER = None
        if self.model == "ACE":
            growth_data = self.get_growth_data(organ_index)
            if "RER" not in growth_data:
                raise AnalysisError("no growth length")
            self._check_units(growth_data, series)
            RER = growth_data["RER"]
        times = series.times
        angle_deviations = self.get_angle_deviations(organ_index)

        def fit(t1, t2):
            return analysis.fit_gamma(times, angle_deviations, series.time_unit,
                                      t1, t2, RER=RER)

        previous = self.get_postprocessed_dict("gamma_data", organ_index)
        gamma_data, line = self._fit_with_default_range(
            fit, t1, t2, previous,
            analysis.default_gamma_range(times, angle_deviations), times)
        gamma_data["gamma_unit"] = series.rate_unit
        self.replace_organ_data_dict("gamma_data", gamma_data, organ_index)
        return gamma_data, line

    def fit_movement(self, organ_index, t1=None, t2=None):
        """
        Estimate and save β, γ and the growth zone of the AC model, from the
        angles at all points of the organ between times 't1' and 't2'. If they are
        None, use the previous ones, or the whole recording.

        The results are saved separately from those of the other estimations.

        Returns
        -------
        data, s, measured, fitted : see 'movement_fit.fit_movement'
        """
        series = self.get_organ_series(organ_index)
        if t1 is None or t2 is None:
            previous = self.get_postprocessed_dict("movement_data", organ_index) or {}
            # After a change of the image times, the previous range is meaningless.
            if as_text(previous.get("time_unit")) == series.time_unit:
                t1, t2 = previous["t1"], previous["t2"]
        result = movement_fit.fit_movement(
            series.times, series.s, series.angles, series.time_unit, t1, t2)
        data = result[0]
        data["time_unit"] = series.time_unit
        data["length_unit"] = series.length_unit
        data["beta_unit"] = f"{series.inv_length_unit}.{series.rate_unit}"
        data["gamma_unit"] = series.rate_unit
        data["delay_unit"] = "image" if series.time_unit == "image" else "h"
        self.replace_organ_data_dict("movement_data", data, organ_index)
        return result

    @staticmethod
    def _check_units(growth_data, series):
        """The growth may have been estimated before a change of units."""
        for key, unit in (("RER_unit", series.rate_unit),
                          ("length_unit", series.length_unit)):
            if key in growth_data and as_text(growth_data[key]) != unit:
                raise AnalysisError("unit mismatch")

    @staticmethod
    def _fit_with_default_range(fit, t1, t2, previous_data, default_range, times):
        """
        Call fit(t1, t2). If the boundaries are not given, try the previous
        ones, then the automatic ones, then the whole time range.
        """
        if t1 is not None and t2 is not None:
            return fit(t1, t2)
        ranges = [default_range, (times[0], times[-1])]
        if previous_data and "t1" in previous_data and "t2" in previous_data:
            ranges.insert(0, (previous_data["t1"], previous_data["t2"]))
        for bounds in ranges:
            try:
                return fit(*bounds)
            except AnalysisError as e:
                error = e
        raise error

    def estimate_balance_number(self, organ_index):
        """
        Estimate and save the balance number B of an organ, from its shape at
        steady state.

        Returns
        -------
        B_data : dict
        s_gz : 1-D array
            Arc length from the beginning of the growth zone.
        angles_gz : 1-D array
            Smoothed angles in the growth zone, in radians.
        """
        image = self.steady_state_image
        if image is None:
            # The image may have been selected in a previous analysis.
            previous = self.get_postprocessed_dict("B_data", organ_index) or {}
            image = previous.get("steady_state_image", previous.get("num_img_fit"))
            if image is None:
                raise AnalysisError("no steady-state image")
            image = int(image)
        growth_data = self.get_growth_data(organ_index)
        if "Lgz" not in growth_data:
            raise AnalysisError("no growth length")
        series = self.get_organ_series(organ_index, keep_steady_state=True)
        self._check_units(growth_data, series)

        window_width = compute_moving_window_size(
            self.organ_data, organ_index, self.hdf5_file)
        B, Lc, R2, s_gz, angles_gz = analysis.fit_balance_number(
            series.s[image], series.angles[image], growth_data["i_gz0"],
            growth_data["Lgz"], window_width)
        B_data = {"steady_state_image": image, "Lc": Lc, "unit": series.length_unit,
                  "B": B, "R2": R2}
        self.save_organ_data_dict({"B_data": B_data}, organ_index)
        return B_data, s_gz, angles_gz

    ###############################################################################

    ############################# LAGRANGIAN MARKS ################################

    def save_marks(self, marks):
        """Save a list of marks in the HDF5 file, in place of the current ones."""
        h5store.save_marks(self.hdf5_file, marks)
        self._marks = None

    def add_mark(self, image, start, end):
        """
        Add a mark, i.e. a line segment drawn accross an organ on an image.

        Return False if the segment does not intersect any organ.
        """
        if self.organ_data is None:
            return False
        A, B = array(start, dtype=float), array(end, dtype=float)
        center = (A + B) / 2
        # Organs which are closer to the mark are checked first.
        candidates = []
        for organ_index in range(self.nb_organs):
            x, y = self._get_skeleton(organ_index, image)
            if len(x):
                middle = len(x) // 2
                distance = ((x[middle] - center[0])**2 + (y[middle] - center[1])**2)
                candidates.append((distance, organ_index, x, y))
        for _, organ_index, x, y in sorted(candidates, key=lambda c: c[:2]):
            if analysis.intersection_index(A, B, x, y) is not None:
                marks = h5store.get_marks(self.hdf5_file)
                marks.append({
                    "name": max([mark["name"] for mark in marks], default=0) + 1,
                    "image": int(image), "start": A, "end": B,
                    "organ": self.get_hdf5_organ_index(organ_index)})
                self.save_marks(marks)
                return True
        return False

    def get_skeletons(self, organ_index):
        """
        Return the raw coordinates (in pixels) of an organ on all images, as two
        masked arrays (nb_images × nb_points).
        """
        if self.organ_data is None:
            raise AnalysisError("organ not processed")
        return (ma.masked_invalid(self.organ_data.xc[organ_index]),
                ma.masked_invalid(self.organ_data.yc[organ_index]))

    def _get_skeleton(self, organ_index, image):
        """Return the raw coordinates (in pixels) of an organ on an image."""
        x = self.organ_data.xc[organ_index, image]
        y = self.organ_data.yc[organ_index, image]
        nb_points = analysis.nb_valid(x)
        return ma.getdata(x)[:nb_points], ma.getdata(y)[:nb_points]

    def get_number_of_marks(self):
        """Return the number of marks saved in the HDF5 file."""
        return 0 if self.hdf5_file is None else len(self.get_marks())

    def get_marks(self):
        """
        Return the list of marks, as dictionaries.

        Besides the name, image, start and end points of the mark, there are the
        index of the organ, the index of the point of the organ where the mark is,
        the arc length, position (from the base) and curvature at this point, and
        the mean curvature along a zone following the mark.
        """
        if self._marks is None:
            self._marks = []
            series = {}
            for mark in h5store.get_marks(self.hdf5_file):
                try:
                    organ_index = self.get_hdf5_organ_indices().index(mark["organ"])
                    if organ_index not in series:
                        series[organ_index] = self.get_organ_series(
                            organ_index, keep_steady_state=True)
                except (ValueError, AnalysisError):
                    continue  # the organ does not exist, or is not processed
                mark["organ"] = organ_index
                if self._locate_mark(mark, series[organ_index]):
                    self._marks.append(mark)
        return self._marks

    def _locate_mark(self, mark, series):
        """Complete a mark with the properties of the organ at this point."""
        image = mark["image"]
        i = analysis.intersection_index(
            mark["start"], mark["end"], *self._get_skeleton(mark["organ"], image))
        nb_points = analysis.nb_valid(series.s[image])
        if i is None or not nb_points:
            return False  # the organ has moved since the mark was drawn
        i = min(i, nb_points - 1)  # smoothed skeletons are a bit shorter

        averaging_length = CURVATURE_AVERAGING_PIXELS
        if self.scale_cmpix is not None:
            averaging_length = CURVATURE_AVERAGING_LENGTH / self.scale_cmpix
        nb_averaging_points = int(round(
            averaging_length / h5store.get_detection_step(self.hdf5_file)))
        zone = slice(i, min(i + nb_averaging_points, nb_points))
        mark.update({
            "intersection_index": i,
            "averaging_zone": zone,
            "s": series.s[image, i],
            "intersection_point_from_base": (series.x[image, i], series.y[image, i]),
            "curvature": series.curvatures[image, i],
            "mean_curvature": series.curvatures[image, zone].mean()})
        return True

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
            Names of the time series to export, among "timestamp", "time",
            "length", "tip_angle", "mean_radius" and "mean_curvature".
        """
        series = self.get_organ_series(organ_name=organ_name)
        # Means are computed on regularly-spaced grids
        _, C_reg, R_reg = interpolate_on_regularly_spaced_grid(
            series.s, series.curvatures, series.radii)

        length_unit, inv_length_unit = series.length_unit, series.inv_length_unit
        df_time_series = pd.DataFrame()

        for name in series_list:
            if name == "timestamp":
                image_timestamps = h5store.get_images_datetimes(self.hdf5_file)
                df_time_series["image timestamp"] = \
                    [image_timestamps[i] for i in series.images]
            elif name == "time":
                df_time_series[f"time ({series.time_unit})"] = series.times
            elif name == "length":
                df_time_series[f"length ({length_unit})"] = series.lengths
            elif name == "tip_angle":
                df_time_series["tip angle (deg)"] = series.tip_angles
            elif name == "mean_radius":
                df_time_series[f"mean radius ({length_unit})"] = mean_over_space(R_reg)
            elif name == "mean_curvature":
                df_time_series[f"mean curvature ({inv_length_unit})"] = \
                    mean_over_space(C_reg)

        df_time_series.to_csv(file_name, index=False)

    def get_global_time_series(self, with_skeletons=False):
        """
        Return the time series of all processed organs, for all images, as a
        single table with one row per organ and image.

        If 'with_skeletons' is True, the coordinates of all points of the
        skeletons are included.
        """
        image_names = self.get_image_names()
        image_times = self.photo_times or arange(len(image_names))
        tables = []
        for organ_index in self.get_processed_organs():
            series = self.get_organ_series(organ_index, keep_steady_state=True)
            table = {
                "organ": series.name,
                "image name": image_names,
                "time": image_times,
                f"delta t ({series.time_unit})": series.times,
                "tip_angle": series.tip_angles,
                f"length ({series.length_unit})": series.lengths,
                f"mean radius ({series.length_unit})": series.radii.mean(axis=1),
                f"mean curvature ({series.inv_length_unit})":
                    series.curvatures.mean(axis=1)}
            if with_skeletons:
                table[f"x ({series.length_unit})"] = series.x.tolist()
                table[f"y ({series.length_unit})"] = series.y.tolist()
            tables.append(pd.DataFrame(table))
        if not tables:
            raise AnalysisError("organ not processed")
        return pd.concat(tables)

    def export_global_time_series(self, file_name, with_skeletons=False):
        """Export the time series of all organs into a single csv file."""
        self.get_global_time_series(with_skeletons).to_csv(file_name, index=False)

    def get_processed_organs(self):
        """Return the indices of the organs whose skeletons were extracted."""
        return [i for i in range(self.nb_organs)
                if self.get_postprocessed_dict("smooth_xc", organ_index=i) is not None]

    def export_profile(self, file_name, organ_index, image):
        """Export the profile of an organ on a given image into a csv file."""
        series = self.get_organ_series(organ_index, keep_steady_state=True)
        nb_points = analysis.nb_valid(series.s[image])
        if not nb_points:
            raise AnalysisError("organ not detected")
        length_unit = series.length_unit
        pd.DataFrame({
            "organ": series.name,
            "image": image + 1,
            f"curvilinear abscissa ({length_unit})": series.s[image, :nb_points],
            f"x ({length_unit})": series.x[image, :nb_points],
            f"y ({length_unit})": series.y[image, :nb_points],
            "angle (rad)": series.angles[image, :nb_points],
            f"curvature ({series.inv_length_unit})": series.curvatures[image, :nb_points],
            f"radius ({length_unit})": series.radii[image, :nb_points],
        }).to_csv(file_name, index=False)

    def export_curvature_heatmap(self, file, organ_index=None, organ_name=None):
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
            Name of the organ (alternative to index).
        """
        series = self.get_organ_series(organ_index=organ_index, organ_name=organ_name)
        s_reg, C_reg = interpolate_on_regularly_spaced_grid(series.s, series.curvatures)
        pd.DataFrame(C_reg, columns=s_reg, index=series.times).to_csv(file)

    def get_curvature_averaging_zone_option(self):
        """
        Return the previously chosen option for the curvature averaging zone.

        There are three valid options:
            * 'whole_organ'
            * 'growth_zone'
            * 'manually_defined'
        """
        return as_text(self.get_value_from_hdf5_file("curvature_averaging_zone_option"))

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
            option='whole_organ',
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
            Distances of the start and end of the averaging zone, measured from
            the tip (in cm, or in pixels if the image scale is unknown).
        """
        if option not in ("whole_organ", "growth_zone", "manually_defined"):
            raise ValueError(f"Unknown averaging zone: {option}")

        columns = {}
        for organ_name in organ_names:
            series = self.get_organ_series(organ_name=organ_name)
            length_unit = series.length_unit
            time_name = f"time ({series.time_unit})"
            columns.setdefault(time_name, series.times)
            s_reg, C_reg = interpolate_on_regularly_spaced_grid(
                series.s, series.curvatures)

            column_name = f"{organ_name} average curvature ({series.inv_length_unit})"
            if option == "whole_organ":
                columns[column_name + " for the whole organ"] = mean_over_space(C_reg)
                continue

            if option == "growth_zone":
                growth_data = self.get_growth_data(self.organ_names.index(organ_name))
                if "Lgz" not in growth_data:
                    raise AnalysisError("no growth length")
                self._check_units(growth_data, series)
                from_tip = (growth_data["Lgz"], 0)
                column_name += " in the growth zone"
            else:
                from_tip = (end, start)
                column_name += (f" between {start} {length_unit} and {end} "
                                f"{length_unit} from the tip")

            C_average = full(len(series.times), nan)
            for i, length in enumerate(ma.filled(series.lengths, nan)):
                if not isnan(length):
                    i_start, i_end = [nearest_index(s_reg, length - distance)
                                      for distance in from_tip]
                    C_average[i] = mean_over_space(C_reg[[i], i_start:i_end+1])[0]
            columns[column_name] = C_average

        pd.DataFrame(columns).set_index(time_name).to_csv(file)

    def get_phenotypes(self):
        """
        Return a table with the parameters of the current model estimated for
        each organ.
        """
        rows = []
        for organ_index in range(self.nb_organs):
            growth, beta, gamma, B = [
                self.get_postprocessed_dict(name, organ_index=organ_index) or {}
                for name in ("growth_data", "beta_data", "gamma_data", "B_data")]
            movement = self.get_postprocessed_dict(
                "movement_data", organ_index=organ_index) or {}
            row = {"organ_name": self.organ_names[organ_index]}

            if self.model == "AC":
                if "beta" in beta:
                    row[f"beta ({as_text(beta['beta_unit'])})"] = beta["beta"]
                    row["beta_fit_R2"] = beta["R2"]
                if "gamma" in gamma:
                    row[f"gamma_({as_text(gamma['gamma_unit'])})"] = gamma["gamma"]
                    row["gamma_fit_R2"] = gamma["R2"]
                if "Lgz" in growth:
                    unit = as_text(growth.get("length_unit")) or "unknown unit"
                    row[f"Lgz ({unit})"] = growth["Lgz"]
                if "beta" in beta:
                    row["Ainit_(rad)"] = beta["Ainit"]
                    row[f"dAdt_({as_text(beta['dAdt_unit'])})"] = beta["dAdt"]
                if "B" in B:
                    row["B"] = B["B"]
                    row["Lc"] = B["Lc"]
                if "beta" in movement:
                    # Estimations from the whole movement
                    units = {"beta": as_text(movement["beta_unit"]),
                             "gamma": as_text(movement["gamma_unit"]),
                             "Lgz": as_text(movement["length_unit"])}
                    for key, unit in units.items():
                        row[f"movement_{key} ({unit})"] = movement[key]
                        row[f"movement_{key}_error ({unit})"] = movement[f"{key}_error"]
                    row["movement_B"] = movement["B"]
                    if "delay" in movement:
                        unit = as_text(movement["delay_unit"])
                        row[f"movement_delay ({unit})"] = movement["delay"]
                    row["movement_rms (deg)"] = movement["rms"]
                    row["movement_warning"] = as_text(movement["warning"])

            elif self.model in ("ACE", "Linear growth"):
                if self.model == "ACE":
                    if "beta_tilde" in beta:
                        row["beta_tilde"] = beta["beta_tilde"]
                        row["beta_fit_R2"] = beta["R2"]
                    if "gamma" in gamma:
                        row[f"gamma_({as_text(gamma['gamma_unit'])})"] = gamma["gamma"]
                        row["gamma_fit_R2"] = gamma["R2"]
                        if "gamma_tilde" in gamma:
                            row["gamma_tilde"] = gamma["gamma_tilde"]
                    if "B" in B:
                        row["B"] = B["B"]
                        if "gamma_tilde" not in gamma and "beta_tilde" in beta \
                                and "Lgz" in growth:
                            # Compute gamma_tilde from B and beta_tilde
                            row["gamma_tilde"] = (beta["beta_tilde"] * growth["Lgz"]
                                                  / (B["B"] * beta["radius"]))
                        row["Lc"] = B["Lc"]
                if "dLdt" in growth:
                    unit = as_text(growth["length_unit"])
                    row[f"dLdt_({as_text(growth['dLdt_unit'])})"] = growth["dLdt"]
                    if "RER" in growth:
                        row[f"Lgz_({unit})"] = growth["Lgz"]
                        row[f"RER_({as_text(growth['RER_unit'])})"] = growth["RER"]
                if self.model == "ACE" and "beta_tilde" in beta:
                    unit = as_text(beta.get("length_unit", growth.get("length_unit")))
                    row[f"radius_({unit})"] = beta["radius"]
                    row["Ainit_(rad)"] = beta["Ainit"]
                    row[f"dAdt_({as_text(beta['dAdt_unit'])})"] = beta["dAdt"]

            row["scale (cm/pix)"] = self.scale_cmpix
            rows.append(row)

        # An organ may lack some estimations: use the columns of all organs.
        table = pd.DataFrame(rows)
        scale = table.pop("scale (cm/pix)")
        table["scale (cm/pix)"] = scale
        return table

    def export_phenotypes(self, file_name):
        """Export the estimated parameters of all organs into a csv file."""
        self.get_phenotypes().to_csv(file_name, index=False)


def unit_to_TeX(unit):
    """Convert a unit such as "cm.h-1" into TeX."""
    return unit.replace("-1", "$^{-1}$")


def mean_over_space(values):
    """Mean along the organ for each time, ignoring NaN (NaN if there is no value)."""
    means = full(len(values), nan)
    valid = ~isnan(values).all(axis=1)
    means[valid] = nanmean(values[valid], axis=1)
    return means
