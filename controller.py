#!/usr/bin/python
# -*- coding: utf-8 -*-

"""
Controller of the Model-View-Controller design pattern.

It passes the requests of the View on to the Model. Methods which are not
commented here are documented in 'model.py'.
"""

class Controller():

    def __init__(self, model, view):
        self.model = model
        self.view = view

    def set_hdf5_file(self, hdf5_file):
        """Set the HDF5 file in the Model."""
        self.model.hdf5_file = hdf5_file

    def close_hdf5_file(self):
        """Forget the current file."""
        self.model.close_hdf5_file()

    def count_images_in_hdf5_file(self, hdf5_file):
        """Return the number of images in a file which is not loaded yet."""
        return self.model.count_images_in_hdf5_file(hdf5_file)

    def import_images(self, image_paths, hdf5_file, progress=None):
        """Store images in a new HDF5 file, and load it."""
        self.model.import_images(image_paths, hdf5_file, progress=progress)

    def load_data_from_hdf5_file(self, hdf5_file):
        """Load data from a HDF5 file and postprocess them."""
        self.model.load_hdf5_file(hdf5_file)

    def get_value_from_hdf5_file(self, key, hdf5_organ_index=None, organ_name=None):
        """Get the value associated with the given key.

        The key should be present in the HDF5 file associated with the model.

        Normally called by the View. Return None if value not found.

        Parameters
        ----------
        key : str
            Name of the key associated with the value in the HDF5 file.
        hdf5_organ_index : int, default is None
            Index of the organ with which the value is associated
            in the HDF5 file.
        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the HDF5 organ index; otherwise the index is used.
            If both are None, the value is considered common to all organs.
        """
        return self.model.get_value_from_hdf5_file(
            key, hdf5_organ_index=hdf5_organ_index, organ_name=organ_name)

    def save_value_to_hdf5_file(
            self,
            value,
            key,
            hdf5_organ_index=None,
            organ_name=None,
            type_converter=None):
        """Save a value in the HDF5 file.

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
            used to resolve the HDF5 organ index; otherwise the index is used.
            If both are None, the value is considered common to all organs.
        type_converter : function, default is None
            Function for converting the value to the desired type.
        """
        self.model.save_value_to_hdf5_file(
            value, key,
            hdf5_organ_index=hdf5_organ_index,
            organ_name=organ_name,
            type_converter=type_converter)

    def get_detection_step(self):
        """Return the space step for organ skeleton detection."""
        return self.model.detection_step

    def set_detection_step(self, detection_step):
        """Set the space step for organ skeleton detection."""
        self.model.detection_step = detection_step

    def create_new_organ(self, base):
        """Create and store a new organ given its base."""
        self.model.create_new_organ(base)

    def remove_organ(self, organ_index):
        """Remove a given organ from the Model."""
        self.model.remove_organ(organ_index)

    def remove_all_organs(self):
        """Remove all organs from the Model."""
        self.model.remove_all_organs()

    def launch_process(self):
        """Launch image processing in the Model to extract skeletons."""
        self.model.launch_process()
        # Check whether image processing is completed
        self.check_process()

    def is_processing(self):
        """Return True if image processing is ongoing in the Model."""
        thread = self.model.processing_thread
        return thread is not None and thread.is_alive()

    def get_processing_info(self):
        """Return information on ongoing image processing in the Model.

        The returned object is a dictionary.
        """
        return self.model.processing_info

    def check_process(self):
        """Check whether image processing is completed.

        If not, update the progress bar in the View

        After completion, launch processing and postprocessing of extracted data,
        and update the plot.
        """
        if self.is_processing():
            # Update progress bar in the View
            processing_info = self.get_processing_info()
            if processing_info is not None:
                self.view.update_progress_bar(processing_info)
            # Wait a bit before next check
            self.view.parent.after(20, self.check_process)
        else:
            error = None
            try:
                self.take_action_after_skeleton_extraction()
            except Exception as e:
                print(f"Error during image processing: {e!r}")
                error = e
            self.view.on_process_completed(error)

    def take_action_after_skeleton_extraction(self):
        """Called after skeleton extraction is completed.

        Join the image-processing thread and reset processing informations
        in the Model. Then, process and postprocess data of the extracted
        skeletons. Finally, reload organ data in the Model from the result file.
        """
        self.model.processing_thread.join()
        self.model.processing_info = None
        self.model.process_data()
        self.model.load_organ_data()
        self.model.postprocess_data(save=True)

    def postprocess_data(self, save=True):
        """Launch postprocessing of extracted data in the Model."""
        self.model.postprocess_data(save=save)

    def get_postprocessed_dict(self, dict_name, organ_index=None, organ_name=None):
        """Get selected postprocessed data for a given organ as a dictionary.

        Parameters
        ----------
        dict_name : str
            Name of the postprocessed dictionary to retrieve.
        organ_index : int, optional
            Index of the organ (0‑based) as used internally.
        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the HDF5 organ index; otherwise the index is used.
            If both are None, the value is considered common to all organs.
        """
        return self.model.get_postprocessed_dict(
            dict_name, organ_index=organ_index, organ_name=organ_name)

    def get_postprocessed_data(self, organ_index):
        """Get postprocessed data for a given organ from the Model."""
        return self.model.get_postprocessed_data(organ_index)

    def save_organ_name(self, organ_name, organ_index):
        """Save the name of a given organ."""
        self.model.save_organ_name(organ_name, organ_index)

    def save_organ_data_dict(self, dictionary, organ_index):
        """Save a dictionary of data for a given organ."""
        self.model.save_organ_data_dict(dictionary, organ_index)

    def get_image_time_interval(self):
        """Get the time interval between two images from the Model."""
        return self.model.get_image_time_interval()

    def set_image_time_interval(self, image_time_interval):
        """Set the time interval between two images in the Model."""
        self.model.set_image_time_interval(image_time_interval)

    def all_images_have_timestamp(self):
        """
        Return True if all images in the HDF5 file have a creation timestamp.
        """
        return self.model.all_images_have_timestamp()

    def make_image_time_interval_valid_or_None(self, image_time_interval):
        """
        Try to convert the input into a valid image time interval.
        If this is not possible, return None
        """
        return self.model.make_image_time_interval_valid_or_None(image_time_interval)

    def get_time_data(self, unit=None):
        """Return useful time-related variables.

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
        return self.model.get_time_data(unit=unit)

    def set_spline_smoothing(self, value):
        """Set the new spline_smoothing value in the Model."""
        self.model.spline_smoothing = value

    def set_is_root(self, value):
        """Set the new is_root value in the Model."""
        self.model.is_root = value

    def set_angle_0_360(self, value):
        """Set the new angle_0_360 value in the Model."""
        self.model.angle_0_360 = value

    def get_number_of_organs(self):
        """Get the number of organs from the Model."""
        return self.model.nb_organs

    def get_organ_names(self):
        """Get the list of organ names from the Model."""
        return self.model.organ_names

    def get_organ_name(self, organ_index):
        """Get the list of organ names from the Model."""
        return self.model.organ_names[organ_index]

    def get_organ_bases(self):
        """Get the list of organ bases from the Model."""
        return self.model.organ_bases

    def get_number_of_marks(self):
        """Get the number of marks from the Model."""
        return self.model.get_number_of_marks()

    def get_marks(self):
        """Get the list of marks (dictionaries) from the Model."""
        return self.model.get_marks()

    def add_mark(self, image, start, end):
        """Add a mark. Return False if it does not cross any organ."""
        return self.model.add_mark(image, start, end)

    def remove_all_marks(self):
        """Remove all marks from the Model."""
        self.model.save_marks([])

    def get_organ_data(self):
        """Get data for all organs from the Model."""
        return self.model.organ_data

    def is_data(self, data_name, organ_index):
        """Return True if the given data exist for the given organ."""
        return self.model.is_data(data_name, organ_index)

    def get_scale_cmpix(self):
        """Get the image scale (pixel-to-centimeter conversion)."""
        return self.model.scale_cmpix

    def set_scale_pixel_to_cm(self, scale_cmpix):
        """Set the image scale (pixel-to-centimeter conversion)."""
        self.model.scale_cmpix = scale_cmpix

    def get_number_of_images(self):
        """Return the number of stored images."""
        return self.model.nb_images

    def get_image(self, image_index, resolution):
        """Return an image at a given resolution."""
        return self.model.get_image(image_index, resolution)

    def get_image_name(self, image_index):
        """Return the name of a given image."""
        return self.model.get_image_name(image_index)

    def get_image_names(self):
        """Return the list of image names."""
        return self.model.get_image_names()

    def get_image_scale_factors(self, resolution):
        """Return the scale factors of the images for a given resolution."""
        return self.model.get_image_scale_factors(resolution)

    def get_number_of_points_to_remove_from_organ_end(self, organ_index=None):
        """
        Return the number of points to remove from the end of organ skeletons.

        If an 'organ_index' is given, return the number of points only for
        this organ. Otherwise, return a list.
        """
        return self.model.get_number_of_points_to_remove_from_organ_end(
                organ_index=organ_index)

    def set_number_of_points_to_remove_from_organ_end(self, nb_points, organ_index):
        """Set the number of points to remove from the end of an organ."""
        self.model.set_number_of_points_to_remove_from_organ_end(nb_points, organ_index)

    def get_steady_state(self):
        """
        Return the index of the steady-state image (or None), and whether it is
        excluded from time series.
        """
        return (self.model.steady_state_image,
                self.model.exclude_steady_state_from_time_series)

    def set_steady_state(self, image, exclude_from_time_series):
        """Set the steady-state image, and whether time series exclude it."""
        self.model.set_steady_state(image, exclude_from_time_series)

    def set_growth_model(self, name):
        """Set the theoretical model: "No model", "Linear growth", "AC" or "ACE"."""
        self.model.model = name

    ############################### Analyses ##################################

    def get_processed_organs(self):
        """Return the indices of the organs whose skeletons were extracted."""
        return self.model.get_processed_organs()

    def get_processed_organ_names(self):
        """Return the names of the organs whose skeletons were extracted."""
        return [self.model.organ_names[i] for i in self.model.get_processed_organs()]

    def get_organ_series(self, organ_index, keep_steady_state=False):
        """Return the scaled time series and profiles of an organ."""
        return self.model.get_organ_series(
            organ_index, keep_steady_state=keep_steady_state)

    def get_skeletons(self, organ_index):
        """Return the raw coordinates of an organ on all images, in pixels."""
        return self.model.get_skeletons(organ_index)

    def get_heatmaps(self, organ_index):
        """Return the series of an organ, and its heatmaps on a regular grid."""
        return self.model.get_heatmaps(organ_index)

    def get_growth_data(self, organ_index):
        """Return previous estimations of growth, as a dictionary."""
        return self.model.get_growth_data(organ_index)

    def get_growth_points(self, organ_index):
        """Return the points previously used for estimating the growth rate."""
        return self.model.get_growth_points(organ_index)

    def get_fitted_lengths(self, organ_index):
        """Return the lengths according to the growth rate, and the range of the fit."""
        return self.model.get_fitted_lengths(organ_index)

    def get_reference_tip_angles(self, organ_index):
        """Return tip angles as if the organ was oriented to the right."""
        return self.model.get_reference_tip_angles(organ_index)

    def get_angle_deviations(self, organ_index):
        """Return the angle deviations between the tip and the base."""
        return self.model.get_angle_deviations(organ_index)

    def estimate_growth_rate(self, organ_index, point_1, point_2):
        """Estimate and save the growth rate from two points of the growth curve."""
        return self.model.estimate_growth_rate(organ_index, point_1, point_2)

    def estimate_growth_length(self, organ_index, s_gz0=None):
        """Estimate and save the length of the growth zone."""
        return self.model.estimate_growth_length(organ_index, s_gz0)

    def estimate_beta(self, organ_index, t1=None, t2=None):
        """Estimate and save the graviceptive sensitivity β or β̃."""
        return self.model.estimate_beta(organ_index, t1, t2)

    def estimate_gamma(self, organ_index, t1=None, t2=None):
        """Estimate and save the proprioceptive sensitivities γ and γ̃."""
        return self.model.estimate_gamma(organ_index, t1, t2)

    def fit_movement(self, organ_index, t1=None, t2=None):
        """Estimate and save β, γ and the growth zone from the whole movement."""
        return self.model.fit_movement(organ_index, t1, t2)

    def estimate_balance_number(self, organ_index):
        """Estimate and save the balance number B."""
        return self.model.estimate_balance_number(organ_index)

    ################################ Exports ##################################

    def export_global_time_series(self, file_name, with_skeletons=False):
        """Export the time series of all organs into a single csv file."""
        self.model.export_global_time_series(file_name, with_skeletons)

    def export_phenotypes(self, file_name):
        """Export the estimated parameters of all organs into a csv file."""
        self.model.export_phenotypes(file_name)

    def export_profile(self, file_name, organ_index, image):
        """Export the profile of an organ on a given image into a csv file."""
        self.model.export_profile(file_name, organ_index, image)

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
        self.model.export_time_series(
            file_name, organ_name, series_list
        )

    def export_curvature_heatmap(self, file, organ_index=None, organ_name=None):
        """
        Export the curvature heatmap C(s, t) of a given organ into a CSV file.

        Parameters
        ----------
        file : str
            Name of the postprocessed dictionary to retrieve.
        organ_index : int, optional
            Index of the organ (0‑based) as used internally.
        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the HDF5 organ index; otherwise the index is used.
        organ_name : str, optional
            Name of the organ (alternative to index). If provided, it will be
            used to resolve the HDF5 organ index; otherwise the index is used.
        """
        self.model.export_curvature_heatmap(
            file, organ_index=organ_index, organ_name=organ_name)

    def get_curvature_averaging_zone_option(self):
        """
        Return the previously chosen option for the curvature averaging zone.

        There are three valid options:
            * 'whole_organ'
            * 'growth_zone'
            * 'manually_defined'
        """
        return self.model.get_curvature_averaging_zone_option()

    def set_curvature_averaging_zone_option(self, value):
        """
        Save in the HDF5 file the option chosen for averaging the curvature.
        """
        self.model.set_curvature_averaging_zone_option(value)

    def get_curvature_averaging_zone_bounds(self):
        """
        Return the previously chosen bounds the curvature averaging zone.
        """
        return self.model.get_curvature_averaging_zone_bounds()

    def set_curvature_averaging_zone_bounds(self, start, end):
        """
        Save in the HDF5 file the bounds of the curvature averaging zone.
        """
        self.model.set_curvature_averaging_zone_bounds(start, end)

    def export_average_curvature(
        self,
        file_name,
        organ_names,
        option,
        start=None,
        end=None):
        """
        Export the average curvature of organs over time into a csv file.

        Parameters
        ----------
        file_name : str
            Full path of the output file.
        organ_names : list of str
            Names of the organs whose average curvature will be exported.
        option : str
            Option chosen for the averaging zone.
            There are three valid options:
                * 'whole_organ'
                * 'growth_zone'
                * 'manually_defined'
        start and end : float, default is None
            Distances (in cm) of the start and end of the averaging zone,
            measured from the tip.
        """
        self.model.export_average_curvature(
            file_name, organ_names, option,
            start=start, end=end
        )
