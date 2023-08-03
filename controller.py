#!/usr/bin/python
# -*- coding: utf-8 -*-

"""
"""

class Controller():

    def __init__(self, model, view):
        self.model = model
        self.view = view

    def process_data(self):
        """Process data in the Model."""
        # Is it used?
        self.model.Traite_data(save_to_hdf5=True)

    def set_spline_smoothing(self, value):
        """Set the new spline_smoothing value in the Model."""
        self.model.spline_smoothing = value

    def set_angle_0_360(self, value):
        """Set the new angle_0_360 value in the Model."""
        self.model.angle_0_360 = value
