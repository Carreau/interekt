# -*- coding: utf-8 -*-
"""
Functions of the ACα model which are NOT ported to the MVC architecture yet.

This file is not used by the program, and its code cannot run as is: it relies
on the global variables of the former 'interekt.py'. 'show_Delta_alpha' exists
nowhere else, therefore it is kept here until somebody decides whether the ACα
model (estimation of the differential maturation strains Δα) should be ported.

To port them, follow the example of the windows in 'analysis_windows.py': the
computation goes to 'analysis.py' and 'model.py', the figure to a subclass of
'AnalysisWindow', and the menu items to 'View.update_floatmenu'.
"""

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
