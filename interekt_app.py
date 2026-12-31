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

__version__ = '2026-12-31'

import gettext  # internationalization
import os
import sys
from collections import OrderedDict

import tkinter as Tk

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from controller import Controller
from model import Interekt
from view import View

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

    def __init__(self, parent, hdf5_file=None):
        self.parent = parent
        self.hdf5_file = hdf5_file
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
        lang = self.tk_lang.get()
        set_lang(lang)

        self.language_selector.destroy()

        interekt = Interekt()

        view = View(self.parent, version=__version__)

        controller = Controller(interekt, view)

        view.set_controller(controller)

        # If a data file has been given in command line, load it now
        if self.hdf5_file is not None:
            view.open_hdf5_file(self.hdf5_file)


###############################################################################

################################ Main windows #################################
def main():
    """Start the graphical interface."""
    root = Tk.Tk()

    # A data file may be given in command line
    hdf5_file = None
    if len(sys.argv) > 1 and sys.argv[1].endswith('.h5'):
        hdf5_file = os.path.abspath(sys.argv[1])

    LanguageSelector(root, hdf5_file)

    def on_close():
        """Close the main GUI and all Matplotlib windows."""
        root.destroy()
        plt.close('all')

    root.protocol('WM_DELETE_WINDOW', on_close)

    root.mainloop()


if __name__ == '__main__':
    main()
