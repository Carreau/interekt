#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
Created on Mon May 18 14:14:54 2015

Petite interface graphique pour traiter les tiges ou les racines

@author: hugo chauvet

Change:
20/01/2020: [Félix] Adding Lagrangian marks
                    + popup window for manualy estimating the growth length using curvature heatmap
06/09/2019: [Hugo] Fin de la première version compatible HDF5
19/07/2019: [Félix] Ajout du calcul de gamma pour expérience sous clinostat, Hugo ajout de la fonction reset_globals_data
04/05/2019: [Hugo] Correct bugs on export when tige_id_mapper was defined with string names for bases. Allow float in the slide to select sensitivity.
24/09/2018: [Hugo] Remove test dectection (ne marche pas en Thread avec matplotlib!) + Correction bug pour traiter une seule image.
08/06/2018: [Hugo] Correct queue.qsize() bug in osX (car marche pas sur cette plateforme
18/04/2018: [Hugo] correct datetime bug. Set percentdiam to 1.4 in MethodOlivier (previous 0.9). Windows system can now use thread
22/10/2017: [Hugo] Optimisation du positionnement du GUI, utilisation de Tk.grid a la place de Tk.pack
16/10/2015: [Hugo] Ajout de divers options pour la tige (suppression etc..) avec menu click droit
                   +Refactorisation de plot_image et de la gestion du global_tige_id_mapper (pour gerer les suppressions)

30/07/2015: [Hugo] Correction bugs pour les racines dans libgravimacro + Ajout visu position de la moyenne de l'ange + Ajout d'options pour le temps des photos
25/05/2015: [Hugo] Ajout des menus pour l'export des moyennes par tiges et pour toutes les tiges + figures
20/05/2015: [Hugo] Première version
"""

import platform
import matplotlib
matplotlib.use('TkAgg')

#Remove zoom key shorcuts
matplotlib.rcParams['keymap.back'] = 'c'
matplotlib.rcParams['keymap.forward'] = 'v'

#from pylab import *
import matplotlib.pylab as mpl
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2TkAgg
from matplotlib.collections import LineCollection
from matplotlib.ticker import MultipleLocator
from matplotlib.backend_bases import cursors

from numpy import (array, linspace, newaxis, arctan2, sqrt, sin, cos, pi,
                   timedelta64, nonzero, arange, hstack, diff, NaN, isnan,
                   rad2deg, deg2rad, mean, argmin, zeros_like, zeros,
                   ma, ones, exp, log, argsort, gradient)
from numpy.linalg import norm


from pylab import find
from scipy.optimize import fmin
import pandas as pd
#pd.options.display.mpl_style = 'default'

import cPickle as pkl
# implement the default mpl key bindings
from matplotlib.backend_bases import key_press_handler
from matplotlib.widgets import RectangleSelector
from new_libgravimacro import (save_results, load_results,
                               traite_tiges2, traite_tige2,
                               get_differential_arc_length,
                               get_differential_arc_length_for_one_image,
                               integrate_diff_arc_length, get_arc_length,
                               get_tige_curvature,
                               plot_sequence,
                               convert_angle, get_photo_time, Image,
                               compute_pattern_motion, ProcessImages,
                               get_tiges_lines,
                               do_intersect, moving_avg_cookbook)

import rootstem_hdf5_store as h5store

from Extrawidgets import DraggableLines, DraggablePoints

import sys, os
if sys.version_info[0] < 3:
    import Tkinter as Tk, tkFileDialog, tkMessageBox
else:
    import tkinter as Tk, tkFileDialog, tkMessageBox

import re
finddigits = re.compile(r'\d+?')
from ttk import Style, Button, Frame, Progressbar, Entry, Scale
from threading import Thread
import Queue

__version__ = '20012020'

########################## GLOBAL DATA ########################################
tiges_data = None
img_object = None
text_object = None
tiges_plot_object = []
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
dtphoto = []
thread_process = None  # To store the thread that run image processing
infos_traitement = None
old_step = 0
add_dist_draw = False
dist_measure_pts = []
pixel_distance = None
cm_distance = None
tk_list_images = None # Contient l'objet TK listbox qui accueil les noms des images
tk_toplevel_listimages = None # Contient la fenetre TK qui contient la list des images
hdf5file = None #Contient l'emplacement du fichier hdf5 qui contient les données
PAS_TRAITEMENT = 0.3
CURVATURE_AVERAGING_LENGTH = 2  # Length (in cm) of the zone over which the curvature is averaged
tiges_names = [] #Contient un nom pour les tiges 

def reset_graph_data():
    global img_object, text_object, tiges_plot_object
    global btige_plt, btige_text, btige_arrow
    global mark_plt, mark_text

    img_object = None
    text_object = None
    tiges_plot_object = []
    btige_plt = []
    btige_text = []
    btige_arrow = []
    mark_plt = []
    mark_text = []

    
def reset_globals_data():
    """
    Fonction pour remettre à zéro les variables globales, ala Fortran

    utile lors du chargement d'un nouveau fichier
    """
    print("Remise à zéro des données")
    
    global data_out, text_object, tige_plot_object, base_pts_out, base_dir_path
    global cur_image, cur_tige, toptige, add_tige, btige_arrow
    global nbclick, base_tiges, btige_plt, btige_text, tiges_colors
    global marks, mark_plt, mark_text
    global dtphoto, local_photo_path, thread_process, infos_traitement
    global old_step, add_dist_draw, dist_measure_pts, pixel_distance
    global cm_distance, tk_list_images, tk_toplevel_listimages
    global hdf5file, tiges_data, tiges_names
    
    # Reset des dicos
    # RAZ des autres valeurs
    data_out = None
    img_object = None
    text_object = None
    tige_plot_object = None
    base_pts_out = None
    base_dir_path = None
    cur_image=None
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
    dtphoto = []
    local_photo_path = False  # If true the photo path is removed
    thread_process = None  # To store the thread that run image processing
    infos_traitement = None
    old_step = 0
    add_dist_draw = False
    dist_measure_pts = []
    pixel_distance = None
    cm_distance = None
    tk_list_images = None
    hdf5file = None
    tiges_data = None
    tiges_names = []
    
    # On ferme la liste des images si elle est ouverte 
    if tk_toplevel_listimages:
        tk_toplevel_listimages.destroy()
        tk_toplevel_listimages = None
        
###############################################################################

######################## CONVERT OLD PKL TO HDF5 ##############################
def convert_pkl_to_hdf(pklfile, hdf5file):
    """
    Fonction pour convertir le vieux format .pkl en hdf5
    """
    global tiges_data
    
    base_dir_path =  os.path.dirname(pklfile)+'/'
    
    display_mpl_message('Ancien format de données: CONVERSION (rootstem_data.pkl -> rootstem_data.h5)\nChargement des résultats',
                        ax, canvas)

    # On charge le fichier pkl
    data_out = load_results(pklfile)

    # On converti les images (avec deux images réduites)
    display_mpl_message('Ancien format de données: CONVERSION (rootstem_data.pkl -> rootstem_data.h5)\nConversion des images...', ax, canvas)

    Nimgs = len(data_out['tiges_info'])
    for tps_step in data_out['tiges_info']:
        # Test si les images sont disponibles à partir du chemin
        # d'origine ou dans le même dossier que le fichier
        # RootStemData.pkl
        if os.path.exists(tps_step['imgname']):
            img_path = tps_step['imgname']
        else:
            img_path= base_dir_path+os.path.basename(tps_step['imgname'])

        # On affiche l'état d'avancement
        display_mpl_message('Ancien format de données: CONVERSION (rootstem_data.pkl -> rootstem_data.h5)\nConversion des images... (%i/%i)' % (tps_step['iimg'], Nimgs),
                            ax, canvas)
        # On augmente la barre de progression du GUI
        dstep = 1/float(Nimgs) * 100.
        #print(dstep)
        prog_bar.step(dstep)
        prog_bar.update_idletasks()
        root.update()

        # On sauvagarde la photo dans le fichier hdf5, on fait garde
        # que le niveau 0 et 2

        # On sauvegarde les valeurs des résolutions de la pyramide
        # juste pour le dernier pas de temps
        store_resolutions = False
        if tps_step['iimg'] == Nimgs-1:
            store_resolutions = True
            
        h5store.image_to_hdf(hdf5file, img_path,
                             tps_step['iimg'],
                             max_pyramid_layers=2,
                             save_resolutions=store_resolutions,
                             selected_resolutions=[0,2])



    # Remise a zero de la progress bar
    prog_bar.step(0.0)
    prog_bar.update_idletasks()
    root.update()

    # Chargement des points de base
    tiges_data = data_out['tiges_data']
    if 'pts_base' in data_out:
        base_tiges = data_out['pts_base']
    else:
        base_tiges = [[(tiges_data.xc[ti,0,0], tiges_data.yc[ti,0,0])]*2 for ti in range(len(tiges_data.yc[:,0,0]))]

    #chargement des numeros des tiges
    if os.path.isfile(base_dir_path+'tige_id_map.pkl'):
        with open(base_dir_path+'tige_id_map.pkl', 'rb') as f:
            datapkl = pkl.load(f)
            tige_id_mapper = datapkl['tige_id_mapper']

            # Cherche si il y a d'autre données du post-processing a
            # charger Leur nom de variable est le même que la clef du
            # dico, on utilise la fonction eval pour créer la variable
            # Expl: scale_cmpix = datapkl['scale_cmpix']
            for dname in ('scale_cmpix', 'L_data', 'growth_data', 'B_data', 'beta_data',
                          'gamma_data', 'End_point_data', 'Tiges_seuil_offset'):
                
                if dname in datapkl:
                    exec("%s = datapkl['%s']" % (dname, dname))
                else:
                    #Creation d'un dico vide
                    exec("%s = {}" % (dname))
    else:
        tige_id_mapper = {}            

    # Création des dossiers des tiges et du tige_id_mapper si il n'a
    # pas été defini dans le fichier tige_id_map.pkl
    for it in range(len(base_tiges)):
        h5store.create_tige_in_hdf(hdf5file, it)
        if it not in tige_id_mapper:
            tige_id_mapper[it] = it + 1


    # On lance le postrocessing des données des squelette des tiges
    # pour les enregistrer ensuite dans le fichier hdf5
    Traite_data(save_to_hdf5=True)

    # Pour l'échelle de l'image
    scale_cmpix = None
    
    # Chargement des données du traitement dans le fichier hdf5
    for id_tige in range(len(base_tiges)):
        # Est ce qu'il y a un nom pour cette tige
        if id_tige in tige_id_mapper:
            tige_nom = tige_id_mapper[id_tige]
        else:
            tige_nom = ""

        display_mpl_message('Ancien format de données: CONVERSION (rootstem_data.pkl -> rootstem_data.h5)\nConversion des données des squelettes... (tige %i/%i)' % (id_tige+1, len(base_tiges)),
                            ax, canvas)
        h5store.tige_to_hdf5(hdf5file, id_tige, tige_nom, base_tiges[id_tige],
                             tiges_data.xc[id_tige], tiges_data.yc[id_tige],
                             tiges_data.theta[id_tige], tiges_data.diam[id_tige],
                             tiges_data.xb1[id_tige], tiges_data.yb1[id_tige],
                             tiges_data.xb2[id_tige], tiges_data.yb2[id_tige])


        # Enregistrement des données comme dans fonction l'ancienne
        # fonction save_tige_idmapper() On sauve aussi cet ancien
        # tige_id_mapper dans le champ 'name' de la tige qui est plus
        # logique et qui serra dorénavant utilisé
        postprocess_data = {'OLD_tige_id_mapper': tige_id_mapper[id_tige]}

        h5store.save_tige_name(hdf5file, id_tige, str(tige_id_mapper[id_tige]))

        # On boucle sur les autres données du post-processing leur nom
        # est le même que le nom de la variable
        for dname in ('L_data', 'growth_data', 'B_data', 'beta_data',
                      'gamma_data', 'End_point_data', 'Tiges_seuil_offset'):
            try:
                postprocess_data[dname] = eval('%s[%i]' % (dname, id_tige))
            except Exception as e:
                print('No postprocessing data %s for tige %i' % (dname, id_tige))
                print(e)

            # On enregistre la valeur de l'échelle pour la sauvegarder
            # dans la H5 une seule fois à la fin
            if 'scale_cmpix' in postprocess_data:
                scale_cmpix = postprocess_data['scale_cmpix']

        # Cas un peu particulier de B_data qui contient des clefs
        # avec des '/' ce qui fait des sous-dossiers dans le
        # fichier h5, il faut donc les changer
        if 'B_data' in postprocess_data:
            if 'Lc (fit Log(A/A0))' in postprocess_data['B_data']:
                try:
                    postprocess_data['B_data']['Lc (fit Log(A over A0))'] = postprocess_data['B_data'].pop('Lc (fit Log(A/A0))')
                except:
                    print('Pas capable de convertir la clef "Lc (fit Log(A/A0))"')

            if 'Lc (fit exp(A/A0))' in postprocess_data['B_data']:
                try:
                    postprocess_data['B_data']['Lc (fit exp(A over A0))'] = postprocess_data['B_data'].pop('Lc (fit exp(A/A0))')
                except:
                    print('Pas capable de convertir la clef "Lc (fit exp(A/A0))"')
                
        h5store.save_tige_dict_to_hdf(hdf5file, id_tige, postprocess_data)

    # Sauvegarde de l'échelle
    h5store.save_pixelscale(hdf5file, scale_cmpix)
    
def load_hdf5_tiges(hdf5file, display_message=True):
    """
    Fonction pour recharger toutes les tiges depuis le fichier hdf5
    vers les variables globales de rootstem

    load_data: permet de charger en mémoire les données tiges_data et
               celle du post_processing pour afficher les profils des
               tiges voir la fonction Load_postprocessed_data()
    """
    global tiges_data, base_tiges, btige_plt, btige_text, tiges_names
    global tiges_plot_object
    
    # On trouve combien on a de tiges traitées
    Ntiges = h5store.get_number_of_tiges(hdf5file)

    # On crée les listes pour stoker les textes et les plots
    # pour chaque tiges
    btige_plt = [None]*Ntiges
    btige_text = [None]*Ntiges
    tiges_plot_object = [None]*Ntiges
    
    # Chargement du nom des tiges
    if display_message:
        display_mpl_message('Chargement des données en mémoire', ax, canvas)
    tiges_names = h5store.get_tiges_names(hdf5file)
    base_tiges = h5store.get_tiges_bases(hdf5file)
    #Recharge la colormap pour les tiges ouvertes
    set_tiges_colormap()
    
    #Traitement des données
    print(u"Chargement des données du fichier h5 dans la mémoire")    
    tiges_data = h5store.get_tigesmanager(hdf5file)

    # For each tige, let's check whether useful data have been stored by 'Traite_data'
    for tige_id in range(Ntiges):
        # Let's get the id of the tige in the hdf5 file
        hdf_tige_id = get_hdf5_tigeid(hdf5file, tige_id)
        angle = h5store.get_postprocessing(hdf5file, 'angle', hdf_tige_id)
        if angle is None:
            Traite_data(save_to_hdf5=True)
            
def load_hdf5_file(hdf5file):
    """
    Fonction pour charger un fichier hdf5 dans rootstemextractor
    """
    global dtphoto
    
    # On charge les données des tiges
    load_hdf5_tiges(hdf5file)
    
    # Doit on charger le temps des photos 
    if get_photo_datetime.get():
        print('Chargement des photos')
        dtphoto = h5store.get_images_datetimes(hdf5file)
        # On regarde si tous les temps sont des datetime sinon on
        # prends le numéro de la photo
        for t in dtphoto:
            if t is None:
                print("Erreur pas de temps pour toutes les photos, on utilise le numéros des images à la place")
                dtphoto = []
                break
    else:
        print('Pas de temps, on utilise le numéro des photos à la place')
        dtphoto = []

    # Si pas de temps dans les photos on mets l'option dans
    # l'interface graphique à False
    if dtphoto == []:
        get_photo_datetime.set(False)

def get_hdf5_tigeid(h5file, gui_tige_id):
    """
    Fonction qui renvoie l'id sous lequel est enregistrer la tige dans le fichier hdf5
    """

    tiges_ids = h5store.get_tiges_indices(h5file)
    tigeid = tiges_ids[gui_tige_id]

    return tigeid

########################## LOAD FILES #########################################
def _open_files():
    """
    Fonction pour charger un fichier dans rootstem extractor.
    
    Ce fichier peut soit être un fichier .pkl (ancien format de
    rootstem), une liste d'image pour un nouveau traitement, ou un
    fichier hdf5 (le nouveau format de rootstem)
    """
    global base_dir_path, data_out, imgs_out, base_tiges
    global btige_plt, btige_text, dtphoto, cidkey
    global hdf5file, tiges_data
    
    reset_graph_data()

    #TODO: Bug mac version TK and wild-cards
    #OLD, ('Images', '*.jpg,*.JPG'), ('Projet', '*.pkl')
    #ftypes = [('all files', '.*'), ('Images', '*.jpg,*.JPG'), ('Projet', '*.pkl')]

    #todo  filetypes=ftypes
    files = tkFileDialog.askopenfilenames(parent=root, title='Choisir les images a traiter')

    if files != '' and len(files) > 0:

        # On fait une RAZ toutes les données globales dans rootstem
        reset_globals_data()
        
        #base_dir_path = os.path.abspath(files[0]).replace(os.path.basename(files[0]),'')
        base_dir_path =  os.path.dirname(files[0])+'/'
        base_dir_path = base_dir_path.encode(sys.getfilesystemencoding()) # ENCODING POUR LES NOMS de dossiers avec de l'utf8
        #Test si c'est un fichier de traitement ou des images qui sont chargées

        # Si c'est un fichier en pkl (ancienne version, il faut le convertir en hdf5)
        if '.pkl' in files[0]:

            output_hdf5_file = base_dir_path + 'rootstem_data.h5'
            hdf5file = output_hdf5_file

            # A t on déjà un fichier h5
            process = True
            if os.path.exists(hdf5file):
                # On demande si on vuet continuer en supprimant le fichier 
                resp = tkMessageBox.askokcancel('Un fichier de traitement rootstem_data.h5 existe',
                                                "Le fichier rootstem_data.h5 existe déjà voulez vous continuer?\nCela supprimera le fichier rootstem_data.h5 existant")
                
                if resp:
                    os.unlink(hdf5file)
                else:
                    process = False

            if process:
                # On lance la conversion
                convert_pkl_to_hdf(files[0], output_hdf5_file)
            
                # On charge le fichier créé
                load_hdf5_file(hdf5file)

        elif '.h5' in files[0]:

            # On enregistre le chemin vers le fichier hdf5file
            hdf5file = files[0]
            
            # On charge le fichier 
            load_hdf5_file(hdf5file)
            
        else:

            # Nom du fichier
            hdf5file = base_dir_path + 'rootstem_data.h5'
            
            # Si on ouvre des images, il faut verifier que le fichier
            # h5 n'existe pas sinon on le supprime en mettant un
            # message d'avertissement.
            process = True
            if os.path.exists(hdf5file):
                # On demande si on vuet continuer en supprimant le fichier 
                resp = tkMessageBox.askokcancel('Un fichier de traitement existe',
                                                "Le fichier rootstem_data.h5 existe déjà voulez vous continuer?\nCela supprimera le fichier rootstem_data.h5 existant")
                
                if resp:
                    os.unlink(hdf5file)
                else:
                    process = False
                    
            if process:
                # Chargement des nom des images

                # ENCODING DUMMY
                files_to_process = [f.encode(sys.getfilesystemencoding()) for f in files]
                #print files_to_process, files
                #f.encode(sys.getfilesystemencoding())

                #Try to sort images with their numbers
                try:
                    files_to_process = sorted(files_to_process, key=lambda x: int(''.join(finddigits.findall(x.split('/')[-1]))) )
                except:
                    print(u"Pas de trie des photos...car pas de numéros dans le nom des images!")

                # Boucle sur les fichier image pour les ajouter dans un nouveau fichier HDF           
                Nimgs = len(files_to_process)
                for i, f in enumerate(files_to_process):
                    # On affiche l'état d'avancement
                    display_mpl_message('Création du fichier rootstem_data.h5\ndans le dossier %s\nConversion des images... (%i/%i)' % (base_dir_path, i, Nimgs),
                                        ax, canvas)

                    # On augmente la barre de progression du GUI
                    dstep = 1/float(Nimgs) * 100.
                    #print(dstep)
                    prog_bar.step(dstep)
                    prog_bar.update_idletasks()
                    root.update()
                
                    # On sauvegarde la pyramide de résolution juste pour le
                    # dernier pas de temps
                    store_resolutions = False
                    if i == Nimgs-1:
                        store_resolutions = True
            
                    h5store.image_to_hdf(hdf5file, f, i,
                                         max_pyramid_layers=2,
                                         save_resolutions=store_resolutions,
                                         selected_resolutions=[0,2])


                # Chargement du temps a partir du fichier hdf5
                dtphoto = h5store.get_images_datetimes(hdf5file)
            
    change_button_state()
    plot_image(0, force_clear=True)


    #Restore focus on the current canvas
    canvas.get_tk_widget().focus_force()

def change_button_state():

    if len(marks) > 0:
        button_suppr_all_marks.config(state=Tk.NORMAL)
    else:
        button_suppr_all_marks.config(state=Tk.DISABLED)

    if len(base_tiges) > 0:
        for bt in [button_suppr_all_tiges, button_traiter, button_addmark]:
            bt.config(state=Tk.NORMAL)
    else:
        for bt in [button_suppr_all_tiges, button_traiter, button_addmark]:
            bt.config(state=Tk.DISABLED)

    if len(h5store.get_images_names(hdf5file)) > 0:
        for bt in [button_addtige, button_listimages]:
            bt.config(state=Tk.NORMAL)
    else:
        for bt in [button_addtige, button_suppr_all_tiges, button_traiter, button_addmark,
                   button_listimages]:
            bt.config(state=Tk.DISABLED)


def display_mpl_message(message, axe, img_canvas, msg_color='red'):
    """
    Fonction pour faire apparaître un message au centre du canvas matplotlib

    Paramètres
    ----------

    message, string:
        Message a afficher

    axe, matplotlib ax object:
        Objet de type matplotlib.axes

    img_canvas, matplotlib canvas object:
        Objet renvoyant le canvas de la figure
        
    msg_color, string optional:
        Permet de définir la couleur du message affiché

    Exemple:
    --------

    fig = figure()
    ax = fig.add_subplot(111)

    display_mpl_message('This is my message', ax, fig.canvas)
    """
    
    axe.clear()
    axe.axis("off")
    axe.text(0.5, 0.5, message.decode('utf8'),
            ha='center', va='center', color=msg_color,
            transform=axe.transAxes)
    img_canvas.draw()

# La variable globale update_imgid permet de stocker le after de
# tkinter qui met a jour la figure en fullresolution et de pouvoir
# l'annuler si on change l'image trop vite.
update_imgid = None
def plot_image_fullres():
    """
    Affiche l'image en pleine résolution. Cette fonction est lancée par
    la méthode after de tkinter pour améliorer la résolution de l'image
    quand on reste dessus.
    """
    global img_object, update_imgid

    # On charge l'image en basse résolution
    if cur_image is not None:
        plot_image(cur_image, keep_zoom=True, image_resolution=0)
        
    # Remet l'id pour tk after a None
    update_imgid = None

#global pour sauvegarde la résolution utilisée cela permet de faire
#suivre les xlims ylims de la figure correctement
used_scale = 1
def plot_image(img_num, keep_zoom=False, force_clear=False, image_resolution=1):
    global cur_image, btige_plt, btige_text, mark_plt, mark_text, img_object, text_object
    global update_imgid, used_scale

    # Doit on annuler la mise a jour de l'image fullresolution
    if update_imgid is not None:
        root.after_cancel(update_imgid)
        update_imgid = None
        
    # Met a jour la variable globale cur_image
    cur_image = img_num

    # Doit on garder le zoom en mémoire pour le restaurer à la fin
    if keep_zoom:
        oldxlims = ax.get_xlim()
        oldylims = ax.get_ylim()

    # Doit-on tout nettoyer
    if force_clear:
        ax.clear()
        
        # Reset btige
        btige_plt = [None] * len(base_tiges)
        btige_text = [None] * len(base_tiges)

        # Reset marks
        mark_plt = [None] * len(marks)
        mark_text = [None] * len(marks)
        
    if img_num is None:
        ax.axis('off')
        ax.set_xlim(0,1)
        ax.set_ylim(0,1)
        if text_object is None:
            text_object = ax.text(0.5,0.5,"Charger des images \nou\n un fichier de resultat (rootstem_data.pkl)",ha='center',va='center')
            fig.tight_layout()
        else:
            text_object.set_text("Charger des images \nou\n un fichier de resultat (rootstem_data.pkl)")

    else:
        ax.axis('on')

        # On charge l'image en petite résolution
        imtmp = h5store.open_hdf5_image(hdf5file, img_num,
                                        resolution=image_resolution)

        scalefactors = h5store.get_image_scale(hdf5file,
                                               resolution=image_resolution)

        # Changer le titre de la fenetre principal pour afficher la photo
        try:
            root.wm_title("RootStemExtractor | %s" % (h5store.get_images_names(hdf5file,
                                                                               img_num)))
        except Exception as e:
            print('Erreur dans le changement de nom de la fenêtre')
            print(e)

        # Mise a jour de la position sélectionnée dans la liste des
        # images si elle existe (si la fenetre "tk_toplevel_listimages"
        # est ouverte)
        if tk_list_images:
            tk_list_images.selection_clear(0, Tk.END)
            tk_list_images.selection_set(img_num)
            tk_list_images.see(img_num)
            
        if img_object is None:
            if imtmp.shape < 3:
                 img_object = ax.imshow(imtmp, cmap=mpl.cm.gray)
            else:
                img_object = ax.imshow(imtmp)
        else:
            #print shape(imtmp)
            img_object.set_data(imtmp)
            # Mise a jour de l'extent de l'imshow
            img_object.set_extent((0, imtmp.shape[1], imtmp.shape[0], 0))

        # Plot des bases de tige et des marques lagrangiennes
        image_scale = 1/float(scalefactors[0])
        plot_basetiges(ratio=image_scale)
        plot_marks(ratio=image_scale)

        if image_resolution > 0:
            # On decime le nombre de points sur les tiges pour augmenter la vitesse d'affichage
            tige_plot_decimation = 100
        else:
            # Quand on est en fullresolution on decime moins les tiges
            tige_plot_decimation = 10
            
        if tiges_data is not None:
            # Plot des tiges traitée
            for ti, tige_xyplot in enumerate(tiges_plot_object):
                # On teste d'abord si il y a des données 
                tigeh5id = get_hdf5_tigeid(hdf5file, ti)
                
                if h5store.is_data(hdf5file, 'xc', tigeh5id):
                    
                    # Creation des graphiques
                    if tige_xyplot is None:
                        # Les tiges sont tracées avec une décimation définie
                        # avec le scalefactor
                        try:
                            tmp, = ax.plot(tiges_data.xc[ti,int(img_num),::tige_plot_decimation].T*image_scale,
                                           tiges_data.yc[ti,int(img_num),::tige_plot_decimation].T*image_scale,
                                           lw=3, picker=5, label="%i"%(ti),
                                           color=tiges_colors[ti])
                            tiges_plot_object[ti] = tmp
                        except Exception as e:
                            print(u'Erreur de chargement des données pour la tige %s en position %i du gui'%(tiges_names[ti], ti))
                            print(e)

                    # Mise a jour des graphiques
                    else:
                        try:
                            tiges_plot_object[ti].set_data(tiges_data.xc[ti,int(img_num),::tige_plot_decimation].T*image_scale,
                                                           tiges_data.yc[ti,int(img_num),::tige_plot_decimation].T*image_scale)
                        except Exception as e:
                            print(u'Erreur de mise à jour des données pour la tige %s en position %i du gui'%(tiges_names[ti], ti))
                            print(e)
        else:
            print("Aucune tige n'a de données")                


        if keep_zoom:
            #print(oldxlims, oldylims)
            # Ici on gère si c'est un grandissement
            if used_scale > scalefactors[0]:
                oldxlims = [l*used_scale for l in oldxlims]
                oldylims = [l*used_scale for l in oldylims]

            # Quand c'est un rétrécissement
            if used_scale < scalefactors[0]:
                oldxlims = [l/float(scalefactors[0]) for l in oldxlims]
                oldylims = [l/float(scalefactors[0]) for l in oldylims]

            #print(used_scale, scalefactors[0])
            #print(oldxlims, oldylims)

            ax.set_xlim(oldxlims)
            ax.set_ylim(oldylims)

    canvas.draw()
    print(u'fin de mise à jour de la figure à la résolution %i' % image_resolution)

    # Mise a jour de la memoire de la résolution utilisée
    if img_num is not None:
        used_scale = scalefactors[0]
    # On lance un after si pas de changement d'image et que la
    # résolution est une résolution plus faible que l'image originale
    if img_num is not None and image_resolution > 0:
        update_imgid = root.after(350, plot_image_fullres)

########################### GESTION GRAPHIQUE DES TIGES #######################
def _addtige():
    """
    Fonction pour activer l'ajout d'une tige avec le gui (voir la
    gestion des clics plus bas)
    """
    global add_tige, nbclick, btige_plt, btige_text
    add_tige = True
    nbclick = 0
    change_button_state()


def _suppr_all_tiges():
    """
    Suppression de toutes les tiges dans le fichier hdf5
    """
    reset_graph_data()

    tiges_ids_hdf = h5store.get_tiges_indices(hdf5file)

    for idt in tiges_ids_hdf:
        h5store.delete_tige(hdf5file, idt)

    # Recharge les données depuis le fichier hdf
    load_hdf5_tiges(hdf5file)
    # Replot the current image
    plot_image(cur_image, force_clear=True)
    change_button_state()

def set_tiges_colormap():
    global tiges_colors
    #Fonction pour construire le vecteur des couleurs pour les tiges
    if len(base_tiges) > 20:
        s = len(base_tiges)+1
    else:
        s = 20

    try:
        tiges_colors = mpl.cm.tab20(linspace(0, 1, s))
    except Exception as e:
        print(e, "Mets à jour Matplotlib !")
        tiges_colors = mpl.cm.hsv(linspace(0, 1, s))

def plot_basetiges(force_redraw=False, ratio=1):
    """
    Trace les bases des tiges sur le graphique avec la ligne du centre
    de la tige si le traitement a été effectué.

    force_redraw: Si True, On force matplotlib a retracer la figure 
    ratio: avec quelle ratio d'image doit on dessiner les tiges
           (permet de tracer avec des images dont la résolution a été
           diminuée)
    """
    global btige_plt, btige_text, btige_arrow

    print('plot base tige')

    oldxlims = ax.get_xlim()
    oldylims = ax.get_ylim()

    # On efface les arrow des tiges
    for a in btige_arrow:
        try:
            a.remove()
        except Exception as e:
            print(u'Erreur lors de la suppression de la flèche de la base')
            print(e)
    # Reinitialise la list des fleches
    btige_arrow = []

    for i in range(len(base_tiges)):
        #print('Ajout de la base %i' %i)
        #check tige name
        try:
            tname = tiges_names[i]
            base = base_tiges[i]
        except:
            print('No base data for %i'%i)
            base = []

        if len(base) > 1:
            if base[0][0] < base[1][0]:
                #Vers le haut
                symb='r-'
            else:
                symb='m-'

            if len(btige_plt) <= i:
                btige_plt += [None]
            if len(btige_text) <= i:
                btige_text += [None]

            if btige_plt[i] is None:
                btige_plt[i], = ax.plot([base[0][0]*ratio,base[1][0]*ratio],
                                        [base[0][1]*ratio,base[1][1]*ratio],
                                        symb, label='base_%i'%i, lw=1.1, picker=5)
            else:
                btige_plt[i].set_data([base[0][0]*ratio,base[1][0]*ratio],
                                      [base[0][1]*ratio,base[1][1]*ratio])

            #Dessin de la normale
            theta = arctan2(base[1][1]-base[0][1], base[1][0]-base[0][0])
            L = 0.25 * sqrt((base[1][1]-base[0][1])**2 + (base[1][0]-base[0][0])**2) * ratio #Taille en pixel de la normale
            xc = 0.5*(base[1][0]+base[0][0])*ratio
            yc = 0.5*(base[1][1]+base[0][1])*ratio
            xn = L * cos(theta-pi/2.)
            yn = L * sin(theta-pi/2.)
            ar = ax.arrow(xc, yc, xn, yn, color=symb[0], length_includes_head=True, head_width=2)
            btige_arrow += [ar]

            if btige_text[i] is None:
                btige_text[i] = ax.text(base[0][0]*ratio, base[0][1]*ratio, '%s'%str(tname), color='r')
            else:
                btige_text[i].set_text('%s'%str(tname))
                btige_text[i].set_x(base[0][0]*ratio)
                btige_text[i].set_y(base[0][1]*ratio)

        ax.set_xlim(oldxlims)
        ax.set_ylim(oldylims)

    if force_redraw:
        canvas.draw()

###############################################################################

############### GESTION GRAPHIQUE DES MARQUES LAGRANGIENNES ###################
def _addmark():
    """
    Fonction pour activer l'ajout d'une marque sur une tige avec le gui (voir la
    gestion des clics plus bas).
    """
    global add_mark, nbclick, mark_plt, mark_text
    add_mark = True
    nbclick = 0
    change_button_state()


def _suppr_all_marks():
    """
    Suppression de toutes les marques dans le fichier hdf5.
    """
    global marks
    marks = []
    reset_graph_data()
#     marks_ids_hdf = h5store.get_marks_indices(hdf5file)

#     for idt in marks_ids_hdf:
#         h5store.delete_mark(hdf5file, idt)

    # Recharge les données depuis le fichier hdf
    load_hdf5_tiges(hdf5file)

    # Replot the current image
    plot_image(cur_image, force_clear=True)

    change_button_state()


def find_mark_tige_intersection(mark):
    """Find whether the mark intersects a tige.

    If an intersection is found, returns True, else returns False.

    In case of intersection, the mark dictionary is completed with the intersected tige
    and the arc length of the closest tige point toward the base,
    """
    if tiges_data is None:  # no tige present
        return False

    image = mark['image']
    A, B = mark["start"], mark["end"]
    mark_center = (A + B) / 2

    # Scaling factor (conversion from pixels to cm)
    scale_cmpix = h5store.get_pixelscale(hdf5file)

    # First, the tiges are sorted according to their distance to the midpoint of the mark,
    # so that tiges more likely to intersect the mark are checked first.

    tige_midpoints = []
    for tige in range(len(tiges_data.xc)):
        xc, yc = tiges_data.xc[tige, image], tiges_data.yc[tige, image]
        mezo = len(xc) // 2
        tige_midpoints.append(array([xc[mezo], yc[mezo]]))

    distances = [norm(tige_midpoint - mark_center) for tige_midpoint in tige_midpoints]
    tige_order = argsort(distances)

    # Second, tige-mark intersection is actually checked for.

    for tige in tige_order:
        xc, yc = tiges_data.xc[tige, image], tiges_data.yc[tige, image]
        tige_points = [array([x, y]) for x, y in zip(xc, yc)]
        for i, (C, D) in enumerate(zip(tige_points, tige_points[1:])):
            if any(isnan(C)) or any(isnan(D)):
                continue
            if do_intersect(A, B, C, D):
                mark["tige"] = tige
                mark["intersection_index"] = i
                # Retrieve tige ids from the h5 file
                hdf_tiges_id = h5store.get_tiges_indices(hdf5file)
                hdfid = hdf_tiges_id[tige]
                smoothed_x, smoothed_y, s, _, angles, _, _, _ = \
                        load_postprocessed_data(hdf5file, hdfid)
                s, angles = s[image], angles[image]
                # Remove non-valid values
                imax = find(s.mask == False).max() + 1
                s = s[:imax]
                angles = angles[:imax]
                # mark-tige intersection coordinates
                intersection_point = array([smoothed_x[image, i], smoothed_y[image, i]])
                base_point = array([smoothed_x[image, 0], smoothed_y[image, 0]])
                intersection_point_from_base = intersection_point - base_point
                averaging_zone = 80  # in pixels
                if scale_cmpix is not None:
                    s *= scale_cmpix
                    averaging_zone = int(round(CURVATURE_AVERAGING_LENGTH / scale_cmpix))
                    intersection_point *= scale_cmpix
                    intersection_point_from_base *= scale_cmpix
                mark["s"] = s[i]
                mark["intersection_point"] = intersection_point
                mark["intersection_point_from_base"] = intersection_point_from_base
                W = int(4 * round(tiges_data.diam[cur_tige].mean() / PAS_TRAITEMENT))
                curvatures = get_tige_curvature(angles, s,
                                                smoothing=True, window_width=W)[0]
                mark["curvature"] = curvatures[i]
                averaging_points = int(round(averaging_zone / PAS_TRAITEMENT))
                if i + averaging_points <= len(curvatures):
                    mean_curvature = mean(curvatures[i:i+averaging_points])
                    mark["mean_curvature"] = mean_curvature
                print("""Mark {} intersects tige {} between {} and {}, at """
                      """arc length {}, curvature {} and mean curvature {}.""".format(
                          mark["name"], tiges_names[tige], C, D, mark.get("s"),
                          mark.get("curvature"), mark.get("mean_curvature")))
                return True

    return False


def plot_marks(force_redraw=False, ratio=1):
    """
    Trace les marques lagrangiennes sur le graphique.

    force_redraw: Si True, on force matplotlib à retracer la figure 
    ratio: avec quel ratio d'image doit on dessiner les tiges
           (permet de tracer avec des images dont la résolution a été diminuée)
    """
    global mark_plt, mark_text

    # Scaling factor (conversion from pixels to cm)
    scale_cmpix = h5store.get_pixelscale(hdf5file)

    for i, mark in enumerate(marks):
        name = mark["name"]
        tige = mark['tige']
        image = mark['image']
        time = mark.get("image")
        start, end = mark["start"], mark["end"]

        if len(mark_plt) <= i:
            mark_plt += [None]
        if len(mark_text) <= i:
            mark_text += [None]

        color = 'blue'
        if mark_plt[i] is None:
            mark_plt[i], = ax.plot([start[0] * ratio, end[0] * ratio],
                                   [start[1] * ratio, end[1] * ratio], color=color,
                                   linestyle='-', label='mark_%i'%name, lw=1.1, picker=5)
        else:
            mark_plt[i].set_data([start[0] * ratio, end[0] * ratio],
                                 [start[1] * ratio, end[1] * ratio])

        text = "%i\n"%(name)
        if time is not None:
            # Time in minutes
            text += "%imin"%time
        else:
            # Image number
            text += "i%i"%(image+1)

        # Arc length of the mark along the tige
        s = mark["s"]
        # Local curvature at the mark
        curvature = mark.get("curvature")
        # Mean curvature in a zone after the mark
        mean_curvature = mark.get("mean_curvature")

        length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
        if scale_cmpix is not None:
            length_unit, inv_length_unit = "cm", r"cm$^{-1}$"

        text += "\n{:.2f}{}".format(s, length_unit)
#         text += "\n{:.2e}{}".format(curvature, inv_length_unit)
        if mean_curvature is not None:
            text += "\n{:.2e}{}".format(mean_curvature, inv_length_unit)

        if mark_text[i] is None:
            mark_text[i] = ax.text(start[0] * ratio, start[1] * ratio, text, color=color)
        else:
            mark_text[i].set_text(text)
            mark_text[i].set_x(start[0] * ratio)
            mark_text[i].set_y(start[1] * ratio)

    if force_redraw:
        canvas.draw()

###############################################################################

############################ Affiche la liste des images ######################
def onChangeImage(event):
    try:
        sender=event.widget
        idx = sender.curselection()
        #print("idx %i"%idx)
        plot_image(idx[0], keep_zoom=True)
    except Exception as e:
        print(u"Erreur de chargement !!!")
        print(e)

def show_image_list():
    global tk_list_images, tk_toplevel_listimages

    if tk_toplevel_listimages is None:
        tk_toplevel_listimages = Tk.Toplevel(master=root)
        tk_toplevel_listimages.title("Liste des images ouvertes")


        topsbar = Tk.Scrollbar(tk_toplevel_listimages, orient=Tk.VERTICAL)
        listb = Tk.Listbox(master=tk_toplevel_listimages,
                           yscrollcommand=topsbar.set)
        topsbar.config(command=listb.yview)
        topsbar.pack(side=Tk.RIGHT, fill=Tk.Y)

        for imgname in h5store.get_images_names(hdf5file):
            listb.insert(Tk.END, imgname)

        # Selection de l'image que l'on regarde
        if cur_image:
            listb.selection_set(cur_image)
            listb.see(cur_image)
        else:
            listb.selection_set(0)
            listb.see(0)

        listb.bind("<<ListboxSelect>>", onChangeImage)
        listb.pack(side=Tk.LEFT, fill=Tk.BOTH, expand=1)
        tk_list_images = listb

        # Signal pour déclencher la fonction qui ferme proprement la
        # liste d'image en gérant les globals
        tk_toplevel_listimages.protocol("WM_DELETE_WINDOW", destroy_list_images)
        
    else:
        # Si la fenêtre existe déjà mais est cachée on la ramène devant
        tk_toplevel_listimages.lift()
        
def destroy_list_images():
    """
    Fonction pour fermer correctement la fenêtre de la liste des images
    """
    global tk_list_images, tk_toplevel_listimages

    # On détruit la fenetre 
    tk_toplevel_listimages.destroy()

    # On remet les variables global à None (Fortran Style)
    tk_list_images = None
    tk_toplevel_listimages = None
    
###############################################################################


########################## Pour le Traitement #################################
def _export_to_csv():
    """
    Fonction pour exporter la serie temporelle pour les tiges soit
    l'évolution de l'angle moyen au bout et de la taille au cours du
    temps
    """

    if len(base_tiges) > 0:
        proposed_filename = "Serie_tempotelle_AngleBout_et_taille.csv"
        outfileName = tkFileDialog.asksaveasfilename(parent=root,
                                                     filetypes=[("Comma Separated Value, csv","*.csv")],
                                                     title="Export serie temporelle",
                                                     initialfile=proposed_filename,
                                                     initialdir=base_dir_path)

    if len(outfileName) > 0:

        # Creation du tableau Pandas pour stocquer les données
        data_out = pd.DataFrame(columns=['tige', 'angle', 'temps',
                                         'taille', 'rayon', 'angle_0_360'])

        # Récupérations des id des tiges dans le fichier h5
        hdf_tiges_id = h5store.get_tiges_indices(hdf5file)
        tiges_names = h5store.get_tiges_names(hdf5file)
        pictures_names = h5store.get_images_names(hdf5file)
        
        # Récupère le temps
        if get_photo_datetime.get() and dtphoto != []:
            tps = dtphoto
        else:
            tps = arange(len(pictures_names))
            
        # Boucle sur les tiges
        for i in range(len(base_tiges)):

            hdfid = hdf_tiges_id[i]
            tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle, tige_zone,\
                    _ = load_postprocessed_data(hdf5file, hdfid)
            tige_R = tiges_data.diam[i]/2.0
            tname = tiges_names[i]
                
            data_tmp = pd.DataFrame({'tige': tname, 'angle': tige_tip_angle,
                                     'temps': tps, 'taille': tige_taille,
                                     'rayon': tige_R.mean(1),
                                     'angle_0_360': convert_angle(tige_tip_angle)})

            data_out = data_out.append(data_tmp, ignore_index=True)

        #Add some usefull data
        #Ntige = data_out.tige.unique()
        output = []
        #print Ntige
        for tige, datatige in data_out.groupby('tige'):
            # print(dataout.tige)
    
            #Compute dt (min)
            if get_photo_datetime.get():
                dtps = (datatige['temps']-datatige['temps'].min())/timedelta64(1,'m')
                datatige.loc[:,'dt (min)'] = dtps

            datatige.loc[:,'pictures name'] = pictures_names

            # Trouve la position de la tige dans les données du GUI
            itige = tiges_names.index(tige)
            
            datatige.loc[:,'x base (pix)'] = [tiges_data.xc[itige,:,0].mean()]*len(datatige.index)
            output += [datatige]

        dataout = pd.concat(output)
        print(dataout.head())
        #print datatige.tail()
        dataout.to_csv(outfileName, index=False)

def _export_xytemps_to_csv():
    """
    Export du squelette des tiges/racines au cours du temps sous
    format csv, pour un pas de temps on aura le xy complet (soit pour
    chaque abscisse curviligne).
    """

    if len(base_tiges) > 0:
        proposed_filename = "Squelette.csv"
        outfileName = tkFileDialog.asksaveasfilename(parent=root,
                                                  filetypes=[("Comma Separated Value, csv","*.csv")],
                                                  title="Export serie temporelle",
                                                  initialfile=proposed_filename,
                                                  initialdir=base_dir_path)

    if len(outfileName) > 0:
        # Creation du tableau Pandas pour stocquer les données
        data_out = pd.DataFrame(columns=['tige', 'angle', 'temps',
                                         'taille', 'rayon', 'x', 'y', 'nom photo',
                                         'angle_0_360'])

        # Récupérations des id des tiges dans le fichier h5
        hdf_tiges_id = h5store.get_tiges_indices(hdf5file)
        tiges_names = h5store.get_tiges_names(hdf5file)
        pictures_names = h5store.get_images_names(hdf5file)
        
        # Récupère le temps
        if get_photo_datetime.get() and dtphoto != []:
            tps = dtphoto
        else:
            tps = arange(len(pictures_names))

        # Boucle sur les tiges
        for i in range(len(base_tiges)):

            hdfid = hdf_tiges_id[i]
            tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle, tige_zone,\
                    _ = load_postprocessed_data(hdf5file, hdfid)
            tige_R = tiges_data.diam[i]/2.0
            tname = tiges_names[i]
                
            data_tmp = pd.DataFrame({'tige': tname, 'angle': tige_tip_angle,
                                     'temps': tps, 'taille': tige_taille,
                                     'rayon': tige_R.mean(1),
                                     'x': tige_x.tolist(),
                                     'y': tige_y.tolist(),
                                     'nom photo': pictures_names,
                                     'angle_0_360': convert_angle(tige_tip_angle)})

            data_out = data_out.append(data_tmp, ignore_index=True)

        print(data_out.head())
        print(u"Enregistré dans %s" % outfileName)
        data_out.to_csv(outfileName, index=False)

def _export_mean_to_csv():
    """
    Fonction qui exporte la courbe moyennée pour toutes les tiges de
    l'angle et taille en fonction du temps
    """

    if len(base_tiges) > 0:
        proposed_filename = "Serie_tempotelle_moyenne.csv"
        outfileName = tkFileDialog.asksaveasfilename(parent=root,
                                                  filetypes=[("Comma Separated Value, csv","*.csv")],
                                                  title="Export serie temporelle",
                                                  initialfile=proposed_filename,
                                                  initialdir=base_dir_path)

    if len(outfileName) > 0:

         # Creation du tableau Pandas pour stocquer les données
        data_out = pd.DataFrame(columns=['tige', 'angle', 'temps',
                                         'taille', 'rayon', 'angle_0_360'])

        # Récupérations des id des tiges dans le fichier h5
        hdf_tiges_id = h5store.get_tiges_indices(hdf5file)
        tiges_names = h5store.get_tiges_names(hdf5file)
        pictures_names = h5store.get_images_names(hdf5file)
        
        # Récupère le temps
        if get_photo_datetime.get() and dtphoto != []:
            tps = dtphoto
        else:
            tps = arange(len(pictures_names))
            
        # Boucle sur les tiges
        for i in range(len(base_tiges)):

            hdfid = hdf_tiges_id[i]
            tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle, tige_zone,\
                    _ = load_postprocessed_data(hdf5file, hdfid)
            tige_R = tiges_data.diam[i]/2.0
            tname = tiges_names[i]
                
            data_tmp = pd.DataFrame({'tige': tname, 'angle': tige_tip_angle,
                                     'temps': tps, 'taille': tige_taille,
                                     'rayon': tige_R.mean(1),
                                     'angle_0_360': convert_angle(tige_tip_angle)})

            data_out = data_out.append(data_tmp, ignore_index=True)
            

        #Creation de la moyenne
        datamoy = data_out.groupby('temps').mean()
        datamoy['temps'] = data_out.temps.unique()
        datamoy['tige'] = ['%s->%s'%(str(data_out['tige'].min()),
                                     str(data_out['tige'].max()))]*len(datamoy['temps'])
        
        #Convert to timedelta in minute
        if get_photo_datetime.get():
            dtps = (datamoy['temps']-datamoy['temps'][0])/timedelta64(1,'m')
            datamoy['dt (min)'] = dtps

        datamoy['pictures name'] = pictures_names
        print(u"Saved to %s"%outfileName)
        datamoy.to_csv(outfileName, index=False)

def _export_meandata_for_each_tiges():
    """
    Dans un dossier donnée par l'utilisateur on exporte les données
    taille et angle au cours de temps avec un fichier .csv par
    tiges/racines
    """

    #Ask for a directory where to save all files
    outdir = tkFileDialog.askdirectory(title=u"Choisir un répertoire pour sauvegarder les tiges")
    if len(outdir) > 0:
        # Creation du tableau Pandas pour stocquer les données
        data_out = pd.DataFrame(columns=['tige', 'angle', 'temps',
                                         'taille', 'rayon', 'angle_0_360'])

        # Récupérations des id des tiges dans le fichier h5
        hdf_tiges_id = h5store.get_tiges_indices(hdf5file)
        tiges_names = h5store.get_tiges_names(hdf5file)
        pictures_names = h5store.get_images_names(hdf5file)
        
        # Récupère le temps
        if get_photo_datetime.get() and dtphoto != []:
            tps = dtphoto
        else:
            tps = arange(len(pictures_names))
            
        # Boucle sur les tiges
        for i in range(len(base_tiges)):

            hdfid = hdf_tiges_id[i]
            tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle, tige_zone,\
                    _ = load_postprocessed_data(hdf5file, hdfid)
            tige_R = tiges_data.diam[i]/2.0
            tname = tiges_names[i]
                
            data_tmp = pd.DataFrame({'tige': tname, 'angle': tige_tip_angle,
                                     'temps': tps, 'taille': tige_taille,
                                     'rayon': tige_R.mean(1),
                                     'angle_0_360': convert_angle(tige_tip_angle)})

            data_out = data_out.append(data_tmp, ignore_index=True)
            
        #Loop over tiges
        # Ntige = dataframe.tige.unique()
        for tige, datatige in data_out.groupby('tige'):
            #Compute dt (min)
            if get_photo_datetime.get():
                dtps = (datatige['temps']-datatige['temps'][datatige.index[0]])/timedelta64(1,'m')
                datatige['dt (min)'] = dtps

            datatige['pictures name'] = pictures_names
            # Trouve la position de la tige dans les données du GUI
            itige = tiges_names.index(tige)
            datatige['x base (pix)'] = [tiges_data.xc[itige,:,0].mean()]*len(datatige.index)

            #print datatige.head()
            outfileName = outdir+'/data_mean_for_tige_%s.csv'%str(tige)
            print(u"Sauvegardé dans %s"%outfileName)
            datatige.to_csv(outfileName, index=False)

def update_tk_progress(infos, root):
    global old_step
    if infos is not None:

        im_num = infos['inum']
        old_num = infos['old_inum']
        tot = infos['tot']
        #print im_num, old_num, tot
        msg = "Traitement de l'image %i / %i"%(int(im_num),int(tot))
        root.wm_title("RootStemExtractor | %s"%msg)
        root.update_idletasks()


        #New version with Tkk progressbar
        if im_num != old_step and tot > 1:
            old_step = im_num
            #print(old_step, nstep, nstep-old_step)
            dstep = (im_num-old_num)/float(tot-1) * 100.
            #print(dstep)
            prog_bar.step(dstep)
            prog_bar.update_idletasks()
            root.update()

def plot_progress(**kwargs):
    global infos_traitement
    infos_traitement = kwargs

def none_print(**kwargs):
    output = kwargs

def check_process():
    global root, infos_traitement

    if thread_process.isAlive():
        update_tk_progress(infos_traitement, root)
        root.after(20, check_process)

    else:
        update_tk_progress(infos_traitement, root)
        root.wm_title("RootStemExtractor")
        thread_process.join()
        infos_traitement = None
        try:
            process_data()
        except Exception as e:
            print('Failed to process data')
            print(e)

def process_data():
    global data_out, tiges_data

    #Get Queue result
    data_out = data_out.get()
    # print(data_out.keys())

    #When it's done get the tiges_data from the data from data_out
    tiges_data = data_out['data']['tiges_data']
    
    #On affiche que l'on fait la sauvegarde
    display_mpl_message("Sauvegarde des données dans le fichier .h5", ax, canvas)
    for idt in range(len(base_tiges)):
        # Recup l'id dans le fichier hdf
        idhdf = get_hdf5_tigeid(hdf5file, idt)
        tige_name = h5store.get_tiges_names(hdf5file, idhdf)
        
        h5store.tige_to_hdf5(hdf5file, idhdf, tige_name, base_tiges[idt],
                             tiges_data.xc[idt], tiges_data.yc[idt],
                             tiges_data.theta[idt], tiges_data.diam[idt],
                             tiges_data.xb1[idt], tiges_data.yb1[idt],
                             tiges_data.xb2[idt], tiges_data.yb2[idt])
        
    # On lance le traitement et on le sauvegarde dans le fichier hdf5
    display_mpl_message("Traitement des données extraites", ax, canvas)
    Traite_data(save_to_hdf5=True)

    # Recharge les données des tiges a partir du fichier hdf5
    load_hdf5_tiges(hdf5file)

    #Plot the first image in the list
    plot_image(cur_image, force_clear=True)

    change_button_state()
    prog_bar.stop()

    #Restore focus on the current canvas
    canvas.get_tk_widget().focus_force()

def launch_process():
    """
    Fonction pour lancer le traitement des images chargées dans
    rootstem pour les tiges tracées.
    """
    global data_out, old_step, thread_process, Crops_data


    Crops_data = []
    #Windows OK in thread now
    is_thread = True

    if len(base_tiges) > 0:

        #Create a process to start process image (that can into all processors)
        #is_thread = False
        reset_graph_data()
        data_out = Queue.Queue()

        # On regarde le nombre d'image que l'on a
        Nimgs = h5store.get_number_of_images(hdf5file)

        # Récup les options pour les tiges (on a que le seuil de coupure)
        # Attention cela retourne un dictionnaire avec aa['hdf5_id'] = value
        hdf_tiges_seuil_offset = h5store.get_postprocessing(hdf5file, 'Tiges_seuil_offset')

        # Il faut convertir les id hdf en position des tiges qui correspondent a base_tiges
        Tiges_seuil_offset = {}
        for i in range(len(base_tiges)):
            hdf5_id = get_hdf5_tigeid(hdf5file, i)
            if hdf5_id in hdf_tiges_seuil_offset:
                # On regarde si la valeur enregistrée est pas None et
                # si c'est le cas on met la valeur de l'offset à 0
                tmp_offset = hdf_tiges_seuil_offset[hdf5_id]
                if tmp_offset is None:
                    tmp_offset = 0
                    
                Tiges_seuil_offset[i] = tmp_offset
            else:
                Tiges_seuil_offset[i] = 0
                
        #print('Les offset des tiges')
        #print(Tiges_seuil_offset)
        if Nimgs > 0:
            
            # Doit on faire un pre-processing pour estimer la taille max (en faisant la détection sur la dernière image)
            if Nimgs > 5:
                print('Pre-processing last image (to get maximum plant size)')
                #Preprocessing to guess the max size of the objects and set crop zone for each of them
                pre_data = {}

                pre_data = ProcessImages(file_names=hdf5file,
                                         num_images=[Nimgs-1, Nimgs],
                                         num_tiges=len(base_tiges),
                                         base_points=base_tiges, thread=is_thread,
                                         pas=PAS_TRAITEMENT,
                                         tiges_seuil_offset=Tiges_seuil_offset,
                                         output_function=none_print)

                tiges_x = traite_tiges2(pre_data[0]['tiges_data'], pas=PAS_TRAITEMENT)[0]
                #print(tiges_tailles/0.3)
                #print(tiges_x.shape)
                max_array_size = tiges_x.shape[2] + 100
                print("Taille maximum pour les itérations %i" % max_array_size)
                
            else:

                max_array_size = 10000

            # Creation du thread principal qui va traiter toutes les images
            thread_process = Thread(name="ImageProcessing",
                                    target=ProcessImages,
                                    kwargs={'file_names':hdf5file,
                                            'num_images':'all',
                                            'num_tiges':len(base_tiges),
                                            'base_points':base_tiges,
                                            'output_function':plot_progress,
                                            #'output_function_args': {'root':root},
                                            'thread':is_thread,
                                            'pas':PAS_TRAITEMENT,
                                            'outputdata':data_out,
                                            'tiges_seuil_offset': Tiges_seuil_offset,
                                            'memory_size': max_array_size,
                                            'crops':Crops_data})

            # On lance le thread
            thread_process.setDaemon(True)
            thread_process.start()

            # Lance la fonction qui va surveiller l'avancement du traitement des images 
            check_process()


def Traite_data(save_to_hdf5=False):
    """Fonction qui lance le post processing pour sortir les variation
    temporelles des données issues du traitement des tiges. Elle
    utilise la fonction traite_tiges2 de new_libgravimacro qui permet
    de lisser les squelettes et renvoie les séries temporelles pour
    l'angle au bout (moyennée sur un certain nombre de points le long
    de la tige) "tiges_angles" (dimension Ntiges x Nimages), la taille
    "tiges_tailles" (dimension Ntiges x Nimages), le squelette (x
    centre et y centre) de la tige lissé ("tiges_x", "tige_y",
    dimension Ntiges x Nimages x abscisse curv), un zip(x,y) contenant
    les squelette ("tiges_lines") et la délimitation de la zone le
    long du profil de la tige ou l'on fait la moyenne de l'angle au
    bout ("tiges_measure_zone", dimension Ntiges x Nimages)
    """
    tiges_x, tiges_y, tiges_s, tiges_tailles, tiges_angles, tiges_tip_angles, \
            tiges_lines, tiges_measure_zone = traite_tiges2(tiges_data, pas=PAS_TRAITEMENT,
                                               return_estimation_zone=True)

    if save_to_hdf5:
        for id_tige in range(len(tiges_x)):
            data_tmp = {"smooth_xc": tiges_x[id_tige],
                        "smooth_yc": tiges_y[id_tige],
                        "smooth_s": tiges_s[id_tige],
                        "taille": tiges_tailles[id_tige],
                        "angle": tiges_angles[id_tige],
                        "angle_au_bout": tiges_tip_angles[id_tige],
                        "angle_zone_de_mesure": tiges_measure_zone[id_tige]}

            tigeidhdf = get_hdf5_tigeid(hdf5file, id_tige)
            h5store.save_tige_dict_to_hdf(hdf5file, tigeidhdf, data_tmp)
    else:
        return (tiges_x, tiges_y, tiges_s, tiges_tailles, tiges_angles,
                tiges_tip_angles, tiges_lines, tiges_measure_zone)


def load_postprocessed_data(hdf5file, hdf_tige_id):
    """
    Fonction pour charger les données issue de traite_tiges2 et
    enregistrées dans le fichier hdf5 pour la tige définit par son
    identifiant dans le fichier hdf.
    
    Voir la fonction Traite_data()
    """

    print("Chargement des données de la tige %s depuis le fichier h5" % hdf_tige_id)
    # Recuperation des données dont on a besoin
    tige_x = h5store.get_postprocessing(hdf5file, 'smooth_xc', hdf_tige_id)
    tige_y = h5store.get_postprocessing(hdf5file, 'smooth_yc', hdf_tige_id)
    tige_s = h5store.get_postprocessing(hdf5file, 'smooth_s', hdf_tige_id)
    tige_taille = h5store.get_postprocessing(hdf5file, 'taille', hdf_tige_id)
    tige_angle = h5store.get_postprocessing(hdf5file, 'angle', hdf_tige_id)
    tige_tip_angle = h5store.get_postprocessing(hdf5file, 'angle_au_bout', hdf_tige_id)
    tige_measure_zone = h5store.get_postprocessing(hdf5file, 'angle_zone_de_mesure',
                                                   hdf_tige_id).tolist()

    print("Chargement fini!")

    # Masque les données invalide qui ont une valeur de -30000
    badval = -30000
    tige_x = ma.masked_equal(tige_x, badval)
    tige_y = ma.masked_equal(tige_y, badval)
    tige_s = ma.masked_equal(tige_s, badval)
    tige_taille = ma.masked_equal(tige_taille, badval)
    tige_angle = ma.masked_equal(tige_angle, badval)
    tige_tip_angle = ma.masked_equal(tige_tip_angle, badval)

    # Creation d'une liste de la ligne du centre de la tige compatible
    # avec matplotlib LineCollection pour afficher le squelette de la
    # tige au cours du temps
    # Version très lente l'ancienne version
    # tige_lines = [zip(tige_x[t], tige_y[t]) for t in range(len(tige_x))]

    # Version beaucoup plus rapide
    tige_lines = ma.dstack((tige_x, tige_y))
    
    return (tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle,
            tige_measure_zone, tige_lines)

###############################################################################

###################### Gestion des actions du menu pour les tiges individuelles ####

def remove_tige():
    """
    Fonction pour supprimer une tige qui est sélectionnée par la
    valeur contenue dans la variable globale cur_tige.

    Étapes de la suppression:
    1- on trouve l'id de la tige dans le fichier hdf5 (car elle
       peuvent avoir des ids discontinue)
    2- on supprime les données de cette tige dans le fichier hdf5 
    3- on re-charge à partir du fichier hdf5 les données des variables
       globales: tiges_data, tige_id_mapper, base_tiges
    4- on fait un refresh des plots
    """

    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False
    
    # Récupération des ids dans le fichier hdf5
    tigeid = get_hdf5_tigeid(hdf5file, cur_tige)
    tname = h5store.get_tiges_names(hdf5file, tigeid)
    
    print('Suppression de la tige %s (gui: %i, h5:tige%i)'%(str(tname), cur_tige, tigeid))
    
    # Suppression de la tige dans le fichier hdf5
    h5store.delete_tige(hdf5file, tigeid)

    # remet a zero les tracés sur la figure
    reset_graph_data()
    
    # recharger les données du fichier hdf5 en mémoire
    load_hdf5_tiges(hdf5file)
    
    plot_image(cur_image, force_clear=True)


###################### Fenetre pour afficher une tige #########################
def export_one_tige():
    """
    Fonction pour exporter les données d'une tige (celle définit par
    la variable globale cur_tige) pour le pas de temps affiché à
    l'écran en csv
    """

    # Id de la tige dans le fichier h5
    hdf_tige_id = get_hdf5_tigeid(hdf5file, cur_tige)

    # Le nom de la tige
    tname = h5store.get_tiges_names(hdf5file, hdf_tige_id)
    proposed_filename = "tige_%s_image_%i.csv"%(tname, cur_image+1)
    outfileName = tkFileDialog.asksaveasfilename(parent=toptige,
                                              filetypes=[("Comma Separated Value, csv","*.csv")],
                                              title="Export des données tige %s"%tname,
                                              initialfile=proposed_filename,
                                              initialdir=base_dir_path)
    if len(outfileName) > 0:
        #Creation du tableau avec pandas
        tx = tiges_data.xc[cur_tige,cur_image]
        ty = tiges_data.yc[cur_tige,cur_image]
        tsmoothx, tsmoothy, tangle, ts, tW = traite_tige2(
                tx, ty, tiges_data.diam[cur_tige, cur_image]/2.0, pas=PAS_TRAITEMENT)
        tsmoothx = tsmoothx[:-1]
        tsmoothy = tsmoothy[:-1]
        tcourbure = diff(tangle)/diff(ts)
        tcourbure = hstack((tcourbure,tcourbure[-1]))
        data_tmp = {'tige':[tname]*len(tsmoothx),'image':[cur_image+1]*len(tsmoothy),
                    'angle (deg)': tangle,'x (pix)': tsmoothx,'y (pix)': tsmoothy,
                    'abscisse curviligne (pix)': ts, 'courbure c (deg/pix)':tcourbure,
                    'angle_0_360 (pix)': convert_angle(tangle)}

        data_tmp = pd.DataFrame(data_tmp, columns=['tige','image','angle (deg)','x (pix)',
                                                   'y (pix)', 'abscisse curviligne (pix)',
                                                   'courbure c (deg/pix)','angle_0_360 (pix)'])

        data_tmp.to_csv(outfileName, index=False)

        print("Export finit")
        
def save_tige_options():
    """
    Fonction pour sauvegarder les options modifiées dans le gui
    (fonction show_tiges_options) dans le fichier hdf5
    """
    
    reset_graph_data()

    new_tige_name = tktigeid.get()
    new_offset = tk_tige_offset.get()
    id_tige_h5 = get_hdf5_tigeid(hdf5file, cur_tige)
    
    try:
        h5store.save_tige_name(hdf5file, id_tige_h5, new_tige_name)
        # Mise a jour des données de la tiges dans le fichier hdf5
        new_data_tige = {"Tiges_seuil_offset": new_offset}
        #besoin de recup l'id de la tiges dans le fichier hdf5
        h5store.save_tige_dict_to_hdf(hdf5file, id_tige_h5,
                                      new_data_tige)
        
    except Exception as e:
        print(u"La mise à jour des options a raté")
        print(e)


    # Rechargement des données des tiges a partir du hdf5
    load_hdf5_tiges(hdf5file)
    
    # Replot the main image
    plot_image(cur_image, keep_zoom=True, force_clear=True)


toptige = None
tk_tige_offset = None
def show_tige_options():
    global toptige, tktigeid, tk_tige_offset

    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False
    
    # Récupération des données du fichier hdf5 et de la variable tige_id_mapper
    tname = tiges_names[cur_tige]
    id_tige_hdf = get_hdf5_tigeid(hdf5file, cur_tige)
    seuil = h5store.get_postprocessing(hdf5file, 'Tiges_seuil_offset', id_tige_hdf)

    # Ajout d'une boite tk pour l'export
    toptige = Tk.Toplevel(master=root)
    toptige.title("Réglage des option pour la tige: tige%i du fichier hdf"%id_tige_hdf)

    #Case pour changer nom de la tige
    idframe = Tk.Frame(toptige)
    Tk.Label(idframe, text='Nom de la tige:').pack(fill='x', expand=True)
    tktigeid = Tk.Entry(idframe)
    tktigeid.insert(0, str(tname))
    tktigeid.pack(fill='x', expand=True)

    Tk.Label(idframe, text='Sensibilité du seuil\n (offset n x seuil):').pack(fill='x', expand=True)
    tk_tige_offset = Tk.DoubleVar()

    if seuil is not None:
        tk_tige_offset.set(seuil)

    #label = Tk.Label(idframe, textvariable=tk_tige_offset).pack(fill='x', expand=True)
    w2 = Tk.Scale(idframe, from_=-5, to=5, resolution=0.1, variable=tk_tige_offset, orient=Tk.HORIZONTAL)
    w2.pack(fill='x', expand=True)

    Tk.Button(idframe,text="Sauvegarder", command = save_tige_options).pack(fill='x', expand=True)

    idframe.pack(fill='x', expand=True)

    tigebutton_export = Tk.Button(master=toptige,
                                  text='Exporter la tige a t=%i vers (csv)'%(cur_image+1),
                                  command=export_one_tige)
    
    tigebutton_export.pack(side=Tk.BOTTOM)


tktigeid = None
def show_one_tige(tige_id=None):
    global cur_tige, toptige
    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False

    if tige_id is not None:
        cur_tige = int(tige_id)

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_tigeid(hdf5file, cur_tige)

    # Retrieving useful data
    x, y, s, lengths, angles, tip_angles, measure_zone, lines = \
            load_postprocessed_data(hdf5file, tige_hdf_id)

    # Create the figure with the tige name
    tige_name = h5store.get_tiges_names(hdf5file, tige_hdf_id)
    fig_time = mpl.figure('Tige %s'%str(tige_name), figsize=(10, 6))

#     grid = mpl.GridSpec(4, 3, wspace=.4, hspace=.4)
    grid = mpl.GridSpec(4, 3)

    # Scaling
    length_unit = "pix"
    scale_cmpix = h5store.get_pixelscale(hdf5file)
    if scale_cmpix is not None:
        length_unit = "cm"
        x *= scale_cmpix
        y *= scale_cmpix
        s *= scale_cmpix
        lengths *= scale_cmpix
        lines *= scale_cmpix

    # If photo times are given, convert photo numbers into minutes
    if get_photo_datetime.get() and dtphoto != []:
        # Time in minutes
        time_unit = "min"
        times = array([(t - dtphoto[0]).total_seconds() for t in dtphoto]) / 60.
        cur_time = times[cur_image]
        xlabel = "temps (%s)"%time_unit
        graduation = 60   # une graduation par 60 minutes
    else:
        # Time = pphoto-1hoto number
        time_unit = "photo"
        # Photo numbers as displayed should start at 1, not 0
        times = arange(1, len(s)+1)
        cur_time = cur_image + 1
        xlabel = "num photo"
        graduation = 10   # one tick every 60 minutes if photos taken every 6 minutes

    # Subplot with tige profiles
    axProfiles = fig_time.add_subplot(grid[:,0])
    lcollec = LineCollection(lines, linewidth=(2,), color='gray')
    lcollec.set_array(times)
    axProfiles.add_collection(lcollec)
    axProfiles.set_xlim((x.min(), x.max()))
    axProfiles.set_ylim((y.min(), y.max()))
    axProfiles.set_xlabel("x - x0 (%s)"%length_unit)
    axProfiles.set_ylabel("y - y0 (%s)"%length_unit)
    axProfiles.axis('equal')

    # Displaying the zones on which the mean angle is computed
    #colors = cm.jet(linspace(0,1,len(tps)))
    xt = x[cur_image, ~x[cur_image].mask]
    yt = y[cur_image, ~y[cur_image].mask]
    try:
        # The current tige profile is black and thicker
        colortige, = axProfiles.plot(xt, yt, 'k', lw=2.5)
    except Exception as e:
        print('Erreur dans le "plot" de la forme de la tige')
        print(e)

    axAngle = fig_time.add_subplot(grid[:2, 1:])
    axLength = fig_time.add_subplot(grid[2:, 1:], sharex=axAngle)

    axLength.grid(True)
    axLength.xaxis.set_major_locator(MultipleLocator(graduation))

    axAngle.grid(True)
    axAngle.xaxis.set_major_locator(MultipleLocator(graduation))

    if angle_0_360.get():
        tip_angles = convert_angle(tip_angles)

    axAngle.plot(times, tip_angles, '+-', color=tiges_colors[cur_tige], lw=2)
    axAngle.set_ylabel(r'angle au bout (deg)')

    axLength.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
    axLength.set_xlabel(xlabel)
    axLength.set_ylabel("longueur (%s)"%length_unit)

    time_select_angle, = axAngle.plot([cur_time, cur_time], axAngle.get_ylim(),
                                      'k--', lw=1.5)
    time_select_length, = axLength.plot([cur_time, cur_time], axLength.get_ylim(),
                                        'k--', lw=1.5)

    def on_press(event):

        if event.xdata is not None and (axAngle.contains(event)[0]
                                        or axLength.contains(event)[0]):

            # image closest to clicked point
            cur_image = ((times - event.xdata)**2).argmin()
            xt = x[cur_image, ~x[cur_image].mask]
            yt = y[cur_image, ~y[cur_image].mask]
            try:
                colortige.set_data(xt, yt)
            except Exception as e:
                print(e)

            time_select_angle.set_xdata([times[cur_image], times[cur_image]])
            time_select_length.set_xdata([times[cur_image], times[cur_image]])

            # redraw figure
            fig_time.canvas.draw()

            # Change figure on main frame
            plot_image(cur_image, keep_zoom=True)

    def on_close(event):
        mpl.close(fig_time)

    # Add events for the figure
    fig_time.canvas.mpl_connect('button_press_event', on_press)
    fig_time.canvas.mpl_connect('close_event', on_close)

    grid.tight_layout(fig_time)

    # Show the figure
    fig_time.show()


def show_angle_and_curvature(tige_id=None):
    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False

    # Retrieving the tige id from the hdf5 file
    tige_hdf_id = get_hdf5_tigeid(hdf5file, cur_tige)

    # Retrieving useful data
    _, _, s, _, angles, _, _, lines = load_postprocessed_data(hdf5file, tige_hdf_id)

    # Create the figure with the tige name
    tige_name = h5store.get_tiges_names(hdf5file, tige_hdf_id)
    fig_curvature = mpl.figure("Angles et courbures pour l'organe %s"%(tige_name),
                               figsize=(12, 10))

    # Scaling
    scale_cmpix = h5store.get_pixelscale(hdf5file)
    unit, inv_unit = "(pix)", r"(pix$^{-1}$)"
    nb_averaging_points = 80  # default
    if scale_cmpix is not None:
        unit, inv_unit = "(cm)", r"(cm$^{-1}$)"
        s *= scale_cmpix
        lines *= scale_cmpix
        nb_averaging_points = int(round(CURVATURE_AVERAGING_LENGTH
                                        / (scale_cmpix * PAS_TRAITEMENT)))

    # Size of the averaging window
    W = int(4 * round(tiges_data.diam[cur_tige].mean() / PAS_TRAITEMENT))

#     grid = mpl.GridSpec(3, 2, wspace=.7, hspace=.7)
    grid = mpl.GridSpec(3, 2)

    axProfiles = fig_curvature.add_subplot(grid[0,:])
    axAngle = fig_curvature.add_subplot(grid[1,:])
    axCurvature = fig_curvature.add_subplot(grid[2,:], sharex=axAngle)

    axProfiles.set_xlabel(r"$x - x_0$ %s"%unit)
    axProfiles.set_ylabel(r"$y - y_0$ %s"%unit)

    axAngle.set_xlabel("abscisse curviligne %s"%unit)
    axAngle.set_ylabel("angle (deg)")
    axAngle.grid(True)

    axCurvature.set_xlabel("abscisse curviligne %s"%unit)
    axCurvature.set_ylabel("courbure %s"%inv_unit)
    axCurvature.grid(True)

    for mark in marks:
        image, name = mark["image"], mark["name"]
        mark_index = mark["intersection_index"]
        time = mark.get("time")
        if time is not None:
            # Time in minutes
            name = "mark " + str(name) + " (t = %imin)"%time
        else:
            # Image number
            name = "mark " + str(name) + " (t = %i)"%image

        s_i, angles_i, lines_i = s[image], angles[image], lines[image]
        x, y = lines_i[:, 0], lines_i[:, 1]

        # Remove non-valid values
        imax = find(angles_i.mask == False).max() + 1
        angles_i = angles_i[:imax]
        s_i = s_i[:imax]
        x = x[:imax]
        y = y[:imax]

        curvatures, smooth_angles = get_tige_curvature(angles_i, s_i,
                                                       smoothing=True, window_width=W)
        smooth_angles = rad2deg(smooth_angles)
        if angle_0_360.get():
            angles = convert_angle(angles)
            smooth_angles = convert_angle(smooth_angles)

        l, = axAngle.plot(s_i, smooth_angles, '-', label=name)
        color = l.get_color()
        # Big point where the mark is placed
        axAngle.plot(s_i[mark_index], smooth_angles[mark_index], 'o', color=color, ms=4)

        axCurvature.plot(s_i, curvatures, '--', color=color, label=name)
        # Big point where the mark is placed
        axCurvature.plot(s_i[mark_index], curvatures[mark_index],
                         'o', color=color, ms=4)
        # The averaging zone (used for computing mean curvature) as a continuous line
        averaging_zone = slice(mark_index, mark_index+nb_averaging_points)
        axCurvature.plot(s_i[averaging_zone], curvatures[averaging_zone], '-',
                         color=color)

        profile = mpl.Line2D(x, y)
        profile.set_linestyle("-")
        profile.set_linewidth(1)
        profile.set_color(color)
        axProfiles.add_line(profile)
        # Big point where the mark is placed
        xy_mark = mark["intersection_point_from_base"]
        axProfiles.plot(xy_mark[0], xy_mark[1], 'o', color=color, ms=4)

        # The averaging zone (used for computing mean curvature) as a thicker line
        averaging_line = mpl.Line2D(x[averaging_zone], y[averaging_zone])
        averaging_line.set_linestyle("-")
        averaging_line.set_linewidth(2)
        averaging_line.set_color(color)
        axProfiles.add_line(averaging_line)

    if cur_image not in [mark["image"] for mark in marks]:
        if get_photo_datetime.get() and dtphoto != []:
            time = int((dtphoto[cur_image] - dtphoto[0]).total_seconds() / 60.)
            name = "t = %imin"%time  # time in minutes
        else:
            name = "t = %i"%cur_image  # image number
        s_i, angles_i, lines_i = s[cur_image], angles[cur_image], lines[cur_image]
        x, y = lines_i[:, 0], lines_i[:, 1]
        # Remove non-valid values
        imax = find(angles_i.mask == False).max() + 1
        angles_i = angles_i[:imax]
        s_i = s_i[:imax]
        x = x[:imax]
        y = y[:imax]
        curvatures, smooth_angles = get_tige_curvature(angles_i, s_i,
                                                       smoothing=True, window_width=W)
        smooth_angles = rad2deg(smooth_angles)
        if angle_0_360.get():
            angles_i = convert_angle(angles_i)
            smooth_angles = convert_angle(smooth_angles)
        l, = axAngle.plot(s_i, smooth_angles, '-', lw=1, label=name)
        color = l.get_color()
        axCurvature.plot(s_i, curvatures, '-', color=color, lw=1, label=name)
        profile = mpl.Line2D(x, y)
        profile.set_linestyle("-")
        profile.set_linewidth(1)
        profile.set_color(color)
        axProfiles.add_line(profile)

    axProfiles.axis('equal')
    axAngle.legend()
    axCurvature.legend()

    def on_close(event):
        mpl.close(fig_curvature)

    # Add events for the figure
    fig_curvature.canvas.mpl_connect('close_event', on_close)

    grid.tight_layout(fig_curvature)
    fig_curvature.show()


def show_growth_length():
    """Interactive estimation of the growth length.

    The user can select the point on the organ from which the growth begins.
    """
    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False

    # Recup l'id de la tige dans le fichier h5
    hdf_tige_id = get_hdf5_tigeid(hdf5file, cur_tige)

    # L'échelle si elle a été définie
    scale_cmpix = h5store.get_pixelscale(hdf5file)

    # Récuperation des données dont on a besoin
    _, _, s, _, angles, _, _, _ = load_postprocessed_data(hdf5file, hdf_tige_id)

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        s *= scale_cmpix

    # If photo times are given, convert photo numbers into minutes
    if get_photo_datetime.get() and dtphoto != []:
        # Time in minutes
        time_unit = "min"
        times = array([(t - dtphoto[0]).total_seconds() for t in dtphoto]) / 60.
        time = times[cur_image]
        ylabel = "temps (%s)"%time_unit
        line_label = "%imin"%time
    else:
        # Time = photo number
        time_unit = "photo"
        # Photo numbers as displayed should start at 1, not 0
        times = arange(1, len(s)+1)
        time = cur_image + 1
        ylabel = "num photo"
        line_label = "photo %i"%time

    initial_image = 0

    # Creating the figure
    fig_growth_length = \
            mpl.figure("Estimation de la longueur de croissance pour l'organe %i"%(
                       cur_tige+1), figsize=(12, 10))

#     grid = mpl.GridSpec(2, 2, wspace=.2, hspace=.2)
    grid = mpl.GridSpec(2, 2)

    axProfiles = fig_growth_length.add_subplot(grid[0, 1])

    xc, yc = tiges_data.xc[cur_tige], tiges_data.yc[cur_tige].copy()
    # Removing shifts along the y-axis due to incorrect camera angles
    yc0_ref = yc[initial_image, 0]
    yc -= yc[:, 0, newaxis] - yc0_ref

    xmin, xmax = xc.min(), xc.max()
    ymin, ymax = yc.min(), yc.max()

    imgxmin = int(xmin - 0.02*xmin)
    imgxmax = int(xmax + 0.02*xmax)
    imgymin = int(ymin - 0.02*ymin)
    imgymax = int(ymax + 0.02*ymax)

    t_i = h5store.open_hdf5_image(hdf5file, initial_image, 0)
    img_i = t_i[imgymin:imgymax, imgxmin:imgxmax]
    axProfiles.imshow(img_i, 'gray', alpha=0.7)

    axProfiles.plot(xc[0] - imgxmin, yc[0] - imgymin, 'g-', lw=2)
    pl_profile_cur, = axProfiles.plot(xc[cur_image] - imgxmin,
                                     yc[cur_image] - imgymin, 'm--', lw=2)
    axProfiles.axis('equal')
    axProfiles.axis('off')

    # Size of the averaging window
    W = int(4 * round(tiges_data.diam[cur_tige].mean() / PAS_TRAITEMENT))

    # Smoothing and computation of the curvatures
    smooth_angles = zeros_like(angles) - 3000
    smooth_s = zeros_like(angles) - 3000
    curvatures = zeros_like(angles) - 3000
    cutoff = 15
    for i in range(len(angles)):
        imax = find(angles[i].mask == False).max() + 1
        angles_i = angles[i, :imax-cutoff]
        s_i = s[i, :imax-cutoff]
        curvatures_i, smooth_angles_i = get_tige_curvature(angles_i, s_i, smoothing=True,
                                                           window_width=W)
        smooth_angles_i -= smooth_angles_i[0]
        smooth_angles_i = rad2deg(smooth_angles_i)
        if angle_0_360.get():
            smooth_angles_i = convert_angle(smooth_angles_i)
        smooth_angles[i, :len(smooth_angles_i)] = smooth_angles_i
        smooth_s[i, :len(s_i)] = s_i
        curvatures[i, :len(curvatures_i)] = curvatures_i

    smooth_angles = ma.masked_equal(smooth_angles, -3000)
    smooth_angles = ma.masked_invalid(smooth_angles)
    smooth_s = ma.masked_equal(smooth_s, -3000)
    smooth_s = ma.masked_invalid(smooth_s)
    curvatures = ma.masked_equal(curvatures, -3000)
    curvatures = ma.masked_invalid(curvatures)

    t_min, t_max = times.min(), times.max()
    s_max = smooth_s.max()
    angle_min, angle_max = smooth_angles.min(), smooth_angles.max()
    curvature_min, curvature_max = curvatures.min(), curvatures.max()

    axAngle = fig_growth_length.add_subplot(grid[0,0])
    axCurvatureMap = fig_growth_length.add_subplot(grid[1,:])

    pl_angles_cur, = axAngle.plot(smooth_s[cur_image],
                                  smooth_angles[cur_image],
                                  'm', label=line_label)
    axAngle.plot(smooth_s[initial_image],
                 smooth_angles[initial_image],
                 'g', label='initial')
    axAngle.set_xlim([-s_max/50, s_max + s_max/50])
    axAngle.set_ylim([angle_min, angle_max])
    axAngle.set_xlabel('s (%s)'%length_unit)
    axAngle.set_ylabel(r'angle $A - A(s=0)$ (deg)')
    axAngle.grid(True)
    axAngle.legend()

    imax = find(smooth_s[-1].mask == False).max() + 1
    curvatures_resized = curvatures[:,:imax]
    cmap = mpl.get_cmap('jet')
    colorm = axCurvatureMap.pcolormesh(smooth_s[-1, :imax], times,
                                       curvatures_resized,
                                       norm=SymLogNorm(linthresh=0.6, linscale=5),
                                       # linthresh highest normal curvature observed
                                       cmap=cmap, rasterized=True)
    cbar = mpl.colorbar(colorm, use_gridspec=True, pad=0.01, extend='both')
    cbar.ax.tick_params(labelsize=8)
    axCurvatureMap.set_xlim([-s_max/100, s_max + s_max/100])
    axCurvatureMap.set_ylim([-t_max/50, t_max + t_max/50])
    axCurvatureMap.set_xlabel('s (%s)'%length_unit)
    axCurvatureMap.set_ylabel(ylabel)

    # Les données enregistrées dans L_data
    L_data = h5store.get_postprocessing(hdf5file, 'L_data', hdf_tige_id)

    # array index at the beginning of the growth zone
    if L_data is not None and 'i_gz' in L_data:
        i_gz = L_data['i_gz']
    else:
        i_gz = 0

    # Check if the value of i_gz is possible, otherwise set it at a bound
    if i_gz < 0:
        i_gz = 0
    elif i_gz >= len(smooth_s[initial_image]):
        i_gz = len(smooth_s[0]) - 1

    # arc-length at the beginning of the growth zone, s_gz
    s_gz = smooth_s[initial_image, i_gz]

    # big red dot on the tige image at s_gz
    pl_s_gz, = axProfiles.plot(xc[initial_image, i_gz] - imgxmin,
                               yc[initial_image, i_gz] - imgymin, 'ro', ms=10)

    pl_s_angle, = axAngle.plot([s_gz]*2, axAngle.get_ylim(), 'r--', lw=3, picker=10)
    pl_s_curvaturemap, = axCurvatureMap.plot([s_gz]*2, axCurvatureMap.get_ylim(),
                                             'r--', lw=3, picker=10)
    pl_t_curvaturemap, = axCurvatureMap.plot(axCurvatureMap.get_xlim(), [time]*2,
                                             'm--', lw=3, picker=10)

    # fixed (non-growing) length
    Lf = s_gz - smooth_s[initial_image, 0]
    # growth length
    Lgz = smooth_s[cur_image].max() - s_gz

    dlines = DraggableLines([pl_s_angle, pl_s_curvaturemap, pl_t_curvaturemap],
                            linked=[pl_s_angle, pl_s_curvaturemap])

    text_infos = mpl.figtext(.5, 0.01,
            """fixed length (Lf): %0.2f%s | growth length (Lgz): %0.2f%s"""%(
                Lf, length_unit, Lgz, length_unit), fontsize=11, ha='center', color='Red')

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
            image = find(times >= time)[0]
            if time_unit == "min":
                label = "%imin"%times[image]
            else:
                # Photo numbers start at 1, not 0
                label = "photo %i"%(image+1)

            # arc-length at the beginning of the growth zone
            s_gz = pl_s_angle.get_data()[0][0]
            if s_gz < 0:
                s_gz = 0
            elif s_gz > smooth_s[initial_image].max():
                s_gz = smooth_s[initial_image].max()
            # array index at the beginning of the growth zone
            i_gz = find(smooth_s[initial_image] >= s_gz)[0]

            pl_s_gz.set_data(xc[0, i_gz] - imgxmin,
                             yc[0, i_gz] - imgymin)
            pl_profile_cur.set_data(xc[image] - imgxmin,
                                    yc[image] - imgymin)
            pl_angles_cur.set_data(smooth_s[image],
                                   smooth_angles[image])
            pl_angles_cur.set_label(label)
            axAngle.legend(loc=0, prop={'size':10})

            # fixed (non-growing) length
            Lf = s_gz - smooth_s[initial_image, 0]
            # growth length
            Lgz = smooth_s[image].max() - s_gz

            L_data = {'i_gz': i_gz, 's_gz': s_gz, 'Lf': Lf, 'length_unit': length_unit}

            text_infos.set_text(
                """fixed length (Lf): %0.2f%s | growth length (Lgz): %0.2f%s"""%(
                    L_data["Lf"], L_data["length_unit"], Lgz, L_data["length_unit"]))

            fig_growth_length.canvas.draw()

            # Saving L_data in the hdf5 file
            h5store.save_tige_dict_to_hdf(hdf5file, hdf_tige_id, {'L_data': L_data})

    def on_close(evt):
        mpl.close(fig_growth_length)

    fig_growth_length.canvas.mpl_connect('pick_event', on_pick)
    fig_growth_length.canvas.mpl_connect('button_release_event', on_release)
    fig_growth_length.canvas.mpl_connect('motion_notify_event', on_motion)
    fig_growth_length.canvas.mpl_connect('close_event', on_close)

#     fig_growth_length.tight_layout()
    # The '0.05' in the 'rect' keyword argument ensures that 'text_infos' does not
    # overlap with an axis label at the bottom of the figure.
    grid.tight_layout(fig_growth_length, rect=[0, 0.05, 1, 1])
    fig_growth_length.show()


def show_growth_rate():
    """Interactive estimation of the growth rate."""
    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False

    # Recup l'id de la tige dans le fichier h5
    hdf_tige_id = get_hdf5_tigeid(hdf5file, cur_tige)

    # L'échelle si elle a été définie
    scale_cmpix = h5store.get_pixelscale(hdf5file)

    # Récuperation des données dont on a besoin
    x, y, s, lengths, _, _, _, lines = load_postprocessed_data(hdf5file, hdf_tige_id)

    # Scaling
    length_unit, inv_length_unit = "pix", r"pix$^{-1}$"
    if scale_cmpix is not None:
        length_unit, inv_length_unit = "cm", r"cm$^{-1}$"
        x *= scale_cmpix
        y *= scale_cmpix
        s *= scale_cmpix
        lengths *= scale_cmpix
        lines *= scale_cmpix

    # If photo times are given, convert photo numbers into minutes
    if get_photo_datetime.get() and dtphoto != []:
        # Time in minutes
        time_unit = "min"
        RER_unit = "h-1"
        RER_unit_tex = r"h$^{-1}$"
        times = array([(t - dtphoto[0]).total_seconds() for t in dtphoto]) / 60.
        xlabel = "temps (%s)"%time_unit
        graduation = 60   # une graduation par 60 minutes
    else:
        # Time = photo number
        time_unit = "photo"
        RER_unit = "photo-1"
        RER_unit_tex = r"photo$^{-1}$"
        # Photo numbers as displayed should start at 1, not 0
        times = arange(1, len(s)+1)
        xlabel = "photo"
        graduation = 10   # une graduation par 60 minutes si photo chaque 6 minutes
    dLdt_unit = "%s.%s"%(length_unit, RER_unit)
    dLdt_unit_tex = "%s.%s"%(length_unit, RER_unit_tex)

    t_min, t_max = times.min(), times.max()

    # Creating the figure
    fig_growth_rate = \
            mpl.figure("Estimation du taux de croissance pour l'organe %i"%(
                       cur_tige+1), figsize=(12, 10))

#     grid = mpl.GridSpec(3, 3, wspace=.4, hspace=.4)
    grid = mpl.GridSpec(3, 3)

    axProfiles = fig_growth_rate.add_subplot(grid[:, 0])
    lcollec = LineCollection(lines, linewidth=(2,), color='gray')
    lcollec.set_array(times)
    axProfiles.add_collection(lcollec)
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    axProfiles.set_xlim((xmin, xmax))
    axProfiles.set_ylim((ymin, ymax))
    axProfiles.set_xlabel("x - x0 (%s)"%length_unit)
    axProfiles.set_ylabel("y - y0 (%s)"%length_unit)
    axProfiles.axis('equal')
    text_growth = axProfiles.text(xmin + (xmax - xmin) / 20, ymax, '')

    axSelect = fig_growth_rate.add_subplot(grid[0, 1:])
    axSelect.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
    axSelect.set_xlabel(xlabel)
    axSelect.set_ylabel("taille (%s)"%length_unit)
    axSelect.grid(True)
    axSelect.xaxis.set_major_locator(MultipleLocator(graduation))

    axFit = fig_growth_rate.add_subplot(grid[1, 1:])
    axFit.plot(times, lengths, '+-', color=tiges_colors[cur_tige], lw=2)
    axFit.set_xlabel(xlabel)
    axFit.set_ylabel("taille (%s)"%length_unit)
    axFit.grid(True)
    axFit.xaxis.set_major_locator(MultipleLocator(graduation))

    axResiduals = fig_growth_rate.add_subplot(grid[2, 1:])
    axResiduals.set_xlim((t_min, t_max))
    axResiduals.set_xlabel(xlabel)
    axResiduals.set_ylabel(u"résidus")
    axResiduals.grid(True)
    axResiduals.xaxis.set_major_locator(MultipleLocator(graduation))
    axResiduals.plot([times[0], times[-1]], [0, 0], 'k-', lw=2)
    residuals_plot, = axResiduals.plot([], [], 'k+')

    def compute_growth(P1, P2, plot_residuals=False):
        """Compute growth and RER from two points on the growth curve."""
        t1, L1 = P1.get_data()
        t2, L2 = P2.get_data()
        t1, t2, L1, L2 = float(t1), float(t2), float(L1), float(L2)
        if t1 > t2:
            t1, t2 = t2, t1
            L1, L2 = L2, L1
        dLdt = (L2 - L1) / (t2 - t1)
        lengths_fitted = dLdt * (times - t1) + L1
        if time_unit == "min":
            # The Relative Elongation Rate (RER) should be in h¯¹.
            # Hence the multiplication by 60.
            dLdt *= 60
        text = (r"""$\frac{dL}{dt} = %0.4f$ %s"""
                """\n"""%(dLdt, dLdt_unit))
        # The fixed length Lf is stored in L_data
        L_data = h5store.get_postprocessing(hdf5file, 'L_data', hdf_tige_id)
        if L_data is not None and L_data.get("Lf") is not None:
            Lf = L_data["Lf"]
            Lgz = float(L1 - Lf)
            RER = dLdt / Lgz
            text += (r"""$\dot{E} = %0.4f$ %s"""
                     """\n"""
                     r"""$L_{gz} = %0.1f$ %s"""
                     """\n"""%(RER, RER_unit_tex, Lgz, length_unit))
        else:
            Lgz, RER = None, None

        text_growth.set_text(text)

        if t1 < times[0] or t1 > times[-1]:
            i1 = "out"
        else:
            i1 = find(times >= t1)[0]
        if t2 < times[0] or t2 > times[-1]:
            i2 = "out"
        else:
            i2 = find(times >= t2)[0]

        growth_data = {"L1": L1, "L2": L2, "t1": t1, "t2": t2, "i1": i1, "i2": i2,
                       "dLdt": dLdt, "RER": RER, "Lgz": Lgz,
                       "dLdt_unit": dLdt_unit, "dLdt_unit_tex": dLdt_unit_tex,
                       "RER_unit": RER_unit, "length_unit": length_unit}

        # Saving growth_data in the hdf5 file
        h5store.save_tige_dict_to_hdf(hdf5file, hdf_tige_id, {'growth_data': growth_data})

        if plot_residuals:
            if i1 == "out":
                i1 = 0
            if i2 == "out":
                i2 = -1
            residuals = lengths[i1:i2] - lengths_fitted[i1:i2]
            y_half_span = max(abs(residuals.min()), abs(residuals.max()))
            axResiduals.set_ylim((-y_half_span, y_half_span))
            residuals_plot.set_data(times[i1:i2], residuals)

        fig_growth_rate.canvas.draw()

        return dLdt, RER, Lgz

    growth_data = h5store.get_postprocessing(hdf5file, 'growth_data', hdf_tige_id)
    if growth_data is not None:
        t1, t2 = growth_data['t1'], growth_data['t2']
        L1, L2 = growth_data['L1'], growth_data['L2']
    else:
        t1, t2 = t_min, t_max
        L1, L2 = lengths[0], lengths[-1]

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
        mpl.close(fig_growth_rate)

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
            drawtype='box', useblit=True, button=[1, 3],  # don't use middle button
            minspanx=5, minspany=5, spancoords='pixels', interactive=True)

    def on_draw(evt):
        zone_selector.set_visible(True)

    fig_growth_rate.canvas.mpl_connect('draw_event', on_draw)

#     fig_growth_rate.tight_layout()
    grid.tight_layout(fig_growth_rate)
    fig_growth_rate.show()


    Le code de cette fonction reprend en partie celui de la fonction 'show_one_tige'
    initialement écrit par Hugo Chauvet.
    """
    global cur_tige

    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False
    
    def fit_gamma():
        global gamma_data
        
        xa = select_deb.get_xdata()[0]
        xb = select_fin.get_xdata()[0]
        xdeb = min(xa, xb)
        xfin = max(xa, xb)

        # Indices de début et fin de la plage de fit
        ideb = find(tps >= xdeb)[0]
        ifin = find(tps >= xfin)[0]

        # Tableaux pour le fit de la différence d'angle
        tps_range = tps[ideb:ifin]
        A_dev_range = angle_deviation[ideb:ifin]
        log_A_dev_range = log_A_dev[ideb:ifin]

        # La stratégie consiste à passer au log pour se ramener à une régression
        # linéaire. Ce passage pose cependabt un problème du point de vue de la théorie
        # de la régression linéaire. Il y a un biais en faveur des petites valeurs de
        # angle_deviation. Le moyen propre d'y remédier est d'ajouter une pondération
        # sous la forme de l'argument 'w=ma.sqrt(A_ecart_plage)' dans l'appel à polyfit.
        # Sources :
        #   - http://mathworld.wolfram.com/LeastSquaresFittingExponential.html
        #   - https://stackoverflow.com/questions/3433486/how-to-do-exponential-and-logarithmic-curve-fitting-in-python-i-found-only-poly
        weights = ma.sqrt(A_dev_range)
        fit_log_A_dev, res, _, _, _ = ma.polyfit(tps_range, log_A_dev_range, 1,
                                                   w=weights, full=True)

        weighted_mean = mean(weights * log_A_dev_range)
        S_res, S_tot = res[0], ma.sum((weights * log_A_dev_range - weighted_mean)**2)
        R2 = 1 - S_res / S_tot

        log_A_dev_fitted = fit_log_A_dev[0] * tps + fit_log_A_dev[1]
        plfit_log_A_dev.set_data(tps_range, log_A_dev_fitted[ideb:ifin])
        plfit_A_dev.set_data(tps[ideb:], exp(log_A_dev_fitted[ideb:]))

        gamma = -fit_log_A_dev[0] * 60  # Unité : h¯¹
        gamma_data = {'ideb':ideb, 'ifin':ifin, 'gamma':gamma, 'R2':R2}
        compute_gamma_tilde()
        
    def compute_gamma_tilde():
        global gamma_data

        # Position des taquets mobiles sur le graphe temps-taille
        xa_taille = select_deb_taille.get_xdata()[0]
        xb_taille = select_fin_taille.get_xdata()[0]
        xdeb_taille = min(xa_taille, xb_taille)
        xfin_taille = max(xa_taille, xb_taille)

        # Indices des extrêmités pour l'interpolation
        if xdeb_taille == tps[0] and xfin_taille == tps[-1]:
            # Interpolation par défaut
            taille_deb, taille_fin = taille_min, taille_max
            ideb_taille, ifin_taille = 0, len(tps) - 1
        else:
            # Extrêmités affinées manuellement
            ideb_taille = find(tps >= xdeb_taille)[0]
            ifin_taille = find(tps >= xfin_taille)[0]
            taille_deb = taille[ideb_taille]
            taille_fin = taille[ifin_taille]

        # Tracé de l'interpolation
        pl_taille_line.set_data([xdeb_taille, xfin_taille], [taille_deb, taille_fin])

        # On veut un Relative Elongation Rate en h¯¹, d'où la multiplication par 60.
        DLDT = 60 * (taille_fin - taille_deb) / (tps[ifin_taille] - tps[ideb_taille])
        RER = DLDT / taille_deb

        gamma = gamma_data['gamma']
        gamma_tilde = gamma / RER

        gamma_data['gamma_tilde'] = gamma_tilde
        gamma_data['RER'] = RER
        gamma_data['ideb_croissance'] = ideb_taille
        gamma_data['ifin_croissance'] = ifin_taille
 
        text_gamma.set_text(r"""$\gamma = %0.4f h^{-1}$"""
                            """\n"""
                            r"""$\tilde{\gamma} = %0.4f$"""
                            """\n"""
                            r"""$\dot{E} = %0.4f h^{-1}$"""
                            """\n"""
                            r"""$R^2 = %0.4f$"""%(gamma, gamma_tilde, RER,
                                                  gamma_data['R2']))

        fig_gamma.canvas.draw_idle()

        # Sauvegarde du gamma_data dans le fichier hdf5
        print('Sauvegarde de gamma_data')
        h5store.save_tige_dict_to_hdf(hdf5file, hdf_tige_id, {'gamma_data': gamma_data})

    def init_fit():
        # Récupération de gamma_data dans le fichier hdf5
        tigeid = get_hdf5_tigeid(hdf5file, cur_tige)
        gamma_data = h5store.get_postprocessing(hdf5file, 'gamma_data',
                                                 tigeid)
        if gamma_data is not None:
            xdeb, xfin = tps[gamma_data['ideb']], tps[gamma_data['ifin']]
            ideb_croissance = gamma_data.get('ideb_croissance', 0)
            ifin_croissance = gamma_data.get('ifin_croissance', -1)
            xdeb_taille, xfin_taille = tps[ideb_croissance], tps[ifin_croissance]
        else:
            # Placement automatique des bornes pour l'ajustement
            try:
                ideb = angle_deviation.argmax() + 2
                if any(angle_deviation [ideb:] <= 0):
                    ifin = ideb + nonzero(angle_deviation[ideb:] <= 0)[0][0] - 3
                else:
                    ifin = -5
                xdeb, xfin = tps[ideb], tps[ifin]
                xdeb_taille, xfin_taille = tps[0], tps[-1]
            except:
                print("""Échec de l'ajustement automatique.\nSélectionnez les bornes
                         manuellement.""")
                ideb, ifin = 0, -1
                xdeb, xfin = tps[ideb], tps[ifin]
        try:
            select_deb.set_xdata((xdeb, xdeb))
            select_fin.set_xdata((xfin, xfin))
            select_deb_taille.set_xdata((xdeb_taille, xdeb_taille))
            select_fin_taille.set_xdata((xfin_taille, xfin_taille))
            fit_gamma()
        except:
            print("Erreur dans l'initiation de l'ajustement.")
            print(xdeb, xfin)

    if tige_id is not None:
        #print(tige_id)
        cur_tige = int(tige_id)

    # Recup de l'id de la tige dans le fichier hdf5
    hdf_tige_id = get_hdf5_tigeid(hdf5file, cur_tige)
    # Le nom de la tige
    tname = h5store.get_tiges_names(hdf5file, hdf_tige_id)
    # Récupération des données du scale_cmpix dans le fichier hdf5
    scale_cmpix = h5store.get_pixelscale(hdf5file)

    # Recup des données utiles
    x, y, s, taille, angle, tip_angle, measure_zone, lines =\
            load_postprocessed_data(hdf5file, hdf_tige_id)
    
    unit = "(pix)"
    if scale_cmpix is not None:
        unit = "(cm)"
        x *= scale_cmpix
        y *= scale_cmpix
        s *= scale_cmpix
        taille *= scale_cmpix

    fig_gamma = mpl.figure('Estimation de gamma sur la tige %s'%str(tname), figsize=(10, 8))

    G = mpl.GridSpec(6, 3, wspace=.7, hspace=1)
    dtps = arange(len(taille))
    if get_photo_datetime.get() and dtphoto != []:
        tps = dtphoto
        #Temps en dt (min)
        tps = array([(t-tps[0]).total_seconds() for t in tps])/60.
        xlabel='Temps (min)'
    else:
        tps = dtps
        xlabel = 'N photos'

    # Affiche les profiles de tige
    gaxProfiles = fig_gamma.add_subplot(G[:,0])
    lcollec = LineCollection(lines, linewidth=(2,), color='gray')
    lcollec.set_array(dtps)
    gaxProfiles.add_collection(lcollec)
    gaxProfiles.set_xlim((x.min(), x.max()))
    gaxProfiles.set_ylim((y.min(), y.max()))
    gaxProfiles.set_xlabel("x - x0 %s"%unit)
    gaxProfiles.set_ylabel("y - y0 %s"%unit)
    gaxProfiles.axis('equal')

    #Affiche les zones de calcul de l'angle moyen
    #colors = cm.jet(linspace(0,1,len(tps)))
    for t in [0]:
        xt = x[t, ~x[t].mask]
        yt = y[t, ~y[t].mask]
        try:
            xlims = [xt[tige_measure_zone[t][0]],
                     xt[tige_measure_zone[t][1]]]
            ylims = [yt[tige_measure_zone[t][0]],
                     yt[tige_measure_zone[t][1]]]
            colortige, = gaxProfiles.plot(xt, yt, 'k', lw=2.5)
            lims, = gaxProfiles.plot(xlims, ylims, 'o', color='m', ms=10)
        except:
            pass

    gaxTaille = fig_gamma.add_subplot(G[4:, 1:])
    gaxAngle = fig_gamma.add_subplot(G[2:4, 1:], sharex=gaxTaille)
    gaxLogAngle = fig_gamma.add_subplot(G[0:2, 1:], sharex=gaxTaille)

    xlims = (tps[0], tps[-1])
    gaxTaille.set_xlim(xlims)
    gaxAngle.set_xlim(xlims)
    gaxLogAngle.set_xlim(xlims)
    gaxAngle.set_ylim((-30, 100))

    graduation = 60   # une graduation par 60 minutes
    gaxTaille.grid(True)
    gaxTaille.xaxis.set_major_locator(MultipleLocator(graduation))
    gaxAngle.grid(True)
    gaxAngle.xaxis.set_major_locator(MultipleLocator(graduation))
    gaxLogAngle.grid(True)
    gaxLogAngle.xaxis.set_major_locator(MultipleLocator(graduation))

    # Les tailles min et max sont resp. le min/max sur les 5 premiers/derniers points.
    taille_min = min(taille[:5])
    taille_max = max(taille[-5:])

    if len(tps) > 1:
        # Tracé de la taille en fonction du temps
        taille_mean = (taille_min + taille_max) / 2
        span = 300
        if scale_cmpix is not None:
            span *= scale_cmpix
        gaxTaille.plot(tps, taille, '+-', color=tiges_colors[cur_tige], lw=2)
        gaxTaille.set_ylim((taille_mean - span/2, taille_mean + span/2))
        gaxTaille.set_ylabel("Taille %s"%unit)

        pl_taille_line, = gaxTaille.plot([], [], 'b', lw=1.5)
        gaxTaille.set_xlabel(xlabel)

        angle = rad2deg(angle)

        if angle_0_360.get():
            angle = convert_angle(angle)
            tip_angle = convert_angle(tip_angle)

        # Il faut soustraire l'angle en début de tige A(s = 0)
        angle_mean = angle.mean(axis=0)   # moyenne temporelle
        angle_mean_s0 = ma.mean(angle_mean[:10])    # moyenne spatiale en début de tige
        angle_deviation = tip_angle - angle_mean_s0   # angle deviation from base to tip

        log_A_dev = log(angle_deviation)
        gaxLogAngle.plot(tps, log_A_dev, '+-', color=tiges_colors[cur_tige], lw=2)
        gaxLogAngle.set_ylabel(r'$\log(A_{bout} - A_{base})$')
        gaxLogAngle.set_xlabel(xlabel)

        gaxAngle.plot(tps, angle_deviation, '+-', color=tiges_colors[cur_tige], lw=2)
        gaxAngle.set_ylabel(r'$A_{bout} - A_{base}$ (deg)')
        gaxAngle.set_xlabel(xlabel)

        # Taquets mobiles pour définir la plage de fit
        try:
            select_deb, = gaxLogAngle.plot([tps[5]] * 2, gaxLogAngle.get_ylim(), 'b',
                                           lw=2, picker=5)
            select_fin, = gaxLogAngle.plot([tps[-5]] * 2, gaxLogAngle.get_ylim(), 'b',
                                           lw=2, picker=5)
        except:
            print('Not enough images for estimation of gamma.')
            select_deb, = gaxLogAngle.plot([tps[0]] * 2, gaxLogAngle.get_ylim(), 'b',
                                           lw=2, picker=5)
            select_fin, = gaxLogAngle.plot([tps[0]] * 2, gaxLogAngle.get_ylim(), 'b',
                                           lw=2, picker=5)

        # Le taux de croissance relatif (Relative Elongation Rate, RER) est calculé par
        # défaut sur toute la durée de l'expérience. Il est possible de définir
        # manuellement une plage plus restreinte avec un second couple de taquets mobiles.
        select_deb_taille, = gaxTaille.plot([tps[0]] * 2, gaxTaille.get_ylim(), 'b',
                                            lw=2, picker=5)
        select_fin_taille, = gaxTaille.plot([tps[-1]] * 2, gaxTaille.get_ylim(), 'b',
                                            lw=2, picker=5)
 
        plfit_A_dev, = gaxAngle.plot([], [], 'b', lw=1.5)
        plfit_log_A_dev, = gaxLogAngle.plot([], [], 'b', lw=1.5)
        dlines = DraggableLines([select_deb, select_fin,
                                 select_deb_taille, select_fin_taille])
        xmin, xmax = gaxProfiles.get_xlim()
        text_gamma = gaxProfiles.text(xmin + (xmax - xmin) / 10,
                                      gaxProfiles.get_ylim()[-1], '')
        init_fit()
    else:
        print("Zarbi. Une seule image.")
        #Si une seul image est traité on montre Angle(f(s)) et Courbure(f(s))
        tsmoothx, tsmoothy, tangle, ts, tW = traite_tige2(
                tiges_data.xc[cur_tige, 0],
                tiges_data.yc[cur_tige, 0],
                tiges_data.diam[cur_tige, 0] / 2.,
                pas=PAS_TRAITEMENT)
        #Recentre tout entre 0 et 2pi (le 0 est vertical et rotation anti-horaire)
        #tangle[tangle<0] += 2*pi
        tangle = rad2deg(tangle)
        if angle_0_360.get():
            tangle = convert_angle(tangle)
        if scale_cmpix == None:
            gaxTaille.plot(ts, tangle, color=tiges_colors[cur_tige], lw=2)
            gaxAngle.plot(ts[:-5], diff(tangle[:-4])/diff(ts[:-4]),
                          color=tiges_colors[cur_tige], lw=2)
            gaxAngle.set_xlabel('Abscisse curviligne, s (pix)')
            gaxAngle.set_ylabel('Courbure (deg/pix)')
        else:
            gaxTaille.plot(ts*scale_cmpix, tangle,
                            color=tiges_colors[cur_tige], lw=2 )
            gaxAngle.plot(ts[:-5]*scale_cmpix,
                          diff(tangle[:-4])/diff(ts[:-4]*scale_cmpix),
                          color=tiges_colors[cur_tige], lw=2 )
            gaxAngle.set_xlabel('Abscisse curviligne, s (cm)')
            gaxAngle.set_ylabel('Courbure (deg/cm)')

        gaxTaille.set_ylabel('Angle (deg)')

    def OnPick(e):
        dlines.on_press(e)

    def OnMotion(e):
        dlines.on_motion(e)

    def OnRelease(e):
        dlines.on_release(e)
        if gaxLogAngle.contains(e)[0]:
            # Ajustement pour trouver gamma puis calcul du RER pour obtenir gamma_tilde
            fit_gamma()
        if gaxTaille.contains(e)[0]:
            # Pas besoin de réestimer gamma, seulement le RER pour obtenir gamma_tilde
            compute_gamma_tilde()

    def on_close(event):
        mpl.close(fig_gamma)   # faut-il changer ça ?

    #Add click event for the figure
    fig_gamma.canvas.mpl_connect('close_event', on_close)
    fig_gamma.canvas.mpl_connect('pick_event', OnPick)
    fig_gamma.canvas.mpl_connect('button_release_event', OnRelease)
    fig_gamma.canvas.mpl_connect('motion_notify_event', OnMotion)

    #Show the figure
    fig_gamma.show()


tktigeid = None
def show_beta(tige_id=None):
    global cur_tige, toptige, tktigeid, toptige
    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False

    def fit_beta(xdeb, xfin):
        #Fonction pour fitter A(t), et L(t) pour calculer b =1/sin(a(t=0)) * Da/dt/Dl/dt * R
        ideb = find(tps>=xdeb)[0]
        ifin = find(tps>=xfin)[0]

        good_tps = tps[ideb:ifin]
        good_A = A[ideb:ifin]
        good_L = tige_taille[ideb:ifin]

        #Need init time tige data
        ti_xc, ti_yc = tiges_data.xc[cur_tige,0], tiges_data.yc[cur_tige,0] #raw tige xc,yc
        dx, dy = diff(ti_xc,1), diff(-ti_yc,1)
        Atotti = ma.arctan2( -dx, dy )

        fitA = ma.polyfit(good_tps, good_A, 1)
        fitL = ma.polyfit(good_tps, good_L, 1)

        xfit = linspace(xdeb, xfin)
        plfitA.set_data(xfit, fitA[0]*xfit+fitA[1])

        if scale_cmpix is None:
            plfitL.set_data(xfit, fitL[0]*xfit+fitL[1] )
        else:
            plfitL.set_data(xfit, scale_cmpix*(fitL[0]*xfit+fitL[1]) )

        figt.canvas.draw_idle()

        DADT = abs(deg2rad(fitA[0]))
        DLDT = fitL[0]
        Ainit = abs(Atotti.mean()) #Angle moyen de la tige au temps 0 (deja en radiant)

        R = tiges_data.diam[cur_tige].mean()/2.
        Runit = R
        DLDTunit = DLDT
        lscale = 'pix'
        if scale_cmpix is None:
            printR = r'$R=%0.2f$ (pix)'%R
        else:
            printR = r'$R=%0.2f$ (cm)'%(R*scale_cmpix)
            Runit *= scale_cmpix
            DLDTunit *= scale_cmpix
            lscale = 'cm'

        Betat = R/sin(Ainit) * (DADT/DLDT)
        print("""R=%0.2f (%s), sin(Ainit)=%0.2f, DADT=%0.3f (rad/min),"""
              """DLDT=%0.3f (%s/min), DADT/DLDT=%0.3f, Betatilde=%0.4f"""%(
                  Runit, lscale, sin(Ainit), DADT, DLDTunit, lscale, DADT/DLDT, Betat))
        textB.set_text(r"""$\tilde{\beta} = %0.4f$"""
                       """\n"""
                       r"""%s"""%(Betat, printR))

        # Sauvegarde des données dans le fichier hdf5

        # Attention pas de / dans les clefs car sinon ça créer un sous
        # groupe dans le fichier hdf5 car '/toto/tata/tutu' veut dire
        # groupe toto puis groupe tata et datatset tutu
        datadict = {"Beta_data":{'ideb':ideb, 'ifin':ifin, 'R':Runit,
                                 'Ainit(rad)':Ainit,'DADT(rad.min-1)':DADT,
                                 'DLDT(lenght unit.min-1)':DLDTunit,
                                 'Betatilde':Betat}}

        try:
            print('Sauvegarde de Beta')
            h5store.save_tige_dict_to_hdf(hdf5file, tige_hdf_id, datadict)
        except Exception as e:
            print('Erreur dans la sauvegarde de Beta:')
            print(e)

        #textB.set_x(xfin)

    def init_fit():
        # Récupération des données dans le fichier hdf5
        Beta_data = h5store.get_postprocessing(hdf5file, "Beta_data",
                                               tige_hdf_id)
        
        if Beta_data is not None:
            xdeb = tps[Beta_data['ideb']]
            xfin = tps[Beta_data['ifin']]
            try:
                fit_beta(xdeb, xfin)
                select_deb.set_xdata((xdeb,xdeb))
                select_fin.set_xdata((xfin,xfin))
            except:
                print('Error in init_fit')
                print(xdeb, xfin)
                xdeb = tps[5]
                xfin = tps[-5]


    if tige_id is not None:
        #print(tige_id)
        cur_tige = int(tige_id)

    # On choppe l'id de la tige dans le fichier hdf5
    tige_hdf_id = get_hdf5_tigeid(hdf5file, cur_tige)
    # Le nom de la tige
    tname = h5store.get_tiges_names(hdf5file, tige_hdf_id)

    # La mise à l'échelle
    scale_cmpix = h5store.get_pixelscale(hdf5file)

    # Récuperation des données dont on a besoin
    tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle, tige_measure_zone,\
            tige_lines = load_postprocessed_data(hdf5file, tige_hdf_id)

    # Création de la figure avec le nom de la tige
    figt = mpl.figure('tige %s'%str(tname), figsize=(10,6))

    G = mpl.GridSpec(4, 3, wspace=.7, hspace=1)

    # Gestion de l'axe du temps (a-t-on des temps ou des numéros d'image)
    dtps = arange(len(tige_taille))
    if get_photo_datetime.get() and dtphoto != []:
        tps = dtphoto
        #Temps en dt (min)
        tps = array([(t-tps[0]).total_seconds() for t in tps])/60.
        xlabel='dt (min)'
    else:
        tps = dtps
        xlabel = 'N photos'

    #A = convert_angle(tiges_angles[cur_tige])
    tax1 = figt.add_subplot(G[:,0])
    lcollec = LineCollection(tige_lines, linewidth=(2,), color='gray')
    lcollec.set_array(dtps)
    tax1.add_collection(lcollec)
    tax1.set_xlim((tige_x.min(), tige_x.max()))
    tax1.set_ylim((tige_y.min(), tige_y.max()))
    tax1.set_xlabel('x-x0 (pix)')
    tax1.set_ylabel('y-y0 (pix)')
    tax1.axis('equal')

    #Affiche les zones de calcul de l'angle moyen
    #colors = cm.jet(linspace(0,1,len(tps)))
    xt = tige_x[0, ~tige_x[0].mask]
    yt = tige_y[0, ~tige_y[0].mask]
    istart = int(tige_measure_zone[0][0])
    istop = int(tige_measure_zone[0][1])

    try:
        xlims = [xt[istart], xt[istop]]
        ylims = [yt[istart], yt[istop]]
        colortige, = tax1.plot(xt, yt, 'k', lw=2.5)
        lims, = tax1.plot(xlims, ylims,'o', color='m', ms=10)
    except Exception as e:
        print('Erreur dans le "plot" de la forme de la tige')
        print(e)
        print(istart, istop)


    # Creation des subplot
    tax2 = figt.add_subplot(G[3:,1:])
    tax3 = figt.add_subplot(G[1:3,1:], sharex=tax2)
    tax4 = figt.add_subplot(G[0,1:], sharex=tax2)
    #Affiche les timeseries Angle au bout et Taille
    if len(tps) > 1:
        #tax2 = figt.add_subplot(G[2:,1:])
        if scale_cmpix is None:
            tax2.plot(tps, tige_taille, '+-',
                      color=tiges_colors[cur_tige], lw=2 )
            tax2.set_ylabel('Taille (pix)')
        else:
            tax2.plot(tps, tige_taille*scale_cmpix, '+-',
                      color=tiges_colors[cur_tige], lw=2 )
            tax2.set_ylabel('Taille (cm)')

        plfitL, = tax2.plot([],[],'m', lw=1.5)
        tax2.set_xlabel(xlabel)
        l1, = tax2.plot([tps[0],tps[0]],tax2.get_ylim(),'k--',lw=1.5)

        #tax3 = figt.add_subplot(G[:2,1:],sharex=tax2)
        if angle_0_360.get():
            A = convert_angle(tige_tip_angle)
        else:
            A = tige_tip_angle

        #A = tiges_angles[tige_id]
        tax3.plot(tps, A, '+-',  color=tiges_colors[cur_tige], lw=2 )
        tax3.set_ylabel('Tip angle (deg)')
        tax3.set_xlabel(xlabel)
        l2, = tax3.plot([tps[0], tps[0]], tax3.get_ylim(), 'k--', lw=1.5)
        try:
            select_deb, = tax4.plot([tps[5]]*2, [0,1],'m', lw=3, picker=5)
            select_fin, = tax4.plot([tps[-5]]*2, [0,1],'m', lw=3, picker=5)
        except:
            print('Not enouth images for estimation of beta')
            select_deb, = tax4.plot([tps[0]]*2, [0,1],'m', lw=3, picker=5)
            select_fin, = tax4.plot([tps[0]]*2, [0,1],'m', lw=3, picker=5)

        plfitA, = tax3.plot([],[], 'm', lw=1.5)
        dlines = DraggableLines([select_deb, select_fin])
        #tax4.set_xticks([])
        tax4.set_yticks([])
        textB = tax4.text(tps[-2], 0.5, '', va='center', ha='right')
        init_fit()
    else:
        #Si une seul image est traité on montre Angle(f(s)) et Courbure(f(s))
        tsmoothx, tsmoothy, tangle, ts, tW = traite_tige2(tiges_data.xc[cur_tige,0], tiges_data.yc[cur_tige,0], 
                                                          tiges_data.diam[cur_tige,0]/2.0, pas=PAS_TRAITEMENT)
        #Recentre tout entre 0 et 2pi (le 0 est verticale et rotation anti-horraire)
        #tangle[tangle<0] += 2*pi
        tangle = rad2deg(tangle)
        if angle_0_360.get():
            tangle = convert_angle(tangle)

        if scale_cmpix is None:
            tax2.plot(ts, tangle, color=tiges_colors[cur_tige], lw=2 )
            tax3.plot(ts[:-5], diff(tangle[:-4])/diff(ts[:-4]),
                      color=tiges_colors[cur_tige], lw=2)
            tax3.set_xlabel('Abscice curviligne, s (pix)')
            tax3.set_ylabel('Courbure (deg/pix)')
        else:
            tax2.plot(ts*scale_cmpix, tangle, color=tiges_colors[cur_tige], lw=2)
            tax3.plot(ts[:-5]*scale_cmpix,
                      diff(tangle[:-4])/diff(ts[:-4]*scale_cmpix),
                      color=tiges_colors[cur_tige], lw=2)
            tax3.set_xlabel('Abscice curviligne, s (cm)')
            tax3.set_ylabel('Courbure (deg/cm)')

        tax2.set_ylabel('Angle (deg)')
        tax4.axis('off')

    def OnPick(e):
        dlines.on_press(e)

    def OnMotion(e):
        dlines.on_motion(e)

    def OnRelease(e):
        dlines.on_release(e)

        if tax4.contains(e)[0]:
            #Update fillbetween_x
            xa = select_deb.get_xdata()[0]
            xb = select_fin.get_xdata()[0]
            xdeb = min(xa,xb)
            xfin = max(xa,xb)
            #print(xdeb, xfin)
            fit_beta(xdeb, xfin)

    def OnClick(event):

        if event.xdata is not None and (tax3.contains(event)[0] or tax2.contains(event)[0]):

            t = int(round(event.xdata))
            #Min distance to clicked point
            t = ((tps - event.xdata)**2).argmin()
            if len(tps) > 1:
                xt = tige_x[t, ~tige_x[t].mask]
                yt = tige_y[t, ~tige_y[t].mask]
                try:
                    xlims = [xt[int(tige_measure_zone[t][0])],
                             xt[int(tige_measure_zone[t][1])]]
                    ylims = [yt[int(tige_measure_zone[t][0])],
                             yt[int(tige_measure_zone[t][1])]]
                    colortige.set_data(xt,yt)
                    lims.set_data(xlims,ylims)
                except Exception as e:
                    print(e)

                l1.set_xdata([tps[t],tps[t]])
                l2.set_xdata([tps[t],tps[t]])

                #redraw figure
                figt.canvas.draw()

                #Change figure on main frame
                plot_image(t, keep_zoom=True)

    def on_close(event):
        global toptige
        # Gestion fermeture de la figure
        try:
            toptige.destroy()
            toptige = None
        except:
            pass

        mpl.close('tige %s'%str(tname))

    #Add click event for the figure
    figt.canvas.mpl_connect('button_press_event', OnClick)
    figt.canvas.mpl_connect('close_event', on_close)
    figt.canvas.mpl_connect('pick_event', OnPick)
    figt.canvas.mpl_connect('button_release_event', OnRelease)
    figt.canvas.mpl_connect('motion_notify_event', OnMotion)

    #Show the figure
    figt.show()


def show_B(tige_id=None):
    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False

    Nimgs = h5store.get_number_of_images(hdf5file)
    get_growth_length(tiges_data, cur_tige, image_debut=0, image_fin=Nimgs-1)
    mpl.gcf().show()


def show_angle_and_curvature(tige_id=None):
    global floatmenuisopen
    # Force la fermeture du menu popup dans tk
    floatmenuisopen = False

    # On choppe l'id de la tige dans le fichier hdf5
    tige_hdf_id = get_hdf5_tigeid(hdf5file, cur_tige)
    # Le nom de la tige
    tname = h5store.get_tiges_names(hdf5file, tige_hdf_id)

    # Récuperation des données dont on a besoin
    _, _, s, _, angles, _, _, lines = load_postprocessed_data(hdf5file, tige_hdf_id)

    # Scaling
    scale_cmpix = h5store.get_pixelscale(hdf5file)
    unit, inv_unit = "(pix)", r"(pix$^{-1}$)"
    nb_averaging_points = 80  # default
    if scale_cmpix is not None:
        unit, inv_unit = "(cm)", r"(cm$^{-1}$)"
        s *= scale_cmpix
        lines *= scale_cmpix
        nb_averaging_points = int(round(CURVATURE_AVERAGING_LENGTH 
                                        / (scale_cmpix * PAS_TRAITEMENT)))

    # Size of the averaging window
    W = int(4 * round(tiges_data.diam[cur_tige].mean() / PAS_TRAITEMENT))

    # Création de la figure avec le nom de la tige
    fig = mpl.figure('tige %s'%str(tname), figsize=(15,6))

    G = mpl.GridSpec(3, 2, wspace=.4, hspace=1)
    axProfile = fig.add_subplot(G[0,:])
    axAngle = fig.add_subplot(G[1,:])
    axCurvature = fig.add_subplot(G[2,:], sharex=axAngle)

    axProfile.set_xlabel(r"$x - x_0$ %s"%unit)
    axProfile.set_ylabel(r"$y - y_0$ %s"%unit)

    axAngle.set_xlabel("Abscisse curviligne %s"%unit)
    axAngle.set_ylabel("Angle")
    axAngle.grid(True)

    axCurvature.set_xlabel("Abscisse curviligne %s"%unit)
    axCurvature.set_ylabel("Courbure %s"%inv_unit)
    axCurvature.grid(True)

    for mark in marks:
        image, name = mark["image"], mark["name"]
        mark_index = mark["intersection_index"]
        time = mark.get("time")
        if time is not None:
            # Time in minutes
            name = "mark " + str(name) + " (t = %imin)"%time
        else:
            # Image number
            name = "mark " + str(name) + " (t = %i)"%image

        s_i, angles_i, lines_i = s[image], angles[image], lines[image]
        x, y = lines_i[:, 0], lines_i[:, 1]

        # Remove non-valid values
        imax = find(angles_i.mask == False).max()
        cutoff = 15  # ça c'est une rustine, et je ne comprends pas le problème profond
        angles_i = angles_i[:imax-cutoff]
        s_i = s_i[:imax-cutoff]
        x = x[:imax-cutoff]
        y = y[:imax-cutoff]

        smooth_angles = moving_avg_cookbook(angles_i, window_len=W)
        smooth_curvatures = gradient(smooth_angles, PAS_TRAITEMENT)
        smooth_angles = rad2deg(smooth_angles)
        if angle_0_360.get():
            angles = convert_angle(angles)
            smooth_angles = convert_angle(smooth_angles)

        l, = axAngle.plot(s_i, smooth_angles, '-', label=name)
        color = l.get_color()
        # Big point where the mark is placed
        axAngle.plot(s_i[mark_index], smooth_angles[mark_index], 'o', color=color, ms=4)

        axCurvature.plot(s_i, smooth_curvatures, '--', color=color, label=name)
        # Big point where the mark is placed
        axCurvature.plot(s_i[mark_index], smooth_curvatures[mark_index],
                         'o', color=color, ms=4)
        # The averaging zone (used for computing mean curvature) as a continuous line
        averaging_zone = slice(mark_index, mark_index+nb_averaging_points)
        axCurvature.plot(s_i[averaging_zone], smooth_curvatures[averaging_zone], '-',
                         color=color)

        profile = mpl.Line2D(x, y)
        profile.set_linestyle("-")
        profile.set_linewidth(1)
        profile.set_color(color)
        axProfile.add_line(profile)
        # Big point where the mark is placed
        xy_mark = mark["intersection_point_from_base"]
        axProfile.plot(xy_mark[0], xy_mark[1], 'o', color=color, ms=4)

        # The averaging zone (used for computing mean curvature) as a thicker line
        averaging_line = mpl.Line2D(x[averaging_zone], y[averaging_zone])
        averaging_line.set_linestyle("-")
        averaging_line.set_linewidth(2)
        averaging_line.set_color(color)
        axProfile.add_line(averaging_line)

    if cur_image not in [mark["image"] for mark in marks]:
        if get_photo_datetime.get() and dtphoto != []:
            time = int((dtphoto[cur_image] - dtphoto[0]).total_seconds() / 60.)
            name = "t = %imin"%time  # time in minutes
        else:
            name = "t = %i"%cur_image  # image number
        s_i, angles_i, lines_i = s[cur_image], angles[cur_image], lines[cur_image]
        x, y = lines_i[:, 0], lines_i[:, 1]
        # Remove non-valid values
        imax = find(angles_i.mask == False).max()
        cutoff = 15  # ça c'est une rustine, et je ne comprends pas le problème profond
        angles_i = angles_i[:imax-cutoff]
        s_i = s_i[:imax-cutoff]
        x = x[:imax-cutoff]
        y = y[:imax-cutoff]
        smooth_angles = moving_avg_cookbook(angles_i, window_len=W)
        smooth_curvatures = gradient(smooth_angles, PAS_TRAITEMENT)
        smooth_angles = rad2deg(smooth_angles)
        if angle_0_360.get():
            angles_i = convert_angle(angles_i)
            smooth_angles = convert_angle(smooth_angles)
        l, = axAngle.plot(s_i, smooth_angles, '-', lw=1, label=name)
        color = l.get_color()
        axCurvature.plot(s_i, smooth_curvatures, '-', color=color, lw=1, label=name)
        profile = mpl.Line2D(x, y)
        profile.set_linestyle("-")
        profile.set_linewidth(1)
        profile.set_color(color)
        axProfile.add_line(profile)

    axProfile.axis('equal')
    axAngle.legend()
    axCurvature.legend()
    fig.show()


def show_curvature_around_mark(mark_number):
    pass



def plot_moyenne():
    """
    Trace l'ensemble des courbes angles/tailles vs temps pour toutes
    les tiges ainsi que la courbe moyenne
    """
    

    if len(base_tiges) > 1:

        # Creation du tableau Pandas pour stocquer les données
        data_out = pd.DataFrame(columns=['tige', 'angle', 'temps',
                                         'taille', 'rayon', 'angle_0_360', 'sequence'])

        # Récupérations des id des tiges dans le fichier h5
        hdf_tiges_id = h5store.get_tiges_indices(hdf5file)
        tiges_names = h5store.get_tiges_names(hdf5file)
        pictures_names = h5store.get_images_names(hdf5file)
        scale_cmpix = h5store.get_pixelscale(hdf5file)
        
        # Récupère le temps
        if get_photo_datetime.get() and dtphoto != []:
            tps = dtphoto
        else:
            tps = arange(len(pictures_names))
            
        # Boucle sur les tiges
        data_tmp = [None] * len(base_tiges)
        for i in range(len(base_tiges)):

            hdfid = hdf_tiges_id[i]
            tige_x, tige_y, tige_s, tige_taille, tige_angle, tige_tip_angle, tige_zone,\
                    _ = load_postprocessed_data(hdf5file, hdfid)
            tige_R = tiges_data.diam[i]/2.0
            tname = tiges_names[i]
                
            data_tmp[i] = pd.DataFrame({'tige': tname, 'angle': tige_tip_angle,
                                     'temps': tps, 'taille': tige_taille,
                                     'rayon': tige_R.mean(1),
                                     'angle_0_360': convert_angle(tige_tip_angle),
                                     'sequence': 0})

        data_out = pd.concat(data_tmp, ignore_index=True)


        # La figure
        legendtige=["tige %s"%str(i) for i in tiges_names]
        fig = mpl.figure(u'Série temporelles avec moyenne',figsize=(10,5))
        G = mpl.GridSpec(2,4)
        ax1 = mpl.subplot(G[0,:3])
        if angle_0_360.get():
            dataa = "angle_0_360"
        else:
            dataa = "angle"


        plot_sequence(data_out, tige_color=tiges_colors, show_lims=False,
                      ydata=dataa, tige_alpha=1.0)
        if not get_photo_datetime.get():
            mpl.xlabel("Number of images")
        mpl.grid()

        mpl.subplot(G[1,:3], sharex=ax1)
        yplot = 'taille'
        if scale_cmpix is not None:
            data_out['taille(cm)'] = data_out['taille'] * scale_cmpix
            yplot = 'taille(cm)'
            
        plot_sequence(data_out, tige_color=tiges_colors, show_lims=False,
                      ydata=yplot, tige_alpha=1)
        ylims = mpl.ylim()
        mpl.ylim(ylims[0]-20, ylims[1]+20)
        if not get_photo_datetime.get():
            mpl.xlabel("Number of images")
        mpl.grid()

        #axl = subplot(G[:,3])
        #print legendtige
        ax1.legend(legendtige+["Moyenne"], bbox_to_anchor=(1.02, 1), loc=2)

        fig.tight_layout()
        fig.show()

    else:
        print(u"Pas de serie temporelle, une seule photo traitée")


def No_output_print(**kwargs):
    pass

def save_tige_idmapper():
    """
    Fonction pour sauvegarder les données de post-processing sur les
    estimation des perceptions et autres

    TODO: A supprimer quand le passage a hdf5 est fini
    """
    print('Save data...')
    
    #Save the tige_id_mapper
    with open(base_dir_path+'tige_id_map.pkl','wb') as f:
        pkl.dump({'tige_id_mapper':tige_id_mapper,
                  'scale_cmpix':scale_cmpix,
                  'L_data': L_data,
                  'growth_data': growth_data,
                  'B_data': B_data,
                  'beta_data': beta_data,
                  'gamma_data': gamma_data,
                  'Tiges_seuil_offset': Tiges_seuil_offset}, f)

#Calcul de la longueur de croissance
GoodL = 0 #Some global variables
Lc = 0
Lcexp = 0
B = 0
Bexp = 0
def get_growth_length(tiges, cur_tige, thresold='auto',
                      image_debut=0, image_fin=None, pas = 0.3):
    """
    Compute the curvature length as described in the AC model of Bastien et al.

    tiges: is the tiges instance
    thresold[auto]: the thresold if computed as 2 times the mean diameter.
    image_debut, donne la position de la première image a afficher dans le fichier h5
    image_fin, donne la position de la dernière image a afficher dans le fichier h5
    """

    # Recup l'id de la tige dans le fichier h5
    hdf_tige_id = get_hdf5_tigeid(hdf5file, cur_tige)

    # Les données enregistrées dans B_data
    B_data = h5store.get_postprocessing(hdf5file, 'B_data', hdf_tige_id)
    # L'échelle si elle a été définie
    scale_cmpix = h5store.get_pixelscale(hdf5file)
    
    if B_data is not None and 'num_img_fit' in B_data:
        cur_tps = B_data['num_img_fit'] #Temps (ou photo) sur laquel on prend la forme finale
    else:
        cur_tps = -1

    def compute_R(model, data):
        #Cf wikipedia Coefficient_of_determination
        sstot = ma.sum( (data - data.mean())**2 )
        #ssreg = ma.sum( (model - data.mean())**2 )
        ssres = ma.sum( (model - data)**2 )

        R = 1 - ssres/sstot
        return R

    def Curve_zone(ds_start, Arad, cur_tps):
        s = integrate_diff_arc_length(sdx, sdy, cur_tps, scale=scale_cmpix)
        Atest = Arad[cur_tps]
        Sc = s[ds_start:] - s[ds_start]
        AA0 = Arad[cur_tps, ds_start:] / Arad[cur_tps, ds_start]
        #Prise en compte des données non masquées
        Sc = Sc[~AA0.mask]
        signal = ma.log(AA0[:len(Sc)])
        pl_A_exp.set_data(Sc, AA0[:len(Sc)])
        pl_A_log.set_data(Sc, signal)

        try:
            ax4.set_xlim(0, Sc.max())
            ax4.set_ylim(AA0.min(), AA0.max())
            ax5.set_xlim(0, Sc.max())
            ax5.set_ylim(signal.min(), signal.max())
        except:
            pass

        return Sc, AA0, signal


    def fit_As(Sc, signal, cur_tps):
        global GoodL, Lc, Lcexp, B, Bexp
        
        min_func = lambda p, x, y: sum( sqrt( (x*p[0] - y)**2 ) )
        min_func_exp = lambda p, x, y: sum( sqrt( (ma.exp(-x/p[0]) - y)**2 ) )
        #p0 = signal.std()/Sc[~signal.mask].std()
        #print(p0)

        opt_params = fmin(min_func, [1.0], args = (Sc[~signal.mask], signal[~signal.mask]))
        opt_params_exp = fmin(min_func_exp, [1.0], args = (Sc[~signal.mask], ma.exp(signal[~signal.mask])))
        #fitA = poly1d( ma.polyfit(Sc, log(AA0), 1) )
        #print(opt_params)
        #print(opt_params_exp)
        #print(fitA)
        Lc = -1/opt_params[0]
        Lgz = Sc.max()
        Si = sinit-sinit[0]
        Lo = Si.max()
        GoodL = min((Lgz,Lo))
        B = GoodL/Lc
        Lcexp = opt_params_exp[0]
        Bexp = GoodL/Lcexp
        if cur_tps == -1:
            print_tps = sdx.shape[0]
        else:
            print_tps = cur_tps

        length_scale='pix'
        if scale_cmpix is not None:
            length_scale = 'cm'

        text_infos.set_text("Img: %i, unit: %s, Lzc=%0.2f, Ltot=%0.2f || fit (A/A0): Lc=%0.2f, B=%0.2f || fit log(A/A0): Lc=%0.2f, B=%0.2f"%(print_tps, length_scale, Lgz, Lo, Lcexp, Bexp, Lc, B))

        xtmp = linspace(0,max(mpl.gca().get_xlim()))
        fit4log.set_data(xtmp, exp(-xtmp/Lc))
        fit4exp.set_data(xtmp, exp(-xtmp/opt_params_exp[0]))

        Rlogexp = compute_R(ma.exp(-Sc[~signal.mask]/Lc), ma.exp(signal[~signal.mask]))
        Rexp = compute_R(ma.exp(-Sc[~signal.mask]/opt_params_exp[0]), ma.exp(signal[~signal.mask]))
        fit4log.set_label(r'$R^2 = %0.3f$'%Rlogexp)
        fit4exp.set_label(r'$R^2 = %0.3f$'%Rexp)
        ax4.legend(loc=0,prop={'size':10})

        xtmp = linspace(0,max(mpl.gca().get_xlim()))
        fit5.set_data(xtmp, -xtmp/Lc)

        Rlog = compute_R(-Sc[~signal.mask]/Lc, signal[~signal.mask])
        fit5.set_label(r'$R^2 = %0.3f$'%Rlog)
        ax5.legend(loc=0,prop={'size':10})


    def OnPick(evt):
        #Connect dragable lines
        dlines.on_press(evt)

    def OnMotion(evt):
        dlines.on_motion(evt)

    def On_close(evt):
        #Do things when close the B windows.

        #Save the data to tige_id_map.pkl
        is_start = find(sinit >= pl_seuil_tps.get_data()[0][0])[0]
        icur_img = int(pl_curv_img.get_data()[1][0])

        #Check if it is possible
        if icur_img >= sdx.shape[0] - 1:
            icur_img = sdx.shape[0] - 1

        unit='pix'
        if scale_cmpix is not None:
            unit = 'cm'

        
        newb_data = {'s0': is_start, 'num_img_fit': icur_img, 'Lgz': GoodL,
                     'Lc (fit Log(A over A0))':Lc, 'Lc (fit exp(A over A0))': Lcexp,
                     'unit': unit, 'B (log)': B, 'B (exp)': Bexp}

        # Sauvegarde dans le fichier h5
        datadict = {'B_data': newb_data}
        h5store.save_tige_dict_to_hdf(hdf5file, hdf_tige_id, datadict)

        print(newb_data)


    def OnRelease(evt):

        dlines.on_release(evt)

        if dlines.changed:
            dlines.changed = False
            #Update final position of both lines
            #pl_seuil_tps.set_xdata([evt.xdata]*2)
            #pl_seuil_tps2.set_xdata([evt.xdata]*2)

            cur_tps = int(pl_curv_img.get_data()[1][0])
            if cur_tps >= sdx.shape[0]:
                cur_tps = -1

            ds_start = find(sinit >= pl_seuil_tps.get_data()[0][0])[0]
            pl_seuil_pts.set_data(tiges.xc[cur_tige,0,ds_start]-imgxmi,
                                  tiges.yc[cur_tige,0,ds_start]-imgymi)

            Sc, AA0, signal = Curve_zone(ds_start, A, cur_tps)
            fit_As(Sc, signal, cur_tps)
            scur = integrate_diff_arc_length(sdx, sdy, cur_tps, scale=scale_cmpix)

            if cur_tps == -1:
                print_tps = sdx.shape[0]-1
            else:
                print_tps = cur_tps

            pl_average.set_data(scur[~A[cur_tps, :].mask],
                                A[cur_tps, ~A[cur_tps, :].mask] - A[cur_tps, 0])
            pl_average.set_label('Img %i'%print_tps)
            ax2.legend(loc=0,prop={'size':10})
            pl_photo_cur_tige.set_data(tiges.xc[cur_tige,cur_tps]-imgxmi,
                                       tiges.yc[cur_tige,cur_tps]-imgymi)
            fig.canvas.draw()

    #Need init time tige data
    ti_xc, ti_yc = tiges.xc[cur_tige,0], tiges.yc[cur_tige,0] #raw tige xc,yc

    #Need last time tige data
    tf_xc, tf_yc = tiges.xc[cur_tige,-1], tiges.yc[cur_tige,-1]

    xmax = max((ti_xc.max(), tf_xc.max()))
    xmin = min((ti_xc.min(), tf_xc.min()))
    ymax = max((ti_yc.max(), tf_yc.max()))
    ymin = min((ti_yc.min(), tf_yc.min()))

    imgxma = int(xmax+0.02*xmax)
    imgxmi = int(xmin-0.02*xmin)
    imgyma = int(ymax+0.02*ymax)
    imgymi = int(ymin-0.02*ymin)

    fig = mpl.figure('B for organ %i'%(cur_tige), figsize=(12,10))

    G = mpl.GridSpec(3,4)
    ax1 = mpl.subplot(G[:2,2:])

    tmpi = h5store.open_hdf5_image(hdf5file, image_debut, 0)
    imgi = tmpi[imgymi:imgyma, imgxmi:imgxma]
    ax1.imshow(imgi, 'gray')

    if image_fin is not None:
        tmpf = h5store.open_hdf5_image(hdf5file, image_fin, 0)
        imgf = tmpf[imgymi:imgyma, imgxmi:imgxma]
        ax1.imshow(imgf, 'gray', alpha=0.5)

    ax1.plot(tiges.xc[cur_tige,0]-imgxmi, tiges.yc[cur_tige,0]-imgymi, 'g-', lw=2)
    pl_photo_cur_tige, = ax1.plot(tiges.xc[cur_tige,cur_tps]-imgxmi,
                                  tiges.yc[cur_tige,cur_tps]-imgymi, 'm--', lw=2)
    ax1.axis('equal')
    ax1.axis('off')

    # Calcul du spatio-temporel
    sdx, sdy = get_differential_arc_length(tiges, cur_tige, cutoff=5, pas=pas)

    Arad = ma.arctan2(-sdx, sdy)
    A = rad2deg(Arad)

    sinit = integrate_diff_arc_length(sdx, sdy, 0, scale=scale_cmpix)
    sfinal = integrate_diff_arc_length(sdx, sdy, -1, scale=scale_cmpix)
    scur = integrate_diff_arc_length(sdx, sdy, cur_tps, scale=scale_cmpix)

    lscale = 'pix'
    if scale_cmpix is not None:
        lscale = 'cm'

    ax2 = mpl.subplot(G[0,:2])
    if cur_tps == -1:
        print_tps = sdx.shape[0] - 1
    else:
        print_tps = cur_tps

    ax2.plot(scur[~A[-1,:].mask], A[-1,~A[-1,:].mask]-A[-1,0], 'gray', label='Last')
    pl_average, = ax2.plot(scur, A[cur_tps,:]-A[cur_tps,0], 'm', label='Img %i'%print_tps)
    pl_first, = ax2.plot(sinit, A[0,:]-A[0,0], 'g', label='First')
    seuil = (A[0,:len(A[0][~A[0].mask])/2]-A[0,0]).mean()
    xlims = ax2.get_xlim()
    pl_seuil_A, = ax2.plot(xlims,[seuil]*2, 'r--')
    mpl.xlabel('s (%s)'%lscale)
    mpl.ylabel('Angle A-A(s=0) (deg)')

    #Find intersection with an offset
    if B_data is not None and 's0' in B_data:
        ds_start = B_data['s0']
    else:
        try:
            ds_start = len(A.mean(0)) - find( abs( (A.mean(0)-A.mean(0)[0]) - seuil )[::-1] < 5.0 )[0]
        except:
            ds_start = 0

    #check if the value is possible otherwise put the value to the half of s
    if ds_start >= len(sinit[~sinit.mask]):
        ds_start = int(len(sinit[~sinit.mask])/2)

    pl_seuil_tps, = ax2.plot([sinit[ds_start]]*2, ax2.get_ylim(), 'k--', picker=5)
    pl_seuil_pts, = ax1.plot(tiges.xc[cur_tige,0,ds_start]-imgxmi, tiges.yc[cur_tige,0,ds_start]-imgymi, 'ro', ms=12)
    ax2.legend(loc=0,prop={'size':10})

    ax3 = mpl.subplot(G[1,:2], sharex=ax2)
    #print(sfinal, type(sfinal), sfinal.shape)
    #print(dx.shape[0])
    colorm = ax3.pcolormesh(sfinal[~sfinal.mask], arange(sdx.shape[0]), A[:,~sfinal.mask])
    ax3.set_ylim(0, sdx.shape[0])
    cbar = mpl.colorbar(colorm, use_gridspec=True, pad=0.01)
    cbar.ax.tick_params(labelsize=10)
    pl_seuil_tps2, = ax3.plot([sinit[ds_start]]*2, ax3.get_ylim(), 'k--', picker=5)
    if cur_tps == -1:
        tmpy = sdx.shape[0] - 1
    else:
        tmpy = cur_tps

    pl_curv_img, = ax3.plot(ax3.get_xlim(), [tmpy]*2, 'm--', picker=5)
    mpl.ylabel('Num Photo')
    mpl.xlabel('s (%s)'%lscale)

    #Fit sur le log(A/A0)
    ax4 = mpl.subplot(G[2,:2])
    pl_A_exp,= ax4.plot([], [], 'o')
    fit4exp, = ax4.plot([], [], 'r', lw=2, label='R')
    fit4log, = ax4.plot([], [], 'g--', lw=2, label='R')
    mpl.ylabel('A/A0')
    mpl.xlabel('Sc (%s)'%lscale)

    ax5 = mpl.subplot(G[2,2:])
    pl_A_log, = ax5.plot([], [], 'o')
    fit5, = ax5.plot([], [], 'g', lw=2, label='R')
    mpl.ylabel('log(A/A0)')
    mpl.xlabel('Sc (%s)'%lscale)

    text_infos = mpl.figtext(.5,0.01,'', fontsize=11, ha='center', color='Red')
    #Plot the growth zone (i.e. the one that curve)
    Sc, AA0, signal = Curve_zone(ds_start, A, cur_tps)
    fit_As(Sc, signal, cur_tps)

    dlines = DraggableLines([pl_seuil_tps,pl_seuil_tps2, pl_curv_img],
                            linked=[pl_seuil_tps,pl_seuil_tps2])
    fig.canvas.mpl_connect('pick_event', OnPick)
    fig.canvas.mpl_connect('button_release_event', OnRelease)
    fig.canvas.mpl_connect('motion_notify_event', OnMotion)
    fig.canvas.mpl_connect('close_event', On_close)

    mpl.tight_layout()


def measure_pixels():
    global add_dist_draw, dist_measure_pts, plt_measure
    #Function to measure the pixel by drawing two points
    if not add_dist_draw:
        add_dist_draw = True
        dist_measure_pts = [] #empty points list to store them
        try:
            plt_measure.set_data([],[])
            canvas.draw()
        except:
            pass


def update_scale_pxcm():
    global pixel_distance, cm_distance

    done = False
    try:
        px = float(pixel_distance.get())
        cm = float(cm_distance.get())
        print("scale %0.4f cm/pix"%(cm/px))
        scale_cmpix = cm/px
        done = True
    except:
        print('Error in scale')
        scale_cmpix = None #reset scale to none

    if done:
        pixel_distance.delete(0, Tk.END)
        cm_distance.delete(0, Tk.END)
        pixel_distance.insert(0, '1.0')
        cm_distance.insert(0, '%0.4f'%scale_cmpix)

        #On sauvegarde dans le fichier h5
        h5store.save_pixelscale(hdf5file, scale_cmpix)

        #On efface le trait sur la figure
        try:
            plt_measure.set_data([],[])
            canvas.draw()
        except:
            pass

def pixel_calibration():
    #Function to calibrate pixel->cm
    global pixel_distance, cm_distance

    def update_cm_distance(sv):
        #new_val = sv.get()
        update_scale_pxcm()

    #Ajout d'une boite tk pour l'export
    topcal = Tk.Toplevel(master=root)
    topcal.title("Calibration pix->cm")

    #Case pour changer nom de la tige
    calframe = Frame(topcal)
    pixel_distance = Entry(calframe, width=10)

    #Récupère l'échelle dans le fichier h5
    scale_cmpix = h5store.get_pixelscale(hdf5file)

    if scale_cmpix is not None:
        pixel_distance.insert(0, str('1.0'))

    cm_distance = Entry(calframe, width=10)
    if scale_cmpix is not None:
        cm_distance.insert(0, str('%0.4f'%scale_cmpix))

    Tk.Label(calframe, text='pixel:').pack()
    pixel_distance.pack()
    Tk.Label(calframe, text='cm:').pack()
    cm_distance.pack()
    calframe.pack()

    calbutton_calibration = Button(master=topcal, text='Measure distance',
                                   command=measure_pixels)
    calbutton_calibration.pack(fill=Tk.X)

    calbutton_updatecalibration = Button(master=topcal, text='Update scale',
                                         command=update_scale_pxcm)
    calbutton_updatecalibration.pack(fill=Tk.X)


def trouve_dict_subkeys(input_dict):
    """"
    Fonction pour trouver les clefs d'un dictionnaire contenu dans un autre dictionnaire.

    data = {"0": {"a":0,"b":1},
            "1": {"a": 10, "b": 12}}

    La fonction retourne ["a", "b"] ou [] si les sous dictionnaires sont vides
    """

    dict_keys = []
    for key in list(input_dict):
        if input_dict[key] is not None:
            dict_keys = input_dict[key].keys()
            break

    return dict_keys

def _export_tige_id_mapper_to_csv():
    """
    Fonction pour exporter les données de phénotypage des tiges/racines 
    Beta et Gamma etc...
    """

    proposed_filename = "Phenotype_gravi_proprio.csv"
    outfileName = tkFileDialog.asksaveasfilename(parent=root,
                                                  filetypes=[("Comma Separated Value, csv","*.csv")],
                                                  title=u"Export des données de phénotypage",
                                                  initialfile=proposed_filename,
                                                  initialdir=base_dir_path)

    if len(outfileName) > 0:

        # On récupère les données dans le fichier hdf5
        L_data = h5store.get_postprocessing(hdf5file, 'L_data')
        G_data = h5store.get_postprocessing(hdf5file, 'G_data')
        B_data = h5store.get_postprocessing(hdf5file, 'B_data')
        Beta_data = h5store.get_postprocessing(hdf5file, 'Beta_data')
        gamma_data = h5store.get_postprocessing(hdf5file, 'gamma_data')
        tiges_names = h5store.get_tiges_names(hdf5file)
        hdf_tiges_id = h5store.get_tiges_indices(hdf5file)

        # Il faut trouver les clés des données standards pour chaque dico
        L_keys = trouve_dict_subkeys(L_data)
        G_keys = trouve_dict_subkeys(G_data)
        B_keys = trouve_dict_subkeys(B_data)
        Beta_keys = trouve_dict_subkeys(Beta_data)
        gamma_keys = trouve_dict_subkeys(gamma_data)

        scale_cmpix = h5store.get_pixelscale(hdf5file)

        ntiges = len(base_tiges)
        output = pd.DataFrame()
        try:
            for i in range(ntiges):
                tmp_out = {}
                tmp_out['scale (cm/pix)'] = scale_cmpix
                tmp_out['id_tige'] = hdf_tiges_id[i]
                tmp_out['tige_name'] = tiges_names[i]

                hdf_id = hdf_tiges_id[i]

                if hdf_id in L_data:
                    for key in L_keys:
                        if L_data[hdf_id] is None:
                            tmp_out["L_%s" % key] = None
                        else:
                            tmp_out["L_%s" % key] = L_data[hdf_id][key]

                if hdf_id in G_data:
                    for key in G_keys:
                        if G_data[hdf_id] is None:
                            tmp_out["G_%s" % key] = None
                        else:
                            tmp_out["G_%s" % key] = G_data[hdf_id][key]

                if hdf_id in B_data:
                    for key in B_keys:
                        if B_data[hdf_id] is None:
                            tmp_out["B_%s" % key] = None
                        else:
                            tmp_out["B_%s" % key] = B_data[hdf_id][key]

                if hdf_id in Beta_data:
                    for key in Beta_keys:
                        if Beta_data[hdf_id] is None:
                            tmp_out["Beta_%s" % key] = None
                        else:
                            tmp_out["Beta_%s" % key] = Beta_data[hdf_id][key]

                if hdf_id in gamma_data:
                    for key in gamma_keys:
                        if gamma_data[hdf_id] is None:
                            tmp_out["gamma_%s" % key] = None
                        else:
                            tmp_out["gamma_%s" % key] = gamma_data[hdf_id][key]

                output = output.append(tmp_out, ignore_index=True)
        except Exception as e:
                print(u"Error dans l'export des données\nError (tige %i): %s"%(i, e))

        print(u"Saved to %s"%outfileName)
        output.to_csv(outfileName, index=False)

###############################################################################

################################ Main windows #################################
if __name__ == '__main__':

    root = Tk.Tk()
    root.style = Style()
    root.style.theme_use("clam")
    root.wm_title("RootStemExtractor -- version:%s" % (__version__))
    print("RootStemExtractor -- version:%s" % (__version__))
    
    #TOP MENU BAR
    menubar = Tk.Menu(root)

    # Export menu
    exportmenu = Tk.Menu(menubar, tearoff=0)
    exportmenu.add_command(label=u"Série temporelle moyenne", command=_export_mean_to_csv)
    exportmenu.add_command(label=u"Séries temporelles par tiges", command=_export_meandata_for_each_tiges)
    exportmenu.add_command(label=u"Séries temporelles globales [A(t,s=tip), L(t)]", command=_export_to_csv)
    exportmenu.add_command(label=u"Séries temporelles globales + squelette", command=_export_xytemps_to_csv)
    exportmenu.add_command(label=u"Phénotype (graviception, proprioception)", command=_export_tige_id_mapper_to_csv)
    menubar.add_cascade(label="Exporter", menu=exportmenu)

    #Plot menu
    plotmenu = Tk.Menu(menubar, tearoff=0)
    plotmenu.add_command(label=u"Série temporelles", command=plot_moyenne)
    menubar.add_cascade(label="Figures", menu=plotmenu)

    #Options menu
    options_menu = Tk.Menu(menubar)
    #Pour chercher le temps dans les données EXIFS des images
    get_photo_datetime = Tk.BooleanVar()
    get_photo_datetime.set(True)
    options_menu.add_checkbutton(label="Extract photo time", onvalue=True, offvalue=False, variable=get_photo_datetime)
    angle_0_360 = Tk.BooleanVar()
    angle_0_360.set(False)
    options_menu.add_checkbutton(label="Angle modulo 360 (0->360)", onvalue=True, offvalue=False, variable=angle_0_360)
    #check_black = Tk.BooleanVar()
    #check_black.set(False)
    #options_menu.add_checkbutton(label="Photos noires (<5Mo)", onvalue=True, offvalue=False, variable=check_black)
    # options_menu.add_command(label=u"Test detection", command=test_detection) # TODO: BUG WITH THREAD
    options_menu.add_command(label=u"Calibration (pix/cm)", command=pixel_calibration)
    #TODO: Pour trier ou non les photos
    #sort_photo_num = Tk.BooleanVar()
    #sort_photo_num.set(True)
    #options_menu.add_checkbutton(label="Sort pictures", onvalue=True, offvalue=False, variable=sort_photo_num)

    menubar.add_cascade(label='Options', menu=options_menu)

    #Display the menu
    root.config(menu=menubar)
    root.columnconfigure(1, weight=1, minsize=600)
    root.rowconfigure(1, weight=1)
    #Floating menu (pour afficher des infos pour une tige)
    floatmenu = Tk.Menu(root, tearoff=0)
    #floatmenu.add_command(label="Inverser la base", command=_reverse_tige)
    floatmenu.add_command(label="Réglages", command=show_tige_options)
    floatmenu.add_command(label="Séries temporelles", command=show_one_tige)
    floatmenu.add_command(label="Angles et courbures", command=show_angle_and_curvature)
    floatmenu.add_command(label="Obtenir la longueur de croissance",
                          command=show_growth_length)
    floatmenu.add_command(label="Obtenir le taux de croissance", command=show_growth_rate)
    floatmenu.add_command(label="Obtenir gamma", command=show_gamma)
    floatmenu.add_command(label="Obtenir beta", command=show_beta)
    floatmenu.add_command(label="Obtenir B", command=show_B)
    floatmenu.add_command(label="Supprimer la base", command=remove_tige)
    floatmenuisopen = False


    def popup(tige_id):
        global floatmenuisopen, cur_tige
         # display the popup menu
        cur_tige = tige_id

        try:
            floatmenu.tk_popup(int(root.winfo_pointerx()), int(root.winfo_pointery()))
            floatmenuisopen = True
        finally:
            # make sure to release the grab (Tk 8.0a1 only)
            floatmenu.grab_release()
            #pass


    #BOTTOM MENU BAR
    buttonFrame = Frame(master=root)
    #buttonFrame.pack(side=Tk.BOTTOM)
    buttonFrame.grid(row=0, column=0, sticky=Tk.W)
    button_traiter = Button(master=buttonFrame, text='Traiter', command=launch_process, state=Tk.DISABLED)
    button_listimages = Button(master=buttonFrame, text="Liste d'images", command=show_image_list, state=Tk.DISABLED)
    button_addtige = Button(master=buttonFrame, text='Ajouter une base', command=_addtige, state=Tk.DISABLED)
    button_suppr_all_tiges = Button(master=buttonFrame, text='Supprimer les bases',
                                   command=_suppr_all_tiges, state=Tk.DISABLED)
    button_addmark = Button(master=buttonFrame, text='Ajouter une marque',
                            command=_addmark, state=Tk.DISABLED)
    button_suppr_all_marks = Button(master=buttonFrame, text='Supprimer les marques',
                                   command=_suppr_all_marks, state=Tk.DISABLED)
    button_ouvrir = Button(master=buttonFrame, text='Ouvrir', command=_open_files)
    prog_bar = Progressbar(master=root, mode='determinate')
    #Ajout d'un bouton export to csv
    #button_export = Tk.Button(master=buttonFrame, text=u'Exporter série vers (csv)', command=_export_to_csv, state=Tk.DISABLED)

    button_ouvrir.grid(row=0, column=0)
    button_listimages.grid(row=0, column=1)
    button_addtige.grid(row=0, column=2)
    button_suppr_all_tiges.grid(row=0, column=3)
    button_traiter.grid(row=0, column=4)
    button_addmark.grid(row=0, column=5)
    button_suppr_all_marks.grid(row=0, column=6)
    prog_bar.grid(row=2, columnspan=2, sticky=Tk.E+Tk.W)
    
    #button_export.pack(side=Tk.LEFT)
    #figsize=(10,8)
    fig = mpl.figure()
    ax = fig.add_subplot(111)
    
    # a tk.DrawingArea
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.show()
    #canvas.get_tk_widget().pack(side=Tk.BOTTOM, fill=Tk.BOTH, expand=1)
    canvas.get_tk_widget().grid(row=1, columnspan=2, sticky=Tk.W+Tk.E+Tk.N+Tk.S)
    tbar_frame = Tk.Frame(root)
    tbar_frame.grid(row=0, column=1, sticky="ew")
    toolbar = NavigationToolbar2TkAgg(canvas, tbar_frame)
    toolbar.update()
    #canvas._tkcanvas.pack(side=Tk.BOTTOM, fill=Tk.BOTH, expand=1)

    #On affiche la première image
    plot_image(cur_image)
    canvas._tkcanvas.config(cursor='cross')
    
    def on_key_event(event):
        global nbclick, add_tige, add_mark
        print(u'you pressed %s'%event.key)
        key_press_handler(event, canvas, toolbar)

        if event.key == '+':
            add_tige = True
            nbclick = 0

        if event.key == 'right':
            if cur_image + 1 < len(h5store.get_images_names(hdf5file)):
                plot_image(cur_image + 1, keep_zoom=True)

        if event.key == 'left':
            if cur_image > 1:
                plot_image(cur_image - 1, keep_zoom=True)

        if event.key == 'escape':
            
            # Cancel add_tige
            if add_tige:
                add_tige = False
                if nbclick == 1:
                    nbclick = 0
                    base_tiges.pop(-1)
                plot_image(cur_image, keep_zoom=True)
                change_button_state()
            
            # Cancel add_mark
            elif add_mark:
                add_mark = False
                if nbclick == 1:
                    nbclick = 0
                    marks.pop(-1)
                plot_image(cur_image, keep_zoom=True)
                change_button_state()

    def onClick(event):
        global base_tiges, marks, nbclick, add_tige, add_mark
        global floatmenuisopen
        global plt_measure, add_dist_draw, dist_measure_pts, pixel_distance, used_scale
        #print event

        # Restore focus on the current canvas
        canvas.get_tk_widget().focus_force()

        if event.button == 1:
            # Manage how to add a tige
            if add_tige:
                x, y = event.xdata, event.ydata
                if x != None and y != None:
                    # On récupère la résolution de l'image affiché
                    scale = used_scale
                    xyscale = [x*scale, y*scale]
                    if nbclick == 0:
                        base_tiges.append([xyscale])
                        nbclick += 1
                        ax.plot(x, y, 'r+')
                        canvas.draw()
                    else:
                        base_tiges[-1].append(xyscale)
                        nbclick = 0
                        add_tige = False

                        # Création de la tige dans le fichier hdf5.
                        # On crée un id qui est plus grand que l'id max
                        # qui se trouve déjà dans le fichier hdf5.
                        tiges_ids = h5store.get_tiges_indices(hdf5file)
                        print('ids dans le fichier hdf5' + str(tiges_ids))
                        if tiges_ids == []:
                            # c'est la première base
                            new_tige_id = 0
                        else:
                            # On ajoute 1 au max
                            new_tige_id = max(tiges_ids) + 1

                        print('nouvel id pour la tige dans hdf' + str(new_tige_id))
                        h5store.create_tige_in_hdf(hdf5file, new_tige_id)

                        # Besoin de sauvegarder les points de base de la tige
                        h5store.save_base_tige(hdf5file, new_tige_id, base_tiges[-1])

                        # Besoin de crée un nom pour la tige (ancien
                        # role du tige_id_mapper). On lui donne le nom
                        # qui correspond a son tige_id
                        h5store.save_tige_name(hdf5file, new_tige_id, str(new_tige_id))

                        # On recharge les données des tiges dans le GUI
                        load_hdf5_tiges(hdf5file, display_message=False)

                        # Tracé des bases de tiges
                        plot_basetiges(force_redraw=True)

                    change_button_state()

            elif add_mark:
                x, y = event.xdata, event.ydata
                if x != None and y != None:
                    # On récupère la résolution de l'image affiché
                    scale = used_scale
                    xy_scaled = scale * array([x, y])
                    if nbclick == 0:
                        mark = {"name": len(marks) + 1,
                                "image": cur_image,
                                "start": xy_scaled}
                        if get_photo_datetime.get() and dtphoto != []:
                            # Time in minutes
                            t = int((dtphoto[cur_image] - dtphoto[0]).total_seconds()
                                    / 60.)
                            mark["time"] = t
                        marks.append(mark)
                        nbclick += 1
                        ax.plot(x, y, 'b+')
                        canvas.draw()
                    else:
                        mark = marks[-1]
                        mark["end"] = xy_scaled
                        if not find_mark_tige_intersection(mark):
                            marks.pop()
                        nbclick = 0
                        add_mark = False

                        # Création de la marque dans le fichier hdf5.
                        # On crée un id qui est plus grand que l'id max
                        # qui se trouve déjà dans le fichier hdf5.
#                         tiges_ids = h5store.get_tiges_indices(hdf5file)
#                         print('ids dans le fichier hdf5' + str(tiges_ids))
#                         if tiges_ids == []:
#                             # c'est la première base
#                             new_tige_id = 0
#                         else:
#                             # On ajoute 1 au max
#                             new_tige_id = max(tiges_ids) + 1
# 
#                         print('nouvel id pour la tige dans hdf' + str(new_tige_id))
#                         h5store.create_tige_in_hdf(hdf5file, new_tige_id)
# 
#                         # Besoin de sauvegarder les points de base de la tige
#                         h5store.save_base_tige(hdf5file, new_tige_id,
#                                                base_tiges[-1])
#                         
#                         # Besoin de crée un nom pour la tige (ancien
#                         # role du tige_id_mapper). On lui donne le nom
#                         # qui correspond a son tige_id
#                         h5store.save_tige_name(hdf5file,
#                                                new_tige_id,
#                                                str(new_tige_id))

                        # On recharge les données des tiges dans le GUI
#                         load_hdf5_tiges(hdf5file, display_mpl_message=False)

                        # Tracé des marques
                        plot_marks(force_redraw=True)

                    change_button_state()

            if add_dist_draw:
                if dist_measure_pts == []:
                    plt_measure, = ax.plot(event.xdata,event.ydata, 'yo-',
                                           label='measure', zorder=10)
                    dist_measure_pts += [event.xdata, event.ydata]
                    canvas.draw_idle()
                else:
                    plt_measure.set_data((dist_measure_pts[0], event.xdata),
                                         (dist_measure_pts[1], event.ydata))
                    canvas.draw_idle()
                    if pixel_distance != None:
                        tmpd = sqrt((dist_measure_pts[0] - event.xdata)**2
                                    + (dist_measure_pts[1] - event.ydata)**2)
                        pixel_distance.delete(0, Tk.END)
                        pixel_distance.insert(0, str('%0.2f'%tmpd))

                    dist_measure_pts = []
                    add_dist_draw = False

            #Close floatmenu
            if floatmenuisopen:
                floatmenu.unpost()
                floatmenuisopen = False

        if event.button == 3:
            
            # Cancel add_tige
            if add_tige:
                add_tige = False
                if nbclick == 1:
                    nbclick = 0
                    base_tiges.pop(-1)
                plot_image(cur_image, keep_zoom=True, force_clear=False)
                change_button_state()

            # Cancel add_mark
            elif add_mark:
                add_mark = False
                if nbclick == 1:
                    nbclick = 0
                    marks.pop(-1)
                plot_image(cur_image, keep_zoom=True, force_clear=False)
                change_button_state()


    def onPick(event):
        
        if isinstance(event.artist, mpl.Line2D):
            #print event.mouseevent
            thisline = event.artist
            label = thisline.get_label()
            
            # Besoin de savoir si c'est la base ou la tige qui a été pickée
            # pour éviter les ouvertures à répétition de la même fenêtre.
            # Si c'est une marque, on arrête tout.

            if 'mark_' in label:
                line_type = "mark"
            elif 'base_' in label:
                line_type = "base"
                label = label.replace('base_','')
            else:
                line_type = "tige"

            if line_type == "base" or line_type == "tige":
                tige_id = int(label)
                tige_id_hdf = get_hdf5_tigeid(hdf5file, tige_id)
                try:
                    print(u'Selection de la tige %s' % tiges_names[tige_id])
                    print(u'Enregistrée dans le fichier hdf sous tige%i ' % tige_id_hdf)
                    print(u'Position dans la liste du gui %i' % tige_id)
                except:
                    print(u'Selection de la tige %i du gui'%(tige_id))
                    print(u'Enregistrée sous le nom tige%i dans le fichier hdf' % tige_id_hdf)

            if event.mouseevent.button == 1:
                if line_type == "tige":
                    print('run show tige')
                    show_one_tige(tige_id=tige_id)
                elif line_type == "mark":
                    mark_number = int(label.split("_")[-1])
                    show_curvature_around_mark(mark_number)
                
            if event.mouseevent.button == 3:
                if not floatmenuisopen and (line_type == "tige" or line_type == "base"):
                    print('open float menu')
                    popup(tige_id)


    def onmousemove(evt):
        """
        Fonction déclancher à chaque mouvement de la souris dans le
        canvas matplotlib
        """
        # print(toolbar._active)
        if toolbar._active == 'PAN':
            canvas._tkcanvas.config(cursor='hand2')

        if toolbar._active == 'ZOOM':
            canvas._tkcanvas.config(cursor='sizing')

        if toolbar._active is None:
            if add_tige:
                canvas._tkcanvas.config(cursor='crosshair')
            else:
                canvas._tkcanvas.config(cursor='arrow')
        #print(cursors.POINTER)
        
    # Connxion de fonctions retours au canvas matplotlib
    cidkey = canvas.mpl_connect('key_press_event', on_key_event)
    canvas.mpl_connect('button_press_event', onClick)
    canvas.mpl_connect('pick_event', onPick)
    canvas.mpl_connect("motion_notify_event", onmousemove)
    
    def onclose():
        root.destroy()
        mpl.close('all')
        #sys.exit(0)

    root.protocol('WM_DELETE_WINDOW', onclose)


    root.mainloop()

