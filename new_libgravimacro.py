# -*- coding: utf-8 -*-
"""
Portagee de la detection de tige de Olivier (en matlab) vers python

Regroupe les differentes fonctions pour le traitements des images de la manip
du gravitron.

Version: 3.1
Date: 19/04/2018

Modif
-----
13/10/2016 Hugo: Clean the file libgravimacro to only keep one method and usefull functions

"""

#try:
    # for speeding up image loading
#    import cv2
#    _iscv2 = True
#except:
    # print('OpenCv is not installed, image loading will be slower')
#    _iscv2 = False

# It looks like our OpenCV code does not work anylonger
_iscv2 = False

from math import factorial
import numpy
from numpy import (array, asarray, arange, linspace, ones, ones_like, uint8, ma,
                   zeros, zeros_like, flatnonzero, concatenate, insert,
                   diff, append, convolve, gradient, sign, vstack, hstack,
                   sin, cos, tan, arctan2, rad2deg, deg2rad, pi,
                   sqrt, log, exp, std, cumsum, nan, isnan, nanmax,
                   searchsorted)
from numpy.linalg import pinv

from pylab import where
from scipy.stats import circmean  # for correct means of angular values
from scipy import ndimage
from scipy import signal
from scipy import interpolate
from scipy.interpolate import make_smoothing_spline
import matplotlib.pyplot as plt

import glob
import time
import os

try:
    from IPython.display import HTML, Javascript, display, clear_output

    cfg = get_ipython().config
    if 'InteractiveShell' in cfg:
        _isnotebook = False
    else:
        _isnotebook = True
except:
    _isnotebook = False

import multiprocessing
import multiprocessing.queues

from skimage.exposure import (adjust_sigmoid)
from skimage.morphology import disk
try:
    from PIL import Image as pilimage
except:
    import Image as pilimage

import datetime
import re
import interekt_hdf5_store as h5store
from interekt_hdf5_store import TigesManager, get_image_datetime

import traceback
# Regexp pour trouver des nombres dans une ligne de texte
finddigits = re.compile(r'\d+?')


class Image():
    """
    Class pour gerer la façon dont on ouvre les image, elle permet
    de réunir opencv ou PIL avec les même méthodes pour ouvrir les
    images lors du traitement

    Paramètres:
    - fname: le nom de l'image a ouvrir ou son adresse dans le fichier hdf5
    - use_bw: doit on utilise du noir et blanc
    - color_transform: doit on changer l'espace des couleurs, utiliser par opencv (expl: cv2.COLOR_BGR2RGB)
    - color_band: doit utiliser une bande (R->0,G->1,B->2) particulière lors de l'ouverture
    - maxwidth: on donne la taille max de l'image, si plus grande elle est réduite
    - h5file: si on utilise le hdf5, c'est le nom du fichier qui contient les images

    Expl avec param par defaut
    Image_reader().load( name )

        Option

            band

            color_converter:

            cv2.COLOR_BGR2LAB


    """

    def __init__(self, fname=None, use_bw=False, color_transform=None,
                 color_band=None, maxwidth=None, h5file=None):

        self.data = None
        self.use_bw = use_bw
        self.color_transform = color_transform
        self.color_band = color_band
        self.maxwidth = maxwidth
        self.ratio = 1.0
        self.orientation = 1
        self.h5file = h5file

        # Check if cv2 is loaded to open images
        if _iscv2:
            self.loader = cv2.imread
        else:
            self.loader = pilimage.open

        # Doit on charger les données d'une image dès la création de la classe
        if fname is not None:
            self.load(fname)

    def load_img_part(self, fname, crop):
        """
        Petite fonction pour ne charger qu'une partie des images
        """
        if self.h5file is not None:
            imgn = h5store.image_to_bytesio(self.h5file, fname, resolution=0)
        else:
            imgn = fname

        imgobj = pilimage.open(imgn)
        imgc = imgobj.crop(crop).convert('L')

        if self.use_bw:
            return asarray(imgc) / 255.0
        else:
            return asarray(imgc, 'gray') / 255.0

    def load(self, fname):
        """
        Charge l'image "fname" ou le chemin h5 "fname" en mémoire
        """
        if self.use_bw:
            if _iscv2:
                # Test si on doit utilise un fichier h5
                if self.h5file is None:
                    self.data = self.loader(fname, 0)
                else:
                    # Cas du fichier hdf5
                    imgio = h5store.image_to_bytesio(self.h5file, fname, resolution=0)
                    img_array = asarray(bytearray(imgio.read()), dtype=uint8)
                    self.data = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
            else:
                if self.h5file is None:
                    self.data = self.loader(fname).convert('L')
                else:
                    imgio = h5store.image_to_bytesio(self.h5file, fname, resolution=0)
                    self.data = self.loader(imgio).convert('L')
        else:
            if self.h5file is None:
                self.data = self.loader(fname)
            else:
                imgio = h5store.image_to_bytesio(self.h5file, fname, resolution=0)
                if _iscv2:
                    img_array = asarray(bytearray(imgio.read()), dtype=uint8)
                    self.data = cv2.imdecode(img_array, cv2.IMREAD_ANYCOLOR)
                else:
                    self.data = self.loader(imgio)
        if self.maxwidth is None:
            if _iscv2:
                self.maxwidth = self.data.shape[0]
            else:
                self.maxwidth = self.data.size[0]

    def render(self, rescale=True):
        if _iscv2:
            # Check if we need to resize
            if self.maxwidth < self.data.shape[0]:
                self.resize()
            # Check if we need to transform color
            if self.color_transform is not None:
                out = cv2.cvtColor(self.data, getattr(cv2, self.color_transform))
            else:
                out = self.data
            # Check if we have select a specific image band
            if self.color_band is not None:
                out = out[:, :, self.color_band]
        else:
            if self.maxwidth < self.data.size[0]:
                self.resize()

            out = array(self.data)

        if rescale:
            return out / 255.
        else:
            return out

    def is_bw(self):
        out = False
        if _iscv2:
            if len(self.data.shape) > 2:
                out = True
        else:
            if self.data.mode == 'L':
                out = True
        return out

    def resize(self):
        if _iscv2:
            self.ratio = self.maxwidth / float(self.data.shape[0])
            self.data = cv2.resize(self.data, (int(self.ratio * self.data.shape[1]), int(self.maxwidth)))
        else:
            self.ratio = self.maxwidth / float(self.data.size[0])
            self.data = self.data.resize((int(self.maxwidth), int(self.ratio * self.data.size[1])))

    def __repr__(self):
        return self.render()


class Tiges():

    def __init__(self, nbtige, size=2000):
        """
            Class pour stocker les tiges d'une image

            nbtige (int): number of tige inside the picture
            size: (int) [2000]: the number of step to store for the
        """

        self.size = size
        modeltab = ones([nbtige, size]) * 30000

        self.diam = ma.masked_equal(modeltab, 30000)
        self.xc = ma.masked_equal(modeltab, 30000)
        self.yc = ma.masked_equal(modeltab, 30000)
        self.theta = ma.masked_equal(modeltab, 30000)
        self.xb1 = ma.masked_equal(modeltab, 30000)
        self.yb1 = ma.masked_equal(modeltab, 30000)
        self.xb2 = ma.masked_equal(modeltab, 30000)
        self.yb2 = ma.masked_equal(modeltab, 30000)

        """
        for i in [self.diam, self.xc, self.yc, self.theta, self.xb1, self.yb1, self.xb2, self.yb2]:
            i.unshare_mask()
        """

    def add_point(self, nbimage, id_tige, pos_in_tige, diam, xc, yc, theta, xb1, yb1, xb2, yb2, graylevel):
        """
            Add values to the structure
        """

        self.diam[id_tige, pos_in_tige] = diam
        self.xc[id_tige, pos_in_tige] = xc
        self.yc[id_tige, pos_in_tige] = yc
        self.theta[id_tige, pos_in_tige] = theta
        self.xb1[id_tige, pos_in_tige] = xb1
        self.yb1[id_tige, pos_in_tige] = yb1
        self.xb2[id_tige, pos_in_tige] = xb2
        self.yb2[id_tige, pos_in_tige] = yb2

    def Mask_invalid(self):

        self.diam = ma.masked_equal(self.diam, 30000)
        self.xc = ma.masked_equal(self.xc, 30000)
        self.yc = ma.masked_equal(self.yc, 30000)
        self.theta = ma.masked_equal(self.theta, 30000)
        self.xb1 = ma.masked_equal(self.xb1, 30000)
        self.yb1 = ma.masked_equal(self.yb1, 30000)
        self.xb2 = ma.masked_equal(self.xb2, 30000)
        self.yb2 = ma.masked_equal(self.yb2, 30000)

    def crop(self):
        """Reduce the arrays to the size of the longest detected organ."""
        detected = flatnonzero(~ma.getmaskarray(self.xc).all(axis=0))
        self.size = int(detected.max()) + 1 if len(detected) else 1
        for attr in ('diam', 'xc', 'yc', 'theta', 'xb1', 'yb1', 'xb2', 'yb2'):
            # copy, for freeing the memory used by the original array
            setattr(self, attr, getattr(self, attr)[:, :self.size].copy())


def get_tige_border(xi, yi, image, seuil_coupure=0.1):
    """
        Obtenir les bords de la tige a partir du profil

    """

    # zi = ndimage.map_coordinates(image.T, vstack( (xi, yi) ), order=1 )
    # cv2.INTER_LINEAR
    if _iscv2:
        zi = cv2.remap(image, xi, yi, cv2.INTER_LINEAR)[:, 0]
    else:
        zi = ndimage.map_coordinates(image.T, vstack((xi, yi)), order=1)

    # figure('line')
    # plot( zi )
    ib1, ib2 = get_min_max(zi, coupure=seuil_coupure)
    if type(ib1) == type(None) or type(ib2) == type(None):
        xcenterf = 30000.0
        ycenterf = 30000.0
        diam = 30000.0
        theta = 30000.0
        b1f = 30000.0
        b2f = 30000.0
        cgray = 30000
    else:

        # Calcul du centre et du rayon
        xb1, yb1 = xi[ib1], yi[ib1]
        xb2, yb2 = xi[ib2], yi[ib2]

        xcenterf, ycenterf = 0.5 * (xb1 + xb2), 0.5 * (yb1 + yb2)
        diam = sqrt((xb2 - xb1) ** 2 + (yb1 - yb2) ** 2)

        # Get the level of gray at center
        # ixc, iyc = int(xcenterf), int(ycenterf)
        # npix = int(diam/2) #taille du rectangle pour faire la moyenne sur les pixels
        # if npix > 2:
        #    cgray = image[iyc-npix/2:iyc+npix/2, ixc-npix/2:ixc+npix/2].mean()
        # else:
        cgray = 30000

        # L'angle de la pente
        theta = arctan2(-(yb2 - yb1), xb2 - xb1)
        # theta = arctan2( -yb2+yb1, -(xb2-xb1) )

        b1f = (xb1, yb1)
        b2f = (xb2, yb2)

    return xcenterf, ycenterf, diam, theta, b1f, b2f, cgray


def get_min_max(z, coupure=0.1):
    """
        Pour obtenir la position
        du maximum et du minimum de la derivee
        du profil de la tige z

    """

    # On vire la moyenne entre min et max
    minz = z.min()
    maxz = z.max()
    zic = z - 0.5 * (minz + maxz)
    # print z.max() - z.min()
    # figure('line')
    # clf()
    # zic = detrend( zic )
    # plot( zic)

    if (maxz - minz) < coupure:
        # print("cut ")
        ib1 = None
        ib2 = None
    else:
        # On interpole
        # zici = interp1d( arange( len(zic) ), zic )
        # Recup le gradient position du gradient max pour obtenir le bord
        gradz = gradient(sign(zic))
        # On va chercher tous les pics positifs et negatifs
        ib1 = flatnonzero(gradz == 1.0)
        ib2 = flatnonzero(gradz == -1.0)

        if len(ib1) > 0 and len(ib2) > 0:
            if ib1[0] <= ib2[0]:  # the organ is brighter than the background
                ib1 = ib1[0]
                ib2 = ib2[-1]
            else:  # the organ is darker than the background
                ib1, ib2 = ib2[0], ib1[-1]
        else:
            ib1 = None
            ib2 = None

    return ib1, ib2



def circular_mean(angles):
    """
    Circular mean of a few angles, in [0, 2π[.

    Same result as 'scipy.stats.circmean', which is slow for small arrays.
    """
    return arctan2(sin(angles).mean(), cos(angles).mean()) % (2*pi)


def MethodeOlivier(image, tige_table, id_tige, nbimage, xi, yi, step, Np,
                   seuil_coupure=0.2, percent_diam=1.4, show_tige=False, rayonfilter=True,
                   target=None, output_fig=None):
    """
    Methode d'Olivier
    """

    basexi = arange(100, dtype='float32')
    # Variables
    Max_iter = tige_table.size
    cpt = 0
    bufferangle = int(3 / step)
    passflag = True
    imp = image
    # Mon reglage avnt 0.9 et oliv 1.4

    # Operations on masked arrays are slow: the loop works on the underlying
    # data, and the points which were found are unmasked at the end.
    columns = [tige_table.diam, tige_table.xc, tige_table.yc, tige_table.theta,
               tige_table.xb1, tige_table.yb1, tige_table.xb2, tige_table.yb2]
    diams, xcs, ycs, thetas, xb1s, yb1s, xb2s, yb2s = \
        [ma.getdata(column)[id_tige] for column in columns]

    # ny, nx = shape(image)
    # fi = RectBivariateSpline(arange(nx), arange(ny), image.T, kx=1, ky=1 )
    # imp_local = local_contrast( imp, mean(xi), mean(yi) )
    # Premier transect
    xc, yc, D, theta, b1, b2, cgray = get_tige_border(xi, yi, imp, seuil_coupure=seuil_coupure)

    # plot(xni, yni,'r')
    if b1 != 30000.0 and b2 != 30000.0:
        diams[cpt], xcs[cpt], ycs[cpt], thetas[cpt] = D, xc, yc, theta
        (xb1s[cpt], yb1s[cpt]), (xb2s[cpt], yb2s[cpt]) = b1, b2
        cpt += 1

    # Pour le plot en live
    if show_tige:
        if output_fig is None:
            fig = plt.figure('test')
            axt = plt.gca()
        else:
            print(output_fig)
            fig = output_fig
            axt = fig.get_axes()[0]

        # axt.imshow(image)
        linedetect, = axt.plot(xi, yi, color=(0, 1, 0), lw=2)
        b1line, = axt.plot(xb1s[:cpt], yb1s[:cpt], 'co', mec='c')
        b2line, = axt.plot(xb2s[:cpt], yb2s[:cpt], 'go', mec='g')
        # fig.show()
        fig.canvas.draw()

    # print "#########"

    # Target
    if target != None:
        xtarget = target['xc']
        ytarget = target['yc']
        rtarget = target['R']

    # Boucle jusqu'au sommet
    if xc != 30000.0 and yc != 30000.0:
        for i in range(Max_iter - 1):
            if show_tige:
                # plt.figure('test')
                linedetect.set_data(xi, yi)
                b1line.set_data(xb1s[:cpt], yb1s[:cpt])
                b2line.set_data(xb2s[:cpt], yb2s[:cpt])
                # plot( [xi[0], xi[-1]], [yi[0], yi[-1]] , 'r--')
                fig.canvas.draw()

            # print theta, xc, yc
            # Angle et projection pour le tir suivant ATTENTION AU MASQUE
            # 0ld 1.4
            RR = percent_diam * diams[max(cpt - bufferangle, 0):cpt].mean()
            sin_theta, cos_theta = sin(theta), cos(theta)

            # Oldway
            x1n = xc - step * sin_theta - RR * cos_theta
            y1n = yc - step * cos_theta + RR * sin_theta
            x2n = xc - step * sin_theta + RR * cos_theta
            y2n = yc - step * cos_theta - RR * sin_theta

            dx = (x2n - x1n) / float(Np - 1)
            dy = (y2n - y1n) / float(Np - 1)

            xi = basexi * dx + x1n
            yi = basexi * dy + y1n

            # imp_local = local_contrast( imp, xc, yc )
            xc, yc, D, thetat, b1, b2, cgray = get_tige_border(xi, yi, imp, seuil_coupure=seuil_coupure)

            if xc != 30000.0 and yc != 30000.0:

                # Save tige data
                diams[cpt], xcs[cpt], ycs[cpt], thetas[cpt] = D, xc, yc, thetat
                (xb1s[cpt], yb1s[cpt]), (xb2s[cpt], yb2s[cpt]) = b1, b2

                if cpt > bufferangle:
                    # The angle is averaged over the previous points, with the
                    # circular mean because of the singularity between -180 and
                    # +180 (downward organ).
                    last = slice(cpt - (bufferangle + 1) // 2, cpt)
                    thetatmp = circular_mean(arctan2(-diff(xcs[last]), -diff(ycs[last])))
                    theta = circular_mean(
                        append(thetas[cpt - bufferangle:cpt], thetatmp))
                    thetas[cpt] = theta

                cpt += 1

            else:
                passflag = False

            # coupure sur le rayon si trop petit
            if rayonfilter:
                buffR = diams[:cpt]
                if len(buffR) > 10:
                    Rmean = buffR[:-10].mean()
                else:
                    Rmean = None

                # Old 0.5 et 1.2
                if Rmean != None and D != 30000.0:
                    if D <= 0.5 * Rmean or D >= 1.2 * Rmean:
                        passflag = False
                        print("Interuption changement de rayon R=%0.2f moy=%0.2f" % (D, Rmean))

            if cpt >= Max_iter:
                passflag = False
                # print("Iterations coupure")

            # Add a stop condition if target is defined (distance relative to target less than a value)
            if xc != None and target != None:
                dist = sqrt((xtarget - xc) ** 2 + (ytarget - yc) ** 2)
                if dist <= rtarget:
                    # print('End point reached')
                    passflag = False

            if not passflag:
                # Stop iteration
                break

    for column in columns:
        # 'column' was created by 'masked_equal': its mask is a full array
        column[id_tige, :cpt] = ma.getdata(column)[id_tige, :cpt]


###############################################################################


#implementation alternative de Queue pour avoir un qsize qui fonctionne meme sous osX

class SharedCounter(object):
    """ A synchronized shared counter.

    The locking done by multiprocessing.Value ensures that only a single
    process or thread may read or write the in-memory ctypes object. However,
    in order to do n += 1, Python performs a read followed by a write, so a
    second process may read the old value before the new one is written by the
    first process. The solution is to use a multiprocessing.Lock to guarantee
    the atomicity of the modifications to Value.

    This class comes almost entirely from Eli Bendersky's blog:
    http://eli.thegreenplace.net/2012/01/04/shared-counter-with-pythons-multiprocessing/

    See also:
    https://gist.github.com/FanchenBao/d8577599c46eab1238a81857bb7277c9
    """

    def __init__(self, n=0):
        self.count = multiprocessing.Value('i', n)

    def increment(self, n=1):
        """ Increment the counter by n (default = 1) """
        with self.count.get_lock():
            self.count.value += n

    @property
    def value(self):
        """ Return the value of the counter """
        return self.count.value


class JoinableQueue(multiprocessing.queues.JoinableQueue):
    """ A portable implementation of multiprocessing.Queue.

    Because of multithreading / multiprocessing semantics, Queue.qsize() may
    raise the NotImplementedError exception on Unix platforms like Mac OS X
    where sem_getvalue() is not implemented. This subclass addresses this
    problem by using a synchronized shared counter (initialized to zero) and
    increasing / decreasing its value every time the put() and get() methods
    are called, respectively. This not only prevents NotImplementedError from
    being raised, but also allows us to implement a reliable version of both
    qsize() and empty().
    """

    def __init__(self):
        super().__init__(ctx=multiprocessing.get_context())
        self.size = SharedCounter(0)

    def __getstate__(self):
        """Help to make JoinableQueue instance serializable.
        Note that we record the parent class state, which is the state of the
        actual queue, and the size of the queue, which is the state of MyQueue.
        self.size is a SharedCounter instance. It is itself serializable.
        """
        return {
            'parent_state': super().__getstate__(),
            'size': self.size,
        }

    def __setstate__(self, state):
        super().__setstate__(state['parent_state'])
        self.size = state['size']

    def put(self, *args, **kwargs):
        super().put(*args, **kwargs)
        self.size.increment(1)

    def get(self, *args, **kwargs):
        item = super().get(*args, **kwargs)
        self.size.increment(-1)
        return item

    def qsize(self):
        """ Reliable implementation of multiprocessing.Queue.qsize() """
        return self.size.value

    def empty(self):
        """ Reliable implementation of multiprocessing.Queue.empty() """
        return not self.qsize()


class Queue(multiprocessing.queues.Queue):
    """ A portable implementation of multiprocessing.Queue.

    Because of multithreading / multiprocessing semantics, Queue.qsize() may
    raise the NotImplementedError exception on Unix platforms like Mac OS X
    where sem_getvalue() is not implemented. This subclass addresses this
    problem by using a synchronized shared counter (initialized to zero) and
    increasing / decreasing its value every time the put() and get() methods
    are called, respectively. This not only prevents NotImplementedError from
    being raised, but also allows us to implement a reliable version of both
    qsize() and empty().

    Note the implementation of __getstate__ and __setstate__ which help to
    serialize MyQueue when it is passed between processes. If these functions
    are not defined, MyQueue cannot be serialized, which will lead to the error
    of "AttributeError: 'MyQueue' object has no attribute 'size'".
    See the answer provided here: https://stackoverflow.com/a/65513291/9723036
    """

    def __init__(self):
        super().__init__(ctx=multiprocessing.get_context())
        self.size = SharedCounter(0)

    def __getstate__(self):
        """Help to make Queue instance serializable.
        Note that we record the parent class state, which is the state of the
        actual queue, and the size of the queue, which is the state of MyQueue.
        self.size is a SharedCounter instance. It is itself serializable.
        """
        return {
            'parent_state': super().__getstate__(),
            'size': self.size,
        }

    def __setstate__(self, state):
        super().__setstate__(state['parent_state'])
        self.size = state['size']

    def put(self, *args, **kwargs):
        super().put(*args, **kwargs)
        self.size.increment(1)

    def get(self, *args, **kwargs):
        item = super().get(*args, **kwargs)
        self.size.increment(-1)
        return item

    def qsize(self):
        """ Reliable implementation of multiprocessing.Queue.qsize() """
        return self.size.value

    def empty(self):
        """ Reliable implementation of multiprocessing.Queue.empty() """
        return not self.qsize()


class TraiteImageThread:

    def __init__(self, image_file, image_num, xypoints, max_iter, step=0.3, seuil="auto",
                 Np=100, show_tige=False, rayonfilter=False, method="Olivier",
                 end_points={}, tiges_seuil_offset={}, tiges_percent_diam={},
                 output_fig=None):

        self.img = image_file
        self.image_num = image_num
        self.xypoints = xypoints
        self.max_iter = max_iter
        self.step = step
        self.seuil = seuil
        self.Np = Np
        self.show_tige = show_tige
        self.rayonfilter = rayonfilter
        self.method = method
        self.end_points = end_points
        self.tiges_seuil_offset = tiges_seuil_offset
        self.tiges_percent_diam = tiges_percent_diam
        self.output_fig = output_fig

        # Create memory space and special variables
        self.Ntige = len(self.xypoints)
        self.tige_data = Tiges( self.Ntige, self.max_iter )

    def __call__(self, imageprocessor):

        """
        Run the processing for the given image

        :return: The Tige data and image number
        """

        # Read the image and export them with the good
        imageprocessor.load(self.img)
        image_bw = imageprocessor.render()

        # TODO: Clean the tige_data to default value before processing

        for i in range(self.Ntige):
            xystart = self.xypoints[i]
            xi = linspace(xystart[0][0], xystart[1][0], self.Np, dtype='float32')
            yi = linspace(xystart[0][1], xystart[1][1], self.Np, dtype='float32')

            target = None
            if i in self.end_points:
                target = {'xc': float(self.end_points[i]['xc'][self.image_num]),
                          'yc': float(self.end_points[i]['yc'][self.image_num]),
                          'R': float(self.end_points[i]['R'])}

            if self.method == "Olivier":
                if self.seuil == "auto":
                    seuil_i = auto_seuil(image_bw, xi, yi)
                else:
                    seuil_i = self.seuil

                if i in self.tiges_seuil_offset:
                    dseuil = seuil_i * (float(self.tiges_seuil_offset[i]))

                    # Quand sensibilité negative on doit augmenter le seuil pour être moins sensible au gradient d'intentensité
                    seuil_i -= dseuil

                if i in self.tiges_percent_diam:
                    percent_diam_i = float(self.tiges_percent_diam[i])
                else:
                    percent_diam_i = 1.4  # default value chosen by Hugo

                MethodeOlivier(image_bw, self.tige_data, i, self.image_num, xi, yi,
                               self.step, self.Np, seuil_i, percent_diam_i, self.show_tige,
                               self.rayonfilter, target, self.output_fig)

        # Most of the allocated memory is useless
        self.tige_data.crop()
        return self.image_num, self.tige_data

    def __str__(self):
        return 'Task for image %i'%self.image_num

class Worker(multiprocessing.Process):

    def __init__(self, task_queue, result_queue, image_processor):
        """

        :param task_queue: an multiprocessing.JoinableQueue with a list of collable task
        :param result_queue: an multiprocessing.Queue to store the results
        """
        multiprocessing.Process.__init__(self)
        self.task_queue = task_queue
        self.result_queue = result_queue
        self.imagep = image_processor


    def run(self):
        proc_name = self.name

        # An infinit loop until we get a None in the task_queue
        while True:

            next_task = self.task_queue.get()
            if next_task is None:
                print('{} stop running: end of tasks'.format(proc_name))
                self.task_queue.task_done()
                # Stop the infinit loop
                break

            try:
                task_result = next_task(self.imagep)
            except Exception as e:
                print('Detection Failed')
                print(e)
                # The organs will be considered as undetected on this image
                task_result = (getattr(next_task, 'image_num', None), None)
                traceback.print_exc()

            self.result_queue.put(task_result)
            self.task_queue.task_done()

def adjust_image(image, rois, gains, cut_off, disk_size):
    """
        Fonction pour aplliquer une correction de courbe (courbe sigmoid de skimage) sur certaines zones de l'image
        définies par les Region Of Interes (rois).
        Un filtre morph_open permet de diminuer les poussieres sur l'image

        THIS FUNCTION IS NOT USED. SHOULD WE KEEP IT?
    """
    imgF = image

    # Les test pour savoir si on definit un int ou une list (different seuil et gain pour les differents rois)
    is_gain_list = type(gains) == type([])
    is_cutoff_list = type(cut_off) == type([])

    for i, roi in enumerate(rois):
        if is_gain_list:
            curgains = gains[i]
        else:
            curgains = gains

        if is_cutoff_list:
            curcut_off = cut_off[i]
        else:
            curcut_off = cut_off

        imgF[roi[0]:roi[1], roi[2]:roi[3]] = adjust_sigmoid(imgF[roi[0]:roi[1], roi[2]:roi[3]], curcut_off, curgains)
        # Netoyage
        if _iscv2:
            imgF[roi[0]:roi[1], roi[2]:roi[3]] = cv2.morphologyEx(imgF[roi[0]:roi[1], roi[2]:roi[3]], cv2.MORPH_OPEN,
                                                                  disk(disk_size))

    return imgF


def default_output_print(**kwargs):
    imnum = kwargs['inum']
    tot = kwargs['tot']
    print("%i / %i processed" % (imnum, tot))


def ProcessImages(file_names, num_images, num_tiges, step=0.3, seuil="auto", Np=100,
                  thread=False, show_tige=False, base_points=None, rois=None, gains=20,
                  cut_off=0.2, disk_size=4, rayonfilter=False, method="Olivier",
                  use_bw=True, color_transform=None, color_band=None,
                  output_function=default_output_print, output_function_args={},
                  outputdata=None, end_points={}, tiges_seuil_offset={},
                  tiges_percent_diam={}, memory_size=10000, crops=[], output_fig=None):
    """
    Fonction pour lancer le traitement des tiges par recherche de maximum

    Arguments
    ---------

    -file_names: nom des fichier images a charger (style unix on peut utiliser *,? etc) expl: './DSC_*.JPG'
                 or a list of files ['file1.jpg','file2.jpg',etc...]
                 ou le nom d'un fichier hdf5 contenant les données

    -num_images: nombre d'images à traiter
                  - soit un nombre
                  - soit "all" pour toutes les images
                  - soit une liste: [start, stop] avec start stop la position des images dans la liste
                                    stop = 'end' va jusqu'à la dernière image
    -num_tiges: nombre de tiges

    -step: detection step

    -seuil: seuil entre le fond de l'image et la tige.
            seuil = "auto" [defaut], "auto"
            Par defaut le seuil est calculé automatiquement pour chaque tiges à partir du 1er profil
            tracé pour définir la base des tiges

            seuil = value (entre 0 et 1)
            pour rentrer un seuil identique manuellement typiquement seuil = 0.05

    -use_bw: True -> load image in black and white, this speed up the process

    -color_transform: opencv color transformation
                      expl: cv2.COLOR_BGR2LAB

    -denoise: Apply a denoising filter to image (this may be slow !!!)

    -end_points: dict[tige_id] = {'xc':array(len(images)),'yc':array(len(images)), 'R': radius}
            Allow to stop the iterative processe when the distance between the last detected point and the end point is lest than R

    -tiges_seuil_offset: dict[tige_id] = offset seuil, en % pour ajouter au seuil auto afin de rendre + (+xx%) ou - (-xx%) sensible la detection

    -tiges_percent_diam: dict[tige_id] = percent_diam, width of the transverse range for
                         skeleton detection, in units of the actual diameter.

    -output_fig: [optional, default: None] store the figure to display the result of the treatment in live
    """

    # Ouverture des images
    # Check si c'est une liste ou une commande de recherche type unix
    if isinstance(file_names, list):
        imgs = file_names
        use_h5 = False
    elif isinstance(file_names, str):
        if 'h5' in os.path.splitext(file_names)[-1]:
#             print(u"Images obtenues à partir du fichier h5 %s" % file_names)
            imgs = arange(0, h5store.get_number_of_images(file_names))
            use_h5 = True
        else:
            use_h5 = False
            try:
                imgs = sorted(glob.glob(file_names), key=lambda x: int(''.join(finddigits.findall(x.split('/')[-1]))))
            except:
                imgs = sorted(glob.glob(file_names))

    # Creation d'objet Image qui contient les specifications de transformation de l'image a traiter
    if use_h5 is None:
        image = Image(use_bw=use_bw, color_transform=color_transform, color_band=color_band)
    else:
        image = Image(use_bw=use_bw, color_transform=color_transform, color_band=color_band, h5file=file_names)

    # imgs = io.ImageCollection('/home/hugo/developpement/python/testgravitro/Hugo/test/manip11_07_14/apres2/*.JPG')
    if num_images == 'all':
        num_images = len(imgs)

    # Gestion des listes
    if  isinstance(num_images, list) and len(num_images) == 2:
        img_start = num_images[0]
        img_stop = num_images[1]

        if img_stop == 'end':
            img_stop = len(imgs)

        imgs = imgs[img_start:img_stop]
        num_images = len(imgs)

    Num_tiges = num_tiges
    xypoints = base_points
    # print(imgs, Num_tiges, xypoints)
    ##############

    # Lancement du traitement avec ou sans threads
    ta = time.time()
    results = Queue() # to store output of workers
    tasks = JoinableQueue()

    num_worker = multiprocessing.cpu_count()  # Nombre de processeurs
    num_images = len(imgs)

    # Pas trop de worker si pas beaucoup d'images
    if num_worker > num_images:
        num_worker = num_images

    output_function_args['old_inum'] = 0
    output_function_args['inum'] = 0
    output_function_args['tot'] = num_images

    # Create workers
    workers = [ Worker(tasks, results, image) for i in range(num_worker) ]

    # Start their infinite loop in process
    for w in workers:
        w.start()

    # Add callable class to our task list
    for i, img_name in enumerate(imgs):
        tasks.put(TraiteImageThread( img_name, i, xypoints, memory_size, step, seuil, Np,
                show_tige, rayonfilter, method, end_points, tiges_seuil_offset,
                tiges_percent_diam, output_fig))

    # Add the stop to kill workers at the end
    for i in range(num_worker):
        tasks.put(None)

    # Loop to display information
    while tasks.qsize() > 0:
        time.sleep(0.2)
        inum = results.qsize()
        output_function_args['inum'] = inum
        output_function_args['tot'] = num_images
        output_function(**output_function_args)
        output_function_args['old_inum'] = inum

    # Wait untill all task have been done
    tasks.join()

    # Retrieve all data
    all_results = {}
    for i in range(len(imgs)):
        img_num, tigedata = results.get()
        if tigedata is not None:  # None if the detection failed on this image
            all_results[img_num] = tigedata

    # Wait until the workers have exited. They inherit the files open when they are
    # created, and as long as one of them is alive, the HDF5 file may stay locked,
    # which prevents the results from being saved.
    for w in workers:
        w.join()

    # The size of the arrays is given by the longest organ among all images
    size = max([tigedata.size for tigedata in all_results.values()], default=1)
    output_data = TigesManager(len(xypoints), num_images, size)
    for img_num, tigedata in all_results.items():
        for attr in ['diam', 'xc', 'yc', 'theta', 'xb1', 'yb1', 'xb2', 'yb2']:
            getattr(output_data, attr)[:,img_num,:tigedata.size] = getattr(tigedata, attr)

    print("Done in %f s" % (time.time() - ta))

    infos = [{'imgname': iname, 'iimg': ii} for ii, iname in enumerate(imgs)]

    output = {'tiges_data': output_data, 'tiges_info': infos}

    print('Done')
    if outputdata is not None:
        outputdata.put({"data": output, "imgs": imgs, "xypoints": xypoints})
        return
    else:
        return output, imgs, xypoints


###############################################################################
#  Fonction diverses
###############################################################################

def auto_seuil(image, xi, yi):
    """Fonction pour determiner automatiquement le seuil a partir du premier profil"""

    # ligne de gris
    if _iscv2:
        zi = cv2.remap(image, xi, yi, cv2.INTER_LINEAR)[:, 0]
    else:
        zi = ndimage.map_coordinates(image.T, vstack((xi, yi)), order=1)

    # print zi.max(), zi.min(), zi.max()-zi.min()
    # Condition si il y a une tige ou pas
    if (zi.max() - zi.min()) < 0.05:
        # pas de tige ont met le seuil a 1 ce qui coupe la detection
        seuil = 1.0
    else:
        seuil = (zi.max() - zi.min()) * 0.3

    return seuil


def nearest_index(arr, target):
    """
    Return the index of the element closest to `target`.

    `arr` must be a 1‑D NumPy array sorted in ascending order.
    """
    if arr.size == 0:
        raise ValueError("arr must contain at least one element")

    # Position where target would be inserted
    pos = searchsorted(arr, target, side='left')

    # Handle edges
    if pos == 0:
        return 0
    if pos == arr.size:
        return arr.size - 1

    # Compare the two neighbours
    left  = arr[pos - 1]
    right = arr[pos]

    return pos - 1 if abs(target - left) <= abs(right - target) else pos

###############################################################################
#                     TRAITEMENT DES TIGES EXTRAITES                          #
###############################################################################

def moving_average(x, window_width=11, window='hanning'):
    """Smooth the data using a window with requested size.

    This method is based on the convolution of a scaled window with the signal.
    The signal is prepared by introducing reflected copies of the signal
    (with the window size) in both ends so that transient parts are minimized
    in the begining and end part of the output signal.

    input:
        x: the input signal
        window_width: the dimension of the smoothing window; should be an odd integer
        window: the type of window from 'flat', 'hanning', 'hamming', 'bartlett', 'blackman'
            flat window will produce a moving average smoothing.

    output:
        the smoothed signal

    example:

    t=linspace(-2,2,0.1)
    x=sin(t)+randn(len(t))*0.1
    y=smooth(x)

    see also:

    numpy.hanning, numpy.hamming, numpy.bartlett, numpy.blackman, numpy.convolve
    scipy.signal.lfilter

    TODO: the window parameter could be the window itself if an array instead of a string
    NOTE: length(output) != length(input), to correct this:
    return y[(window_width/2-1):-(window_width/2)] instead of just y.
    """

    if x.size < window_width:
       raise ValueError("Input vector needs to be bigger than window width.")

    window_width = int(window_width)
    if window_width < 3:
        return x

    if not window in ['flat', 'hanning', 'hamming', 'bartlett', 'blackman']:
        raise ValueError("""Window is on of 'flat', 'hanning', 'hamming', """
                         """'bartlett', 'blackman'""")

    if window == 'flat':
        w = ones(window_width, 'd')
    else:
        w = eval('numpy.'+window+'(window_width)')

    if x.ndim == 1:
        s = numpy.r_[x[window_width-1:0:-1], x, x[-2:-window_width-1:-1]]
        y = convolve(w/w.sum(), s, mode='valid')
        return y[(window_width//2-1):-(window_width//2)]
    elif x.ndim == 2:
        y = zeros_like(x) - 3000
        for i in len(x):  # loop on rows
            si = numpy.r_[x[i,window_width-1:0:-1], x[i], x[i,-2:-window_width-1:-1]]
            y[i] = convolve(
                    w/w.sum(), si, mode='valid')[(window_width//2-1):-(window_width//2)]
        return y
    else:
        raise ValueError("Smooth only accepts 1 dimension arrays.")


def compute_moving_window_size(tiges_data, tige_id, hdf5file, image=None, mask=None):
    """Compute and return the size of the moving window for smoothing.

    Parameters:
    -----------
    tiges_data: TigesManager instance
    tige_id: int, index of the tige
    hdf5file: path to hdf5 data file
    image: int, for restricting the smoothing to a single image, default None
    mask: a mask array for excluding images, default None
        Not compatible with the 'image' parameter.
    """
    diameters = tiges_data.diam[tige_id]
    if image is not None:
        diameters = diameters[image]
    elif mask is not None:
        diameters = diameters[mask]
    # Retrieve the detection step from the h5 file
    detection_step = h5store.get_detection_step(hdf5file)
    # Size of the averaging window
    W = int(4 * round(diameters.mean() / detection_step))
    return W


# Method used by default for smoothing skeletons with splines.
# See 'compute_splines' for the possible values.
SPLINE_METHOD = "splrep"


def compute_splines(s, x, y, smoothing_prefactor=5*10**-2, endpoint_overweight=19, k=5,
                    method=None):
    """
    Compute splines x = f1(s) and y = f2(s) describing a smoothed organ.

    Parameters
    ----------
    s : 1D-array
        The arc length along the organ. It will be the parameter
        associated to the splines.
    x : 1D-array
        x-coordinates of points along the organ.
    y : 1D-array
        y-coordinates of points along the organ.
    smoothing_prefactor : float, default: 5*10**-2
        The actual smpoothing factor will be
        smoothing_prefactor * len(s). For motivations, see
        https://github.com/scipy/scipy/issues/11916
    endpoint_overweight : float, default: 10
        Added weight to the endpoints of the organ.
    k : int, default:5
        Degree of the splines (only used by the "splrep" method).
    method : {"splrep", "penalized"}, default: SPLINE_METHOD
        "splrep" uses FITPACK smoothing splines, "penalized" uses
        scipy.interpolate.make_smoothing_spline. The two methods do not give
        the same amount of smoothing for a given 'smoothing_prefactor'.

    Returns
    -------
    tck_x : tuple
        A tuple (t,c,k) containing the vector of knots, the B-spline
        coefficients, and the degree of the spline x = f1(s).
    tck_y : tuple
        A tuple (t,c,k) containing the vector of knots, the B-spline
        coefficients, and the degree of the spline y = f2(s).
    """
    if method is None:
        method = SPLINE_METHOD
    if method == "penalized":
        weights = ones_like(s)
        weights[[0, -1]] *= endpoint_overweight
        # On synthetic images, a penalty of 1 (first used with this method) leaves
        # errors several times larger than the curvature itself. A penalty of 10^4
        # gives errors similar to those of the "splrep" method. It depends on the
        # detection step, and on the size of the organ in pixels.
        penalty = 10**4 * smoothing_prefactor / (5*10**-2)
        return (make_smoothing_spline(s, x, weights, lam=penalty).tck,
                make_smoothing_spline(s, y, weights, lam=penalty).tck)

    # weights for x coordinates
    # (a perfectly straight horizontal or vertical organ has a null deviation)
    w_x = 1/(std(x) or 1) * ones(len(x))
    w_x[0] *= endpoint_overweight
    w_x[-1] *= endpoint_overweight
    # weight for y coordinates
    w_y = 1/(std(y) or 1) * ones(len(y))
    w_y[0] *= endpoint_overweight
    w_y[-1] *= endpoint_overweight
    # smoothing factor
    smoothing_factor = smoothing_prefactor * len(s)
    # x-spline and y-spline
    tck_x = interpolate.splrep(s, x, s=smoothing_factor, w=w_x, k=k)
    tck_y = interpolate.splrep(s, y, s=smoothing_factor, w=w_y, k=k)
    return tck_x, tck_y


def compute_angles_from_splines(s, tck_x, tck_y, is_root=False):
    """
    Compute signed angle along the organ, given x and y splines.

    Parameters
    ----------
    s : 1D-array
        The arc length along the organ. It should the parameter
        associated to the splines.
    tck_x : tuple
        A tuple (t,c,k) containing the vector of knots, the B-spline
        coefficients, and the degree of the spline x = f(s).
    tck_y : tuple
        A tuple (t,c,k) containing the vector of knots, the B-spline
        coefficients, and the degree of the spline y = f(s).
    is_root: Bool, default: False
        If True, signed angles are defined with respect to the
        downward vector (0, -1), This is convenient for roots,
        which are growing downward.
        If False, the reference vector is upward (0, 1).

    Returns
    -------
    angles : !D-array, same length as s
    """
    dx = interpolate.splev(s, tck_x, der=1)
    dy = interpolate.splev(s, tck_y, der=1)
    if is_root:
        return arctan2(dx, -dy)
    else:
        return arctan2(-dx, dy)


def compute_curvatures(s, tck_x, tck_y, rectify=True, is_root=False):
    """
    Compute signed curvature along the organ, given x and y splines.

    Parameters
    ----------
    s : 1D-array
        The arc length along the organ. It should the parameter
        associated to the splines.
    tck_x : tuple
        A tuple (t,c,k) containing the vector of knots, the B-spline
        coefficients, and the degree of the spline x = f(s).
    tck_y : tuple
        A tuple (t,c,k) containing the vector of knots, the B-spline
        coefficients, and the degree of the spline y = f(s).
    rectify: Bool, default: True
        If true, take into account the fact that the parameter s
        is not exactly the arc length (non natural parameter).
    is_root: Bool, default: False
        If True, signed angles are defined with respect to the
        downward vector (0, -1), This is convenient for roots,
        which are growing downward.
        If False, the reference vector is upward (0, 1).

    Returns
    -------
    curvatures : !D-array, same length as s
    """
    dx = interpolate.splev(s, tck_x, der=1)
    ddx = interpolate.splev(s, tck_x, der=2)
    dy = interpolate.splev(s, tck_y, der=1)
    ddy = interpolate.splev(s, tck_y, der=2)
    if is_root:
        curvatures = -(dx*ddy - ddx*dy)
    else:
        curvatures = dx*ddy - ddx*dy
    if rectify:
        curvatures /= (dx**2 + dy**2)**(3/2)
    return curvatures


def traite_tige2(xc, yc, R, step,
                 cutoff=5, spline_smoothing=False, smoothness_tuning_factor=1,
                 angle_0_360=False,
                 is_root=False):
    """
    Function for processing a single tige from a given image.

    Parameters
    ----------
    cutoff: int, default: 5
        Number of points removed at the end of the tige.
    spline_smoothing: Bool, default: False
        If True, apply spline smoothing instead of rolling average.
    smoothness_tuning_factor: float, default is 1
        Multiplicative factor for tuning the smoothness of the splines.
    angle_0_360: Bool, default: False
        If True, angles are kept between 0 and 360 degrees.
    is_root: Bool, default: False
        If True, adapt processing to root organs.

    Returns
    -------
    smoothed_x: 1-D ndarray
        Smoothed x-coordinates of points along the tige.
    smoothed_y: 1-D ndarray
        Smoothed y-coordinates of points along the tige.
    s: 1-D ndarray
        Arc length along the tige.
    angles: 1-D ndarray
        Angle along the tige.
    curvatures: 1-D ndarray
        Curvature along the tige.
    R: 1-D ndarray
        Radius along the tige.
    """
    # exclude non-valid data
    # ('mask' is a mere scalar if there is no invalid data)
    xc = xc[~ma.getmaskarray(xc)]
    yc = yc[~ma.getmaskarray(yc)]
    R = R[~ma.getmaskarray(R)]

    # remove end points according to cutoff
    stop = int(max(len(xc) - cutoff, 0))
    xc, yc, R = xc[:stop], yc[:stop], R[:stop]

    if len(xc) < 2:
        return None, None, None, None, None, None

    # coordinates are set to zero at the base of the organ
    x = xc - xc[0]
    y = yc - yc[0]

    # the y-axis is reversed because the photo is taken the other way
    y = -y

    # total length of the organ
    L = sqrt(x[-1]**2 + y[-1]**2)

    if spline_smoothing:
        k = 5  # degree of the splines, see 'compute_splines'
        if len(x) <= k:
            return None, None, None, None, None, None

        points = vstack((x, y))

        # curvilinear abscissa along unfitted points
        s_raw = cumsum(sqrt(numpy.sum(diff(points, axis=1)**2, axis=0)))
        s_raw = insert(s_raw, 0, 0)

        # x-spline and y-spline or raw data
        tck_x, tck_y = compute_splines(s_raw, x, y,
                                       smoothing_prefactor=5*10**-2
                                       * smoothness_tuning_factor)
        smoothed_x = interpolate.splev(s_raw, tck_x, der=0)
        smoothed_y = interpolate.splev(s_raw, tck_y, der=0)
        points_fitted = vstack((smoothed_x, smoothed_y))

        # evenly resampled curvilinear abscissa
        s_resampled = linspace(0, s_raw[-1], len(s_raw))
        smoothed_resampled_x = interpolate.splev(s_resampled, tck_x, der=0)
        smoothed_resampled_y = interpolate.splev(s_resampled, tck_y, der=0)
        points_fitted_resampled = vstack((smoothed_resampled_x,
                                          smoothed_resampled_y))

        # curvilinear abscissa which is almost the correct arc length,
        # based on the fitted resampled points
        s_arclength = cumsum(sqrt(numpy.sum(diff(points_fitted_resampled, axis=1)**2,
                                         axis=0)))
        s_arclength = insert(s_arclength, 0, 0)

        tck_x_arclength, tck_y_arclength = compute_splines(
                s_arclength, smoothed_resampled_x, smoothed_resampled_y,
                smoothing_prefactor=2*10**-6)
        smoothed_x_arclength = interpolate.splev(s_arclength, tck_x_arclength, der=0)
        smoothed_y_arclength = interpolate.splev(s_arclength, tck_y_arclength, der=0)

        s = s_arclength

        angles = compute_angles_from_splines(
                s, tck_x_arclength, tck_y_arclength, is_root=is_root)
        curvatures = compute_curvatures(s, tck_x_arclength, tck_y_arclength,
                                        rectify=True)
        #TODO
        # Reparametrize R so that it is a function of the new s

    else:
        W = round(4 * round(2*R.mean() / step))   #  size of the smoothing window
        if len(x) <= W:
            return None, None, None, None, None, None

        smoothed_x = moving_average(x, W)
        smoothed_y = moving_average(y, W)

        # differentials along x and y
        dx, dy = diff(smoothed_x), diff(smoothed_y)

        # Differential arc length ds
        ds = sqrt(dx**2 + dy**2)

        s = cumsum(ds)        # arc length along the tige
        L = s[-1]             # tige length
        s -= s[0]             # arc length 's' should start from 0

        if is_root:
            # defined with respect to downward vector (0, -1)
            angles = arctan2(dx, -dy)
        else:
            # defined with respect to upward vector (0, 1)
            angles = arctan2(-dx, dy)

        # smooth angles with moving average
        angles = moving_average(angles, window_width=int(W))

        curvatures = gradient(angles, s)

    if len(R) > len(s):
        R = R[:len(s)]

    if angle_0_360:
        angles = abs(angles) % (2*pi)

    return smoothed_x, smoothed_y, s, angles, curvatures, R


def traite_tiges2(tiges, itige=None, step=0.3, cutoffs=None, causette=True,
                  spline_smoothing=False, smoothness_tuning_factor=1,
                  angle_0_360=False, is_root=False,
                  return_measure_zone=False):
    """
    Process detected organs.
    **return x, y, dx, dy, s, L, angles, tip_angles, curvatures, lines**

    Parameters
    ----------
    tiges: list
        Liste des tiges (au format dictionnaire) en fonction du temps obtenus par la fonction load_results
        Tiges, data = load_results( 'file' )
    itiges: Bool
        Si *None* (option par default) prend toute les tiges, sinon doit etre une liste contenant les indices des tiges a traiter
    step: float
        Size of the detection step.
    cutoff: list of int
        Number of points which will be removed from the end of the
        each organ skeleton. If None, no points are removed.
    spline_smoothing: Bool, default False
        If True, apply spline smoothing instead of rolling average.
    smoothness_tuning_factor: float, default is 1
        Multiplicative factor for tuning the smoothness of the splines.
    angle_0_360: Bool
        If True, angles are kept between 0 and 360 degrees.
    is_root: Bool, default: False
        If True, adapt processing to root organs.
    return_measure_zone : Bool
        If True, the averaging zone for the tip angle computation is returned.

    Returns
    -------
    x: 3-D ndarray
       Smoothed x-coordinates for all tiges and for all images.
    y: 3-D ndarray
       Smoothed y-coordinates for all tiges and for all images.
    s: 3-D ndarray
       Arc length along all tiges and for all images.
    L: 2-D ndarray
       Tige length for all tiges and for all images.
    angle: 3-D ndarray
        Angle along the tige for all tiges and for all images.
    tip_angle: 2-D ndarray
        Angle at the tip of the tige for all tiges and for all images.
    curvatures: 3-D ndarray
        Curvature along the tige for all tiges and for all images.
    radii: 1-D ndarray
        Radius along the tige for all tiges and for all images.
    lines: list
        Line segments describing the tige for all tiges and for all images.
    measure_zone: list
        Averaging zone for the tip angle computation.
    """
    if not itige:
        Ntige = len(tiges.xc)
        itige = range(Ntige)
    else:
        Ntige = len(itige)

    if cutoffs is None:
        cutoffs = zeros(Ntige)

    lines = [None] * Ntige

    bad_value = -30000
    Ntime = len(tiges.xc[0, :, 0])
    Max_tige_lengh = len(tiges.xc[0, 0, :]) + 1  # Taille de la convolution possible
#    print("Max_tige_lengh:", Max_tige_lengh)
    x = ma.masked_equal(zeros((Ntige, Ntime, Max_tige_lengh)) + bad_value, bad_value)
    y = ma.masked_equal(zeros((Ntige, Ntime, Max_tige_lengh)) + bad_value, bad_value)
    s = ma.masked_equal(zeros((Ntige, Ntime, Max_tige_lengh)) + bad_value, bad_value)
    L = ma.masked_equal(zeros((Ntige, Ntime)) + bad_value, bad_value)
    angles = ma.masked_equal(zeros((Ntige, Ntime, Max_tige_lengh)) + bad_value, bad_value)
    tip_angles = ma.masked_equal(zeros((Ntige, Ntime)) + bad_value, bad_value)
    curvatures = ma.masked_equal(zeros((Ntige, Ntime, Max_tige_lengh)) + bad_value, bad_value)
    radii = ma.masked_equal(zeros((Ntige, Ntime, Max_tige_lengh)) + bad_value, bad_value)
    measure_zone = []  # List to store indices where we do the mean of values

    R = tiges.diam / 2
    R_mean = R.mean()

    # boucle sur les tiges
    for i in range(Ntige):
        measure_zone_t = []
        # boucle sur le temps
        for t in range(Ntime):
            # Test si pas de detection des le debut
            tmp = ma.masked_invalid(tiges.xc[itige[i], t, :])

            if len(tmp[~tmp.mask]) > 1:
                xt, yt, st, angles_t, curvatures_t, radii_t = \
                        traite_tige2(tiges.xc[itige[i], t, :],
                                     tiges.yc[itige[i], t, :],
                                     R[itige[i], t, :],
                                     step,
                                     cutoff=cutoffs[i],
                                     spline_smoothing=spline_smoothing,
                                     smoothness_tuning_factor=smoothness_tuning_factor,
                                     angle_0_360=angle_0_360,
                                     is_root=is_root)

                if xt is None and yt is None:
                    if causette:
                        print("The size of organ %i on image %i is too small" % (itige[i], t))
                    measure_zone_t += [(0, 0)] # sinon on a des inconsistance de taille

                else:
                    L[i, t] = st[-1]
                    x[i, t, :len(xt)] = xt
                    y[i, t, :len(yt)] = yt
                    s[i, t, :len(st)] = st
                    angles[i, t, :len(angles_t)] = angles_t
                    curvatures[i, t, :len(curvatures_t)] = curvatures_t
                    radii[i, t, :len(radii_t)] = radii_t

                    W = round(R_mean / step)   #  size of the smoothing window
                    di = round(1.5 * W)
                    measure_zone_t += [(-(W + di), -W)]

                    # Average over the tip to get tip angle, defined at 0 when the tige
                    # is vertical.
                    tip_angles[i, t] = rad2deg(circmean(angles_t[-int(W + di):-int(W)],
                                                        high=pi, low=-pi))

            else:
                if causette:
                    print("A problem occurred with organ %i on image %i" % (itige[i], t))
                measure_zone_t += [(0, 0)] # sinon on a des inconsistance de taille

        lines[i] = ma.dstack((x[i], y[i]))
        measure_zone += [measure_zone_t]

    if return_measure_zone:
        return x, y, s, L, angles, tip_angles, curvatures, radii, lines, measure_zone
    else:
        return x, y, s, L, angles, tip_angles, curvatures, radii, lines


def interpolate_on_regularly_spaced_grid(s, *value_arrays):
    """Resample irregularly-spaced data to evenly-spaced grid.

    At each time step, an organ is dicretized according to a specific
    1-D array [s0, s1, …, sN], which is not evenly-spaced and differs
    between time steps. This function create a new, regular grid, and
    interpolate values on it.

    If inputs 's' and '*value_arrays' are masked arrays, they are
    replaced with non-masked arrays, with NaN instead of masked
    elements.

    The interpolant uses monotonic cubic splines to find the value of
    new points.

    Parameters
    ----------
    s : 2-D array of floats, shape is (nb_times × nb_points)
        The space discretization array for each time step.
    *value_arrays : 2-D arrays of floats, shape is (nb_times × nb_points)
        The values estimated on the irregular grid s.

    Returns
    -------
    s_reg : 1-D array of floats, shape is (nb_points,)
        A regular space grid, common to all time steps.
    *value_arrays_reg : 2-D arrays of floats, shape is (nb_times × nb_points)
        Interpolated values on the regular grid, for all time steps.
    """
    value_arrays = list(value_arrays)

    if ma.is_masked(s):
        # Crop masked array to remove useless parts
        imax = ma.notmasked_edges(s, axis=1)[1][1].max()
        s = s[:,:imax+1]
        # Masked values are replaced with NaN
        s = s.filled(nan)
        # Do the some on value arrays
        for i, value_array in enumerate(value_arrays):
            value_array = value_array[:,:imax+1]
            value_array = value_array.filled(nan)
            value_arrays[i] = value_array

    time_steps = arange(len(s))
    t_max = time_steps[-1]
    s_max = nanmax(s)
    nb_points = s.shape[1]
    # I-D array of regularly-spaced points
    s_reg = linspace(0, s_max, nb_points)
    # Initialize the regularly-spaced value arrays
    value_arrays_reg = []
    i = 0
    for value_array in value_arrays:
        i += 1
        value_array_reg = zeros_like(value_array) * nan
        for ti in time_steps:
            if isnan(value_array[ti]).all():
                # The organ was not detected on this image
                continue
            if isnan(value_array[ti,-1]):
                # Find index of first NaN element
                imax = flatnonzero(isnan(value_array[ti])).min()
            else:
                # Otherwise, use all points
                imax = nb_points
            if imax < 2:
                continue
            # Take only the relevant part of the irregularly-spaced array
            s_ti_max = s[ti,imax-1]
            # Corresponding max index of the regularly-spaced array
            s_reg_ti_imax = flatnonzero(s_reg < s_ti_max).max() + 1
            # 'pchip_interpolate' is used for interpolation.
            # PCHIP stands for Piecewise Cubic Hermite Interpolating Polynomial.
            # See https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html
            value_array_reg[ti,:s_reg_ti_imax] = interpolate.pchip_interpolate(
                    s[ti,:imax], value_array[ti,:imax], s_reg[:s_reg_ti_imax])
        value_arrays_reg.append(value_array_reg)

    return tuple([s_reg] + value_arrays_reg)


def get_differential_arc_length_for_one_image(tiges_data, tige, image, cutoff=5, pas=0.3):
    """Return the differential arc length of a tige, for a given image.

    'tiges_data' is a TigesManager instance.
    """
    xt, yt = tiges_data.xc[tige, image, :-cutoff], tiges_data.yc[tige, image, :-cutoff]
    dx, dy = diff(xt, 1), diff(-yt, 1)
    sdx, sdy = zeros_like(dx) - 3000, zeros_like(dy) - 3000

    # smoothing through convolution
    W = int(round((tiges_data.diam[tige].mean() / 2.) / pas) * 2)
    wind = ones(W, 'd')
    dxT = ma.hstack([dx[W-1:0:-1], dx, dx[-1:-W:-1]])
    dyT = ma.hstack([dy[W-1:0:-1], dy[:], dy[-1:-W:-1]])
    cx = convolve(wind / wind.sum(), dxT, mode='valid')[(W/2 - 1):-W/2 - 1]
    cy = convolve(wind / wind.sum(), dyT, mode='valid')[(W/2 - 1):-W/2 - 1]
    sdx[:len(cx)] = cx
    sdy[:len(cy)] = cy
    sdx = ma.masked_less_equal(sdx, -100.)
    sdy = ma.masked_less_equal(sdy, -100.)

    return sdx, sdy


def get_differential_arc_length(tiges_data, tige, cutoff=5, pas=0.3):
    """Return the differential arc length of a tige, for all images.

    'tiges_data' is a TigesManager instance.
    """
    xt, yt = tiges_data.xc[tige, :, :-cutoff], tiges_data.yc[tige, :, :-cutoff]
    dx, dy = diff(xt, 1), diff(-yt, 1)
    sdx, sdy = zeros_like(dx) - 3000, zeros_like(dy) - 3000

    for i in range(dx.shape[0]):
        sdxi, sdyi = get_differential_arc_length_for_one_image(tiges_data, tige, i,
                                                               cutoff=cutoff, pas=pas)
        sdx[i], sdy[i] = sdxi, sdyi

    return sdx, sdy


def integrate_diff_arc_length(sdx, sdy, image, scale=None):
    """
    Integrate the differential arc length of a tige, for a given image.

    Parameters
    ----------
    - sdx (ndarray): x-components of the differential arc length
    - sdy (ndarray): y-components of the differential arc length
    - image (int): image number
    - scale (float): conversion factor between pixels and a unit (optional)
    """
    s = cumsum(sqrt(sdx[image]**2 + sdy[image]**2))
    s -= s[0]   # arc length starts from 0

    if scale is not None:
        s *= scale

    return s


def get_arc_length(tiges_data, tige, image, cutoff=5, pas=0.3, scale=None):
    """Return the arc length of a tige, for a given image.

    'tiges_data' is a TigesManager instance.
    """
    sdx, sdy = get_differential_arc_length_for_one_image(
            tiges_data, tige, image, cutoff=cutoff, pas=pas)

    s = cumsum(sqrt(sdx**2 + sdy**2))
    s -= s[0]   # arc length starts from 0

    if scale is not None:
        s *= scale

    return s


def get_tige_curvatures_for_one_image(
        angles, s, angle_smoothing=False, window_width=30, return_angles=False):
    """Return the curvatures along an organ for a single image.

    Parameters:
    -----------
    angles: 1-D array of floats
        Angles along the organ skeleton.
    s: 1-D array of floats
        Curvilinear abscissa along the organ skeleton.
    angle_smoothing: Bool, default False
        If 'angle_smoothing' is True, 'angles' is smoothed with a
        moving window of width 'window_width'.
    window_width: int, default 30
        Width of the window used for smoothing angles,
        if 'angle_smoothing' is True.
    return_angles: Bool, default False
        If True, return the angles as a 1-D masked array, smoothed if
        'angle_smoothing' is true.
    """
    if angle_smoothing:
        smooth_angles = moving_average(angles, window_width=window_width)
    else:
        smooth_angles = angles
    curvatures = gradient(smooth_angles, s)
    if return_angles:
        return curvatures, smooth_angles
    else:
        return curvatures


def get_tige_curvatures(angles, s, radii=None, angle_smoothing=False, window_width=30,
                        trim_left=0, trim_right=0, mask=None,
                        return_angles=False, return_s=False, return_radii=False):
    """Return the curvatures along an organ for all images.

    Parameters:
    -----------
    angles: 2-D array of floats
        Angle along the organ skeleton, for all images
    s: 2-D array of floats
        Curvilinear abscissa along the organ skeleton, for all images.
    radii; 2-D array of floats, optional, default None.
        radius along the organ skeleton, for all images.
    angle_smoothing: Bool, default False
        If 'smoothing' is True, 'angles' is smoothed with a moving
        window of width 'window_width'.
    window_width: int, default 30
        Width of the window used for the smoothing.
    trim_left: int, default 0
        Number of points to trim on the left of the arrays.
    trim_right: int, default 0
        Number of points to trim on the right of the arrays.
    mask: a mask array for excluding images, default None
    return_angles: Bool, default False
        If True, return the angles as a 2-D masked array, smoothed if
        'angle_smoothing' is True, with the same shape as the
        curvature array.
    return_s: Bool, default False
        If True, return the organ curvilinear abscissa as a 2-D
        masked array, with the same shape as the curvature array.
    return_radii: Bool, default False
        If True and 'radii' given, return the organ radii as a 2-D
        masked array, with the same shape as the curvature array.
    """
    curvatures = zeros_like(angles) - 3000  # curvatures
    if return_angles:
        new_angles = zeros_like(angles) - 3000
    if return_s:
        new_s = zeros_like(angles) - 3000
    if return_radii and radii is not None:
        new_radii = zeros_like(angles) - 3000
    for i in range(len(angles)):  # loop on images
        angles_i_bool = angles[i].mask == False
        if not angles_i_bool.any():  # if no measurement for image i
            continue
        imax = flatnonzero(angles_i_bool).max() + 1
        angles_i = angles[i, trim_left:imax-trim_right]
        s_i = s[i, trim_left:imax-trim_right]
        C_i, smooth_angles = get_tige_curvatures_for_one_image(
                angles_i, s_i, angle_smoothing=True, window_width=window_width,
                return_angles=True)
        curvatures[i, :len(C_i)] = C_i
        if return_angles:
            new_angles[i, :len(smooth_angles)] = smooth_angles
        if return_s:
            new_s[i, :len(s_i)] = s_i
        if return_radii and radii is not None:
            R_i = radii[i, trim_left:imax-trim_right]
            new_radii[i, :len(R_i)] = R_i

    curvatures = ma.masked_equal(curvatures, -3000)
    curvatures = ma.masked_invalid(curvatures)

    if mask is None:
        mask = ones(len(curvatures), dtype=bool)

    curvatures = curvatures[mask]

    arrays_to_return = [curvatures]

    if return_angles:
        new_angles = ma.masked_equal(new_angles, -3000)
        new_angles = ma.masked_invalid(new_angles)
        new_angles = new_angles[mask]
        arrays_to_return.append(new_angles)

    if return_s:
        new_s = ma.masked_equal(new_s, -3000)
        new_s = ma.masked_invalid(new_s)
        new_s = new_s[mask]
        arrays_to_return.append(new_s)

    if return_radii:
        new_radii = ma.masked_equal(new_radii, -3000)
        new_radii = ma.masked_invalid(new_radii)
        new_radii = new_radii[mask]
        arrays_to_return.append(new_radii)

    if len(arrays_to_return) == 1:
        return curvatures
    else:
        return tuple(arrays_to_return)


def plot_sequence(data, tige_color=None, show_lims=True,
                  ydata='angle', tige_alpha=0.5):
    """
        Function to quickly plot sequence from pandas table

        tige_color -> dict[tige_id] = "color"
    """

    Nsec = data.sequence.unique()
    Ntige = data.tige.unique()

    # Automatic color
    if tige_color is None:
        tige_color = plt.cm.Set1(linspace(0, 1, len(Ntige) + 1))

    for i, tige in enumerate(Ntige):
        for sec in Nsec:
            # La couleur il faut enlever le alpha
            tc = tige_color[i]

            # Try except because number of tige may change for each sequence
            try:
                dataq = data.query('sequence == %i and tige == "%s"' % (sec, tige))
                dataq.plot(x='temps', y=ydata, ax=plt.gca(),
                           color=[tc], alpha=tige_alpha, legend=False)
            except Exception as e:
                print("Impossible de tracer la tige %s" % tige)
                print(e)
                traceback.print_exc()

    # Plot the mean over
    ax = plt.gca()
    for sec in Nsec:
        y_mean = data[data.sequence == sec].groupby('temps').mean()[ydata]
        ax.plot(data[data.sequence == sec].temps.unique(), y_mean, color='RoyalBlue', lw=2)

        if show_lims:
            # Plot sec limites
            yminmax = plt.ylim()
            tmin = data[data.sequence == sec].temps.min()
            tmax = data[data.sequence == sec].temps.max()

            ax.plot([tmin, tmin], yminmax, '--', color='gray')
            ax.plot([tmax, tmax], yminmax, '--', color='gray')

    # ylabel
    plt.ylabel(ydata)


###############################################################################


######################### TRACK PATTERN TO MAKE A STOP POINT ##################
def find_pattern(img, pattern, xy_pattern_center, max_box_shift=1, debug=False):
    # La taille du pattern
    pheight, pwidth = pattern.shape
    iheight, iwidth = img.shape
    # Point median
    p_xc, p_yc = xy_pattern_center

    # Borne de la zone d'exploration
    dx = max_box_shift * pwidth
    dy = max_box_shift * pheight
    good_d = max((dx, dy))

    binfx, bsupx = p_xc - good_d, p_xc + good_d
    binfy, bsupy = p_yc - good_d, p_yc + good_d

    # print(binfx,bsupx, binfy,bsupy)
    if binfx < 0:
        binfx = 0
    if binfy < 0:
        binfy = 0

    if bsupx >= iwidth:
        bsupx = iwidth - 1
    if bsupy >= iheight:
        bsupy = iheight - 1

    binfx, bsupx = int(binfx), int(bsupx)
    binfy, bsupy = int(binfy), int(bsupy)

    # Crop the image
    imgc = img[binfy:bsupy, binfx:bsupx].copy()

    if debug:
        plt.figure('cropped img')
        plt.imshow(imgc)

    # Find the pattern
    # patternc = cv2.blur(pattern, (5,5))
    # imgcc = cv2.blur(imgc, (5,5))
    sizeloc = good_d / 4
    if sizeloc % 2 == 0:
        sizeloc += 1

    if sizeloc < 5:
        sizeloc = 5

    patternb = cv2.adaptiveThreshold(pattern, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, sizeloc, -3)
    imgcb = cv2.adaptiveThreshold(imgc, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, sizeloc, -3)

    corr1 = signal.fftconvolve(imgcb, patternb[::-1, ::-1], mode='same')
    # corr2 = signal.fftconvolve(imgcc, patternc[::-1,::-1], mode='same')
    # y_raw, x_raw = unravel_index(np.argmax(corr), corr.shape)
    y_raw1, x_raw1 = where(corr1 == corr1.max())
    # y_raw2, x_raw2 = where(corr2==corr2.max())
    x_raw = x_raw1[0]
    y_raw = y_raw1[0]

    if debug:
        print(good_d)
        print(binfx, bsupx, binfy, bsupy)
        print(sizeloc)
        print(x_raw, y_raw)
    # res = cv2.matchTemplate(imgcb, patternb, cv2.TM_CCORR_NORMED)
    # vmin, vmax, imin, imax = cv2.minMaxLoc( res )
    # y_raw, x_raw = imax

    # Nouveau point de l'opposer du rectangle et celui du centre
    # y_nend, x_nend = y_raw+pheight, x_raw+pwidth
    # xnm, ynm = mean((x_raw,x_nend)), mean((y_raw,y_nend))
    xstart, xend = int(x_raw - pwidth / 2), int(x_raw + pwidth / 2)
    ystart, yend = int(y_raw - pheight / 2), int(y_raw + pheight / 2)
    xnm, ynm = 0.5 * (xstart + xend), 0.5 * (ystart + yend)
    new_pattern = imgc[int(ystart):int(yend) + 1, int(xstart):int(xend) + 1].copy()

    if debug:
        plt.figure('pattern canny')
        plt.cla()
        plt.subplot(131)
        plt.imshow(patternb)
        plt.subplot(132)
        plt.imshow(imgcb)
        plt.plot((xstart, xend, xend, xstart, xstart), (ystart, ystart, yend, yend, ystart), 'r--')
        plt.plot(xnm, ynm, 'mo')
        plt.plot(x_raw, y_raw, 'wo')
        plt.subplot(133)
        plt.imshow(corr1)

        plt.figure('cropped img')
        plt.plot(xnm, ynm, 'mo')
        plt.figure('new_pattern')
        plt.imshow(new_pattern)

    # Remet les points dans les coordonnees generale de img
    return xnm + binfx, ynm + binfy, new_pattern


###############################################################################
#                        PROCESSING OF LAGRANGIAN MARKS                       #
###############################################################################

# https://www.geeksforgeeks.org/check-if-two-given-line-segments-intersect/

def orientation(A, B, C):
    """Return the orientation of the triedron ABC.

    Returns
      * 1 if the orientation is positive;
      * -1 if the orientation is negative;
      * 0 if the points are colinear.
    """
    return sign((B[1] - A[1]) * (C[0] - B[0])
                - (B[0] - A[0]) * (C[1] - B[1]))

def do_intersect(A, B, C, D):
    """Return True if the line segments AB and CD intersect."""
    return orientation(A, C, D) != orientation(B, C, D) \
            and orientation(A, B, C) != orientation(A, B, D)
