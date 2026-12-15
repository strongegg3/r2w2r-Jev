"""Camera basis shared by calibrated marine and studio coordinate systems."""
import numpy as np
from scipy.spatial.transform import Rotation


def basis(az, el):
    a,e = np.deg2rad([az,el])
    return np.array([[np.cos(a), -np.sin(a)*np.sin(e), np.sin(a)*np.cos(e)],
                     [np.sin(a), np.cos(a)*np.sin(e), -np.cos(a)*np.cos(e)],
                     [0., np.cos(e), np.sin(e)]])


def lens_basis(az,el,roll):
    return basis(az,el) @ Rotation.from_euler('z',roll,degrees=True).as_matrix()
