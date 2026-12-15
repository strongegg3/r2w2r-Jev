"""Mark and time the practical hand-to-hand transfer in the existing hero coordinates."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 24
COUNT = 84
ROSE_LINK = 'Link_047'
ROBOT_LINK = 'Link_041'
TOUCH = 46
RELEASE = 54


def ease(t, a, b):
    u = np.clip((np.asarray(t) - a) / (b - a), 0., 1.)
    return u**3 * (10 + u * (-15 + u*6))


def arm_tick(frame):
    return int(round(350*(1-ease(frame, 0, TOUCH-7))))


def finger_tick(frame):
    return int(round(960 + 98*(1-ease(frame, TOUCH-10, TOUCH))))


def offer(frame, robot):
    destination = robot['pinch_xyz_m'][0].astype(float)
    u = ease(frame, 1, TOUCH-10)
    # The arm approaches the space between the open pads along its own side,
    # with a small lift followed by the settling of its wrist.
    start = np.array([-.052, .242, .135])
    finish = np.array([-.001, .006, .0315])
    return destination + (1-u)*start + u*finish + np.array([0.,0.,.039*np.sin(np.pi*u)])


def withdraw(frame):
    u = ease(frame, RELEASE, 78)
    return np.array([.045*u, .205*u, .075*u])
