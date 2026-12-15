"""Integrate a finite-depth free surface and a pressure-driven liner surge coordinate."""
import argparse
import json
from pathlib import Path

import numpy as np


GRAVITY = 9.81
DENSITY = 1025.0
DEPTH = 40.0
MASS = 52e6
SPEED = 8.6
THRUST = -2.6e6
DRAG = abs(THRUST) / SPEED**2
FPS = 24
WARMUP = 20.0
FRAMES = 96

# Film ship waterline stations, in metres, relative to its centre.
STATION_X = np.array([-134.5, -130, -125, -117, -105, -90, -72, -45, 45, 68, 83, 100, 115, 126, 132, 134.5])
HALF_BEAM = np.array([0.05, 1.15, 2.65, 4.95, 8.15, 11.05, 13.12, 14.1, 14.1, 13.7, 12.86, 11.22, 8.72, 6.15, 3.35, 0.1])


class Sea:
    def __init__(self, dx, dt):
        self.dx = dx
        self.dt = dt
        nx, ny = int(1664 / dx), int(1024 / dx)
        self.x = (np.arange(nx) - nx / 2) * dx
        self.y = (np.arange(ny) - ny / 2) * dx
        self.ix = np.flatnonzero((self.x >= -240) & (self.x <= 320))
        self.iy = np.flatnonzero(np.abs(self.y) <= 160)
        self.shape = (ny, nx)
        self.kx = 2 * np.pi * np.fft.rfftfreq(nx, dx)[None, :]
        self.ky = 2 * np.pi * np.fft.fftfreq(ny, dx)[:, None]
        k = np.hypot(self.kx, self.ky)
        self.dtn = k * np.tanh(k * DEPTH)
        self.omega = np.sqrt(GRAVITY * self.dtn)
        self.cos = np.cos(self.omega * dt)
        self.sin_over_omega = dt * np.sinc(self.omega * dt / np.pi)
        self.constant_force = 0.5 * dt**2 * np.sinc(self.omega * dt / (2*np.pi))**2
        self.cell_norm = dx**2 / (nx * ny)
        self.weights = np.ones((1, nx // 2 + 1)) * 2
        self.weights[:, [0, -1]] = 1
        x, y = self.x[None, :], self.y[:, None]
        # Smoothed equivalent pressure, chosen for a linear small-slope regime.
        # The bow and stern lobes approximate entry/exit loading, not hydrostatic support.
        longitudinal = np.interp(self.x, STATION_X, HALF_BEAM, left=0.0, right=0.0)
        beam = self._smooth(longitudinal, sigma_cells=8/dx)
        sections = 3500 * beam / np.max(HALF_BEAM) * np.exp(-0.5*(y / (4+0.68*beam))**2)
        bow = 4200 * np.exp(-0.5*((x + 111)/12)**2 - 0.5*(y/7)**2)
        stern = 2700 * np.exp(-0.5*((x - 108)/17)**2 - 0.5*(y/8)**2)
        self.pressure = np.fft.rfft2(sections + bow + stern)
        # A continuously translated Nyquist mode has no real-valued sine partner.
        self.pressure[:, -1] = 0
        self.pressure[ny // 2, :] = 0
        self.modes = [(5, 3, 0.14, 0.4), (-9, 4, 0.085, 1.8), (14, -5, 0.06, -0.9)]

    @staticmethod
    def _smooth(a, sigma_cells):
        offsets = np.arange(-int(4*sigma_cells), int(4*sigma_cells)+1)
        weights = np.exp(-0.5*(offsets/sigma_cells)**2)
        return np.convolve(a, weights/weights.sum(), mode="same")

    def incident(self, t):
        x, y = self.x[None, :], self.y[:, None]
        z = np.zeros(self.shape)
        rate = np.zeros(self.shape)
        for mx, my, amp, phase in self.modes:
            kx = 2*np.pi*mx / (self.shape[1]*self.dx)
            ky = 2*np.pi*my / (self.shape[0]*self.dx)
            k = np.hypot(kx, ky)
            w = np.sqrt(GRAVITY*k*np.tanh(k*DEPTH))
            p = kx*x + ky*y - w*t + phase
            z += amp*np.cos(p)
            rate += amp*w*np.sin(p)
        return z, rate

    def load(self, x, t, enabled):
        if not enabled:
            return 0.0
        # Four seconds of smooth start before the twenty-second lead-in ends.
        s = np.clip((t + WARMUP)/4, 0., 1.)
        ramp = s*s*(3-2*s)
        return (ramp*self.pressure) * np.exp(-1j*self.kx*x)

    def reaction(self, z, pressure):
        # F_x = -integral p (partial_x eta) dA. Parseval on the real FFT grid.
        return -self.cell_norm * float(np.sum(self.weights * (np.conj(pressure)*1j*self.kx*z).real))

    def advance_wave(self, z, v, p):
        force = -self.dtn*p/DENSITY
        return (self.cos*z + self.sin_over_omega*v + self.constant_force*force,
                self.cos*v - self.omega**2*self.sin_over_omega*z + self.sin_over_omega*force)

    def run(self, pressure=True, feedback=True, all_surfaces=True):
        start = -WARMUP
        end = (FRAMES-1)/FPS
        z0, v0 = self.incident(start)
        z, v = np.fft.rfft2(z0), np.fft.rfft2(v0)
        x = WARMUP*SPEED
        speed = -SPEED
        p = self.load(x, start, pressure)
        wave_force = self.reaction(z, p) if pressure else 0.0
        stride = round(1/(FPS*self.dt))
        first = round(-start/self.dt)
        surfaces, history = [], []
        for step in range(round((end-start)/self.dt)+1):
            t = start + step*self.dt
            if step >= first and (step-first) % stride == 0:
                history.append((t, x, speed, wave_force))
                if all_surfaces or len(history) == FRAMES:
                    grid = np.fft.irfft2(z, s=self.shape, axes=(0,1))
                    surfaces.append(grid[np.ix_(self.iy,self.ix)].astype(np.float32))
            if step == round((end-start)/self.dt):
                break
            force = THRUST - DRAG*speed*abs(speed) + (wave_force if feedback else 0.)
            half_speed = speed + 0.5*self.dt*force/MASS
            next_x = x + self.dt*half_speed
            mid = self.load((x+next_x)/2, t+self.dt/2, pressure)
            z, v = self.advance_wave(z, v, mid)
            wave_force = self.reaction(z, self.load(next_x,t+self.dt,pressure)) if pressure else 0.
            next_force = THRUST - DRAG*half_speed*abs(half_speed) + (wave_force if feedback else 0.)
            speed = half_speed + 0.5*self.dt*next_force/MASS
            x = next_x
        return np.stack(surfaces), np.array(history), z


def solve(out, dx, rate):
    out.mkdir(parents=True, exist_ok=False)
    sea = Sea(dx, 1/rate)
    elevation, motion, _ = sea.run()
    control, baseline, modes = sea.run(pressure=False, feedback=False)
    _, open_loop, _ = sea.run(feedback=False, all_surfaces=False)
    end = (FRAMES-1)/FPS
    known, _ = sea.incident(end)
    error = float(np.max(np.abs(np.fft.irfft2(modes, s=sea.shape, axes=(0,1))-known)))
    x, y = sea.x[sea.ix], sea.y[sea.iy]
    wake = elevation-control
    external = np.abs(y)[:,None] > 18
    outside = wake[:, np.broadcast_to(external, wake.shape[1:])]
    slope = np.gradient(elevation.astype("f8"), dx, axis=(1,2))
    summary = {
        "method": "finite-depth linear potential flow plus two-way reduced surge dynamics",
        "units": "m, m/s, s, Pa, N", "density_kg_m3": DENSITY, "gravity_m_s2": GRAVITY,
        "depth_m": DEPTH, "ship_mass_kg": MASS, "ship_initial_speed_m_s": -SPEED,
        "domain_xy_m": [1664,1024], "dx_m": dx, "step_hz": rate, "warmup_s": WARMUP,
        "visible_frames": len(motion), "fps": FPS,
        "filmed_travel_m": float(motion[0,1]-motion[-1,1]),
        "external_wake_peak_abs_m": float(np.max(np.abs(outside))),
        "external_wake_rms_m": float(np.sqrt(np.mean(outside**2))),
        "max_surface_slope": float(np.max(np.hypot(*slope))),
        "mean_surge_wave_force_N": float(motion[:,3].mean()),
        "force_range_N": [float(motion[:,3].min()), float(motion[:,3].max())],
        "feedback_minus_prescribed_end_x_m": float(motion[-1,1]-open_loop[-1,1]),
        "feedback_minus_prescribed_end_velocity_m_s": float(motion[-1,2]-open_loop[-1,2]),
        "wave_free_surge_displacement_error_m": float(np.max(abs(baseline[:,1]+SPEED*baseline[:,0]))),
        "unforced_analytical_elevation_error_m": error,
        "depth_wave_speed_upper_bound_m_s": float(np.sqrt(GRAVITY*DEPTH)),
        "controls": ["same incident water, no pressure footprint", "same moving load, zero wave feedback to hull"]
    }
    if (len(motion) != FRAMES or error > 2e-9 or summary["wave_free_surge_displacement_error_m"] > 1e-8
            or not 0.005 < summary["external_wake_peak_abs_m"] < 3
            or summary["max_surface_slope"] > 0.35
            or abs(summary["feedback_minus_prescribed_end_velocity_m_s"]) < 1e-4):
        raise RuntimeError("Ship-wave checks failed: " + json.dumps(summary))
    np.savez_compressed(out/"wave-field.npz", x_m=x, y_m=y, surface_z_m=elevation,
                        no_hull_z_m=control, motion=motion, no_feedback_motion=open_loop,
                        no_hull_motion=baseline)
    (out/"wave-checks.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="New output directory")
    cli.add_argument("--dx", choices=(2, 4), type=int, default=4, help="Spatial step in metres")
    cli.add_argument("--hz", choices=(24, 48, 96), type=int, default=24)
    args = cli.parse_args()
    solve(args.output, args.dx, args.hz)
