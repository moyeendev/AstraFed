"""Uplink aggregation from a ground-device cluster to a passing satellite.

``aircomp``: all devices of the cluster transmit their updates at once in one block of
``ceil(d/2)`` complex symbols (two real entries per symbol). Truncated channel inversion aligns
the amplitudes; the residual phase of each device grows during the block with its residual
frequency offset, which follows from the pass geometry:

* the true Doppler ``-f_c (u_k . v) / c`` of device ``k`` (line of sight ``u_k``, satellite
  velocity ``v`` in the Earth-fixed frame);
* minus the Doppler the device predicts from the broadcast ephemeris, whose position and
  velocity errors ``(dr, dv)`` are *common to all devices* of the pass;
* plus a residual oscillator offset after synchronising to the satellite beacon.

Pilots every ``repilot_symbols`` symbols reset the phase reference: each device's phase error is
a pilot-estimation error (variance ``1 / (2 SNR_pilot)``) plus ``2 pi df_k (gap + j / B)`` for the
``j``-th symbol after the pilot. The timing error ``u_k . dr / c`` attenuates the matched-filter
output by ``sinc(B dtau)``. The analytic aggregation error of
a pass, given these realisations, is returned along with the signal-level estimate.

``tdma``: devices send quantised updates one after another at their instantaneous Shannon rate
during the pass, best first, until the pass ends; the satellite averages those it received.

``ideal``: exact mean of all devices, the reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astrafed.core.registry import register
from astrafed.orbits.constants import C_KM_S, K_BOLTZMANN_DBW, OMEGA_E
from astrafed.orbits.frames import eci_to_ecef


def sat_ecef_state(const, epoch, sat: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Earth-fixed position (km) and velocity (km/s) of satellite ``sat`` at times ``t``."""
    t = np.atleast_1d(np.asarray(t, float))
    r, v = const.state(t, np.full(len(t), sat))
    if epoch.earth_rotation:
        w = np.array([0.0, 0.0, OMEGA_E])
        v = v - np.cross(w, r)
    th = epoch.gmst(t)
    return eci_to_ecef(r, th), eci_to_ecef(v, th)


@dataclass
class _Budget:
    freq_hz: float = 2.0e9
    bandwidth_hz: float = 180e3
    p_max_dbm: float = 23.0
    device_gain_dbi: float = 0.0
    sat_gt_dbk: float = -12.0
    misc_loss_db: float = 2.0

    def snr_db(self, range_km: np.ndarray) -> np.ndarray:
        fspl = 20 * np.log10(4 * np.pi * np.asarray(range_km) * 1e3 * self.freq_hz / 299792458.0)
        return (self.p_max_dbm - 30 + self.device_gain_dbi + self.sat_gt_dbk - fspl
                - self.misc_loss_db - K_BOLTZMANN_DBW - 10 * np.log10(self.bandwidth_hz))


@register("aircomp", "aircomp")
@dataclass
class AirCompUplink(_Budget):
    """Over-the-air aggregation of a cluster's updates during one pass (see module doc)."""

    trunc_snr_db: float = -10.0
    ephem_pos_err_m: float = 10.0
    ephem_vel_err_mps: float = 0.05
    cfo_ppm: float = 0.1
    pilot_snr_db: float = 20.0
    repilot_symbols: int = 64
    gap_s: float = 0.0
    doppler_comp: bool = True
    when: str = "culmination"

    def block_seconds(self, d: int) -> float:
        """Air time of ``d`` real entries, including one pilot symbol per pilot interval."""
        L = int(np.ceil(d / 2))
        P = self.repilot_symbols if self.repilot_symbols else L
        return float((L + np.ceil(L / P)) / self.bandwidth_hz)

    def realise(self, dev_ecef: np.ndarray, r_sat: np.ndarray, v_sat: np.ndarray,
                rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Draw the per-device channel and synchronisation errors of one pass."""
        K = len(dev_ecef)
        los = r_sat[None, :] - dev_ecef
        rng_km = np.linalg.norm(los, axis=1)
        u = los / rng_km[:, None]
        dr = rng.standard_normal(3) * self.ephem_pos_err_m * 1e-3  # km, common to all devices
        dv = rng.standard_normal(3) * self.ephem_vel_err_mps * 1e-3  # km/s, common
        f_true = -self.freq_hz * (u @ v_sat) / C_KM_S
        f_pred = -self.freq_hz * (u @ (v_sat + dv)) / C_KM_S
        resid = (f_true - f_pred) if self.doppler_comp else f_true
        resid = resid + rng.standard_normal(K) * self.cfo_ppm * 1e-6 * self.freq_hz
        dtau = (u @ dr) / C_KM_S  # s
        amp = np.sinc(self.bandwidth_hz * dtau)
        snr = 10 ** (self.snr_db(rng_km) / 10)
        return {"range_km": rng_km, "doppler_hz": f_true, "resid_hz": resid, "amp": amp,
                "snr": snr}

    def aggregate(self, deltas: np.ndarray, real: dict[str, np.ndarray],
                  rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
        """Signal-level over-the-air estimate of the *mean* update of the active devices."""
        K, d = deltas.shape
        active = real["snr"] >= 10 ** (self.trunc_snr_db / 10)
        if not active.any():
            return np.zeros(d), {"n": 0, "nmse": np.nan, "nmse_analytic": np.nan, "eta_db": np.nan}
        X = deltas[active]
        if d % 2:
            X = np.concatenate([X, np.zeros((len(X), 1))], axis=1)
        x = X[:, 0::2] + 1j * X[:, 1::2]  # (Ka, L)
        L = x.shape[1]
        c = np.sqrt(np.max(np.mean(np.abs(x) ** 2, axis=1)))  # per-device average power <= 1
        c = c if c > 0 else 1.0
        x = x / c
        eta = float(np.min(real["snr"][active]))
        P = self.repilot_symbols if self.repilot_symbols else L
        seg = np.arange(L) // P
        Ka = int(active.sum())
        phi0 = rng.standard_normal((Ka, int(seg[-1]) + 1)) / np.sqrt(
            2 * 10 ** (self.pilot_snr_db / 10))
        j = np.arange(L) % P
        phase = (phi0[:, seg] + 2 * np.pi * real["resid_hz"][active, None]
                 * (self.gap_s + (j[None, :] + 1) / self.bandwidth_hz))
        gain = real["amp"][active, None] * np.exp(1j * phase)
        noise = (rng.standard_normal(L) + 1j * rng.standard_normal(L)) / np.sqrt(2)
        y = np.sqrt(eta) * np.sum(gain * x, axis=0) + noise
        s_hat = c * y / np.sqrt(eta)
        est = np.empty(2 * L)
        est[0::2], est[1::2] = s_hat.real, s_hat.imag
        est = est[:d] / active.sum()
        true = deltas[active].mean(axis=0)
        mis = c * np.sum((gain - 1) * x, axis=0)
        ana = (np.sum(np.abs(mis) ** 2) + L * c**2 / eta) / active.sum() ** 2
        den = float(np.sum(true**2)) or 1.0
        return est, {"n": int(active.sum()), "nmse": float(np.sum((est - true) ** 2) / den),
                     "nmse_analytic": float(ana / den), "eta_db": 10 * np.log10(eta)}


@register("aircomp", "tdma")
@dataclass
class TDMAUplink(_Budget):
    """Digital orthogonal uploads, best device first, until the pass ends."""

    bits_per_entry: int = 16
    eta: float = 0.7
    step_s: float = 1.0

    def schedule(self, dev_ecef: np.ndarray, r_sat: np.ndarray, t: np.ndarray, d: int) -> np.ndarray:
        """Indices of the devices whose uploads of ``d`` entries complete within the samples
        ``t`` (satellite positions ``r_sat[T, 3]``), in the order they are served."""
        rng_km = np.linalg.norm(r_sat[None, :, :] - dev_ecef[:, None, :], axis=-1)  # (K, T)
        rate = self.eta * self.bandwidth_hz * np.log2(1 + 10 ** (self.snr_db(rng_km) / 10))
        dt = np.diff(t)
        cum = np.concatenate([np.zeros((len(dev_ecef), 1)),
                              np.cumsum(0.5 * (rate[:, 1:] + rate[:, :-1]) * dt, axis=1)], axis=1)
        bits = d * self.bits_per_entry
        order = np.argsort(-rate.mean(axis=1))
        cursor, served = t[0], []
        for k in order:
            c0 = np.interp(cursor, t, cum[k])
            if cum[k, -1] - c0 < bits:
                continue
            cursor = float(np.interp(c0 + bits, cum[k], t))
            served.append(int(k))
        return np.array(served, int)


@register("aircomp", "ideal")
@dataclass
class IdealUplink:
    """Error-free mean of all devices in one instant (reference)."""
