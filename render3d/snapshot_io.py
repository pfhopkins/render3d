"""Snapshot reading for render3d.

Reads GIZMO-family HDF5 snapshots (FIRE, STARFORGE, idealized, cosmological —
anything using the standard PartTypeN/Header schema) directly, independent of
gizmopy. This keeps render3d usable on a bare .hdf5 file with no naming
convention (e.g. an ICs file) as well as on a full sdir/snum simulation
archive. gizmopy (if importable, i.e. $PYDIR on sys.path) is used only as an
optional source of stellar population synthesis luminosities
(StellarLuminosity_* fields), which require its compiled SPS tables.

Port notes (see render3d design doc, Appendix A):
  - filename resolution: modeled on gizmopy/load_from_snapshot.py:check_if_filename_exists
  - cosmological unit conversion table: gizmopy/load_from_snapshot.py:load_from_snapshot (lines ~213-227)
  - get_temperature: gizmopy/load_fire_snap.py:get_temperature (ported verbatim)
  - return_rotation_matrix / return_perp_vectors / get_angmom_projection_vectors:
    pfh_python visualization/image_maker.py
"""
from __future__ import annotations

import os
import glob
import warnings
from dataclasses import dataclass, field as _dc_field
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import h5py

try:
    import gizmopy.load_fire_snap as _gizmopy_fire  # noqa: F401
    HAVE_GIZMOPY = True
except ImportError:
    HAVE_GIZMOPY = False


# ---------------------------------------------------------------------------
# ParticleField: the common data container everything downstream operates on
# ---------------------------------------------------------------------------

@dataclass
class ParticleField:
    """Recentered + rotated particle data for one particle type.

    pos, mass, hsml are always present. `fields` holds every requested
    (possibly derived) scalar/vector array, keyed by its original field
    name (e.g. 'Density', 'Temperature', 'MagneticField'). `meta` carries
    header info and provenance (center used, rotation matrix, periodicity).
    """

    pos: np.ndarray
    mass: np.ndarray
    hsml: np.ndarray
    fields: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.fields[key]

    def __contains__(self, key: str) -> bool:
        return key in self.fields

    @property
    def n(self) -> int:
        return self.pos.shape[0]


# ---------------------------------------------------------------------------
# Filename resolution (port of check_if_filename_exists)
# ---------------------------------------------------------------------------

def _snap_ext(snum: int, four_char: bool = False) -> str:
    ext = "00" + str(snum)
    if snum >= 10:
        ext = "0" + str(snum)
    if snum >= 100:
        ext = str(snum)
    if four_char:
        ext = "0" + ext
    if snum >= 1000:
        ext = str(snum)
    return ext


def _resolve_snapshot_files(source, snum=0, snapshot_name="snapshot", snapdir_name="snapdir",
                             extension=".hdf5", four_char=False):
    """Return (list_of_file_paths, resolved_extension).

    `source` may be:
      - a direct path to an existing .hdf5 file (used as-is; if its header
        says NumFilesPerSnapshot>1 and the filename contains a '.0.'-style
        part index, sibling files are inferred by substitution).
      - a directory (sdir), resolved via `snum` using the same naming
        heuristics as GIZMO's load_from_snapshot.py.
    """
    if os.path.isfile(source):
        files = [source]
        try:
            with h5py.File(source, "r") as f:
                numfiles = int(f["Header"].attrs.get("NumFilesPerSnapshot", 1))
        except Exception:
            numfiles = 1
        if numfiles > 1:
            base, ext = os.path.splitext(source)
            if base.endswith(".0"):
                stem = base[:-2]
                candidates = [f"{stem}.{i}{ext}" for i in range(numfiles)]
                if all(os.path.exists(c) for c in candidates):
                    files = candidates
                else:
                    warnings.warn(
                        f"Header reports {numfiles} sub-files but siblings of {source} "
                        "were not all found; reading only the given file (may be incomplete)."
                    )
        return files, os.path.splitext(source)[1]

    sdir = source
    for extension_touse in [extension, ".h5", ".bin", ""]:
        ext = _snap_ext(snum, four_char=four_char)
        fname_base = f"{sdir}/{snapshot_name}_{ext}"
        s0 = sdir.rstrip("/").split("/")
        snapdir_specific = s0[-1] if len(s0[-1]) > 1 else (s0[-2] if len(s0) > 1 else s0[-1])

        candidates_base = [
            fname_base,
            f"{sdir}/snap_{ext}",
            f"{sdir}/snap_{snapdir_specific}_{ext}",
            f"{sdir}/{snapdir_name}_{ext}/{snapshot_name}_{ext}",
            f"{sdir}/{snapdir_name}_{ext}/snap_{ext}",
        ]
        for base in candidates_base:
            single = base + extension_touse
            if os.path.exists(single) and os.stat(single).st_size > 0:
                return [single], extension_touse
            multi0 = base + ".0" + extension_touse
            if os.path.exists(multi0) and os.stat(multi0).st_size > 0:
                try:
                    with h5py.File(multi0, "r") as f:
                        numfiles = int(f["Header"].attrs.get("NumFilesPerSnapshot", 1))
                except Exception:
                    numfiles = 1
                files = [base + f".{i}" + extension_touse for i in range(numfiles)]
                if all(os.path.exists(fp) for fp in files):
                    return files, extension_touse
    raise FileNotFoundError(
        f"Could not resolve a snapshot for source={source!r}, snum={snum!r}. "
        "Pass a direct path to a .hdf5 file, or a valid sdir with matching snum."
    )


# ---------------------------------------------------------------------------
# Low-level reader: multi-file concat + unit conversion, no naming assumptions
# beyond the standard GIZMO PartTypeN/Header HDF5 schema.
# ---------------------------------------------------------------------------

_HUBBLE_LENGTH = {"Coordinates", "SmoothingLength", "KernelMaxRadius"}
_HUBBLE_VELOCITY = {"Velocities"}
_HUBBLE_DENSITY = {"Density", "Pressure"}
_HUBBLE_MASS = {"Masses"}

# Standard astronomical length units in cm, for deriving a human-readable
# scale-bar/panel-label unit from a snapshot's own UnitLength_In_CGS header
# value -- **real bug fix, 2026-07-31** [Phil: "don't assume everything has
# AU units, they dont. FIRE for example the units are comoving kiloparsec/h"].
# Every render3d gallery image up to this point hardcoded unit="AU" at the
# api.py call sites regardless of which snapshot was being rendered --
# correct only for the forgedinfire family (UnitLength_In_CGS=1.496e13 cm,
# exactly 1 AU) and silently WRONG (not just cosmetically off, a real
# mislabeled physical figure) for every other test snapshot: fire_m11i
# (UnitLength_In_CGS=4.5378e21 cm = 1 kpc / HubbleParam(0.68) -- i.e. this
# run's parameter file baked h into the unit itself, so raw Coordinates are
# stored in comoving kpc/h and the label must say so unless/until the a/h
# correction below has actually been applied), sedov/blob (UnitLength_In_CGS
# = 3.085678e21 cm = 1 kpc exactly, even though these are idealized small-
# scale test problems -- that's genuinely what their headers declare, not a
# render3d assumption), core (UnitLength_In_CGS=3.085678e18 cm = 1 pc). See
# `_derive_unit_label` below and its use in `load_particles`'s meta dict.
_UNIT_CM = {"pc": 3.0856775814913673e18, "AU": 1.495978707e13,
           "kpc": 3.0856775814913673e21, "Mpc": 3.0856775814913673e24,
           "Rsun": 6.957e10}


def _nearest_unit(value_cgs: float):
    """Nearest standard-unit (name, |log10 ratio|) to `value_cgs`, or
    (None, inf) if value_cgs isn't positive."""
    if not value_cgs or value_cgs <= 0:
        return None, float("inf")
    best_name, best_dist = None, float("inf")
    for name, cm in _UNIT_CM.items():
        dist = abs(np.log10(value_cgs / cm))
        if dist < best_dist:
            best_name, best_dist = name, dist
    return best_name, best_dist


def _derive_unit_label(unit_length_cgs: float, cosmological: bool, units_to_physical: bool,
                       hubble: float) -> str:
    """Map a snapshot's UnitLength_In_CGS to a human-readable unit name, so
    panel labels/scale bars report the unit the numbers are ACTUALLY in
    rather than a hardcoded guess (**real bug, see the module-level note
    above `_UNIT_CM`**: every render3d call site previously hardcoded
    unit="AU" regardless of snapshot).

    Two cases, checked in order (tolerance 1% -- GIZMO unit choices are exact
    multiples of cm/AU/pc/kpc/Mpc in every test snapshot checked, not
    approximate, so a loose match would risk mislabeling rather than falling
    back honestly):
    1. `unit_length_cgs` itself matches a standard unit directly (e.g.
       forgedinfire's 1.496e13 cm = AU exactly, core's 3.0857e18 cm = pc
       exactly) -- use that name, with a 'c'+'/h' comoving-per-h wrapper only
       if the caller asked for raw (not physical-converted) cosmological
       units.
    2. `unit_length_cgs * hubble` matches instead (found on fire_m11i:
       UnitLength_In_CGS=4.5378e21 cm = (1 kpc)/HubbleParam(0.68) exactly --
       this snapshot's own parameter file baked 1/h directly into its
       UnitLength_In_CGS rather than the more common convention of a
       fixed, h-independent UnitLength_in_cm with h handled purely via the
       separate ascale*hinv array correction already applied to Coordinates
       -- see load_particles/`_HUBBLE_LENGTH`).

       **Labeling fix, 2026-07-31 (this session), superseding the prior
       "always 'ckpc/h' regardless of units_to_physical" behavior**: that
       was actually self-inconsistent with branch 1 immediately above, which
       DOES switch its label based on whether the ascale*hinv correction was
       applied. Branch 2 must do the same: when `units_to_physical=True`,
       `load_particles`/`SnapshotReader._convert_units` HAS already
       multiplied the raw (native kpc/h-valued, per this branch's own match)
       Coordinates array by `ascale*hinv` -- so labeling the result
       'ckpc/h' would describe the *raw*, uncorrected quantity, not the
       actual numbers the caller has in hand. Verified this is exactly
       gizmopy's own `load_from_snapshot` reference behavior too (this
       session cross-checked byte-for-byte: `SnapshotReader.read('Coordinates',0)`
       vs `gizmopy.load_from_snapshot.load_from_snapshot('Coordinates',0,...)`
       on fire_m11i's real file -- max abs diff 0.0), so render3d is not
       diverging from ground truth here, just correcting its own label logic
       to match what its own numeric pipeline actually does.

       **Still explicitly unresolved (do not read the corrected label as a
       resolution of this)**: whether that a/h correction is *itself*
       physically appropriate for a snapshot whose own `UnitLength_In_CGS`
       already bakes in `1/h` is a genuine ambiguity this session could not
       settle -- gizmopy's `load_from_snapshot` applies `ascale*hinv`
       *unconditionally* to the raw stored numbers, with NO branch on
       `UnitLength_In_CGS`'s value at all (confirmed by reading its source,
       `visualization`-adjacent `gizmopy/load_from_snapshot.py` lines
       ~213-227) -- so render3d matching that behavior exactly is the
       correct "port, don't re-derive" outcome, but it means BOTH gizmopy
       and render3d would apply the same correction to this same file,
       and if this run's own `1/h`-baked `UnitLength_In_CGS` means the
       correction is already accounted for in the unit's own definition,
       BOTH tools would be double-correcting by one extra factor of `1/h`
       (~47% for this snapshot's h=0.68) -- unverifiable without an
       independent physical cross-check (e.g. a known physical scale for
       this m11i run) this session does not have. The `[h?]` suffix below
       flags this honestly in the label rather than asserting either
       'kpc' or 'kpc/h' with unwarranted confidence.

    Falls back to 'code units' (not a wrong guess) if neither matches within
    tolerance."""
    name, dist = _nearest_unit(unit_length_cgs)
    if dist <= 0.01:
        if cosmological and not units_to_physical:
            return f"c{name}/h"
        return name

    if hubble and hubble > 0:
        name_h, dist_h = _nearest_unit(unit_length_cgs * hubble)
        if dist_h <= 0.01:
            if cosmological and not units_to_physical:
                return f"c{name_h}/h"
            # units_to_physical=True: ascale*hinv has already been applied
            # to the raw (native name_h/h-valued) numbers -- label as the
            # physical unit name, but flag the unresolved double-h-count
            # ambiguity explicitly rather than asserting a clean 'kpc'.
            return f"{name_h} [h?]"

    return "code units"


class SnapshotReader:
    """Owns the resolved file list + header for one snapshot; reads datasets on demand."""

    def __init__(self, source, snum=0, units_to_physical=True, **kwargs):
        self.files, self._ext = _resolve_snapshot_files(source, snum=snum, **kwargs)
        with h5py.File(self.files[0], "r") as f:
            self.header = {k: _to_native(v) for k, v in f["Header"].attrs.items()}
        self.units_to_physical = units_to_physical
        time = float(self.header.get("Time", 1.0))
        z = float(self.header.get("Redshift", 0.0))
        self.hubble = float(self.header.get("HubbleParam", self.header.get("Hubble_Param", 1.0)))
        self.cosmological = abs(time * (1.0 + z) - 1.0) < 1e-6
        self.ascale = time if self.cosmological else 1.0
        self.boxsize = float(self.header.get("BoxSize", 0.0))
        self._cache: Dict[tuple, np.ndarray] = {}

    def keys(self, ptype: int):
        with h5py.File(self.files[0], "r") as f:
            grp = f"PartType{ptype}"
            if grp not in f:
                return []
            return list(f[grp].keys())

    def npart_total(self, ptype: int) -> int:
        npart = self.header.get("NumPart_Total")
        return int(npart[ptype]) if npart is not None else 0

    def read(self, value: str, ptype: int, axis_mask=None) -> np.ndarray:
        cache_key = (value, ptype, axis_mask)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if self.npart_total(ptype) < 1:
            return np.zeros(0)

        chunks = []
        for fpath in self.files:
            with h5py.File(fpath, "r") as f:
                grp_name = f"PartType{ptype}"
                if grp_name not in f:
                    continue
                grp = f[grp_name]
                npart_here = int(f["Header"].attrs["NumPart_ThisFile"][ptype])
                if npart_here == 0:
                    continue
                if value == "Masses" and "Masses" not in grp:
                    mtab = self.header.get("MassTable")
                    m0 = float(mtab[ptype]) if mtab is not None else 0.0
                    chunks.append(np.full(npart_here, m0, dtype=np.float64))
                    continue
                if value not in grp:
                    raise KeyError(
                        f"'{value}' not found for PartType{ptype} in {fpath}. "
                        f"Available: {list(grp.keys())}"
                    )
                arr = np.asarray(grp[value])
                if axis_mask is not None:
                    arr = arr[:, axis_mask]
                chunks.append(arr)
        if not chunks:
            return np.zeros(0)
        q = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        q = self._convert_units(value, q)
        self._cache[cache_key] = q
        return q

    def _convert_units(self, value: str, q: np.ndarray) -> np.ndarray:
        if not self.units_to_physical:
            return q
        hinv = 1.0 / self.hubble
        rconv = self.ascale * hinv
        if value in _HUBBLE_LENGTH:
            q = q * rconv
        elif value in _HUBBLE_VELOCITY:
            q = q * np.sqrt(self.ascale)
        elif value in _HUBBLE_DENSITY:
            q = q * hinv / rconv**3
        elif value in _HUBBLE_MASS:
            q = q * hinv
        return q


def _to_native(v):
    if isinstance(v, np.ndarray) and v.shape == ():
        return v.item()
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    return v


# ---------------------------------------------------------------------------
# Derived quantities (temperature, |B|, radial velocity, etc.)
# ---------------------------------------------------------------------------

def _get_temperature(internal_egy_code, helium_mass_fraction, electron_abundance,
                      total_metallicity, mass_density, f_neutral=None, f_molec=None,
                      temperature_stored=None, key="Temperature"):
    """Ported verbatim (formulas + clamps) from gizmopy/load_fire_snap.py:get_temperature."""
    internal_egy_cgs = internal_egy_code * 1.0e10
    gamma_EOS = 5.0 / 3.0
    kB = 1.38e-16
    m_proton = 1.67e-24
    X0 = 0.76

    total_metallicity = np.clip(total_metallicity, None, 0.25)
    helium_mass_fraction = np.clip(helium_mass_fraction, None, 0.35)
    y_helium = helium_mass_fraction / (4.0 * (1.0 - helium_mass_fraction))
    X_hydrogen = 1.0 - (helium_mass_fraction + total_metallicity)
    T_mol = np.clip(100.0 * (mass_density * 4.04621), None, 8000.0)
    A0 = m_proton * (gamma_EOS - 1.0) * internal_egy_cgs / kB
    X, Y, Z, nel = X_hydrogen, helium_mass_fraction, total_metallicity, electron_abundance

    if f_molec is not None and np.size(f_molec) > 0:
        fH, f, xe = X_hydrogen, f_molec, nel
        f_mono = fH * (xe + 1.0 - f) + (1.0 - fH) / 4.0
        f_di = fH * f / 2.0
        gamma_mono, gamma_di = 5.0 / 3.0, 7.0 / 5.0
        gamma_eff = 1.0 + (f_mono + f_di) / (f_mono / (gamma_mono - 1.0) + f_di / (gamma_di - 1.0))
        A0 = m_proton * (gamma_eff - 1.0) * internal_egy_cgs / kB
    else:
        fmol = 0.0
        if temperature_stored is not None and np.size(temperature_stored) > 0:
            fmol = 1.0 / (1.0 + temperature_stored * temperature_stored)
        else:
            for _ in range(3):
                mu = 1.0 / (X * (1.0 - 0.5 * fmol) + Y / 4.0 + nel * X0 + Z / (16.0 + 12.0 * fmol))
                T = mu * A0 / T_mol
                fmol = 1.0 / (1.0 + T * T)

    mu = 1.0 / (X * (1.0 - 0.5 * fmol) + Y / 4.0 + nel * X0 + Z / (16.0 + 12.0 * fmol))
    T = mu * A0
    if "temp" in key.lower():
        return T
    if "weight" in key.lower():
        return mu
    if "number" in key.lower():
        return mass_density * 404.621 / mu
    return T


def _resolve_field(reader: SnapshotReader, name: str, ptype: int, pos: np.ndarray,
                    center: np.ndarray, header: Dict[str, Any]) -> np.ndarray:
    """Resolve a literal dataset, a suffixed op (.mag/.x/.y/.z/.rad/.N), or a derived field."""
    if "." in name:
        base, suffix = name.split(".", 1)
        arr = _resolve_field(reader, base, ptype, pos, center, header)
        if suffix == "mag":
            return np.linalg.norm(arr, axis=-1)
        if suffix in ("x", "y", "z"):
            return arr[:, {"x": 0, "y": 1, "z": 2}[suffix]]
        if suffix == "rad":
            r = pos - center
            rhat = r / np.clip(np.linalg.norm(r, axis=-1, keepdims=True), 1e-30, None)
            return np.sum(arr * rhat, axis=-1)
        if suffix.isdigit():
            return arr[:, int(suffix)]
        raise ValueError(f"Unknown field suffix '.{suffix}' on '{base}'")

    keys = reader.keys(ptype)
    if name in keys:
        return reader.read(name, ptype)

    if name in ("Temperature", "NumberDensity", "MeanMolecularWeight") and ptype == 0:
        rho = reader.read("Density", 0)
        u = reader.read("InternalEnergy", 0)
        n_elec = reader.read("ElectronAbundance", 0)
        z_tot = reader.read("Metallicity", 0, axis_mask=0)
        z_he = reader.read("Metallicity", 0, axis_mask=1)
        f_molec = None
        if "MolecularMassFraction" in keys and "NeutralHydrogenAbundance" in keys:
            f_neutral = reader.read("NeutralHydrogenAbundance", 0)
            f_molec = f_neutral * reader.read("MolecularMassFraction", 0)
        temperature_stored = reader.read("Temperature", 0) if "Temperature" in keys else None
        return _get_temperature(u, z_he, n_elec, z_tot, rho, f_molec=f_molec,
                                 temperature_stored=temperature_stored, key=name)

    if name == "PlasmaBeta" and ptype == 0 and "MagneticField" in keys:
        B = reader.read("MagneticField", 0)
        Bmag2 = np.sum(B * B, axis=-1)
        P = reader.read("Pressure", 0) if "Pressure" in keys else None
        if P is None:
            raise KeyError("PlasmaBeta requires a 'Pressure' dataset")
        gauss = float(header.get("Internal_UnitB_In_Gauss", 1.0))
        Pmag = (Bmag2 * gauss * gauss) / (8.0 * np.pi)
        return P / np.clip(Pmag, 1e-300, None)

    if name == "MachNumber" and ptype == 0 and "SoundSpeed" in keys and "Velocities" in keys:
        cs = reader.read("SoundSpeed", 0)
        v = reader.read("Velocities", 0)
        vmag = np.linalg.norm(v - np.median(v, axis=0), axis=-1)
        return vmag / np.clip(cs, 1e-30, None)

    raise KeyError(
        f"Field '{name}' not found and no derived-field rule matches for PartType{ptype}. "
        f"Available datasets: {keys}"
    )


# ---------------------------------------------------------------------------
# Orientation: euler angles / rotation matrix / view_dir+up / faceon / edgeon
# ---------------------------------------------------------------------------

def return_rotation_matrix(euler_angles):
    """Port of pfh_python visualization/image_maker.py:return_rotation_matrix.
    euler_angles = [theta, psi, phi] = [pitch, roll, yaw] in degrees."""
    tx, ty, tz = np.array(euler_angles) * np.pi / 180.0
    Rx = np.array([[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]])
    Ry = np.array([[np.cos(ty), 0, -np.sin(ty)], [0, 1, 0], [np.sin(ty), 0, np.cos(ty)]])
    Rz = np.array([[np.cos(tz), -np.sin(tz), 0], [np.sin(tz), np.cos(tz), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def return_perp_vectors(a):
    """Port of pfh_python visualization/image_maker.py:return_perp_vectors."""
    eps = 1.0e-10
    a = np.array(a, dtype=float)
    a /= np.sqrt(np.sum(a * a))
    a = np.clip(a, -1.0 + eps, 1.0 - eps)
    a[a == 0.0] = eps
    a /= np.sqrt(np.sum(a * a))
    ax, ay, az = a
    t0 = np.pi / 2.0
    bx, by, bz = 0.0 * ax, np.cos(t0) * ay - np.sin(t0) * az, np.sin(t0) * ay + np.cos(t0) * az
    bmag = np.sqrt(bx**2 + by**2 + bz**2)
    bx, by, bz = bx / bmag, by / bmag, bz / bmag
    cx = ay * bz - az * by
    cy = -(ax * bz - az * bx)
    cz = ax * by - ay * bx
    cmag = np.sqrt(cx**2 + cy**2 + cz**2)
    return np.array([bx, by, bz]), np.array([cx / cmag, cy / cmag, cz / cmag])


def _angmom_axis(pos: np.ndarray, vel: np.ndarray, mass: np.ndarray, rcut: float):
    """Mass-weighted angular momentum axis of particles within rcut of the origin
    (pos/vel must already be recentered). Port of image_maker.get_angmom_projection_vectors,
    adapted to operate on in-memory arrays."""
    d = np.max(np.abs(pos), axis=1)
    ok = d < rcut
    if ok.sum() < 32:
        return None
    xyz, v, m = pos[ok], vel[ok], mass[ok]
    v = v - np.median(v, axis=0)
    jvec = np.cross(v, xyz)
    j_tot = np.sum((m[:, None] * jvec), axis=0)
    jmag = np.sqrt(np.sum(j_tot * j_tot))
    if jmag < 1e-30:
        return None
    return j_tot / jmag


def _angmom_axis_robust(pos: np.ndarray, vel: np.ndarray, mass: np.ndarray, rcut_max: float,
                         shrink: float = 0.5, min_n: int = 200, n_iter: int = 30):
    """Angular-momentum axis of the *innermost well-resolved* region, found by
    shrinking the estimation radius from rcut_max until too few particles
    remain, returning the last (smallest-radius) stable estimate.

    Bug this fixes (found during Phase 1 review on the forgedinfire snapshot):
    a single-shot estimate at whatever radius the caller passed in tracked
    the requested render FOV/rcut, not the actual disk. This snapshot's
    angular-momentum axis is stable from r~300 out to ~3e4 AU (a real,
    coherent inner-disk axis) but drifts hard beyond that -- by r=3e5 AU it
    has rotated by >90 degrees, because the axis becomes dominated by
    warped/turbulent material at large radius. A large-FOV 'edgeon' render
    that reused the FOV as the axis-estimation radius therefore picked a
    confused, blended axis inconsistent with the actual bright inner
    structure, producing an image that looked wrong/asymmetric for reasons
    that had nothing to do with centering, rotation math, or gridding (all
    independently verified correct). Shrinking from a wide net down to the
    innermost well-populated region recovers the coherent axis regardless of
    what FOV/rcut the caller asked to render at.
    """
    r = rcut_max
    z_last = None
    for _ in range(n_iter):
        n_in = int((np.max(np.abs(pos), axis=1) < r).sum())
        if n_in < min_n:
            break
        z = _angmom_axis(pos, vel, mass, r)
        if z is not None:
            z_last = z
        r *= shrink
    return z_last


CYLINDRICAL_ORIENTATIONS = ("edgeon_cyl", "cylindrical")


def _resolve_orientation(orientation, view_dir, up, pos, vel, mass, center, fov):
    """Return a 3x3 rotation matrix mapping world -> camera frame (camera looks along +z)."""
    if isinstance(orientation, np.ndarray) and orientation.shape == (3, 3):
        return orientation

    if view_dir is not None:
        z = np.array(view_dir, dtype=float)
        z /= np.linalg.norm(z)
        up_v = np.array(up if up is not None else [0, 0, 1], dtype=float)
        x = np.cross(up_v, z)
        if np.linalg.norm(x) < 1e-8:
            up_v = np.array([1, 0, 0])
            x = np.cross(up_v, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.array([x, y, z])

    if isinstance(orientation, (tuple, list)) and len(orientation) == 3 and np.isscalar(orientation[0]):
        return return_rotation_matrix(orientation)

    if orientation in ("faceon", "edgeon") + CYLINDRICAL_ORIENTATIONS:
        rcut = fov if fov is not None else np.percentile(np.max(np.abs(pos - center), axis=1), 90)
        # Estimate the axis from the innermost well-resolved region, not from
        # `rcut` directly -- see _angmom_axis_robust docstring for why a
        # single-shot estimate at the render's own FOV/rcut is wrong.
        zvec = _angmom_axis_robust(pos - center, vel, mass, rcut)
        if zvec is None:
            warnings.warn(
                f"orientation='{orientation}' requested but no well-defined angular-momentum "
                "axis was found (non-disky or too few particles); falling back to a fixed "
                "oblique view (30, 45, 0)."
            )
            return return_rotation_matrix((30, 45, 0))
        xvec, yvec = return_perp_vectors(zvec)
        R = np.array([xvec, yvec, zvec])
        if orientation == "edgeon":
            R = return_rotation_matrix((90, 0, 0)) @ R
        # orientation in CYLINDRICAL_ORIENTATIONS: deliberately do NOT apply
        # the extra 90-degree twist here -- leave R as the plain face-on
        # basis [xvec, yvec, zvec] so the rotated frame's columns are exactly
        # [x_disk, y_disk, z_L]. The nonlinear cylindrical-unwrap step
        # (_cylindrical_unwrap, applied to positions only, after this
        # function returns) needs x_disk and y_disk together to form the
        # signed cylindrical radius, and z_L unchanged as the vertical axis
        # -- see _cylindrical_unwrap's docstring for the full convention and
        # its pfh_python source.
        return R

    raise ValueError(f"Could not resolve orientation={orientation!r}")


def _cylindrical_unwrap(pos_faceon: np.ndarray) -> np.ndarray:
    """**DISABLED as of 2026-07-31 -- see `load_particles`'s NotImplementedError
    for why callers can no longer reach this function via orientation=
    'edgeon_cyl'/'cylindrical'.** Left in place (not deleted) because the
    function itself is not wrong as a pure coordinate-math primitive -- it's
    the *use* of it (warping continuous 3D particle positions pre-reconstruction,
    with y_disk double-booked as both a fold input and the volumetric depth
    axis) that produces a real, numerically-verified artifact:

    1. **Jump discontinuity**: as x_disk crosses 0 at fixed y_disk, the
       output horizontal position R_signed jumps from -|y_disk| to +|y_disk|
       -- a discontinuity of size 2*|y_disk|, confirmed directly on the
       forgedinfire snapshot (real particle pairs differing by <0.1 AU in
       x_disk at |y_disk|~5000 AU land ~10000 AU apart in the output image).
    2. **Jacobian collapse / caustic**: dR/dx_disk = x_disk/sqrt(x_disk^2+y_disk^2)
       -> 0 as x_disk -> 0 at fixed y_disk (confirmed numerically: e.g.
       y_disk=5000, dR/dx_disk drops from 0.01 at x_disk=50 to 2e-6 at
       x_disk=0.01) -- a whole neighborhood of physically continuous, smoothly
       varying material gets compressed into a thin ridge at R=|y_disk|,
       manufacturing a spurious bright/sharp feature there regardless of the
       real underlying density field.
    3. On forgedinfire (rcut=15000 AU), ~20% of particles (43698/222438) have
       |x_disk|<5 AU -- i.e. a large fraction of the mass sits close enough to
       the singular seam that this is not an edge-case rounding issue, it
       dominates the image.

    Together these exactly reproduce the "sharp cuts and huge discontinuities
    along exact coordinate axes" Phil identified directly (2026-07-31) as
    "100% an artifact." The earlier finding in this session's predecessor
    (a raw particle scatter in the same warped coordinates shows the same
    hourglass/wing shape, taken at the time as evidence of real physical
    structure) was Phil's explicit correction target: matching artifacts in
    both the volumetric render and a naive scatter do not imply the artifact
    is physical -- they imply it originates upstream of both, in the
    coordinate transform itself, which is exactly items (1)/(2) above.

    Re-verified against pfh_python source directly (not re-guessed): every
    call site that actually uses this sign(x)*sqrt(x^2+...) fold
    (`superzoom_rad.py`'s `examine_torques`/`torque_map`/`szoom_inner_explore`,
    `mm_coordinates.py`'s `coordinates_rotate(coordinates_cylindrical=1)`) is a
    flat 2D scatter (`marker=','`, no continuity/smoothness assumption
    between neighboring points) or an azimuthally-binned radial profile --
    never a continuous, kernel-reconstructed 3D field with a depth axis.
    `image_maker.py` (pfh_python's actual image-making/rendering code, as
    opposed to its profile/torque-diagnostic scripts) has NO cylindrical
    projection mode at all. The original port's choice to reuse y_disk as
    both a fold input and render3d's depth axis was a render3d-specific
    addition with no pfh_python precedent (needed only because render3d's
    raymarch architecture requires *some* depth axis, which this 2D-only
    diagnostic technique never needed) -- and is exactly what turns a
    reversible-looking fold into a genuinely artifact-producing one for a
    volumetric render. A correct fix would need a structurally different
    approach (e.g. true azimuthal binning/deposition into (R,z) cells in
    cylindrical coordinates -- collapsing phi by integration, not by a
    per-particle position substitution before an inherently-Cartesian kernel
    reconstruction), which is a new algorithm, not a bug fix -- out of scope
    for this session's time budget. Disabled explicitly (NotImplementedError)
    rather than left reachable and silently wrong.

    --- original docstring below, still accurate as a description of what
    the (now-unreachable) transform mathematically does ---

    'edgeon_cyl' / 'cylindrical' orientation: a coordinate transform
    applied to PARTICLE POSITIONS ONLY (never vector fields -- it has no
    consistent meaning for a vector, and HANDOFF/design intent is explicitly
    "a coordinate transform applied to the particle positions... BEFORE
    gridding", not a change to how field vectors are expressed) that
    "unwraps" an edge-on view of a disky/axisymmetric-ish system to avoid the
    front/back azimuthal foreshortening/overlap ambiguity of a plain
    Cartesian edge-on projection.

    Ported convention, not re-derived: Phil's pfh_python FIRE zoom-analysis
    scripts build this exact transform throughout `superzoom_rad.py`
    (`examine_torques`, `torque_map`, `szoom_inner_explore` -- all rotate
    into `xyz = proj_matrix @ pos` with `proj_matrix = [x_vec, y_vec, z_vec]`,
    `z_vec` = mass-weighted angular-momentum axis, i.e. exactly this
    project's face-on frame, then plot
    `xplot = sign(xyz[0]) * sqrt(xyz[0]**2 + xyz[1]**2); yplot = xyz[2]`)
    and in `visualization/mm_coordinates.py`
    (`coordinates_rotate(..., coordinates_cylindrical=1)`:
    `x = x/abs(x) * sqrt(x*x + z*z)` in that function's own camera-frame
    convention, same sign(x)*R idea). `pos_faceon` here must already be in
    render3d's FACE-ON frame (columns = [x_disk, y_disk, z_L], i.e. what
    `_resolve_orientation` returns for orientation in ('faceon',) +
    CYLINDRICAL_ORIENTATIONS -- NOT the extra-90-degree-twisted 'edgeon'
    frame, since x_disk and y_disk are both needed to form the radius.

    Horizontal (image) axis = signed cylindrical radius
        R_signed = sign(x_disk) * sqrt(x_disk**2 + y_disk**2)
    A particle's horizontal position now tracks its true in-plane radius,
    not just its foreshortened x_disk -- this is what removes the
    "spiral arm curves/overlaps as it approaches the line of sight"
    read of a plain Cartesian edge-on projection, and is why an
    axisymmetric-ish structure (rings, spiral arms) reads as roughly
    horizontal/radial bands instead of curved, overlapping features. The
    sign of x_disk (i.e. which half of the disk, split by the plane
    containing the angular-momentum axis and the original x_disk direction)
    is preserved, so the near/far halves of the disk still land on opposite
    sides of the image -- matches the "signed by which side of the
    angular-momentum axis" spec.

    Vertical (image) axis = -z_L, unchanged, matching plain 'edgeon's sign
    convention exactly (see the `return_rotation_matrix((90, 0, 0)) @ R`
    line above for why plain edgeon's vertical is -z_L, not +z_L) so the two
    edge-on styles are directly, visually comparable side by side.

    Depth (line-of-sight / camera axis, used for occlusion in the volumetric
    march) = y_disk, UNCHANGED and reused, not dropped. The horizontal
    transform above is intentionally lossy (not invertible -- two near-side
    points at the same radius but different azimuth, e.g. phi=+30deg and
    phi=-30deg, map to the same horizontal position), but reusing y_disk as
    depth preserves the real spatial separation between such points for the
    ray-marcher's occlusion/self-absorption instead of collapsing them onto
    one voxel column. This is exactly plain 'edgeon's own depth axis too
    (see _resolve_orientation: edgeon's rotation puts y_disk at position
    [:, 2]) -- so 'edgeon_cyl' is best understood as "plain edgeon, but with
    the horizontal axis replaced by a signed-radius unwrap," not an
    unrelated new camera convention.
    """
    x_disk, y_disk, z_L = pos_faceon[:, 0], pos_faceon[:, 1], pos_faceon[:, 2]
    r_cyl = np.sqrt(x_disk * x_disk + y_disk * y_disk)
    # np.sign(0.0) == 0.0, which would collapse any exactly-on-axis particle
    # to the horizontal origin regardless of r_cyl -- vanishingly unlikely
    # for real particle data but guarded explicitly (>=0 -> +1) rather than
    # silently relying on floating-point noise to avoid a real zero.
    sign_x = np.where(x_disk >= 0.0, 1.0, -1.0)
    horizontal = sign_x * r_cyl
    vertical = -z_L
    depth = y_disk
    return np.column_stack([horizontal, vertical, depth])


# ---------------------------------------------------------------------------
# Centering
# ---------------------------------------------------------------------------

def _shrinking_sphere_center(pos: np.ndarray, mass: np.ndarray, shrink_factor=0.9, min_frac=0.01):
    cen = np.average(pos, weights=mass, axis=0)
    r = np.max(np.abs(pos - cen))
    n_min = max(32, int(min_frac * pos.shape[0]))
    for _ in range(60):
        d = np.linalg.norm(pos - cen, axis=1)
        ok = d < r
        if ok.sum() < n_min:
            break
        cen = np.average(pos[ok], weights=mass[ok], axis=0)
        r *= shrink_factor
    return cen


def _auto_center(reader: SnapshotReader, ptype: int) -> tuple:
    """Centering ladder: (1) sole sink/BH particle (PartType3 or 5) -> its position;
    (2) shrinking-sphere on the render ptype's mass; (3) box center if periodic."""
    for sink_ptype in (3, 5):
        if reader.npart_total(sink_ptype) == 1:
            pos = reader.read("Coordinates", sink_ptype)
            return pos[0], f"ptype{sink_ptype}"
    if reader.npart_total(ptype) > 0:
        pos = reader.read("Coordinates", ptype)
        mass = reader.read("Masses", ptype)
        return _shrinking_sphere_center(pos, mass), "shrinking_sphere"
    if reader.boxsize > 0:
        return np.full(3, reader.boxsize / 2.0), "box_center"
    return np.zeros(3), "origin"


def _resolve_center(center, reader: SnapshotReader, ptype: int):
    if isinstance(center, str):
        if center == "auto":
            cen, rung = _auto_center(reader, ptype)
            return cen, rung
        if center.startswith("ptype"):
            pt = int(center[5:])
            pos = reader.read("Coordinates", pt)
            if pos.shape[0] != 1:
                warnings.warn(f"center='{center}' but PartType{pt} has {pos.shape[0]} particles; using their mean.")
                return pos.mean(axis=0), center
            return pos[0], center
        if center == "bh":
            return _resolve_center("ptype3", reader, ptype)
        raise ValueError(f"Unrecognized center spec: {center!r}")
    return np.asarray(center, dtype=float), "explicit"


# ---------------------------------------------------------------------------
# Periodicity heuristic
# ---------------------------------------------------------------------------

def _is_periodic(reader: SnapshotReader, pos: np.ndarray, periodic: Optional[bool]) -> bool:
    if periodic is not None:
        return periodic
    if reader.boxsize <= 0:
        return False
    span = pos.max(axis=0) - pos.min(axis=0)
    # Require the particle distribution to actually *fill* something close to
    # one box side, not just exceed a fraction of it -- otherwise a zoom-in
    # snapshot with a vestigial small BoxSize (e.g. BoxSize=1 while particles
    # span ~1e5 in code units) is wrongly classified as periodic, since its
    # span trivially exceeds 0.9*boxsize despite being orders of magnitude
    # larger than the box itself.
    n_wide = np.sum((span > 0.9 * reader.boxsize) & (span < 1.5 * reader.boxsize))
    return bool(n_wide >= 2)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_particles(source, snum=0, ptype=0, fields=None, center="auto", orientation="edgeon",
                    view_dir=None, up=None, rcut=None, periodic=None, units_to_physical=True,
                    hsml_des_ngb=32, verbose=True, **kwargs) -> ParticleField:
    """Load, recenter, orient, and optionally radius-clip particles of one type.

    `fields` is a list of field names (literal dataset names, suffixed ops like
    'MagneticField.mag', or derived names like 'Temperature'). Coordinates,
    Masses, and a smoothing length are always loaded/derived regardless.

    `orientation='edgeon_cyl'` (alias `'cylindrical'`): **DISABLED, raises
    NotImplementedError** -- see `_cylindrical_unwrap`'s docstring (2026-07-31
    update) for the full, numerically-verified root-cause finding. Do not
    re-enable this without first designing a genuinely different
    (non-position-warping) rendering path -- re-enabling the current
    position-warp implementation would silently reintroduce a confirmed
    geometric artifact, not just a rough edge.
    """
    if isinstance(orientation, str) and orientation in CYLINDRICAL_ORIENTATIONS:
        raise NotImplementedError(
            f"orientation={orientation!r} is disabled (2026-07-31). The "
            "position-warp implementation (_cylindrical_unwrap) was confirmed, "
            "via direct numerical inspection of real particle data on this "
            "project's own forgedinfire test snapshot, to produce a genuine "
            "geometric artifact -- not real physical structure: the transform "
            "sign(x_disk)*sqrt(x_disk**2+y_disk**2) has (a) a true jump "
            "discontinuity of size 2*|y_disk| in the output horizontal "
            "position as x_disk crosses zero (verified directly: e.g. two "
            "particles differing by <0.1 AU in x_disk at y_disk~5000 AU land "
            "~10000 AU apart in the rendered image), and (b) a Jacobian "
            "dR/dx_disk -> 0 as x_disk -> 0 at fixed y_disk, meaning a whole "
            "neighborhood of physically continuous material gets compressed "
            "into a thin caustic ridge at R=|y_disk| -- together these produce "
            "exactly the 'sharp cuts / huge discontinuities along coordinate "
            "axes' Phil identified directly (2026-07-31), and the earlier "
            "prior-session finding that a raw particle scatter in the same "
            "warped coordinates shows the identical hourglass/wing shape does "
            "NOT mean it's real structure -- it means the artifact is baked "
            "into the coordinate transform itself, upstream of both the "
            "scatter and the volumetric render (Phil's correction). Re-grepped "
            "pfh_python directly: every source usage of this exact transform "
            "(superzoom_rad.py's examine_torques/torque_map/szoom_inner_explore, "
            "mm_coordinates.py's coordinates_rotate) is a FLAT 2D scatter or "
            "azimuthally-binned radial-profile plot with NO third depth axis "
            "and no continuity/smoothness assumption between neighboring "
            "points -- image_maker.py (pfh_python's actual image-making code) "
            "has zero cylindrical-projection mode. Folding two independently-"
            "structured, non-axisymmetric in-plane coordinates (x_disk, y_disk) "
            "together, THEN reusing one of them (y_disk) a second time as the "
            "volumetric depth/occlusion axis (a render3d-specific addition "
            "with no pfh_python precedent, needed only because render3d's "
            "raymarch architecture requires a depth axis that this 2D-only "
            "technique never had), is precisely what manufactures the jump "
            "and the caustic. A correct 'cylindrical edge-on' would need a "
            "structurally different rendering path (e.g. genuine azimuthal "
            "binning of density into (R,z) shells -- a real deposition/"
            "reconstruction method in cylindrical coordinates, not a "
            "per-particle position warp before an inherently-Cartesian "
            "kernel reconstruction) -- out of scope to build and validate in "
            "this session; disabled rather than left silently wrong. See "
            "_cylindrical_unwrap's docstring for the full numeric verification."
        )
    reader = SnapshotReader(source, snum=snum, units_to_physical=units_to_physical, **kwargs)
    if reader.npart_total(ptype) < 1:
        raise ValueError(f"No particles of PartType{ptype} in this snapshot")

    pos = reader.read("Coordinates", ptype)
    mass = reader.read("Masses", ptype)

    keys = reader.keys(ptype)
    if "SmoothingLength" in keys:
        hsml = reader.read("SmoothingLength", ptype)
    elif "KernelMaxRadius" in keys:
        hsml = reader.read("KernelMaxRadius", ptype)
    else:
        from meshoid import Meshoid
        if verbose:
            print(f"No smoothing length dataset for PartType{ptype}; solving with meshoid ({hsml_des_ngb} ngb)...")
        hsml = Meshoid(pos, m=mass, des_ngb=hsml_des_ngb).SmoothingLength()

    cen, cen_rung = _resolve_center(center, reader, ptype)
    if verbose:
        print(f"center={cen} (via {cen_rung})")

    is_periodic = _is_periodic(reader, pos, periodic)
    pos_c = pos - cen
    if is_periodic and reader.boxsize > 0:
        L = reader.boxsize
        pos_c = (pos_c + L / 2.0) % L - L / 2.0

    vel = reader.read("Velocities", ptype) if "Velocities" in keys else np.zeros_like(pos)
    R = _resolve_orientation(orientation, view_dir, up, pos_c + cen, vel, mass, cen, rcut)
    pos_r = pos_c @ R.T

    if rcut is not None:
        # Real bug fixed 2026-08-01, found from Phil directly checking the
        # numbers rather than accepting a plausible-sounding explanation:
        # this used np.max(np.abs(pos_r), axis=1) < rcut -- an L-infinity
        # (bounding CUBE) cut, not the Euclidean sphere cut this function's
        # own docstring and the cylindrical-unwrap comment just below both
        # already claimed ("rcut is a physical bounding-sphere cut"). A cube
        # of half-width rcut lets particles out to sqrt(3)*rcut through in
        # its corners -- confirmed directly: rcut=15000 let a particle at
        # r=25133 AU through (sqrt(3)*15000=25980, matches). Real particles
        # in that up-to-73%-further corner region become spurious
        # reconstruction neighbors for query points near the loaded region's
        # own corners/edges. Fixed to an actual Euclidean-norm sphere cut.
        keep = np.sum(pos_r**2, axis=1) < rcut**2
        pos_r, mass, hsml = pos_r[keep], mass[keep], hsml[keep]
    else:
        keep = None

    if isinstance(orientation, str) and orientation in CYLINDRICAL_ORIENTATIONS:
        # Nonlinear "unwrap" applied to POSITIONS ONLY, after rcut clipping
        # (rcut is a physical bounding-sphere cut in the linear rotated
        # frame, not a display-space one -- see _cylindrical_unwrap's
        # docstring). Vector fields (out_fields, below) are rotated by R
        # exactly as for every other orientation and are NOT further
        # transformed here -- the cylindrical unwrap has no consistent
        # meaning for a vector, only for the position used to place a
        # particle in the render.
        pos_r = _cylindrical_unwrap(pos_r)

    out_fields: Dict[str, np.ndarray] = {}
    for name in (fields or []):
        arr = _resolve_field(reader, name, ptype, pos, cen, reader.header)
        if arr.ndim == 2 and arr.shape[1] == 3:
            arr = arr @ R.T
        if keep is not None:
            arr = arr[keep]
        out_fields[name] = arr

    meta = dict(
        header=reader.header, center=cen, center_rung=cen_rung, rotation=R,
        periodic=is_periodic, boxsize=reader.boxsize, ptype=ptype,
        cosmological=reader.cosmological, time=float(reader.header.get("Time", 1.0)),
        # 'edgeon_cyl'/'cylindrical' deliberately reuse the SAME rotation
        # matrix R as 'faceon' (see _resolve_orientation) -- the nonlinear
        # cylindrical unwrap is a post-rotation transform on pos_r that R
        # alone does not capture. gridding.py's disk cache key hashes
        # meta['rotation'] as a proxy for "these positions," which is only
        # valid for a pure linear rotation; record the orientation actually
        # used here too so the cache key can distinguish 'faceon' from
        # 'edgeon_cyl' (same R, different pos) instead of silently
        # cache-hitting the wrong cube. Found as a real bug this session:
        # the first edgeon_cyl render came back pixel-identical to the
        # faceon render because of exactly this collision.
        orientation=orientation if isinstance(orientation, str) else repr(orientation),
        # real bug fix, 2026-07-31: unit_label derived from the snapshot's OWN
        # header (UnitLength_In_CGS + cosmological/HubbleParam), not a
        # hardcoded "AU" -- see _derive_unit_label's docstring. api.py's
        # render_snapshot/_render_lines must read this from pf.meta instead
        # of passing a literal unit="AU" to output.auto_scalebar/build_panel_label.
        unit_label=_derive_unit_label(
            float(reader.header.get("UnitLength_In_CGS", reader.header.get("UnitLength_in_cm", 0.0))),
            reader.cosmological, units_to_physical, reader.hubble),
    )
    return ParticleField(pos=pos_r, mass=mass, hsml=hsml, fields=out_fields, meta=meta)


def particle_field_from_arrays(pos, mass=None, hsml=None, fields=None, boxsize=None,
                                center="auto", des_ngb=32) -> ParticleField:
    """Build a ParticleField from raw numpy arrays (non-GIZMO data entry point).

    This is the escape hatch for particle data that didn't come from a GIZMO
    snapshot at all (a synthetic test, another code's particle dump, etc).
    """
    pos = np.asarray(pos, dtype=float)
    n = pos.shape[0]
    mass = np.ones(n) if mass is None else np.asarray(mass, dtype=float)
    fields = fields or {}

    if isinstance(center, str) and center == "auto":
        cen = _shrinking_sphere_center(pos, mass)
    elif isinstance(center, str) and center == "origin":
        cen = np.zeros(3)
    else:
        cen = np.asarray(center, dtype=float)
    pos_c = pos - cen
    if boxsize is not None:
        pos_c = (pos_c + boxsize / 2.0) % boxsize - boxsize / 2.0

    if hsml is None:
        from meshoid import Meshoid
        hsml = Meshoid(pos_c, m=mass, des_ngb=des_ngb, boxsize=boxsize).SmoothingLength()
    else:
        hsml = np.asarray(hsml, dtype=float)

    meta = dict(center=cen, periodic=boxsize is not None, boxsize=boxsize or 0.0, rotation=np.eye(3))
    return ParticleField(pos=pos_c, mass=mass, hsml=hsml, fields=dict(fields), meta=meta)
