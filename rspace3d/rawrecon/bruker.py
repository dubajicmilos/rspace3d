"""Bruker .sfrm rotation frames -> one reciprocal-space volume.

Reads the frames of a Bruker APEX data collection (PHOTON II, kappa
goniometer) directly: the scan angles, the exposure and the detector
geometry come from the .sfrm headers. The runs <stem>_<run>_<frame>.sfrm of
one folder go into one volume (`reconstruct_runs` of the engine).

Conventions (SAINT V8 manual, section 9.1)
-----------------------------------------
Laboratory axes: beam along +X, +Z up, +Y completes a right-handed set.
Goniometer: G = Rz(omega) Rx(-chi) Rz(-phi) takes a crystal vector at zero
angles to the laboratory (omega right-handed about Z, chi left-handed about
X, phi left-handed about Z). The detector swings by 2theta about Z
(right-handed). At 2theta = 0: XD along -Y, YD along +Z, the beam centre at
(CENTER), the detector plane at DISTANC (second value, cm) along +X. DETPAR
holds the SAINT detector corrections X-Cen, Y-Cen (pixels), Dist (cm), pitch,
roll, yaw (deg); the first three are added to the centre and the distance.
The tilts rotate the detector about the sample: Rz(yaw) Ry(pitch) Rx(-roll).

Detector geometry: the frame headers (default), the ADPAR and ADCOR rows of a
SAINT .p4p (`read_p4p_geometry`, the same layout: nominal centre and distance
plus the corrections), or a JSON file with the values (`load_geometry`).

Image rows: fabio row 0 is the top row of the detector, so the detector
coordinate YD (up) is nrows - 1 - row. `read_sfrm` flips the rows: the
row index of the returned image is YD.

Orientation: v = UB hkl (1/Angstrom) in the goniometer frame at zero angles.
Sources: the ORT1-3 rows of an APEX/SAINT .p4p or .spin file (ORT1n-ORT3n for
component n >= 2), or the UB of a CrysAlisPro .par of the imported frames,
UB = diag(-1, -1, 1) UB_cap / lambda. CrysAlisPro stores omega runs in reverse
frame order and flips the images, so this module takes the angles and the
frames only from the .sfrm files.

Scan: an omega run turns about lab Z (sense +1); a phi run turns about
Rz(omega) Rx(-chi) Z (sense -1). R0 is G at the start of frame 1 of the run.
Each frame of width `INCREME` is deposited at `substeps` angles
(j + (s + 0.5) / substeps) INCREME after the start of the run.

Pixel values: (raw - dark) / exposure x 1 / (P cos^3 alpha), with
P = (1 + cos^2 2theta) / 2 (unpolarised beam) and alpha the angle between the
ray and the normal of the swung, tilted detector. Pixels at or above the
saturation level of the header and pixels with 0 counts are not used.

Command line:
    python -m rspace3d.rawrecon.bruker FOLDER --orient FILE --runs 14-24 \\
        --range 8 --step 0.025 --substeps 4 --out vol.h5
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .engine import (RunSpec, reconstruct_runs, reconstruct_to_volumedata, has_cupy,
                     _reciprocal_cell)

BEAM = np.array([1.0, 0.0, 0.0])
SCAN_AXES = {2: 'omega', 3: 'phi'}       # AXIS value of the header -> scan axis
ANGLE_TOL = 0.01                         # deg: allowed error of a header angle
DARK_RADIUS = 6.0                        # px: the beamstop shadow around the direct beam
DARK_RING = (20.0, 40.0)                 # px: the ring outside the shadow
DARK_PERCENTILE = 25.0                   # fallback without a shadow (approximate)
GEOMETRY_KEYS = ('dist', 'xc', 'yc', 'pitch', 'roll', 'yaw')   # and 'ppc' (optional)
P4P_PLACEHOLDER = [512.0, 512.0, 5.0]    # ADPAR of a CELL_NOW harvest: no geometry


# ---------------------------------------------------------------- rotations
def rot(axis, deg):
    """Right-handed rotation about lab axis 0 (X), 1 (Y) or 2 (Z); an array deg gives (..., 3, 3)."""
    a = np.deg2rad(np.asarray(deg, float))
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.zeros(a.shape + (3, 3))
    m[..., axis, axis] = 1.0
    m[..., i, i], m[..., i, j], m[..., j, i], m[..., j, j] = c, -s, s, c
    return m


def goniometer(omega, chi, phi):
    """Crystal -> lab matrix G = Rz(omega) Rx(-chi) Rz(-phi) (SAINT convention)."""
    return rot(2, np.asarray(omega)) @ rot(0, -np.asarray(chi)) @ rot(2, -np.asarray(phi))


def _wrap(deg):
    """Angle difference in (-180, 180]."""
    return (np.asarray(deg, float) + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- detector
@dataclass
class BrukerDetector:
    """Flat Bruker detector on the 2theta arm.

    Duck-typed for the engine: `.shape` (nrows, ncols), `.wavelength` and
    `.scattering_vectors(px)` with px = (XD, YD) = (column, row) of the image of
    `read_sfrm`.
    """
    distance_cm: float
    center: tuple                  # beam centre (XD, YD) at 2theta = 0, pixels
    pixels_per_cm: float
    two_theta: float               # detector swing, deg
    shape: tuple                   # (nrows, ncols)
    wavelength: float              # Angstrom
    pitch: float = 0.0             # deg
    roll: float = 0.0
    yaw: float = 0.0
    beam: np.ndarray = field(default_factory=lambda: BEAM.copy())

    def rotation(self):
        """Detector frame -> lab: Rz(2theta) Rz(yaw) Ry(pitch) Rx(-roll)."""
        tilt = rot(2, self.yaw) @ rot(1, self.pitch) @ rot(0, -self.roll)
        return rot(2, self.two_theta) @ tilt

    def normal(self):
        """Unit normal of the detector plane in the lab frame."""
        return self.rotation() @ BEAM

    def lab_direction(self, x, y):
        """Unit lab direction from the sample to pixel (XD, YD)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        p = 1.0 / self.pixels_per_cm
        xc, yc = self.center
        pos = np.stack([np.full_like(x, self.distance_cm), -(x - xc) * p, (y - yc) * p], axis=-1)
        pos = np.einsum("...ij,...j->...i", self.rotation(), pos)
        return pos / np.linalg.norm(pos, axis=-1, keepdims=True)

    def scattering_vectors(self, px):
        """Pixel (XD, YD) -> scattering vector s1 - s0 (1/Angstrom), lab frame."""
        px = np.atleast_2d(np.asarray(px, float))
        u = self.lab_direction(px[:, 0], px[:, 1])
        return (u - BEAM) / self.wavelength

    def to_pixel(self, s_lab):
        """Lab scattering vector -> pixel (XD, YD); NaN where the ray misses the plane."""
        u = np.asarray(s_lab, float) * self.wavelength + BEAM
        u = np.einsum("...ji,...j->...i", self.rotation(), u)    # into the detector frame
        bad = u[..., 0] <= 0
        t = self.distance_cm / np.where(bad, 1.0, u[..., 0])
        x = self.center[0] - u[..., 1] * t * self.pixels_per_cm
        y = self.center[1] + u[..., 2] * t * self.pixels_per_cm
        return np.where(bad, np.nan, x), np.where(bad, np.nan, y)

    def pixel_corrections(self, *, solid_angle=True, polarization=True):
        """Per-pixel factor 1 / (P cos^3 alpha) in the pixel order of the engine.

        P = (1 + cos^2 2theta) / 2 for an unpolarised beam. alpha is the angle
        between the ray and the detector normal; on a swung or tilted detector
        it is not the angle to the beam (`corrections.pixel_corrections`
        assumes the normal along the beam).
        """
        ny, nx = self.shape
        ys, xs = np.mgrid[0:ny, 0:nx]
        u = self.lab_direction(xs.ravel().astype(float), ys.ravel().astype(float))
        pol = (1 + u[:, 0] ** 2) / 2 if polarization else 1.0
        cosa = np.abs(u @ self.normal()) if solid_angle else 1.0
        return 1.0 / (pol * cosa ** 3) * np.ones(len(u))


# ---------------------------------------------------------------- headers and frames
@dataclass
class SfrmHeader:
    """The header values of one .sfrm frame that the reconstruction uses."""
    angles: tuple          # (2theta, omega, phi, chi) at the start of the frame, deg
    axis: int              # scan axis: 2 = omega, 3 = phi
    increment: float       # scan width of one frame, deg
    exposure: float        # s
    center: tuple          # beam centre (XD, YD) at 2theta = 0, pixels
    distance_cm: float     # sample to detector
    pixels_per_cm: float
    shape: tuple           # (NROWS, NCOLS)
    detpar: tuple          # DETPAR: X-Cen, Y-Cen (px), Dist (cm), pitch, roll, yaw (deg)
    wavelength: float      # Angstrom
    saturation: float | None
    number: int | None     # NUMBER (0 for frame 1 of a run)

    @property
    def two_theta(self):
        return self.angles[0]

    def geometry(self):
        """The header geometry as a geometry dict (`load_geometry`): CENTER and DISTANC
        plus the DETPAR corrections X-Cen, Y-Cen, Dist, and the DETPAR tilts."""
        return {'dist': self.distance_cm + self.detpar[2],
                'xc': self.center[0] + self.detpar[0], 'yc': self.center[1] + self.detpar[1],
                'pitch': self.detpar[3], 'roll': self.detpar[4], 'yaw': self.detpar[5],
                'ppc': self.pixels_per_cm}

    def detector(self, geometry=None):
        """The detector of this frame: header geometry, or `geometry` (see `load_geometry`).
        A geometry without 'ppc' takes the pixels per cm of the header."""
        geometry = self.geometry() if geometry is None else geometry
        dist, xc, yc, pitch, roll, yaw = (float(geometry[k]) for k in GEOMETRY_KEYS)
        ppc = float(geometry.get('ppc', self.pixels_per_cm))
        return BrukerDetector(dist, (xc, yc), ppc, self.two_theta, self.shape, self.wavelength,
                              pitch=pitch, roll=roll, yaw=yaw)


def _values(h, key, n=None, tokens=False):
    if key not in h:
        raise ValueError(f"the .sfrm header has no {key} line")
    parts = str(h[key]).split()
    if tokens:
        return parts
    vals = [float(v) for v in parts]
    if n is not None and len(vals) < n:
        raise ValueError(f"the .sfrm header line {key} has {len(vals)} values, need {n}")
    return vals


def parse_header(h) -> SfrmHeader:
    """`SfrmHeader` from the header dict of fabio (keys ANGLES, AXIS, INCREME, ...)."""
    nrows = int(_values(h, 'NROWS', 1)[0])
    ncols = int(_values(h, 'NCOLS', 1)[0])
    dettype = _values(h, 'DETTYPE', tokens=True)
    if len(dettype) < 2:
        raise ValueError("the .sfrm header line DETTYPE has no pixels/cm value")
    saturation = None
    for key in ('AUTORNG', 'CCDPARM'):                 # full scale of the detector
        if key in h and len(str(h[key]).split()) >= 5 and float(str(h[key]).split()[4]) > 0:
            saturation = float(str(h[key]).split()[4])
            break
    detpar = _values(h, 'DETPAR')
    if len(detpar) != 6:
        raise ValueError(f"the .sfrm header line DETPAR has {len(detpar)} values, need 6")
    number = int(_values(h, 'NUMBER', 1)[0]) if 'NUMBER' in h else None
    return SfrmHeader(
        angles=tuple(_values(h, 'ANGLES', 4)[:4]),
        axis=int(_values(h, 'AXIS', 1)[0]),
        increment=float(_values(h, 'INCREME', 1)[0]),
        exposure=float(_values(h, 'CUMULAT', 1)[0]),
        center=tuple(_values(h, 'CENTER', 2)[:2]),
        distance_cm=float(_values(h, 'DISTANC', 2)[1]),
        pixels_per_cm=float(dettype[1]) * nrows / 512.0,
        shape=(nrows, ncols),
        detpar=tuple(detpar),
        wavelength=float(_values(h, 'WAVELEN', 1)[0]),
        saturation=saturation,
        number=number)


def read_sfrm(path):
    """(image, header dict) of one .sfrm frame.

    The rows are flipped: fabio row 0 is the top of the detector, and the row
    index of the returned image is the detector coordinate YD (up)."""
    import fabio

    img = fabio.open(path)
    return np.ascontiguousarray(img.data[::-1]), img.header


def read_header(path) -> SfrmHeader:
    """`SfrmHeader` of one .sfrm file."""
    return parse_header(read_sfrm(path)[1])


class FrameReader:
    """read_fn for the engine: the image of `read_sfrm`, after a check that the
    scan angle in the frame header is the angle that the reconstruction uses."""

    def __init__(self, expected):
        self.expected = dict(expected)       # path -> (index in ANGLES, start angle)

    def __call__(self, path):
        image, header = read_sfrm(path)
        index, start = self.expected[path]
        got = float(str(header['ANGLES']).split()[index])
        if abs(float(_wrap(got - start))) > ANGLE_TOL:
            raise ValueError(f"{os.path.basename(path)}: the header scan angle {got:.4f} deg is "
                             f"not the expected {start % 360:.4f} deg (frame number x INCREME)")
        return image


# ---------------------------------------------------------------- runs
_SFRM = re.compile(r"^(.+)_(\d+)_(\d+)\.sfrm$", re.IGNORECASE)


def find_sfrm_runs(folder, stem=None):
    """(stem, {run: [(frame number, path), ...]}) of the frames <stem>_<run>_<frame>.sfrm.

    Only the top level of `folder` is read. Without `stem`, the stem with the
    most frames is used (then the first by name). (None, {}) if there are no frames.
    """
    groups: dict[str, dict[int, list]] = {}
    for name in os.listdir(folder):
        m = _SFRM.match(name)
        if m:
            runs = groups.setdefault(m.group(1), {})
            runs.setdefault(int(m.group(2)), []).append((int(m.group(3)),
                                                         os.path.join(folder, name)))
    if not groups:
        return None, {}
    if stem is None:
        stem = max(sorted(groups), key=lambda k: sum(len(v) for v in groups[k].values()))
    elif stem not in groups:
        raise ValueError(f"no frames {stem}_<run>_<frame>.sfrm in {folder}; stems: "
                         f"{', '.join(sorted(groups))}")
    return stem, {r: sorted(v) for r, v in sorted(groups[stem].items())}


def parse_runs(selection, available):
    """Sorted run numbers of a selection such as '14-24' or '13, 15-17'.

    None, '' or 'all' selects all runs. A range selects the available runs in it.
    Raises ValueError for a text that is not valid or a run that is not available."""
    avail = sorted(int(r) for r in available)
    if not avail:
        raise ValueError("there are no runs")
    if selection is None or (isinstance(selection, str)
                             and selection.strip().lower() in ('', 'all')):
        return avail
    chosen = set()
    if isinstance(selection, str):
        text = re.sub(r"\s*-\s*", "-", selection.strip())
        for part in re.split(r"[,\s]+", text):
            if not part:
                continue
            m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
            if m is None:
                raise ValueError(f"'{part}' is not a run number or a range such as 14-24")
            a = int(m.group(1))
            b = a if m.group(2) is None else int(m.group(2))
            if b < a:
                raise ValueError(f"the range {a}-{b} is reversed")
            hit = [r for r in avail if a <= r <= b]
            if a == b and not hit:
                raise ValueError(f"run {a} is not in the folder; runs: {runs_text(avail)}")
            if not hit:
                raise ValueError(f"no run in {a}-{b}; runs: {runs_text(avail)}")
            chosen.update(hit)
    else:
        for r in selection:
            if int(r) not in avail:
                raise ValueError(f"run {r} is not in the folder; runs: {runs_text(avail)}")
            chosen.add(int(r))
    if not chosen:
        raise ValueError("the run selection is empty")
    return sorted(chosen)


def runs_text(numbers):
    """'13-15, 17' for the run numbers [13, 14, 15, 17]."""
    nums = sorted(numbers)
    parts, start = [], None
    for i, n in enumerate(nums):
        if start is None:
            start = n
        if i == len(nums) - 1 or nums[i + 1] != n + 1:
            parts.append(str(start) if start == n else f"{start}-{n}")
            start = None
    return ", ".join(parts)


@dataclass
class BrukerRun:
    """One scan of a Bruker data collection (all frames of <stem>_<run>_*.sfrm)."""
    number: int
    files: list                  # paths in frame-number order
    frame_numbers: list
    header: SfrmHeader           # header of the first frame

    @property
    def n_frames(self):
        return len(self.files)

    @property
    def axis_name(self):
        return SCAN_AXES[self.header.axis]

    @property
    def axis_index(self):
        """Index of the scan angle in ANGLES (2theta, omega, phi, chi)."""
        return 1 if self.header.axis == 2 else 2

    def axis_lab(self):
        """Unit rotation axis in the lab and the sense of the scan increment."""
        h = self.header
        if h.axis == 2:
            return np.array([0.0, 0.0, 1.0]), 1
        m = rot(2, h.angles[1]) @ rot(0, -h.angles[3])
        return m @ np.array([0.0, 0.0, 1.0]), -1

    def gonio(self, scan_deg=0.0):
        """Goniometer matrix at the scan offset `scan_deg` from the start of frame 1."""
        _, om, ph, ch = self.header.angles
        scan = np.asarray(scan_deg, float)
        if self.header.axis == 2:
            return goniometer(om + scan, ch, ph)
        return goniometer(om, ch, ph + scan)

    def frame_starts(self):
        """Start angle of each frame (header angle of frame 1 + frame offset x INCREME)."""
        n0, inc = self.frame_numbers[0], self.header.increment
        start = self.header.angles[self.axis_index]
        return [start + (n - n0) * inc for n in self.frame_numbers]

    def deposit_angles(self, substeps):
        """For each frame, the `substeps` scan offsets (deg) at which it is deposited."""
        n0, inc = self.frame_numbers[0], self.header.increment
        return [[(n - n0 + (s + 0.5) / substeps) * inc for s in range(substeps)]
                for n in self.frame_numbers]


def discover_runs(folder, runs=None, stem=None):
    """(stem, the selected `BrukerRun`s, all run numbers, frames of all runs).

    The headers of the first and the last frame of each selected run are read
    and checked: scan axis omega or phi, the same 2theta, chi, other angle,
    exposure and image size, and a last scan angle that agrees with
    frame number x INCREME (modulo 360 deg)."""
    stem, groups = find_sfrm_runs(folder, stem)
    if not groups:
        raise FileNotFoundError(f"no frames <stem>_<run>_<frame>.sfrm in {folder}")
    selected = parse_runs(runs, groups)
    out = []
    for r in selected:
        items = groups[r]
        nums = [n for n, _ in items]
        files = [p for _, p in items]
        first = read_header(files[0])
        if first.axis not in SCAN_AXES:
            raise ValueError(f"run {r}: scan axis AXIS = {first.axis} is not omega (2) or phi (3)")
        if first.increment == 0:
            raise ValueError(f"run {r}: INCREME is 0")
        run = BrukerRun(r, files, nums, first)
        if len(files) > 1:
            last = read_header(files[-1])
            want = run.frame_starts()[-1]
            got = last.angles[run.axis_index]
            if abs(float(_wrap(got - want))) > ANGLE_TOL:
                raise ValueError(f"run {r}: the last frame starts at {got:.4f} deg, not at "
                                 f"{want % 360:.4f} deg (frame number x INCREME)")
            fixed = [i for i in range(4) if i != run.axis_index]
            if any(abs(float(_wrap(last.angles[i] - first.angles[i]))) > ANGLE_TOL for i in fixed):
                raise ValueError(f"run {r}: 2theta, chi or the other angle changes in the run")
            if (last.exposure != first.exposure or last.shape != first.shape
                    or last.increment != first.increment):
                raise ValueError(f"run {r}: exposure, INCREME or image size changes in the run")
        out.append(run)
    n_total = sum(len(v) for v in groups.values())
    return stem, out, sorted(groups), n_total


# ---------------------------------------------------------------- orientation
def _check_not_placeholder(ub, path):
    off = ub - np.diag(np.diag(ub))
    if not np.any(off):
        raise ValueError(f"{os.path.basename(path)}: the orientation matrix is diagonal "
                         f"({np.diag(ub).tolist()}). This is a placeholder (for example a "
                         "CELL_NOW harvest with a 10 A cell), not an indexed orientation.")


def read_p4p(path):
    """{component: UB} from the ORT rows of an APEX/SAINT .p4p or .spin file.

    Component 1: ORT1, ORT2, ORT3 (rows of UB). Component n (2 to 8): ORT1n,
    ORT2n, ORT3n. v = UB hkl in 1/Angstrom, goniometer frame at zero angles."""
    rows: dict[int, dict[int, list]] = {}
    with open(path, encoding='latin-1') as f:
        for line in f:
            m = re.match(r"ORT([123])([2-8]?)\s+(\S+)\s+(\S+)\s+(\S+)", line)
            if m:
                comp = int(m.group(2) or 1)
                rows.setdefault(comp, {})[int(m.group(1))] = [float(m.group(k)) for k in (3, 4, 5)]
    out = {}
    for comp, r in sorted(rows.items()):
        if sorted(r) != [1, 2, 3]:
            raise ValueError(f"{os.path.basename(path)}: component {comp} lacks ORT rows "
                             f"{sorted({1, 2, 3} - set(r))}")
        out[comp] = np.array([r[1], r[2], r[3]], float)
    if not out:
        raise ValueError(f"{os.path.basename(path)}: no ORT1-ORT3 rows")
    return out


def p4p_zeros(path):
    """{component: six ZEROS values} of a .p4p (goniometer zero corrections, not applied)."""
    out = {}
    with open(path, encoding='latin-1') as f:
        for line in f:
            m = re.match(r"ZEROS([2-8]?)\s+(.*)", line)
            if m:
                out[int(m.group(1) or 1)] = [float(v) for v in m.group(2).split()[:6]]
    return out


def write_p4p(path, ubs, *, wavelength=0.71073, title='rspace3d orientation'):
    """Write the orientation matrices `ubs` (1 to 8, rows ORT1-3) as a minimal SAINT .p4p."""
    ubs = [np.asarray(u, float) for u in ubs]
    if not 1 <= len(ubs) <= 8:
        raise ValueError("a .p4p holds 1 to 8 components")
    lines = ["FILEID rspace3d     ?             5.00",
             f"TITLE  {title}",
             "SMAP   " + " ".join("1" for _ in ubs)]
    for i, ub in enumerate(ubs):
        sfx = "" if i == 0 else str(i + 1)
        c = _reciprocal_cell(ub)
        vol = abs(np.linalg.det(np.linalg.inv(ub)))
        lines.append(f"{'CELL' + sfx:<7s}{c['a']:10.4f}{c['b']:10.4f}{c['c']:10.4f}"
                     f"{c['alpha']:10.4f}{c['beta']:10.4f}{c['gamma']:10.4f}{vol:11.3f}")
        for r in range(3):
            lines.append(f"{'ORT' + str(r + 1) + sfx:<7s} {ub[r, 0]:15.7e} {ub[r, 1]:15.7e} "
                         f"{ub[r, 2]:15.7e}")
        lines.append(f"{'ZEROS' + sfx:<7s} 0.0000000  0.0000000  0.0000000    0.0000    0.0000"
                     "    0.0000")
        if i == 0:
            lines.append(f"SOURCE ?      {wavelength:.5f}")
    with open(path, 'w', newline='\r\n') as f:
        f.write("\n".join(lines) + "\n")


def _par_wavelength(txt):
    """Wavelength of a CrysAlisPro .par: the number of CRYSTALLOGRAPHY WAVELENGTH, or for
    a name such as MO the K-alpha mean (2 A1 + A2) / 3 of its WAVELENGTH line, else None."""
    m = re.search(r"CRYSTALLOGRAPHY WAVELENGTH[ \t]+([-\d.eE+]+)[ \t]*$", txt, re.MULTILINE)
    if m:
        return float(m.group(1))
    m = re.search(r"WAVELENGTH \w+ \(ANG\):\s*A1\s+([\d.]+)\s+A2\s+([\d.]+)", txt)
    if m:
        return (2.0 * float(m.group(1)) + float(m.group(2))) / 3.0
    return None


def read_cap_par(path, wavelength=None):
    """(UB, wavelength) from a CrysAlisPro .par of imported Bruker frames.

    UB (1/Angstrom, Bruker goniometer frame) = diag(-1, -1, 1) UB_cap / lambda,
    with UB_cap the lambda-scaled CRYSTALLOGRAPHY UB. lambda comes from the
    .par; `wavelength` is used only if the .par has none."""
    with open(path, encoding='latin-1') as f:
        txt = f.read()
    m = re.search(r"CRYSTALLOGRAPHY UB[ \t]+([-\d][^\r\n]*)", txt)
    if not m:
        raise ValueError(f"no 'CRYSTALLOGRAPHY UB' line in {path}")
    ub_cap = np.array([float(x) for x in m.group(1).split()[:9]]).reshape(3, 3)
    lam = _par_wavelength(txt)
    if lam is None:
        if wavelength is None:
            raise ValueError(f"no wavelength in {path}")
        lam = float(wavelength)
    return np.diag([-1.0, -1.0, 1.0]) @ ub_cap / lam, lam


def read_orientation(path, component=1, wavelength=None):
    """(UB, description, warnings) from a .p4p, .spin or CrysAlisPro .par file."""
    ext = os.path.splitext(path)[1].lower()
    warnings = []
    if ext in ('.p4p', '.spin'):
        comps = read_p4p(path)
        if component not in comps:
            raise ValueError(f"{os.path.basename(path)} has the components {sorted(comps)}, "
                             f"not {component}")
        ub = comps[component]
        _check_not_placeholder(ub, path)
        zeros = p4p_zeros(path).get(component)
        if zeros and any(zeros):
            warnings.append(f"ZEROS of component {component} are not zero ({zeros}); "
                            "they are not applied")
        desc = f"{os.path.basename(path)} (ORT rows" + (
            f", component {component})" if len(comps) > 1 else ")")
    elif ext == '.par':
        if component != 1:
            raise ValueError("a CrysAlisPro .par has one orientation (component 1)")
        ub, lam = read_cap_par(path, wavelength)
        if wavelength is not None and abs(lam - wavelength) > 1e-4:
            warnings.append(f"the .par wavelength {lam:.5f} A is not the frame wavelength "
                            f"{wavelength:.5f} A")
        desc = f"{os.path.basename(path)} (CrysAlisPro UB, diag(-1,-1,1) UB / {lam:.5f})"
    else:
        raise ValueError(f"orientation file {os.path.basename(path)}: use a .p4p, .spin or "
                         "CrysAlisPro .par file")
    return ub, desc, warnings


def find_orientation_file(folder):
    """(path, skipped) of the first usable orientation file in `folder`.

    Order: *.p4p and *.spin (by name), then the CrysAlisPro par (*_cracker.par
    first). A file with a placeholder orientation is skipped; `skipped` lists
    (name, reason). path is None if there is no usable file."""
    from .geometry import find_crysalis_par

    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(('.p4p', '.spin')))
    candidates = [os.path.join(folder, n) for n in names]
    par = find_crysalis_par(folder)
    if par:
        candidates.append(par)
    skipped = []
    for path in candidates:
        try:
            read_orientation(path)
            return path, skipped
        except (ValueError, OSError) as exc:
            skipped.append((os.path.basename(path), str(exc)))
    return None, skipped


# ---------------------------------------------------------------- geometry and dark level
def read_p4p_geometry(path):
    """Detector geometry from the ADPAR and ADCOR rows of a SAINT .p4p (or .spin) file.

    ADPAR: beam centre X, Y at 2theta = 0 (pixels), nominal distance (cm), frame
    rows and columns. ADCOR: the SAINT detector corrections X-Cen, Y-Cen
    (pixels), Dist (cm), pitch, roll, yaw (deg); SAINT puts a refined centre and
    distance here. Result: xc = X + X-Cen, yc = Y + Y-Cen, dist = distance + Dist,
    the tilts of ADCOR, and the frame size (rows, cols; None if not given).
    Raises ValueError without ADPAR, for the placeholder ADPAR 512, 512, 5.0 of a
    CELL_NOW harvest, and if the ADCOR rows of the components (ADCOR2 ...) differ."""
    name = os.path.basename(path)
    adpar, adcor = None, {}
    with open(path, encoding='latin-1') as f:
        for line in f:
            m = re.match(r"ADPAR\s+(.*)", line)
            if m:
                adpar = [float(v) for v in m.group(1).split()]
            m = re.match(r"ADCOR([2-8]?)\s+(.*)", line)
            if m:
                adcor[int(m.group(1) or 1)] = [float(v) for v in m.group(2).split()[:6]]
    if adpar is None or len(adpar) < 3:
        raise ValueError(f"{name}: no ADPAR line (beam centre and distance)")
    if adpar[:3] == P4P_PLACEHOLDER:
        raise ValueError(f"{name}: ADPAR is 512, 512, 5.0 cm, the placeholder of a CELL_NOW "
                         "harvest, not a detector geometry")
    cor = adcor.get(1, [0.0] * 6)
    if len(cor) != 6:
        raise ValueError(f"{name}: ADCOR has {len(cor)} values, need 6")
    for comp, c in sorted(adcor.items()):
        if len(c) != 6 or max(abs(a - b) for a, b in zip(c, cor)) > 1e-4:
            raise ValueError(f"{name}: ADCOR{comp} is not the same as ADCOR; one detector "
                             "geometry is needed for all components")
    return {'xc': adpar[0] + cor[0], 'yc': adpar[1] + cor[1], 'dist': adpar[2] + cor[2],
            'pitch': cor[3], 'roll': cor[4], 'yaw': cor[5],
            'rows': int(adpar[3]) if len(adpar) > 3 else None,
            'cols': int(adpar[4]) if len(adpar) > 4 else None}


def load_geometry(spec, orient=None):
    """None (the frame headers) or a geometry dict with the keys dist (cm), xc, yc
    (pixels), pitch, roll, yaw (deg) and, optionally, ppc (pixels/cm; default:
    the frame header).

    spec: None or 'header' (frame headers); 'p4p' (ADPAR and ADCOR of the
    orientation file `orient`, `read_p4p_geometry`); a .p4p or .spin file; a
    dict; or a JSON file with these keys, at the top level or under 'geometry'
    (for example a geometry refined with another program)."""
    if spec is None or (isinstance(spec, str) and spec.lower() == 'header'):
        return None
    if isinstance(spec, str) and spec.lower() == 'p4p':
        if orient is None or not str(orient).lower().endswith(('.p4p', '.spin')):
            raise ValueError("the geometry 'p4p' comes from ADPAR and ADCOR of the orientation "
                             "file: give a .p4p or .spin orientation file, or give the .p4p "
                             "file as the geometry")
        spec = orient
    if isinstance(spec, (str, os.PathLike)) and str(spec).lower().endswith(('.p4p', '.spin')):
        return read_p4p_geometry(spec)
    if isinstance(spec, (str, os.PathLike)):
        with open(spec) as f:
            spec = json.load(f)
        spec = spec.get('geometry', spec)
    missing = [k for k in GEOMETRY_KEYS if k not in spec]
    if missing:
        raise ValueError(f"the geometry lacks {missing}; it needs {list(GEOMETRY_KEYS)} "
                         "and optionally ppc")
    out = {k: float(spec[k]) for k in GEOMETRY_KEYS}
    if 'ppc' in spec:
        out['ppc'] = float(spec['ppc'])
    return out


def _check_one_geometry(runs, geo):
    """A geometry file describes one detector position: the runs must have the frame
    size of the file (if it gives one) and one header distance."""
    rows, cols = geo.get('rows'), geo.get('cols')
    for r in runs:
        if rows is not None and cols is not None and (rows, cols) != r.header.shape:
            raise ValueError(f"the geometry is for {rows} x {cols} pixel frames; the frames of "
                             f"run {r.number} have {r.header.shape[0]} x {r.header.shape[1]}")
    dists = [r.header.geometry()['dist'] for r in runs]
    if max(dists) - min(dists) > 0.01:
        raise ValueError(f"the selected runs have different detector distances in their headers "
                         f"({min(dists):.3f} to {max(dists):.3f} cm); one geometry file holds one "
                         "distance. Select runs with one distance, or use the frame headers")


def estimate_dark(runs, detectors, *, frames_per_run=3, saturation=None):
    """{exposure (s): (dark level ADU, method, n pixels)}.

    For each run, `frames_per_run` frames (first, middle, last) are read. The
    beamstop shadow is the disc of DARK_RADIUS pixels around the direct beam. It
    is used if the direct beam falls on the detector (DARK_RING[1] pixels or more
    from the edges) and the median of the disc is lower than the median of the
    ring DARK_RING around it, on every frame read. The dark level is then the
    median of the shadow pixels of all runs with the same exposure time.
    Otherwise it is the DARK_PERCENTILE percentile of all pixels read, an
    approximate value (the background raises it and the noise lowers it).
    Pixels with 0 counts or at or above the saturation level are not used.
    `detectors` maps the run number to its `BrukerDetector`.
    """
    groups: dict[float, list] = {}
    for run in runs:
        groups.setdefault(run.header.exposure, []).append(run)
    out = {}
    for exposure, members in sorted(groups.items()):
        shadow, every, shadow_ok = [], [], True
        for run in members:
            det = detectors[run.number]
            ny, nx = det.shape
            bx, by = (float(v[0]) for v in det.to_pixel(np.zeros((1, 3))))
            edge = DARK_RING[1]
            inside = np.isfinite(bx) and edge <= bx <= nx - 1 - edge and edge <= by <= ny - 1 - edge
            ys, xs = np.mgrid[0:ny, 0:nx]
            dist = np.hypot(xs - bx, ys - by) if inside else None
            picks = sorted({0, (run.n_frames - 1) // 2, run.n_frames - 1})[:frames_per_run]
            for i in picks:
                img = read_sfrm(run.files[i])[0]
                sat = run.header.saturation if saturation is None else saturation
                valid = img > 0
                if sat is not None:
                    valid &= img < sat
                every.append(img[valid])
                if not inside:
                    shadow_ok = False
                    continue
                disc = img[(dist < DARK_RADIUS) & valid]
                ring = img[(dist >= DARK_RING[0]) & (dist < DARK_RING[1]) & valid]
                if disc.size == 0 or ring.size == 0 or not np.median(disc) < np.median(ring):
                    shadow_ok = False
                shadow.append(disc)
        if shadow_ok and shadow:
            vals = np.concatenate(shadow)
            out[exposure] = (float(np.median(vals)), 'beamstop shadow', int(vals.size))
        else:
            vals = np.concatenate(every)
            out[exposure] = (float(np.percentile(vals, DARK_PERCENTILE)),
                             f'{DARK_PERCENTILE:g}th percentile', int(vals.size))
    return out


# ---------------------------------------------------------------- set-up and reconstruction
@dataclass
class BrukerSetup:
    """Everything of a Bruker reconstruction except the frame data."""
    folder: str
    stem: str
    runs: list                 # BrukerRun
    UB: np.ndarray
    orientation: str           # source of UB
    geometry: dict | None      # None: frame headers
    geometry_source: str
    dark: dict                 # exposure -> dark level (ADU)
    dark_method: dict          # exposure -> method text
    substeps: int = 4
    ranges: tuple = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0))
    step: float = 0.025
    bins: tuple = (1, 1, 1)
    corrections: bool = True
    saturation: float | None = None    # override of the header saturation level
    all_runs: list = field(default_factory=list)
    n_total: int = 0
    warnings: list = field(default_factory=list)

    @property
    def n_frames(self):
        return sum(r.n_frames for r in self.runs)

    @property
    def wavelength(self):
        return self.runs[0].header.wavelength

    def runs_text(self):
        return runs_text([r.number for r in self.runs])

    def detectors(self):
        return {r.number: r.header.detector(self.geometry) for r in self.runs}

    def run_specs(self):
        """One engine `RunSpec` per run."""
        specs = []
        for run, det in zip(self.runs, self.detectors().values()):
            e, sense = run.axis_lab()
            sat = run.header.saturation if self.saturation is None else self.saturation
            corr = det.pixel_corrections() if self.corrections else None
            specs.append(RunSpec(frames=list(run.files), angles=run.deposit_angles(self.substeps),
                                 detector=det, R0=run.gonio(0.0), phi0=0.0, osc_axis=tuple(e),
                                 sense=int(sense), corrections=corr,
                                 offset=self.dark[run.header.exposure],
                                 gain=1.0 / run.header.exposure, hot=sat, mask_zero=True))
        return specs

    def frame_reader(self):
        """read_fn that checks the scan angle of each frame header."""
        expected = {}
        for run in self.runs:
            for path, start in zip(run.files, run.frame_starts()):
                expected[path] = (run.axis_index, start)
        return FrameReader(expected)

    def settings(self):
        """The settings as plain values (for the volume metadata)."""
        return {
            'instrument': 'Bruker .sfrm frames',
            'stem': self.stem, 'runs': self.runs_text(),
            'scan': {str(r.number): f"{r.axis_name}, {r.n_frames} frames, 2theta "
                     f"{r.header.two_theta:.3f}, {r.header.exposure:g} s" for r in self.runs},
            'substeps': self.substeps,
            'orientation': self.orientation,
            'geometry': self.geometry_source if self.geometry is None
            else f"{self.geometry_source} {self.geometry}",
            'dark_adu': {f"{k:g} s": v for k, v in self.dark.items()},
            'dark_method': {f"{k:g} s": v for k, v in self.dark_method.items()},
            'normalisation': 'counts per second (1 / exposure)',
            'corrections': ('solid angle (tilted detector normal), unpolarised polarisation'
                            if self.corrections else 'none'),
            'saturation': self.saturation if self.saturation is not None
            else sorted({r.header.saturation for r in self.runs if r.header.saturation}),
            'masked': 'pixels with 0 counts and at or above saturation',
        }


def prepare_bruker(folder, *, orient=None, ub=None, component=1, runs=None, stem=None,
                   geometry=None, dark='auto', substeps=4,
                   ranges=((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0)), step=0.025, bins=(1, 1, 1),
                   corrections=True, saturation=None, log=None) -> BrukerSetup:
    """Find the runs, read the orientation and the geometry, set the dark level.

    orient : .p4p, .spin or CrysAlisPro .par file; `component` selects a twin
        component of a .p4p. None: `ub`, else the first usable file in `folder`.
    ub : orientation matrix (1/Angstrom, rows of ORT) instead of a file.
    runs : run selection such as '14-24' (None: all runs).
    geometry : None or 'header' (frame headers); 'p4p' (ADPAR and ADCOR of the
        orientation .p4p); a .p4p, .spin or JSON file; or a dict (`load_geometry`).
        A geometry that is not the headers is used for all selected runs (2theta
        still comes from each run); the runs must then have one header distance.
    dark : 'auto' (`estimate_dark`) or a number (ADU) for all runs.
    substeps : deposits per frame, spread over its rotation width.
    saturation : raw-count limit; None uses the header of each run.
    """
    say = log or (lambda *_: None)
    stem, sel, all_runs, n_total = discover_runs(folder, runs, stem)
    lam = sel[0].header.wavelength
    if any(abs(r.header.wavelength - lam) > 1e-9 for r in sel):
        raise ValueError("the runs have different wavelengths")
    warnings = []
    if ub is not None:
        UB = np.asarray(ub, float)
        orientation = 'matrix given in the call'
    else:
        if orient is None:
            orient, skipped = find_orientation_file(folder)
            for name, why in skipped:
                say(f"  skipped {name}: {why}")
            if orient is None:
                raise FileNotFoundError(f"no usable .p4p, .spin or CrysAlisPro .par in {folder}; "
                                        "give the orientation file")
        UB, orientation, warnings = read_orientation(orient, component, wavelength=lam)
    if UB.shape != (3, 3) or abs(np.linalg.det(UB)) < 1e-12:
        raise ValueError("the orientation matrix must be a 3 x 3 matrix that is not singular")
    for w in warnings:
        say(f"  WARNING: {w}")
    geo = load_geometry(geometry, orient=orient)
    head = sel[0].header.geometry()
    if geo is None:
        geometry_source = 'frame header'
        if any(any(r.header.detpar[:3]) for r in sel):
            say("  the DETPAR corrections X-Cen, Y-Cen, Dist of the headers are added to the "
                "centre and the distance")
    else:
        if isinstance(geometry, str) and geometry.lower() == 'p4p':
            geometry_source = f"{os.path.basename(orient)} (ADPAR, ADCOR)"
        elif isinstance(geometry, (str, os.PathLike)):
            geometry_source = os.path.basename(geometry) + (
                " (ADPAR, ADCOR)" if str(geometry).lower().endswith(('.p4p', '.spin')) else "")
        else:
            geometry_source = 'given values'
        _check_one_geometry(sel, geo)
        say(f"  detector geometry from {geometry_source}: centre ({geo['xc']:.4f}, "
            f"{geo['yc']:.4f}) px, distance {geo['dist']:.5f} cm, pitch {geo['pitch']:.4f}, roll "
            f"{geo['roll']:.4f}, yaw {geo['yaw']:.4f} deg")
        say(f"  frame header (run {sel[0].number}): centre ({head['xc']:.4f}, {head['yc']:.4f}) px, "
            f"distance {head['dist']:.5f} cm, pitch {head['pitch']:.4f}, roll {head['roll']:.4f}, "
            f"yaw {head['yaw']:.4f} deg")
        if (max(abs(geo[k] - head[k]) for k in ('xc', 'yc')) < 0.01
                and abs(geo['dist'] - head['dist']) < 1e-3
                and max(abs(geo[k] - head[k]) for k in ('pitch', 'roll', 'yaw')) < 1e-3):
            say("  this geometry is the frame-header geometry (not refined)")
    substeps = int(substeps)
    if substeps < 1:
        raise ValueError("substeps must be 1 or more")
    setup = BrukerSetup(folder=folder, stem=stem, runs=sel, UB=UB, orientation=orientation,
                        geometry=geo, geometry_source=geometry_source, dark={}, dark_method={},
                        substeps=substeps, ranges=ranges, step=step, bins=bins,
                        corrections=bool(corrections), saturation=saturation,
                        all_runs=all_runs, n_total=n_total, warnings=warnings)
    exposures = sorted({r.header.exposure for r in sel})
    if isinstance(dark, str) and dark.lower() == 'auto':
        est = estimate_dark(sel, setup.detectors(), saturation=saturation)
        for t, (value, method, n) in est.items():
            setup.dark[t], setup.dark_method[t] = value, method
            say(f"  dark level {value:g} ADU for {t:g} s frames ({method}, {n} pixels)")
    else:
        for t in exposures:
            setup.dark[t], setup.dark_method[t] = float(dark), 'given'
    return setup


def reconstruct_setup(setup: BrukerSetup, *, use_gpu=True, device=0, prefetch=4,
                      progress_callback=None, cancelled=None, log=None):
    """(Volume, info) of a `BrukerSetup`."""
    say = log or (lambda *_: None)
    gpu = use_gpu and has_cupy(device)
    for r in setup.runs:
        say(f"  run {r.number}: {r.n_frames} frames, {r.axis_name} scan, 2theta "
            f"{r.header.two_theta:.2f} deg, chi {r.header.angles[3]:.2f} deg, "
            f"{r.header.exposure:g} s")
    say(f"reconstructing {setup.n_frames} frames x {setup.substeps} sub-angles of runs "
        f"{setup.runs_text()} on {'GPU' if gpu else 'CPU'}, grid "
        f"{[list(r) for r in setup.ranges]} dq={setup.step} ...")
    t0 = time.time()
    vol = reconstruct_runs(setup.run_specs(), setup.UB, ranges=setup.ranges, step=setup.step,
                           bins=setup.bins, read_fn=setup.frame_reader(), use_gpu=gpu,
                           device=device, prefetch=prefetch,
                           progress_callback=progress_callback, cancelled=cancelled)
    dt = time.time() - t0
    n = setup.n_frames
    info = {
        'name': setup.stem, 'folder': setup.folder, 'runs': setup.runs_text(),
        'n_frames': n, 'n_total': setup.n_total, 'substeps': setup.substeps,
        'orientation': setup.orientation, 'geometry_source': setup.geometry_source,
        'dark': dict(setup.dark), 'dark_method': dict(setup.dark_method),
        'cell': _reciprocal_cell(setup.UB), 'gpu': gpu, 'time_s': dt,
        'ms_per_frame': 1e3 * dt / max(n, 1),
        'measured_voxels': int((vol.counts > 0).sum()), 'total_voxels': int(vol.data.size),
        'corrections': setup.corrections, 'settings': setup.settings(),
        'warnings': list(setup.warnings),
    }
    say(f"done in {dt:.1f}s ({info['ms_per_frame']:.1f} ms/frame); measured "
        f"{info['measured_voxels']:,}/{info['total_voxels']:,} voxels "
        f"({100 * info['measured_voxels'] / info['total_voxels']:.1f}%)")
    return vol, info


def reconstruct_bruker(folder, *, use_gpu=True, device=0, prefetch=4, progress_callback=None,
                       cancelled=None, log=None, **kwargs):
    """`prepare_bruker(folder, **kwargs)` and `reconstruct_setup`. Returns (Volume, info)."""
    setup = prepare_bruker(folder, log=log, **kwargs)
    return reconstruct_setup(setup, use_gpu=use_gpu, device=device, prefetch=prefetch,
                             progress_callback=progress_callback, cancelled=cancelled, log=log)


def bruker_volumedata(vol, info):
    """rspace3d VolumeData of a Bruker reconstruction, with its settings in the metadata."""
    sat = info['settings']['saturation']
    meta = {
        'geometry_method': f"bruker_sfrm ({info['geometry_source']})",
        'polarization_axis': 'unpolarised',
        'frame_selection': f"runs {info['runs']}",
        'n_frames_used': int(info['n_frames']), 'n_frames_total': int(info['n_total']),
        'recon_settings': json.dumps(info['settings']),
    }
    if isinstance(sat, (int, float)):
        meta['hot_pixel_cutoff'] = float(sat)
    elif len(sat) == 1:
        meta['hot_pixel_cutoff'] = float(sat[0])
    return reconstruct_to_volumedata(vol, source_folder=info['folder'], extra_meta=meta)


# ---------------------------------------------------------------- command line
def main(argv=None):
    import argparse

    from ..volume_builder import save_volume_h5
    from .engine import bragg_registration_rms

    p = argparse.ArgumentParser(
        prog='python -m rspace3d.rawrecon.bruker',
        description='Reconstruct the Bruker .sfrm runs of a folder into one reciprocal-space '
                    'volume (HDF5).')
    p.add_argument('folder', help='folder with the <stem>_<run>_<frame>.sfrm frames')
    p.add_argument('--orient', help='.p4p, .spin or CrysAlisPro .par file (default: the first '
                                    'usable file in the folder)')
    p.add_argument('--component', type=int, default=1, help='twin component of the .p4p (1)')
    p.add_argument('--runs', default=None, help="runs, for example '14-24' (default: all)")
    p.add_argument('--stem', default=None, help='frame stem (default: the stem with most frames)')
    p.add_argument('--range', type=float, default=6.0, help='grid from -R to +R on h, k, l (6)')
    p.add_argument('--step', type=float, default=0.025, help='voxel size, r.l.u. (0.025)')
    p.add_argument('--substeps', type=int, default=4, help='deposits per frame (4)')
    p.add_argument('--dark', default='auto', help="dark level in ADU, or 'auto' (default)")
    p.add_argument('--geometry', default=None,
                   help="detector geometry: 'header' (default, the frame headers), 'p4p' (ADPAR "
                        "and ADCOR of the --orient .p4p), a .p4p file, or a JSON file with dist, "
                        "xc, yc, pitch, roll, yaw (and ppc)")
    p.add_argument('--saturation', type=float, default=None,
                   help='raw-count limit (default: the frame header)')
    p.add_argument('--no-corrections', action='store_true',
                   help='no solid-angle and polarisation corrections')
    p.add_argument('--cpu', action='store_true', help='do not use the GPU')
    p.add_argument('--device', type=int, default=0, help='GPU number (0)')
    p.add_argument('--out', required=True, help='output .h5 file')
    a = p.parse_args(argv)

    dark = a.dark if a.dark.lower() == 'auto' else float(a.dark)
    vol, info = reconstruct_bruker(
        a.folder, orient=a.orient, component=a.component, runs=a.runs, stem=a.stem,
        geometry=a.geometry, dark=dark, substeps=a.substeps, ranges=((-a.range, a.range),) * 3,
        step=a.step, corrections=not a.no_corrections, saturation=a.saturation,
        use_gpu=not a.cpu, device=a.device, log=print)
    vd = bruker_volumedata(vol, info)
    print(f"orientation: {info['orientation']}; geometry: {info['geometry_source']}")
    print(f"Bragg registration RMS {bragg_registration_rms(vol):.4f} r.l.u. (voxel {a.step})")
    save_volume_h5(a.out, vd)
    print(f"saved {a.out}: grid {vol.data.shape}, measured "
          f"{100 * info['measured_voxels'] / info['total_voxels']:.1f} %")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
