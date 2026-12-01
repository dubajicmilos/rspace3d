"""Tests of the Bruker .sfrm reconstruction (rspace3d.rawrecon.bruker).

Synthetic frames are forward-simulated with their own geometry code (below),
written with fabio and reconstructed on the CPU. Two real frames of a MAPbBr3
100 K dataset (run 14, phi scan at 2theta +6.12 deg; run 15, omega scan at
2theta -6.18 deg; site, user and serial numbers removed from the headers) are
in tests/data/bruker. The test on the full dataset runs when the environment
variable RSPACE3D_BRUKER_DATA gives its folder.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from rspace3d.rawrecon import bruker, engine
from rspace3d.rawrecon.corrections import pixel_corrections

DATA = os.path.join(os.path.dirname(__file__), 'data', 'bruker')
STEM = 'mapbbr3_100K'
REAL = os.environ.get('RSPACE3D_BRUKER_DATA', '')      # folder of the full dataset (optional)
LAM = 0.71073


# ──────────────────────────────────────────────────────────────────
# Forward model of the test (written apart from the module code)
# ──────────────────────────────────────────────────────────────────

def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _axis_rot(e, deg):
    e = np.asarray(e, float) / np.linalg.norm(e)
    a = np.radians(deg)
    k = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def _gonio(om, ch, ph):
    return _rot(2, om) @ _rot(0, -ch) @ _rot(2, -ph)


class _Det:
    """Detector of the test: (distance cm, centre px, px/cm, 2theta, pitch, roll, yaw)."""

    def __init__(self, dist, xc, yc, ppc, tth, pitch, roll, yaw, shape):
        self.dist, self.xc, self.yc, self.ppc = dist, xc, yc, ppc
        self.R = _rot(2, tth) @ _rot(2, yaw) @ _rot(1, pitch) @ _rot(0, -roll)
        self.shape = shape

    def pixel(self, u_lab):
        """Diffracted unit vector (lab) -> (XD, YD), or None if it misses."""
        w = self.R.T @ u_lab
        if w[0] <= 0:
            return None
        t = self.dist / w[0]
        return self.xc - w[1] * t * self.ppc, self.yc + w[2] * t * self.ppc


def _predict(ub, run, det, qmax):
    """[(hkl, frame index, XD, YD)] of the reflections that cross the Ewald sphere."""
    rng = np.arange(-8, 9)
    hkl = np.stack(np.meshgrid(rng, rng, rng, indexing='ij'), -1).reshape(-1, 3)
    hkl = hkl[np.any(hkl != 0, 1)]
    v = hkl @ ub.T
    hkl, v = hkl[np.linalg.norm(v, axis=1) < qmax], v[np.linalg.norm(v, axis=1) < qmax]
    g0 = _gonio(run['omega'], run['chi'], run['phi'])
    if run['axis'] == 2:
        e, sense = np.array([0.0, 0.0, 1.0]), 1
    else:
        e, sense = _rot(2, run['omega']) @ _rot(0, -run['chi']) @ np.array([0.0, 0.0, 1.0]), -1
    out = []
    for h, vc in zip(hkl, v):
        v0 = g0 @ vc
        vpar = (v0 @ e) * e
        vperp = v0 - vpar
        w = np.cross(e, vperp)
        a, b = vperp[0], w[0]
        c = -0.5 * LAM * (v0 @ v0) - vpar[0]
        r = np.hypot(a, b)
        if r < 1e-12 or abs(c) > r:
            continue
        for sgn in (1, -1):
            psi = np.arctan2(b, a) + sgn * np.arccos(c / r)
            scan = np.mod(np.degrees(psi) * sense, 360.0)
            if scan >= run['n'] * run['inc']:
                continue
            u1 = LAM * (_axis_rot(e, np.degrees(psi)) @ v0) + np.array([1.0, 0, 0])
            p = det.pixel(u1)
            if p is None:
                continue
            x, y = p
            if 3 <= x <= det.shape[1] - 4 and 3 <= y <= det.shape[0] - 4:
                out.append((tuple(int(i) for i in h), int(scan // run['inc']), x, y))
    return out


def _header(run, det_args, j):
    dist, xc, yc, ppc, tth, pitch, roll, yaw, (ny, nx) = det_args
    ang = [tth % 360, run['omega'], run['phi'], run['chi']]
    idx = 1 if run['axis'] == 2 else 2
    start = (ang[idx] + j * run['inc']) % 360
    ang[idx] = start
    end = list(ang)
    end[idx] = (start + run['inc']) % 360
    return {
        'ANGLES': ' '.join(f'{a:.6f}' for a in ang), 'ENDING': ' '.join(f'{a:.6f}' for a in end),
        'AXIS': str(run['axis']), 'INCREME': f"{run['inc']:.6f}", 'RANGE': f"{run['inc']:.6f}",
        'START': f'{start:.6f}', 'NUMBER': str(j), 'CUMULAT': f"{run['exposure']:.6f}",
        'CENTER': f'{xc} {yc} {xc} {yc}', 'DISTANC': f'{dist - 1.0} {dist}',
        'DETTYPE': f'CMOS-PHOTONII {ppc * 512 / ny!r} 1.004 0 0.425 0.035 1',
        'NROWS': f'{ny} 1', 'NCOLS': f'{nx} 1',
        'DETPAR': f'0.0 0.0 0.0 {pitch} {roll} {yaw}',
        'WAVELEN': f'{LAM} 0.7093 0.71359 0.63229', 'AUTORNG': '0 0 0 0 163809',
    }


def _write_frame(path, image_yd_up, header):
    """Write an .sfrm with fabio: fabio row 0 is the top, so the rows are flipped."""
    from fabio.bruker100image import Bruker100Image

    img = Bruker100Image(data=np.ascontiguousarray(image_yd_up[::-1]).astype(np.int32))
    for k, v in header.items():
        img.header[k] = v
    img.write(path)


# Low-symmetry cell in a general orientation, off-centre beam, non-zero chi and tilts
_B = np.diag([1 / 3.1, 1 / 3.7, 1 / 4.3])
_U = _axis_rot([0.3, -0.5, 0.81], 37.0) @ _axis_rot([1.0, 0.2, 0.0], 21.0)
UB_SYN = _U @ _B
DET_ARGS = {1: (4.0, 47.3, 64.8, 20.0, 20.0, 1.5, -2.0, 0.8, (120, 100)),
            2: (4.0, 47.3, 64.8, 20.0, -18.0, 1.5, -2.0, 0.8, (120, 100))}
RUNS_SYN = {1: dict(axis=2, omega=5.0, phi=33.0, chi=50.0, inc=1.0, n=60, exposure=2.0),
            2: dict(axis=3, omega=350.0, phi=100.0, chi=320.0, inc=1.0, n=60, exposure=3.0)}
DARK_SYN = 50
AMP = 4000.0


@pytest.fixture(scope='module')
def synthetic(tmp_path_factory):
    """Folder with two forward-simulated runs; returns (folder, spots per run)."""
    folder = str(tmp_path_factory.mktemp('bruker_synthetic'))
    spots = {}
    for num, run in RUNS_SYN.items():
        args = DET_ARGS[num]
        det = _Det(*args)
        ny, nx = args[-1]
        found = _predict(UB_SYN, run, det, qmax=1.0)
        spots[num] = found
        ys, xs = np.mgrid[0:ny, 0:nx]
        for j in range(run['n']):
            img = np.full((ny, nx), float(DARK_SYN))
            for _, f, x, y in found:
                if f == j:
                    img += AMP * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 0.6 ** 2))
            _write_frame(os.path.join(folder, f'synth_{num:02d}_{j + 1:04d}.sfrm'),
                         np.rint(img), _header(run, args, j))
    return folder, spots


def _hit_fraction(vol, spots):
    """Fraction of predicted reflections whose local maximum (+-2 voxels) is within one
    voxel of the integer hkl and above zero."""
    step = vol.H[1] - vol.H[0]
    lo = np.array([vol.H[0], vol.K[0], vol.L[0]])
    hits = []
    for hkl, *_ in spots:
        i = np.rint((np.array(hkl) - lo) / step).astype(int)
        if np.any(i < 2) or np.any(i > np.array(vol.data.shape) - 3):
            continue
        blk = vol.data[i[0] - 2:i[0] + 3, i[1] - 2:i[1] + 3, i[2] - 2:i[2] + 3]
        if not np.isfinite(blk).any() or np.nanmax(blk) <= 0:
            hits.append(False)
            continue
        m = np.array(np.unravel_index(np.nanargmax(blk), blk.shape)) - 2
        hits.append(bool(np.abs(m).max() <= 1))
    assert len(hits) >= 15, len(hits)
    return float(np.mean(hits))


def _recon(folder, runs, **kw):
    kw = {**dict(ub=UB_SYN, runs=runs, dark=DARK_SYN, substeps=4, ranges=((-4.0, 4.0),) * 3,
                 step=0.1, use_gpu=False), **kw}
    return bruker.reconstruct_bruker(folder, **kw)


# ──────────────────────────────────────────────────────────────────
# Synthetic spots: omega and phi runs, and the negative controls
# ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('run', ['1', '2'])
def test_synthetic_spots_land_on_their_hkl(synthetic, run):
    """Omega run (2theta +20, chi 50) and phi run (2theta -18, chi -40), tilted detector."""
    folder, spots = synthetic
    vol, info = _recon(folder, run)
    assert info['n_frames'] == 60 and info['substeps'] == 4
    assert _hit_fraction(vol, spots[int(run)]) >= 0.9


def test_two_runs_in_one_volume_keep_both_runs_on_their_hkl(synthetic):
    folder, spots = synthetic
    vol, info = _recon(folder, '1-2')
    assert info['runs'] == '1-2' and info['n_frames'] == 120
    assert _hit_fraction(vol, spots[1] + spots[2]) >= 0.9


@pytest.mark.parametrize('run', ['1', '2'])
def test_wrong_scan_sense_fails(synthetic, run, monkeypatch):
    folder, spots = synthetic
    orig = bruker.BrukerRun.axis_lab
    monkeypatch.setattr(bruker.BrukerRun, 'axis_lab',
                        lambda self: (orig(self)[0], -orig(self)[1]))
    vol, _ = _recon(folder, run)
    assert _hit_fraction(vol, spots[int(run)]) <= 0.3


@pytest.mark.parametrize('run', ['1', '2'])
def test_wrong_chi_sign_fails(synthetic, run, monkeypatch):
    folder, spots = synthetic
    monkeypatch.setattr(bruker, 'goniometer',
                        lambda om, ch, ph: bruker.rot(2, om) @ bruker.rot(0, ch)
                        @ bruker.rot(2, -np.asarray(ph)))
    vol, _ = _recon(folder, run)
    assert _hit_fraction(vol, spots[int(run)]) <= 0.3


@pytest.mark.parametrize('run', ['1', '2'])
def test_missing_row_flip_fails(synthetic, run, monkeypatch):
    import fabio

    folder, spots = synthetic

    def no_flip(path):
        img = fabio.open(path)
        return np.ascontiguousarray(img.data), img.header

    monkeypatch.setattr(bruker, 'read_sfrm', no_flip)
    vol, _ = _recon(folder, run)
    assert _hit_fraction(vol, spots[int(run)]) <= 0.3


def test_header_angle_that_does_not_match_the_frame_number_raises(synthetic, tmp_path):
    folder, _ = synthetic
    bad = str(tmp_path)
    for name in os.listdir(folder):
        if name.startswith('synth_01_'):
            shutil.copy(os.path.join(folder, name), bad)
    os.remove(os.path.join(bad, 'synth_01_0005.sfrm'))
    # frame numbers 1-4 and 6-40 with a hole: the angle comes from the frame number,
    # so the frame of a wrong number is detected by its header angle
    os.rename(os.path.join(bad, 'synth_01_0006.sfrm'), os.path.join(bad, 'synth_01_0005.sfrm'))
    with pytest.raises(ValueError, match='header scan angle'):
        _recon(bad, '1', ranges=((-1.0, 1.0),) * 3, step=0.5)


def test_cli_writes_volume_with_settings(synthetic, tmp_path):
    import json

    import h5py

    from rspace3d.volume_builder import load_volume_h5

    folder, _ = synthetic
    p4p = str(tmp_path / 'orient.p4p')
    bruker.write_p4p(p4p, [UB_SYN])
    out = str(tmp_path / 'vol.h5')
    assert bruker.main([folder, '--orient', p4p, '--runs', '1-2', '--range', '2',
                        '--step', '0.25', '--substeps', '2', '--dark', '50', '--cpu',
                        '--out', out]) == 0
    vd = load_volume_h5(out)
    assert vd.metadata['grid_kind'] == 'hkl_regular'
    assert vd.metadata['frame_selection'] == 'runs 1-2'
    assert vd.metadata['n_frames_used'] == 120 and vd.metadata['hot_pixel_cutoff'] == 163809
    settings = json.loads(vd.metadata['recon_settings'])
    assert settings['substeps'] == 2 and settings['runs'] == '1-2'
    assert settings['dark_adu'] == {'2 s': 50.0, '3 s': 50.0}
    assert settings['orientation'].startswith('orient.p4p')
    with h5py.File(out) as f:
        assert f['data'].shape == (17, 17, 17)


# ──────────────────────────────────────────────────────────────────
# Engine: several runs in one accumulator
# ──────────────────────────────────────────────────────────────────

class _FixedDetector:
    def __init__(self, r_lab, shape):
        self.r_lab, self.shape, self.wavelength = r_lab, shape, 0.5

    def scattering_vectors(self, px):
        assert len(px) == len(self.r_lab)
        return self.r_lab


def _two_specs(rng):
    shape = (20, 30)
    specs, imgs = [], {}
    for k, (axis, sense) in enumerate((((0, 0, 1), 1), ((0.3, 1.0, 0.2), -1))):
        det = _FixedDetector(rng.uniform(-0.6, 0.6, (shape[0] * shape[1], 3)), shape)
        frames = [f'r{k}f{i}' for i in range(5)]
        for f in frames:
            img = rng.poisson(30.0, shape).astype(np.int32)
            img.flat[rng.integers(0, img.size, 5)] = 0
            imgs[f] = img
        specs.append(engine.RunSpec(
            frames=frames, angles=[[i * 3.0 + 0.5, i * 3.0 + 1.5] for i in range(5)],
            detector=det, R0=engine._axis_rot((1, 1, 0), 10.0 * k), osc_axis=axis, sense=sense,
            corrections=rng.uniform(0.5, 2.0, shape[0] * shape[1]), offset=3.0 + k,
            gain=1.0 / (k + 2), hot=45, mask_zero=True))
    return specs, imgs


def test_runs_in_one_accumulator_equal_the_sum_of_single_runs():
    rng = np.random.default_rng(11)
    specs, imgs = _two_specs(rng)
    kw = dict(ranges=((-0.5, 0.5),) * 3, step=0.0625, read_fn=imgs.__getitem__, use_gpu=False)
    both = engine.reconstruct_runs(specs, np.diag([1.0, 1.25, 0.8]), **kw)
    single = [engine.reconstruct_runs([s], np.diag([1.0, 1.25, 0.8]), **kw) for s in specs]
    assert np.array_equal(both.counts, single[0].counts + single[1].counts)
    sums = sum(np.nan_to_num(v.data.astype(np.float64)) * v.counts for v in single)
    hit = both.counts > 0
    assert 0 < hit.sum() < hit.size
    assert np.allclose(both.data[hit], sums[hit] / both.counts[hit], rtol=1e-6)


def test_run_values_follow_offset_gain_and_masks():
    """One pixel per voxel: value = (r - offset) gain g; 0 and hot pixels are not used."""
    shape = (4, 5)
    n = shape[0] * shape[1]
    step = 0.25
    (nv, _, _), (H, _, _), _ = engine._axes(((-0.5, 0.5),) * 3, step)
    vox = np.stack(np.unravel_index(np.arange(n), (nv, nv, nv)), 1)
    det = _FixedDetector(H[vox], shape)
    img = np.arange(n, dtype=np.int32).reshape(shape) * 3       # 0 .. 57
    g = np.linspace(0.5, 1.5, n)
    spec = engine.RunSpec(frames=['a'], angles=[[0.0]], detector=det, R0=np.eye(3),
                          corrections=g, offset=2.0, gain=0.5, hot=50, mask_zero=True)
    vol = engine.reconstruct_runs([spec], np.eye(3), ranges=((-0.5, 0.5),) * 3, step=step,
                                  read_fn={'a': img}.__getitem__, use_gpu=False)
    r = img.ravel().astype(float)
    use = (r > 0) & (r < 50)
    got = vol.data[tuple(vox.T)]
    assert np.allclose(got[use], (r[use] - 2.0) * 0.5 * g[use], rtol=1e-6)
    assert np.all(np.isnan(got[~use]))
    var = vol.variance[tuple(vox.T)]
    assert np.allclose(var[use], np.maximum(r[use], 1) * (0.5 * g[use]) ** 2, rtol=1e-6)


@pytest.mark.skipif(not engine.has_cupy(), reason='no CuPy GPU')
def test_runs_gpu_equals_cpu():
    rng = np.random.default_rng(12)
    specs, imgs = _two_specs(rng)
    kw = dict(ranges=((-0.5, 0.5),) * 3, step=0.0625, read_fn=imgs.__getitem__)
    cpu = engine.reconstruct_runs(specs, np.diag([1.0, 1.25, 0.8]), use_gpu=False, **kw)
    gpu = engine.reconstruct_runs(specs, np.diag([1.0, 1.25, 0.8]), use_gpu=True, **kw)
    assert np.array_equal(cpu.counts, gpu.counts)
    hit = cpu.counts > 0
    assert np.allclose(cpu.data[hit], gpu.data[hit], rtol=1e-6)
    assert np.allclose(cpu.variance[hit], gpu.variance[hit], rtol=1e-6)


# ──────────────────────────────────────────────────────────────────
# Detector corrections
# ──────────────────────────────────────────────────────────────────

def test_corrections_equal_the_beam_normal_formula_at_zero_swing():
    det = bruker.BrukerDetector(4.0, (30.2, 25.7), 20.0, 0.0, (50, 60), LAM)
    mine = det.pixel_corrections()
    ref = pixel_corrections(det, polarization_fraction=0.5, horizontal=np.array([0.0, 1.0, 0.0]))
    assert np.allclose(mine, ref, rtol=1e-12)


def test_solid_angle_uses_the_swung_tilted_normal():
    det = bruker.BrukerDetector(4.0, (30.2, 25.7), 20.0, 25.0, (50, 60), LAM,
                                pitch=2.0, roll=-1.0, yaw=0.5)
    x, y = det.to_pixel((det.normal() - bruker.BEAM) / LAM)      # foot of the normal
    assert np.allclose(det.lab_direction(x, y), det.normal(), atol=1e-12)
    solid = det.pixel_corrections(polarization=False)
    ny, nx = det.shape
    ys, xs = np.mgrid[0:ny, 0:nx]
    d2 = (xs.ravel() - x) ** 2 + (ys.ravel() - y) ** 2
    assert solid[np.argmin(d2)] == pytest.approx(1.0, abs=1e-3)   # cos(alpha) ~ 1 there
    beam_normal = pixel_corrections(det, polarization=False)
    assert not np.allclose(solid, beam_normal, rtol=1e-3)
    # pixel <-> scattering vector round trip on the tilted, swung detector
    px = np.array([[3.0, 4.0], [55.5, 41.2], [x, y]])
    xb, yb = det.to_pixel(det.scattering_vectors(px))
    assert np.allclose(np.column_stack([xb, yb]), px, atol=1e-9)


# ──────────────────────────────────────────────────────────────────
# Headers, reader and discovery on the two copied frames
# ──────────────────────────────────────────────────────────────────

def _real(name):
    return os.path.join(DATA, name)


def test_header_of_the_copied_frames():
    h14 = bruker.read_header(_real(f'{STEM}_14_0001.sfrm'))
    assert h14.angles == (6.123, 7.819977, 0.000029, 313.5)
    assert h14.axis == 3 and h14.increment == 1.0 and h14.exposure == 7.0
    assert h14.center == (387.6486, 506.4745) and h14.distance_cm == 4.200027
    assert h14.pixels_per_cm == pytest.approx(73.909836, abs=1e-12)
    assert h14.shape == (1024, 768) and h14.wavelength == 0.71073
    assert h14.detpar == (0.0, 0.0, 0.0, -0.223, 0.014, -0.065)
    assert h14.saturation == 163809 and h14.number == 0
    h15 = bruker.read_header(_real(f'{STEM}_15_0001.sfrm'))
    assert h15.angles == (353.822, 358.679, 243.4971, 322.0)
    assert h15.axis == 2 and h15.exposure == 7.0
    det = h15.detector()
    assert det.two_theta == 353.822 and (det.pitch, det.roll, det.yaw) == (-0.223, 0.014, -0.065)


def test_reader_flips_the_rows():
    import fabio

    path = _real(f'{STEM}_14_0001.sfrm')
    img, header = bruker.read_sfrm(path)
    raw = fabio.open(path).data
    assert img.shape == (1024, 768) and img.dtype == np.int32 and img.flags.c_contiguous
    assert np.array_equal(img, raw[::-1]) and not np.array_equal(img, raw)
    assert header['AXIS'] == '3'


def test_discovery_of_the_copied_frames(tmp_path):
    for name in os.listdir(DATA):
        shutil.copy(_real(name), tmp_path)
    (tmp_path / 'other_01_0001.txt').write_text('not a frame')
    stem, runs = bruker.find_sfrm_runs(str(tmp_path))
    assert stem == STEM and sorted(runs) == [14, 15]
    assert [n for n, _ in runs[14]] == [1]
    stem, sel, all_runs, n_total = bruker.discover_runs(str(tmp_path), '15')
    assert all_runs == [14, 15] and n_total == 2 and [r.number for r in sel] == [15]
    run = sel[0]
    assert run.axis_name == 'omega' and run.axis_index == 1
    e, sense = run.axis_lab()
    assert np.allclose(e, [0, 0, 1]) and sense == 1
    run14 = bruker.discover_runs(str(tmp_path), '14')[1][0]
    e, sense = run14.axis_lab()
    assert run14.axis_name == 'phi' and sense == -1
    assert np.allclose(e, bruker.rot(2, 7.819977) @ bruker.rot(0, -313.5) @ [0, 0, 1])
    assert np.allclose(run14.gonio(0.0), bruker.goniometer(7.819977, 313.5, 0.000029))
    assert run14.deposit_angles(4)[0] == [0.125, 0.375, 0.625, 0.875]
    for bad, msg in (('16', 'run 16 is not in the folder'), ('15-14', 'reversed'),
                     ('x', 'not a run number')):
        with pytest.raises(ValueError, match=msg):
            bruker.discover_runs(str(tmp_path), bad)


def test_parse_runs():
    assert bruker.parse_runs('14-24', range(13, 25)) == list(range(14, 25))
    assert bruker.parse_runs(' 13, 15 - 16 ', range(13, 25)) == [13, 15, 16]
    assert bruker.parse_runs(None, [3, 1]) == [1, 3]
    assert bruker.parse_runs([3], [1, 3]) == [3]
    with pytest.raises(ValueError, match='no run in 30-40'):
        bruker.parse_runs('30-40', range(13, 25))


# ──────────────────────────────────────────────────────────────────
# Orientation files
# ──────────────────────────────────────────────────────────────────

def test_p4p_round_trip_with_components(tmp_path):
    ubs = [UB_SYN, _axis_rot([0.1, 0.9, -0.3], 63.0) @ _B, -UB_SYN @ np.diag([1, -1, 1])]
    for ext in ('.p4p', '.spin'):
        path = str(tmp_path / f'twin{ext}')
        bruker.write_p4p(path, ubs)
        back = bruker.read_p4p(path)
        assert sorted(back) == [1, 2, 3]
        for k, ub in enumerate(ubs, start=1):
            assert np.allclose(back[k], ub, rtol=1e-7, atol=0)
        ub2, desc, warn = bruker.read_orientation(path, component=2)
        assert np.allclose(ub2, ubs[1], rtol=1e-7) and 'component 2' in desc and not warn
    with pytest.raises(ValueError, match='components'):
        bruker.read_orientation(path, component=4)


def test_p4p_saint_format_placeholder_and_zeros(tmp_path):
    saint = tmp_path / 'saint.p4p'
    saint.write_text(
        'FILEID SAINT        V8.40B\n'
        'ORT1    -9.8305441e-002  4.1216504e-002 -4.4128615e-002 \n'
        'ORT2    -6.3994117e-002 -7.2303176e-002 -5.4933839e-003 \n'
        'ORT3    -4.3558523e-002  1.3204559e-002  1.0766269e-001 \n'
        'ZEROS   0.0000000  0.0000000  0.0000000    0.0000    0.0000    0.0000 \n'
        'ORT12   -3.8115542e-002 -4.2141497e-002 -9.4304927e-002 \n'
        'ORT22   -3.3700375e-003  7.1246296e-002 -6.1003648e-002 \n'
        'ORT32    1.1811221e-001 -1.1566486e-002 -3.2173373e-002 \n'
        'ZEROS2  0.0000000  0.0000000  0.0000000   -0.1313   -1.6379   -0.0392 \n')
    comps = bruker.read_p4p(str(saint))
    assert comps[1][0, 0] == -9.8305441e-2 and comps[2][2, 0] == 1.1811221e-1
    _, _, warn = bruker.read_orientation(str(saint), component=2)
    assert warn and 'ZEROS' in warn[0]
    assert not bruker.read_orientation(str(saint), component=1)[2]
    placeholder = tmp_path / 'cell_now.p4p'
    placeholder.write_text('ORT1      1.0000000e-01   0.0000000e+00   0.0000000e+00\n'
                           'ORT2      0.0000000e+00   1.0000000e-01   0.0000000e+00\n'
                           'ORT3      0.0000000e+00   0.0000000e+00   1.0000000e-01\n')
    with pytest.raises(ValueError, match='placeholder'):
        bruker.read_orientation(str(placeholder))
    # find_orientation_file skips the placeholder and takes the SAINT file
    path, skipped = bruker.find_orientation_file(str(tmp_path))
    assert os.path.basename(path) == 'saint.p4p' and skipped[0][0] == 'cell_now.p4p'


@pytest.mark.parametrize('wl_line, lam', [
    ('CRYSTALLOGRAPHY WAVELENGTH MO\n', (2 * 0.70930 + 0.71359) / 3),
    ('CRYSTALLOGRAPHY WAVELENGTH 0.71073\n', 0.71073)])
def test_crysalis_par_orientation(tmp_path, wl_line, lam):
    ub_cap = np.array([[9.78912085225E-002, -3.82086817210E-002, 5.83035090046E-002],
                       [4.60070356287E-002, -4.11884866097E-002, -1.02777829846E-001],
                       [5.35783721846E-002, 1.06555292672E-001, -1.85560802966E-002]])
    par = tmp_path / 'x_cracker.par'
    par.write_text('\xa7   - WAVELENGTH MO (ANG): A1    0.70930 A2    0.71359  B1    0.63229\n'
                   'CRYSTALLOGRAPHY UB ' + ' '.join(f'{v:.11E}' for v in ub_cap.ravel()) + '\n'
                   + wl_line, encoding='latin-1')
    ub, desc, warn = bruker.read_orientation(str(par), wavelength=0.71073)
    assert np.allclose(ub, np.diag([-1, -1, 1]) @ ub_cap / lam, rtol=1e-12)
    assert 'CrysAlisPro' in desc and not warn


def test_geometry_override_from_a_json_file(tmp_path):
    import json

    g = dict(dist=4.2033, xc=387.61, yc=508.49, ppc=73.909836, pitch=-0.27, roll=-0.03,
             yaw=-0.03)
    path = tmp_path / 'geometry_refined.json'
    path.write_text(json.dumps({'geometry': g, 'lattices': []}))
    assert bruker.load_geometry(str(path)) == g
    assert bruker.load_geometry('header') is None and bruker.load_geometry(None) is None
    with pytest.raises(ValueError, match='lacks'):
        bruker.load_geometry({'dist': 4.0})
    h = bruker.read_header(_real(f'{STEM}_14_0001.sfrm'))
    det = h.detector(g)
    assert (det.distance_cm, det.center, det.two_theta) == (4.2033, (387.61, 508.49), 6.123)


_ORT = ('ORT1    -9.8305441e-002  4.1216504e-002 -4.4128615e-002 \n'
        'ORT2    -6.3994117e-002 -7.2303176e-002 -5.4933839e-003 \n'
        'ORT3    -4.3558523e-002  1.3204559e-002  1.0766269e-001 \n')


def _p4p_with_geometry(path, ub, adpar, adcor, adcor2=None):
    """A SAINT-style .p4p: ORT rows of `ub`, ADPAR and ADCOR (and ADCOR2) rows."""
    lines = [f"ORT{r + 1}    {ub[r, 0]:15.7e} {ub[r, 1]:15.7e} {ub[r, 2]:15.7e}" for r in range(3)]
    lines.append('ADPAR   ' + ' '.join(f'{v:11.4f}' if i < 3 else f'{int(v):6d}'
                                       for i, v in enumerate(adpar)))
    lines.append('ADCOR   ' + ' '.join(f'{v:11.4f}' for v in adcor))
    if adcor2 is not None:
        lines.append('ADCOR2  ' + ' '.join(f'{v:11.4f}' for v in adcor2))
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


def test_p4p_geometry_adds_the_adcor_corrections(tmp_path):
    ub = np.array([[float(v) for v in ln.split()[1:]] for ln in _ORT.splitlines()])
    adcor = [1.5, -2.0, 0.01, -0.223, 0.014, -0.065]
    p = _p4p_with_geometry(tmp_path / 'saint.p4p', ub, [387.6486, 506.4745, 4.2, 1024, 768],
                           adcor, adcor)
    g = bruker.read_p4p_geometry(p)
    assert g['xc'] == pytest.approx(389.1486) and g['yc'] == pytest.approx(504.4745)
    assert g['dist'] == pytest.approx(4.21) and (g['rows'], g['cols']) == (1024, 768)
    assert (g['pitch'], g['roll'], g['yaw']) == (-0.223, 0.014, -0.065)
    assert bruker.load_geometry('p4p', orient=p) == g == bruker.load_geometry(p)
    for orient in (None, str(tmp_path / 'x_cracker.par')):
        with pytest.raises(ValueError, match="orientation file"):
            bruker.load_geometry('p4p', orient=orient)
    bad = _p4p_with_geometry(tmp_path / 'two.p4p', ub, [387.6, 506.5, 4.2, 1024, 768], adcor,
                             [0.0] * 3 + adcor[3:])
    with pytest.raises(ValueError, match='ADCOR2 is not the same'):
        bruker.read_p4p_geometry(bad)
    cell_now = _p4p_with_geometry(tmp_path / 'cell_now.p4p', ub, [512.0, 512.0, 5.0, 1024],
                                  [0.0] * 6)
    with pytest.raises(ValueError, match='placeholder'):
        bruker.read_p4p_geometry(cell_now)
    (tmp_path / 'no_adpar.p4p').write_text(_ORT)
    with pytest.raises(ValueError, match='no ADPAR'):
        bruker.read_p4p_geometry(str(tmp_path / 'no_adpar.p4p'))


def test_header_detpar_corrections_are_added():
    import fabio

    h = dict(fabio.open(_real(f'{STEM}_14_0001.sfrm')).header)
    h['DETPAR'] = '1.5 -2.0 0.01 -0.2 0.1 0.05'
    det = bruker.parse_header(h).detector()
    assert det.center == pytest.approx((387.6486 + 1.5, 506.4745 - 2.0))
    assert det.distance_cm == pytest.approx(4.200027 + 0.01)
    assert (det.pitch, det.roll, det.yaw) == (-0.2, 0.1, 0.05)


def test_p4p_geometry_drives_the_reconstruction(synthetic, tmp_path):
    """The headers are right. A .p4p with a wrong ADPAR and the ADCOR corrections that
    put it right gives the spots on their hkl; the same ADPAR without the corrections
    does not."""
    folder, spots = synthetic
    dist, xc, yc, _, _, pitch, roll, yaw, (ny, nx) = DET_ARGS[1]
    adpar = [xc + 6.0, yc - 5.0, dist + 0.3, ny, nx]
    good = _p4p_with_geometry(tmp_path / 'good.p4p', UB_SYN, adpar,
                              [-6.0, 5.0, -0.3, pitch, roll, yaw])
    wrong = _p4p_with_geometry(tmp_path / 'wrong.p4p', UB_SYN, adpar,
                               [0.0, 0.0, 0.0, pitch, roll, yaw])
    lines = []
    vol, info = _recon(folder, '1', ub=None, orient=good, geometry='p4p', log=lines.append)
    assert info['geometry_source'] == 'good.p4p (ADPAR, ADCOR)'
    assert any('frame-header geometry (not refined)' in ln for ln in lines)
    assert _hit_fraction(vol, spots[1]) >= 0.9
    vol, info = _recon(folder, '1', geometry=wrong)              # ub= UB_SYN, geometry file
    assert info['geometry_source'] == 'wrong.p4p (ADPAR, ADCOR)'
    assert _hit_fraction(vol, spots[1]) <= 0.3


def test_one_geometry_file_needs_one_distance_and_the_frame_size(synthetic, tmp_path):
    import dataclasses

    folder, _ = synthetic
    _, runs, _, _ = bruker.discover_runs(folder, '1-2')
    geo = {'xc': 47.3, 'yc': 64.8, 'dist': 4.0, 'pitch': 0.0, 'roll': 0.0, 'yaw': 0.0,
           'rows': 120, 'cols': 100}
    bruker._check_one_geometry(runs, geo)                           # no error
    with pytest.raises(ValueError, match='is for 120 x 90 pixel frames'):
        bruker._check_one_geometry(runs, dict(geo, cols=90))
    far = dataclasses.replace(runs[1], header=dataclasses.replace(runs[1].header,
                                                                  distance_cm=4.5))
    with pytest.raises(ValueError, match='different detector distances'):
        bruker._check_one_geometry([runs[0], far], geo)


# ──────────────────────────────────────────────────────────────────
# Dark level
# ──────────────────────────────────────────────────────────────────

def _dark_run(tmp_path, stem, shadow):
    rng = np.random.default_rng(4)
    ny = nx = 128
    run = dict(axis=3, omega=0.0, phi=0.0, chi=0.0, inc=1.0, n=3, exposure=5.0)
    args = (4.0, 60.0, 70.0, 20.0, 0.0, 0.0, 0.0, 0.0, (ny, nx))
    ys, xs = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xs - 60.0, ys - 70.0)
    for j in range(3):
        img = 70.0 + 20.0 * np.exp(-r / 40.0) + rng.normal(0, 5, (ny, nx))
        if shadow:
            img[r < 9] = 58.0 + rng.normal(0, 5, int((r < 9).sum()))
        _write_frame(str(tmp_path / f'{stem}_01_{j + 1:04d}.sfrm'), np.rint(img),
                     _header(run, args, j))
    return bruker.discover_runs(str(tmp_path), stem=stem)[1]


def test_dark_from_the_beamstop_shadow(tmp_path):
    runs = _dark_run(tmp_path, 'shadow', shadow=True)
    est = bruker.estimate_dark(runs, {r.number: r.header.detector() for r in runs})
    value, method, n = est[5.0]
    assert method == 'beamstop shadow' and abs(value - 58.0) <= 1.0 and n > 300


def test_dark_without_shadow_uses_the_low_percentile(tmp_path):
    runs = _dark_run(tmp_path, 'plain', shadow=False)
    est = bruker.estimate_dark(runs, {r.number: r.header.detector() for r in runs})
    value, method, _ = est[5.0]
    assert method == '25th percentile' and 65.0 < value < 80.0


# ──────────────────────────────────────────────────────────────────
# Bruker mode of the reconstruction window
# ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope='module')
def qapp():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_reconstruct_gui_bruker_mode(qapp, synthetic, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QScrollArea

    from rspace3d import reconstruct_gui as rg

    monkeypatch.setattr(rg, 'HAS_GPU', False)
    src, _ = synthetic
    folder = tmp_path / 'bruker'
    folder.mkdir()
    for name in os.listdir(src):
        shutil.copy(os.path.join(src, name), folder)
    bruker.write_p4p(str(folder / 'orient.p4p'), [UB_SYN])
    gui = rg.ReconstructGUI()
    gui._set_folder(str(folder))
    assert gui._bruker is not None and gui._par.endswith('orient.p4p')
    assert gui.run_btn.isEnabled() and gui.dataset_note.isHidden()
    assert not gui.bruker_group.isHidden() and gui.tabbin_chk.isHidden()
    assert gui.pol_frac.isHidden() and gui.nframes.isHidden()
    assert 'in 2 runs' in gui.info_grid.value('Frames')
    assert '1 omega and 1 phi runs' in gui.info_grid.value('Scan')
    assert gui.files_label.text().startswith('synth_recon_sym_')
    # run selection
    key = gui._settings_key()
    gui.runs_edit.setText('2')
    assert '60 frames of runs 2 selected' in gui.info_grid.value('Frames')
    assert gui._settings_key() != key
    gui.runs_edit.setText('9')
    assert not gui.runs_note.isHidden() and 'run selection is not valid' in gui.run_note.text()
    gui.runs_edit.setText('2')
    assert gui.runs_note.isHidden()
    key = gui._settings_key()
    gui.substeps.setValue(2)
    assert gui._settings_key() != key
    with pytest.raises(ValueError, match='not available for Bruker'):
        gui._frame_request()
    settings = gui._bruker_settings()
    assert settings['runs'] == '2' and settings['dark'] == 'auto' and settings['substeps'] == 2
    assert settings['geometry'] is None
    # detector geometry: the orientation .p4p, or a file
    key = gui._settings_key()
    gui.geometry_combo.setCurrentIndex(gui.geometry_combo.findData('p4p'))
    assert gui._geometry_error() is None and gui._bruker_settings()['geometry'] == 'p4p'
    assert gui._settings_key() != key
    gui.geometry_combo.setCurrentIndex(gui.geometry_combo.findData('file'))
    assert 'Choose the geometry file' in gui._geometry_error()
    assert 'Detector geometry (Advanced page)' in gui.run_note.text()
    gui._use_header_geometry()
    assert gui._geometry_error() is None and gui._bruker_settings()['geometry'] is None
    # the worker function of the window, in a worker thread
    results = []
    w = rg.WorkerThread(gui._do_reconstruct_bruker, str(folder), ((-2.0, 2.0),) * 3, 0.25,
                        (1, 1, 1), dict(settings, dark=50.0), True, None, False)
    w.finished.connect(results.append)
    w.error.connect(results.append)
    w.start()
    w.wait()
    qapp.processEvents()
    assert isinstance(results[0], tuple), results[0]
    vol, vd, info = results[0]
    assert vd.metadata['frame_selection'] == 'runs 2' and np.isfinite(info['bragg_rms'])
    gui._running_key = gui._settings_key()
    gui._on_recon_done(results[0])
    assert gui._vd is vd and gui._recon_key == gui._settings_key()
    # the Advanced page of Bruker mode fits in the default window
    gui.resize(1280, 920)
    gui.show()
    gui.show_page('Advanced')
    for _ in range(10):
        qapp.processEvents()
    for area in gui.page_widget(gui.page_names().index('Advanced')).findChildren(QScrollArea):
        if area.widget() is not None and area.isVisibleTo(gui):
            assert area.widget().height() <= area.viewport().height()
    # a folder without frames: the .cbf message, and the .cbf rows again
    empty = tmp_path / 'empty'
    empty.mkdir()
    gui._set_folder(str(empty))
    assert gui._bruker is None and gui.bruker_group.isHidden() and not gui.tabbin_chk.isHidden()
    assert 'No numbered *.cbf frames' in gui.dataset_note.text()
    gui.close()


# ──────────────────────────────────────────────────────────────────
# The full MAPbBr3 100 K dataset (RSPACE3D_BRUKER_DATA; skipped without it)
# ──────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not os.path.isdir(REAL),
                    reason='set RSPACE3D_BRUKER_DATA to the MAPbBr3 100 K Bruker folder')
def test_mapbbr3_100k_dataset():
    stem, runs, all_runs, n_total = bruker.discover_runs(REAL)
    assert stem and all_runs == list(range(13, 25)) and n_total == 2095
    assert [r.axis_name for r in runs].count('omega') == 8
    assert {r.number: r.header.exposure for r in runs}[13] == 1.0
    assert {round(r.header.two_theta, 3) for r in runs} == {0.0, 6.123, 353.822}
    path, _ = bruker.find_orientation_file(REAL)
    assert path.endswith('_cracker.par')
    # the 7 s runs, coarse grid; orientation from the CrysAlisPro par of the folder
    setup = bruker.prepare_bruker(REAL, runs='14-24', ranges=((-5.0, 5.0),) * 3, step=0.1,
                                  substeps=1)
    assert setup.dark_method[7.0] == 'beamstop shadow' and 60.0 <= setup.dark[7.0] <= 64.0
    cell = engine._reciprocal_cell(setup.UB)
    assert all(5.85 < cell[k] < 5.95 for k in 'abc')
    vol, info = bruker.reconstruct_setup(setup)
    assert info['measured_voxels'] > 0.9 * info['total_voxels']
    # Strongest pseudo-cubic nodes |h|, |k|, |l| <= 3: local maximum within one voxel.
    # The six Pnma twin states split a node by up to about 0.1 r.l.u., so this is the
    # resolution of the check.
    step = vol.H[1] - vol.H[0]
    lo = np.array([vol.H[0], vol.K[0], vol.L[0]])
    found = []
    for hkl in np.ndindex(7, 7, 7):
        hkl = np.array(hkl) - 3
        if not hkl.any():
            continue
        i = np.rint((hkl - lo) / step).astype(int)
        blk = vol.data[i[0] - 3:i[0] + 4, i[1] - 3:i[1] + 4, i[2] - 3:i[2] + 4]
        if np.isnan(blk).mean() > 0.2:
            continue
        m = np.array(np.unravel_index(np.nanargmax(blk), blk.shape)) - 3
        found.append((np.nanmax(blk), np.abs(m).max()))
    found.sort(key=lambda f: -f[0])
    assert len(found) > 200
    assert np.mean([off <= 1 for _, off in found[:40]]) >= 0.8
