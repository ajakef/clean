import scipy
import numpy as np
import matplotlib.pyplot as plt
from numpy import pi, sqrt, sin, cos, exp
import obspy
import importlib
import cleanbf
import subprocess
import os
data_dir = os.path.join(os.path.dirname(cleanbf.__file__), 'data')

def test_data_available():
    print(data_dir)
    assert os.path.exists(os.path.join(data_dir, 'aftershock_beginning.mseed'))
    assert os.path.exists(os.path.join(data_dir, 'noise.mseed'))
    assert os.path.exists(os.path.join(data_dir, 'XP_PARK_inventory.xml'))
    assert not os.path.exists(os.path.join(data_dir, 'non-existent-file'))

def test_add_inv_coords():
    eq_stream = obspy.read(os.path.join(data_dir, 'aftershock_beginning.mseed'))
    inv = obspy.read_inventory(os.path.join(data_dir, 'XP_PARK_inventory.xml')) # includes coordinates
    cleanbf.add_inv_coords(eq_stream, inv) # store the coordinates in the stream

def test_calc_station_pair_distance():
    eq_stream = obspy.read(os.path.join(data_dir, 'aftershock_beginning.mseed'))
    inv = obspy.read_inventory(os.path.join(data_dir, 'XP_PARK_inventory.xml')) # includes coordinates
    cleanbf.add_inv_coords(eq_stream, inv) # store the coordinates in the stream

    distances = cleanbf.calc_station_pair_distance(eq_stream)


# this will fail if calc_station_pair_distance fails
def test_calc_station_pair_distance():
    eq_stream = obspy.read(os.path.join(data_dir, 'aftershock_beginning.mseed'))
    inv = obspy.read_inventory(os.path.join(data_dir, 'XP_PARK_inventory.xml')) # includes coordinates
    cleanbf.add_inv_coords(eq_stream, inv) # store the coordinates in the stream

    cleanbf.plot_distances(eq_stream, 0) # plot the array (or sub-array) geometry


def test_nnls_beamform_plane_wave():
    np.random.seed(0)
    s_list = np.arange(-4, 4, 0.25)
    st = cleanbf.make_synth_stream(Nt = 800, Nx = 4, Ny = 4, sx = [1], sy = [-2], amp = [1], fc = [6])
    for smoothing in [0, 0.01]:
        result = cleanbf.nnls_beamform(st, sxList = s_list, syList = s_list, smoothing = smoothing, verbose = False)
        spec = result['cleanSpec'].sum(0)
        sx, sy = np.meshgrid(s_list, s_list, indexing = 'ij')
        near_true = (np.abs(sx - 1) <= 0.25) & (np.abs(sy + 2) <= 0.25) # within one grid cell of the true slowness
        assert spec[near_true].sum() / np.einsum('iik->', result['originalCrossSpec']).real > 0.9
        assert cleanbf.check_output_power(result)
    ## pure noise: little or no power should be assigned to waves
    st = cleanbf.make_synth_stream(Nt = 800, Nx = 4, Ny = 4, sx = [0], sy = [0], amp = [0], fc = [6], uncorrelatedNoiseAmp = 2)
    result = cleanbf.nnls_beamform(st, sxList = s_list, syList = s_list, verbose = False)
    assert result['cleanSpec'].sum() / np.einsum('iik->', result['originalCrossSpec']).real < 0.1


def test_cross_spectrum_batched_matches_loop():
    ## the default (batched) path must agree with the per-window path used when a criterion_function is given
    st = cleanbf.make_synth_stream(Nt = 1200, Nx = 3, Ny = 2, sx = [1], sy = [-2], amp = [1], fc = [6], uncorrelatedNoiseAmp = 0.3)
    all_ok = lambda s: np.ones((len(s), len(s)))
    for kw in [{}, {'prewhiten':True}, {'raw':True}, {'freq_bin_width':3}]:
        a = cleanbf.calc_cross_spectrum(st, **kw)
        b = cleanbf.calc_cross_spectrum(st, criterion_function = all_ok, **kw)
        for x, y in zip(a[:3], b[:3]):
            assert np.allclose(x, y, rtol = 1e-10, atol = 1e-14 * np.abs(y).max())
        assert a[3:] == b[3:]


def test_clean_loop_reuses_weights():
    np.random.seed(2)
    s_list = np.arange(-3, 3, 0.5)
    st = cleanbf.make_synth_stream(Nt = 1000, Nx = 3, Ny = 2, sx = [1], sy = [-2], amp = [1], fc = [6], uncorrelatedNoiseAmp = 0.3)
    out = cleanbf.core.clean_loop(st, loop_step = 3, loop_width = 3, sxList = s_list, syList = s_list, verbose = False)
    single = cleanbf.clean(st.slice(st[0].stats.starttime + 3, st[0].stats.starttime + 6), sxList = s_list, syList = s_list, verbose = False)
    assert np.allclose(out['clean'][1], single['cleanSpec'])
    assert len(out['all_data']) == len(out['t'])
    assert np.allclose(out['original_sx'], 1) and np.allclose(out['original_sy'], -2)


def test_freq_slowness_spec_matches_einsum():
    ## the matrix-product beam power must equal the original einsum formula, including mask and dropped frequencies
    st = cleanbf.make_synth_stream(Nt = 1000, Nx = 3, Ny = 2, sx = [1], sy = [-2], amp = [1], fc = [6], uncorrelatedNoiseAmp = 0.3)
    C, FT, freqs, dfn, dfd = cleanbf.calc_cross_spectrum(st)
    s_list = np.arange(-3, 3, 0.25)
    wB = cleanbf.calc_weights(cleanbf.make_steering_vectors(st, freqs, s_list, s_list))
    nsta = len(st)
    mask = np.ones((nsta, nsta)); mask[0, 2] = mask[2, 0] = 0
    use = np.ones(len(freqs)); use[3] = 0
    expected = np.abs(np.einsum('k,klmi,ijk,klmj,ij->klm', use, wB.conj(), C, wB, mask))
    P = cleanbf.calc_freq_slowness_spec(C, weights = wB, freq_to_use = use, mask = mask)
    assert np.allclose(P, expected, rtol = 1e-12, atol = 1e-12 * expected.max())
    assert np.allclose(cleanbf.calc_freq_slowness_spec(C, weights = wB), np.abs(np.einsum('klmi,ijk,klmj->klm', wB.conj(), C, wB)))


def test_clean_incremental_matches_full():
    ## updating the beam power after each removal must give the same result as recalculating it every iteration
    np.random.seed(3)
    st = cleanbf.make_synth_stream(Nt = 2000, Nx = 3, Ny = 3, sx = [1, -2], sy = [2, 0.5], amp = [1, 0.6], fc = [4, 6], uncorrelatedNoiseAmp = 0.5)
    C, FT, freqs, dfn, dfd = cleanbf.calc_cross_spectrum(st)
    w = freqs <= 15
    C, freqs = C[:, :, w], freqs[w]
    s_list = np.arange(-4, 4, 0.2)
    wB = cleanbf.calc_weights(cleanbf.make_steering_vectors(st, freqs, s_list, s_list))
    nsta = len(st)
    stopF = scipy.stats.f.ppf(0.99, dfn * len(freqs), dfd * len(freqs))
    for method in ['SC', 'PSF']:
        for separate_freqs in [0, 2]:
            out = [cleanbf.clean_step(np.zeros(wB.shape[:3]), C.copy(), wB, 0.1, stopF, separate_freqs, False, s_list, s_list,
                                      False, np.ones((nsta, nsta)), method = method, incremental = inc) for inc in [True, False]]
            assert (out[0]['cleanSpec'] > 0).sum() > 0
            for key in ['cleanSpec', 'cross_spec', 'remainingSpec', 'droppedCrossSpec']:
                assert np.allclose(out[0][key], out[1][key], rtol = 1e-9, atol = 1e-9 * np.abs(out[1][key]).max()), (method, separate_freqs, key)


def _polar_transform_loop(spec, sx_list, sy_list, az_start = 0, backazimuth = False):
    ## the original cell-by-cell version of cleanbf.utils._polar_transform, kept here as a reference
    az_list = np.arange(36) * 10
    az_list = ((az_list - az_start) % 360) + az_start
    r_list = np.concatenate([sx_list[sx_list >= 0], [sx_list.max() + 1e-12]])
    polar_spec = np.zeros(spec.shape[:-2] + (len(az_list), len(r_list)))
    for i, sx in enumerate(sx_list):
        for j, sy in enumerate(sy_list):
            az = np.arctan2(-sx, -sy) * 180/np.pi if backazimuth else np.arctan2(sx, sy) * 180/np.pi
            m = np.argmin(np.abs(cleanbf.utils._az_dist(az, az_list)))
            n = np.argmin(np.abs(r_list - np.sqrt(sx**2 + sy**2)))
            polar_spec[..., m, n] += spec[..., i, j]
    return polar_spec[..., :-1], az_list, r_list[:-1]


def test_polar_transform_matches_loop():
    rng = np.random.default_rng(0)
    for sx, sy in [(np.arange(-4, 4, 0.25),)*2, (np.arange(-4, 4, 0.5), np.arange(-3, 3, 0.25))]:
        for shape in [(3,), (2, 3)]:
            spec = rng.random(shape + (len(sx), len(sy)))
            for kw in [{}, {'backazimuth':True}, {'az_start':-180}]:
                new, az, r = cleanbf.utils._polar_transform(spec, sx, sy, **kw)
                old, az_old, r_old = _polar_transform_loop(spec, sx, sy, **kw)
                assert np.array_equal(az, az_old) and np.array_equal(r, r_old)
                assert np.allclose(new, old, rtol = 1e-13, atol = 0)


def test_steering_vectors_and_factors():
    st = cleanbf.make_synth_stream(Nt = 400, Nx = 3, Ny = 2)
    freqs = np.array([1.5, 4, 9.25])
    sx, sy = np.arange(-3, 3, 0.5), np.arange(-2, 2, 0.25)
    sv = cleanbf.make_steering_vectors(st, freqs, sx, sy)
    x = np.array([tr.stats.coordinates['x'] for tr in st]); y = np.array([tr.stats.coordinates['y'] for tr in st])
    direct = np.exp(-2j * np.pi * freqs[:, None, None, None] * (sx[None, :, None, None] * x + sy[None, None, :, None] * y))
    assert np.allclose(sv, direct, rtol = 0, atol = 1e-13)
    assert np.allclose(cleanbf.make_steering_vectors(st, freqs, sx, sy, x = x, y = y), sv)
    wB = cleanbf.calc_weights(sv)
    assert np.allclose(np.einsum('fxyi,fxyi->fxy', wB.conj(), wB), 1)
    a, bT = cleanbf.core._separable_factors(wB)
    assert np.allclose(a[:, :, None, :] * bT.transpose(0, 2, 1)[:, None, :, :], wB, rtol = 0, atol = 1e-14)
    ## local (spherical-wave) steering vectors are not separable
    gx, gy = np.meshgrid([0.1, 0.3, -0.2], [0.2, -0.1], indexing = 'ij') # source grid [3, 2]
    dist = np.hypot(x - gx[:, :, None], y - gy[:, :, None]) # [3, 2, station]
    local = np.exp(-2j * np.pi * freqs[:, None, None, None] * dist / 0.34) / dist
    assert cleanbf.core._separable_factors(cleanbf.calc_weights(local)) is None
    wB[1, 2, 3, 0] *= 1.5 # one element off is enough
    assert cleanbf.core._separable_factors(wB) is None


def test_clean_factors_match_general():
    ## the separable-weights shortcut must give the same result as the general code
    np.random.seed(4)
    st = cleanbf.make_synth_stream(Nt = 1500, Nx = 3, Ny = 3, sx = [1, -2], sy = [2, 0.5], amp = [1, 0.6], fc = [4, 6], uncorrelatedNoiseAmp = 0.5)
    s_list = np.arange(-4, 4, 0.2)
    mask = np.ones((len(st), len(st))); mask[0, 4] = mask[4, 0] = 0
    for method in ['SC', 'PSF']:
        for kw in [{}, {'separate_freqs':2}, {'cross_spec_mask':mask}]:
            fast = cleanbf.clean(st, sxList = s_list, syList = s_list, method = method, verbose = False, **kw)
            slow = cleanbf.clean(st, sxList = s_list, syList = s_list, method = method, verbose = False, factors = None, **kw)
            assert fast['factors'] is not None and slow['factors'] is None
            assert (fast['cleanSpec'] > 0).sum() > 0
            for key in ['cleanSpec', 'originalSpec', 'remainingSpec', 'remainingCrossSpec']:
                assert np.allclose(fast[key], slow[key], rtol = 1e-9, atol = 1e-9 * np.abs(slow[key]).max()), (method, kw, key)


def test_clean_xy_inputs():
    ## coordinates given as x and y must give the same result as coordinates stored in the stream
    np.random.seed(5)
    st = cleanbf.make_synth_stream(Nt = 800, Nx = 3, Ny = 2, sx = [1], sy = [-2], amp = [1], fc = [6], uncorrelatedNoiseAmp = 0.3)
    x = np.array([tr.stats.coordinates['x'] for tr in st]); y = np.array([tr.stats.coordinates['y'] for tr in st])
    s_list = np.arange(-3, 3, 0.25)
    a = cleanbf.clean(st, sxList = s_list, syList = s_list, verbose = False)
    b = cleanbf.clean(st, x = x, y = y, sxList = s_list, syList = s_list, verbose = False)
    assert np.allclose(a['cleanSpec'], b['cleanSpec'])


def test_clean_loop_keep_all_data():
    np.random.seed(2)
    s_list = np.arange(-3, 3, 0.5)
    st = cleanbf.make_synth_stream(Nt = 1000, Nx = 3, Ny = 2, sx = [1], sy = [-2], amp = [1], fc = [6], uncorrelatedNoiseAmp = 0.3)
    a = cleanbf.core.clean_loop(st, loop_step = 3, loop_width = 3, sxList = s_list, syList = s_list, verbose = False)
    b = cleanbf.core.clean_loop(st, loop_step = 3, loop_width = 3, sxList = s_list, syList = s_list, verbose = False, keep_all_data = False)
    assert b['all_data'] == [] and len(a['all_data']) == len(a['t'])
    for key in ['clean', 'original', 'clean_polar', 'clean_polar_back', 'original_sx', 'original_sy']:
        assert np.array_equal(a[key], b[key])

