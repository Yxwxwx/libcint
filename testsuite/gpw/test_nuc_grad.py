"""Deterministic independent nuclear-gradient validation (no Python threading).

Run with --library /absolute/libgpw.so --report report.json. --quick omits
the expensive nonzero-k Laplace oracle; the default runs all numerical gates.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import mpmath as mp
import numpy as np
from pyscf import gto, __version__ as pyscf_version

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'python'))
import cint_gpw as gpw
from nuc_grad_reference import amplitudes, ao_values, element, powers, s_formula, sources, stock_zero

K = np.array([[0., 0., 0.], [1e-8, -2e-8, 3e-8], [.3, -.2, .5],
              [1.2, .4, -.7], [3., -.8, .8]])
A, C = (.2, -.4, .3), (-.3, .1, -.2)
TABLE = [[6., .25, -.15], [.7, .60, .40], [.08, -.20, .65]]
CHECKS = []


def check(name, value, ref, params=None, atol=1e-11, rtol=1e-10):
    value, ref = np.asarray(value), np.asarray(ref)
    assert value.shape == ref.shape, (name, value.shape, ref.shape)
    error = np.abs(value-ref)
    scaled = error/(atol+rtol*np.abs(ref))
    index = np.unravel_index(np.argmax(scaled), scaled.shape) if scaled.size else ()
    entry = dict(name=name, status='PASS', max_abs=float(error.max(initial=0)),
                 max_scaled=float(scaled.max(initial=0)), worst_index=list(map(int, index)),
                 params=params, atol=atol, rtol=rtol)
    CHECKS.append(entry)
    assert np.isfinite(scaled).all() and entry['max_scaled'] <= 1, entry
    return entry


def same(name, value, ref, params=None):
    return check(name, value, ref, params, atol=1e-12, rtol=1e-11)


def molecule(ls=range(7), table=None, center=A, source=C):
    return gto.M(atom=[('ghost-He', center), ('He', source)], unit='Bohr',
                 basis={'ghost-He': [[l, *(TABLE if table is None else table)] for l in ls]}, verbose=0)


def water():
    return gto.M(atom='O 0 0 .117790; H 0 .755453 -.471161; H 0 -.755453 -.471161',
                 unit='Angstrom', basis='cc-pvdz', verbose=0)


def model(mol, kind, value):
    mol = mol.copy()
    slot = gto.PTR_ZETA if kind == gto.NUC_GAUSS else gto.PTR_FRAC_CHARGE
    mol._atm[1, gto.NUC_MOD_OF] = kind
    mol._atm[1, slot] = len(mol._env)
    mol._env = np.r_[mol._env, value]
    return mol


def describe(mol, **kwargs):
    return dict(centers=mol.atom_coords().tolist(),
                sources=[dict(charge=z, center=c.tolist(), zeta=w) for z, c, w in sources(mol)],
                shells=[dict(l=mol.bas_angular(s), exponents=mol.bas_exp(s).tolist(),
                             amplitudes=amplitudes(mol, s).tolist()) for s in range(mol.nbas)], **kwargs)


def analytical():
    for l in (0, 1):
        mol = molecule([l], [[.7, 1.]], center=(0., 0., 0.), source=(0., 0., 0.))
        ref = (np.zeros((3, 1)) if l == 0 else np.eye(3)*2*np.pi*2/(3*.7))*amplitudes(mol, 0)[0, 0]
        check('centered sign/parity', gpw.nuc_grad(mol, np.zeros(3), cart=True), ref, describe(mol))
    for alpha, wave, zeta, center, source in [(.08, K[2], 0., A, C), (6., K[3], 1.3, A, C),
            (1e4, K[4], 0., A, C), (.005, [4., 0., 0.], 0., (0.,)*3, (0.,)*3)]:
        mol = molecule([0], [[alpha, 1.]], center=center, source=source)
        if zeta:
            mol = model(mol, gto.NUC_GAUSS, zeta)
        ref = np.array(s_formula(alpha, center, source, wave, zeta), complex)*2*amplitudes(mol, 0)[0, 0]
        high = np.array(s_formula(alpha, center, source, wave, zeta, 95, True), complex)*2*amplitudes(mol, 0)[0, 0]
        check('s oracle convergence 75/95 dps', ref, high, describe(mol, k=list(wave)), 1e-14, 1e-13)
        check('s closed form', gpw.nuc_grad(mol, wave, cart=True)[:, 0], ref, describe(mol, k=list(wave)))
        if alpha == .005:
            assert np.exp(-800.) == 0 and abs(ref[0]) > .01
            assert abs(gpw.ovlp(mol, wave)[0]) == 0


def stock_and_amplitudes():
    mol = molecule()
    points = np.array([[.17, -.23, .41], [-.53, .19, .37], [.61, .28, -.14]])
    same('raw normalized amplitudes vs stock eval_gto', ao_values(mol, points), mol.eval_gto('GTOval_cart', points), describe(mol))
    for name, m in [('point', mol), ('gaussian', model(mol, gto.NUC_GAUSS, 1.7)),
                    ('fractional', model(mol, gto.NUC_FRAC_CHARGE, .65)),
                    ('gaussian zero sentinel', model(mol, gto.NUC_GAUSS, 0.))]:
        ref = stock_zero(m)
        for cart in (True, False):
            target = ref if cart else ref @ m.cart2sph_coeff()
            check('stock k=0 all L', gpw.nuc_grad(m, K[0], cart=cart), target,
                  describe(m, model=name, cart=cart, normalization='original / split_l / split_s'))


def independent():
    cases = []
    for l in range(7):
        m = molecule([l])
        j = min(1, len(powers(l))-1)
        cases.append((f'general L={l}', m, 0, 1, j, (l+1)%3, K[2 if l%2 else 3]))
    cases += [('gaussian', model(molecule([3], [[.7, 1.]]), gto.NUC_GAUSS, 1.3), 0, 0, 2, 0, K[4]),
              ('fractional', model(molecule([1], [[.08, 1.]]), gto.NUC_FRAC_CHARGE, .37), 0, 0, 1, 2, K[1]),
              ('gaussian sentinel', model(molecule([1], [[6., 1.]]), gto.NUC_GAUSS, 0.), 0, 0, 1, 0, K[3])]
    h2o = water()
    shells = [next(s for s in range(h2o.nbas) if h2o.bas_angular(s) == l) for l in (0, 1, 2)]
    cases += [('H2O s', h2o, shells[0], 0, 0, 2, K[2]), ('H2O p', h2o, shells[1], 0, 1, 1, K[3]),
              ('H2O d', h2o, shells[2], 0, 1, 2, K[2])]
    for name, mol, shell, ctr, comp, direction, wave in cases:
        params = describe(mol, case=name, shell=shell, contraction=ctr, component=comp,
                          direction=direction, k=wave.tolist(), precision=75)
        start = time.perf_counter()
        oracle = element(mol, shell, ctr, comp, direction, wave)
        ref = complex(oracle)
        actual = gpw.nuc_grad_by_shell(mol, (shell,), wave, cart=True)[direction, ctr*len(powers(mol.bas_angular(shell)))+comp]
        check('direct Laplace', actual, ref, params)
        if name in ('general L=1', 'general L=5', 'gaussian', 'H2O d'):
            high = element(mol, shell, ctr, comp, direction, wave, 95, True)
            with mp.workdps(95):
                uncertainty = float(abs(oracle-high))
            assert uncertainty < 1e-13*(1+abs(ref)), (params, uncertainty)
            CHECKS.append(dict(name='Laplace 75/95 dps/subdivision convergence', status='PASS',
                               uncertainty=uncertainty, params=params))
        print(f'Laplace {name}: error={abs(actual-ref):.3g}, {time.perf_counter()-start:.1f}s', flush=True)
    # Explicitly wrong physics must be distinguishable by the independent oracle.
    mol = molecule([0], [[.7, 1.]])
    ref = np.array([complex(element(mol, 0, 0, 0, d, K[2])) for d in range(3)])
    wrong = {'sign': -ref, 'component swap': ref[[1, 0, 2]],
             'omitted -ikV': ref+1j*K[2]*gpw.nuc(mol, K[2])[0]}
    for name, candidate in wrong.items():
        assert np.any(abs(candidate-ref) > 1e-11+1e-10*abs(ref)), name
    CHECKS.append(dict(name='negative controls', status='PASS', rejected=list(wrong)))
    # A selected continuum has BOTH G and PW components. Replace its GP column
    # by three independent Laplace elements before comparing the contraction.
    s = shells[1]
    ao = h2o.ao_loc_nr()[s]
    g = np.array([complex(element(h2o, s, 0, 0, d, K[2])) for d in range(3)])
    D = h2o.intor('int1e_ipnuc', comp=3, hermi=0)
    gg = -(D+D.swapaxes(-1, -2))[:, ao, ao]
    c, a, b = .3+.2j, -.1+.4j, .6-.2j
    actual = c.conjugate()*(gg*a+gpw.nuc_grad(h2o, K[2])[:, ao]*b)
    check('selected MO-continuum contraction (GG+GP)', actual, c.conjugate()*(gg*a+g*b),
          dict(ao=int(ao), shell=s, k=K[2].tolist(), C=[.3,.2], A=[-.1,.4], B=[.6,-.2]))
    check('independent real cross contribution', 2*np.real(c.conjugate()*gpw.nuc_grad(h2o, K[2])[:, ao]*b),
          2*np.real(c.conjugate()*g*b))


def interfaces():
    rng = np.random.default_rng(20261208)
    wave = np.r_[K, rng.uniform(-1., 1., (12, 3))]
    for mol in (molecule(), water()):
        for cart in (False, True):
            params = describe(mol, cart=cart, k=wave.tolist())
            with gpw.prepare(mol) as opt:
                full = gpw.nuc_grad(mol, wave, cart=cart, opt=opt)
                assert full.dtype == np.complex128 and full.flags.c_contiguous
                same('prepared/unprepared', full, gpw.nuc_grad(mol, wave, cart=cart), params)
                blocks = [gpw.nuc_grad_by_shell(mol, (s,), wave, cart=cart, opt=opt) for s in range(mol.nbas)]
                same('shell assembly', full, np.concatenate(blocks, axis=-1), params)
                for count in (0, 1, 2, 7, 8, 9, 17):
                    same('batch sizes', gpw.nuc_grad(mol, wave[:count], cart=cart, opt=opt), full[:count], dict(count=count, cart=cart))
                same('single shape', gpw.nuc_grad(mol, wave[2], cart=cart, opt=opt), full[2])
                for norm, factor in [('bare', np.ones(17)), ('delta3', np.full(17, (2*np.pi)**-1.5)),
                        ('box', np.full(17, .1)), ('legacy_k', np.linalg.norm(wave, axis=1)*(2*np.pi)**-1.5)]:
                    same('PW normalization', gpw.nuc_grad(mol, wave, cart=cart, opt=opt, pw_norm=norm, volume=100.),
                         full*factor[:, None, None], dict(norm=norm))
                old_origin = mol._env[1:4].copy()
                mol._env[1:4] = [.3, -.2, .1]
                try:
                    gpw.nuc_grad(mol, wave, opt=opt)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('stale OPT accepted')
                with gpw.prepare(mol) as fresh:
                    same('origin independent', gpw.nuc_grad(mol, wave, cart=cart, opt=fresh), full)
                mol._env[1:4] = old_origin
            try:
                gpw.nuc_grad(mol, wave, opt=opt)
            except ValueError:
                pass
            else:
                raise AssertionError('closed OPT accepted')
            same('conjugation', gpw.nuc_grad(mol, -wave, cart=cart), full.conj(), params)
            same('k=0 real', full[0].imag, np.zeros_like(full[0].imag))
            translated = mol.copy()
            a = np.array([.17, -.29, .43])
            for atom in translated._atm:
                pos = atom[gto.PTR_COORD]
                translated._env[pos:pos+3] += a
            same('translation phase', gpw.nuc_grad(translated, wave, cart=cart), full*np.exp(1j*wave@a)[:, None, None], params)
    mol = molecule([1, 3])
    point = gpw.nuc_grad(mol, K)
    fractional = model(mol, gto.NUC_FRAC_CHARGE, .6)
    same('fractional linearity', gpw.nuc_grad(fractional, K), point*.3)
    ghost = mol.copy(); ghost._atm[1, gto.CHARGE_OF] = 0
    same('ghost zero', gpw.nuc_grad(ghost, K), np.zeros_like(point))
    multi = mol.copy()
    extra = multi._atm[1].copy(); extra[gto.PTR_COORD] = len(multi._env)
    multi._atm = np.vstack([multi._atm, extra]); multi._env = np.r_[multi._env, [.6, .1, -.3]]
    second = multi.copy(); second._atm[1, gto.CHARGE_OF] = 0
    same('nuclei additivity including no-basis sources', gpw.nuc_grad(multi, K), point+gpw.nuc_grad(second, K))
    for h in (1e-3, 5e-4, 2.5e-4):
        fd = []
        for d in range(3):
            values = []
            for step in (-2, -1, 1, 2):
                moved = multi.copy()
                for i in (1, 2):
                    moved._env[moved._atm[i, gto.PTR_COORD]+d] += step*h
                assert np.array_equal(moved.atom_coord(0), multi.atom_coord(0))
                values.append(gpw.nuc(moved, K))
            fd.append(-(values[0]-8*values[1]+8*values[2]-values[3])/(12*h))
        check('fixed-source 5-point difference', np.stack(fd, axis=1), gpw.nuc_grad(multi, K),
              describe(multi, step=h, k=K.tolist()), 1e-8, 1e-7)


def native():
    mol = molecule([6])
    waves = np.tile(K[2], (17, 1))
    arrays, args = gpw.inputs(mol._atm, mol._bas, mol._env)
    shell = np.array([0], np.int32)
    lib = gpw.library()
    size = 3*mol.nao_cart()
    work = gpw.Handle()
    gpw.check(lib.gpw_workspace_create(ct.byref(work), size), 'test workspace')
    try:
        for cart in (True, False):
            expected = gpw.nuc_grad(mol, waves, cart=cart)
            guard = np.full(expected.size+2, 123+4j)
            out = guard[1:-1].reshape(expected.shape)
            def call(w=waves, capacity=out.size, envargs=args, workspace=work):
                return lib.gpw_int1e_batch(gpw.double_pointer(out), capacity, 5, int(cart),
                    gpw.int_pointer(shell), gpw.double_pointer(w), len(w), *envargs, None, workspace)
            gpw.check(call(), 'batch')
            same('native batch', out, expected)
            for rep in ('cart', 'sph'):
                single = np.empty_like(gpw.nuc_grad(mol, K[2], cart=rep == 'cart'))
                gpw.check(getattr(lib, f'gpw_int1e_nuc_grad_gp_{rep}')(
                    gpw.double_pointer(single), single.size, gpw.int_pointer(shell), gpw.double_pointer(K[2]),
                    *args, None, work), 'single')
                same('native single '+rep, single, gpw.nuc_grad(mol, K[2], cart=rep == 'cart'))
            for bad, unchanged in [(np.nan, True), (np.inf, True), (1e200, False)]:
                out.fill(123+4j); w = waves.copy(); w[-1] = bad
                assert call(w) < 0
                assert np.all(out == (123+4j if unchanged else 0))
                gpw.check(call(), 'reuse after failure'); same('reuse', out, expected)
            out.fill(123+4j)
            assert call(capacity=out.size-1) == -1 and np.all(out == 123+4j)
            small = gpw.Handle()
            gpw.check(lib.gpw_workspace_create(ct.byref(small), size-1), 'small workspace')
            try:
                assert call(workspace=small) == -5 and np.all(out == 123+4j)
            finally:
                lib.gpw_workspace_destroy(small)
            bad_models = []
            invalid = mol.copy(); invalid._atm[1, gto.NUC_MOD_OF] = 99; bad_models.append(invalid)
            for offset in (-1, len(mol._env)):
                invalid = mol.copy(); invalid._atm[1, gto.PTR_COORD] = offset; bad_models.append(invalid)
            invalid = mol.copy(); invalid._env[invalid._atm[1, gto.PTR_COORD]] = np.nan; bad_models.append(invalid)
            for width in (-1., np.nan, np.inf):
                bad_models.append(model(mol, gto.NUC_GAUSS, width))
            for kind, slot in [(gto.NUC_GAUSS, gto.PTR_ZETA), (gto.NUC_FRAC_CHARGE, gto.PTR_FRAC_CHARGE)]:
                invalid = model(mol, kind, 1.); invalid._atm[1, slot] = len(invalid._env); bad_models.append(invalid)
            bad_models.append(model(mol, gto.NUC_FRAC_CHARGE, np.nan))
            invalid = mol.copy(); invalid._env[8] = .2; bad_models.append(invalid)
            for invalid in bad_models:
                keep, invalidargs = gpw.inputs(invalid._atm, invalid._bas, invalid._env)
                assert call(envargs=invalidargs) < 0 and np.all(out == 123+4j)
            origin = mol.copy(); origin._env[1:4] = np.nan
            keep, originargs = gpw.inputs(origin._atm, origin._bas, origin._env)
            gpw.check(call(envargs=originargs), 'gradient does not validate unused origin')
            same('unused nonfinite origin', out, expected)
            assert np.all(guard[[0, -1]] == 123+4j)
        before = lib.gpw_workspace_rules(work)
        gpw.nuc_grad(mol, K)  # A separate wrapper-owned workspace cannot affect this one.
        assert lib.gpw_workspace_rules(work) == before
        gpw.check(call(), 'shared root count')
        assert lib.gpw_workspace_rules(work)-before == 17*3
    finally:
        lib.gpw_workspace_destroy(work)
    ecp = gto.M(atom='Na 0 0 0', basis='lanl2dz', ecp='lanl2dz', spin=1, verbose=0)
    for fn in (gpw.nuc, gpw.nuc_grad):
        try:
            fn(ecp, K)
        except ValueError as exc:
            assert 'ECP' in str(exc)
        else:
            raise AssertionError('ECP accepted')
    CHECKS.append(dict(name='native failures, guards, shared roots, ECP', status='PASS'))


def snapshot(path):
    mol = water()
    waves = np.r_[K, np.random.default_rng(20261208).uniform(-1., 1., (12, 3))]
    data = {}
    for cart in (False, True):
        for name in ('ovlp', 'kin', 'nuc', 'dipole', 'gpgg', 'gppg'):
            opts = dict(cart=cart)
            if name == 'gpgg': opts['shls'] = (3, 0, 5)
            if name == 'gppg': opts['shls'] = (3, 5)
            extra = (waves*.6,) if name == 'gppg' else ()
            data[f'{name}_{cart}'] = getattr(gpw, name)(mol, waves, *extra, **opts)
        if hasattr(gpw.library(), 'gpw_int1e_nuc_grad_gp_sph'):
            data[f'nuc_grad_{cart}'] = gpw.nuc_grad(mol, waves, cart=cart)
        else:
            try:
                gpw.nuc_grad(mol, K)
            except NotImplementedError as exc:
                assert 'rebuild' in str(exc)
            else:
                raise AssertionError('missing symbol was not detected')
    np.savez(path, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    os.environ['GPW_LIBRARY'] = str(args.library.resolve())
    if args.snapshot:
        snapshot(args.snapshot)
        return
    if args.report is None:
        parser.error('--report required unless --snapshot is used')
    start = time.perf_counter()
    report = dict(library=str(args.library.resolve()),
                  sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                  build=gpw.library().gpw_build_version().decode(), platform=platform.platform(),
                  python=sys.version, numpy=np.__version__, pyscf=pyscf_version, mpmath=mp.__version__,
                  precision=75, convergence_precision=95, seed=20261208,
                  revision=subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[2]), 'rev-parse', 'HEAD'], text=True).strip(),
                  threads=os.environ.get('OMP_NUM_THREADS'), quick=args.quick, checks=CHECKS)
    try:
        for fn in (analytical, stock_and_amplitudes, interfaces, native):
            fn(); print(fn.__name__+' PASS', flush=True)
        if not args.quick:
            independent()
        report['status'] = 'PASS'
    except Exception as exc:
        report['status'], report['failure'] = 'FAIL', repr(exc)
        raise
    finally:
        report['elapsed_s'] = time.perf_counter()-start
        report['skipped'] = ['nonzero-k Laplace and negative controls (--quick)'] if args.quick else []
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(f"PASS: {len(CHECKS)} checks, {report['elapsed_s']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
