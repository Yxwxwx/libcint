"""Fresh-process thread/regression checks and H2O/cc-pVDZ 2500-k timings.

No Python thread/process pool: subprocesses run sequentially; only native
OpenMP parallelizes k. Run with --library, --baseline, --serial-library,
and --output paths. Baseline/serial are optional and reported if absent.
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

import numpy as np

from test_nuc_grad import gpw, water


def metadata(library):
    build = library.parent
    flags = {}
    cache = build/'CMakeCache.txt'
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.startswith(('CMAKE_C_COMPILER:', 'CMAKE_C_FLAGS', 'CMAKE_BUILD_TYPE:',
                                'GPW_WITH_OPENMP:', 'GPW_HAVE_SIMD_MATH:', 'WITH_POLYNOMIAL_FIT:')):
                key, value = line.split('=', 1)
                flags[key] = value
    return dict(path=str(library), sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                build_flags=flags)


def timed(library, output):
    os.environ['GPW_LIBRARY'] = str(library)
    mol = water()
    rng = np.random.default_rng(20261208)
    waves = rng.uniform([-3., -.8, -.8], [3., .8, .8], (2500, 3))
    report = dict(library=metadata(library), build=gpw.library().gpw_build_version().decode(),
                  seed=20261208, wave_min=[-3., -.8, -.8], wave_max=[3., .8, .8],
                  nk=len(waves), cart=False, nao=mol.nao, nuclei='point',
                  geometry_angstrom=mol.atom_coords(unit='Angstrom').tolist(),
                  threads=int(os.environ['OMP_NUM_THREADS']), blas_threads=os.environ['OPENBLAS_NUM_THREADS'],
                  affinity=sorted(os.sched_getaffinity(0)), host=platform.node(), operations={})
    begin = time.perf_counter()
    opt = gpw.prepare(mol)
    report['prepare_s'] = time.perf_counter()-begin
    arrays = {}
    with opt:
        for name in ('nuc', 'dipole', 'nuc_grad'):
            fn = getattr(gpw, name)
            begin = time.perf_counter(); fn(mol, waves, opt=opt)
            warm = time.perf_counter()-begin
            samples = []
            for _ in range(3):
                begin = time.perf_counter(); value = fn(mol, waves, opt=opt)
                samples.append(time.perf_counter()-begin)
            assert np.isfinite(value).all()
            arrays[name] = value
            report['operations'][name] = dict(warmup_s=warm, samples_s=samples,
                median_s=float(np.median(samples)), k_per_s=len(waves)/float(np.median(samples)),
                output_bytes=value.nbytes, shape=list(value.shape))
        # Counters outside timings; the three gradient components share each rule.
        env_arrays, envargs = gpw.inputs(mol._atm, mol._bas, mol._env)
        capacity = 3*max((mol.bas_angular(s)+1)*(mol.bas_angular(s)+2)//2*mol.bas_nctr(s) for s in range(mol.nbas))
        work = gpw.Handle(); lib = gpw.library()
        gpw.check(lib.gpw_workspace_create(ct.byref(work), capacity), 'diagnostic workspace')
        try:
            for name, op, nc in [('nuc', 3, 1), ('dipole', 4, 3), ('nuc_grad', 5, 3)]:
                before = lib.gpw_workspace_rules(work), lib.gpw_workspace_special(work)
                for s in range(mol.nbas):
                    shell = np.array([s], np.int32)
                    out = np.empty(len(waves)*nc*(2*mol.bas_angular(s)+1)*mol.bas_nctr(s), complex)
                    gpw.check(lib.gpw_int1e_batch(gpw.double_pointer(out), out.size, op, 0,
                        gpw.int_pointer(shell), gpw.double_pointer(waves), len(waves), *envargs, opt._handle, work), 'counters')
                report['operations'][name]['rule_calls'] = lib.gpw_workspace_rules(work)-before[0]
                report['operations'][name]['special_calls'] = lib.gpw_workspace_special(work)-before[1]
        finally:
            lib.gpw_workspace_destroy(work)
    report['counter_note'] = 'Counts rule construction calls, not individual roots. Gradient shares rules across x/y/z; odd L uses one extra root.'
    np.savez(output.with_suffix('.npz'), **arrays)
    output.write_text(json.dumps(report, indent=2)+'\n')


def compare(left, right):
    report = {}
    with np.load(left) as a, np.load(right) as b:
        for key in a.files:
            assert key in b.files
            delta = abs(a[key]-b[key])
            scaled = delta/(1e-12+1e-11*abs(a[key]))
            assert a[key].shape == b[key].shape and np.isfinite(scaled).all() and scaled.max(initial=0) <= 1, key
            report[key] = dict(shape=list(a[key].shape), max_abs=float(delta.max(initial=0)),
                               max_scaled=float(scaled.max(initial=0)), bitwise=bool(np.array_equal(a[key].view(np.uint64), b[key].view(np.uint64))))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--serial-library', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    library = args.library.resolve()
    if args.worker:
        timed(library, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    test = Path(__file__).with_name('test_nuc_grad.py')
    def run(script, options, threads):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1',
                   OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE')
        subprocess.run([sys.executable, str(script), *map(str, options)], env=env, check=True)
    report = dict(status='RUNNING', library=metadata(library),
                  cpu=subprocess.check_output(['lscpu'], text=True), checks={}, benchmarks={}, skipped=[])
    for threads in (1, 2, 4):
        dest = args.output/f'threads{threads}.npz'
        run(test, ['--library', library, '--snapshot', dest], threads)
        run(test, ['--library', library, '--quick', '--report', args.output/f'quick_threads{threads}.json'], threads)
        report['checks'][f'threads1_vs_{threads}'] = compare(args.output/'threads1.npz', dest)
    for name, lib in [('baseline', args.baseline), ('serial', args.serial_library)]:
        if lib is None:
            report['skipped'].append(name+' library not supplied')
            continue
        dest = args.output/f'{name}.npz'
        run(test, ['--library', lib.resolve(), '--snapshot', dest], 1)
        report[name] = metadata(lib.resolve())
        report['checks'][name] = compare(dest, args.output/'threads1.npz')
    for threads in (1, 4):
        dest = args.output/f'benchmark_threads{threads}.json'
        run(Path(__file__), ['--worker', '--library', library, '--output', dest], threads)
        report['benchmarks'][str(threads)] = json.loads(dest.read_text())
        print(f'Benchmark {threads} threads: '+str({op: v['median_s'] for op, v in report['benchmarks'][str(threads)]['operations'].items()}), flush=True)
    report['checks']['full_2500_k_threads1_vs4'] = compare(args.output/'benchmark_threads1.npz', args.output/'benchmark_threads4.npz')
    report['status'] = 'PASS'
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Thread, regression and benchmark checks PASS', flush=True)


if __name__ == '__main__':
    main()
