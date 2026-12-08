"""Independent raw-polynomial references; no libgpw calls or Rys roots."""
import math

import mpmath as mp
import numpy as np
from pyscf import gto


def powers(l):
    return [(x, y, l-x-y) for x in range(l, -1, -1)
            for y in range(l-x, -1, -1)]


def sp(l):
    return np.sqrt((2*l+1)/(4*np.pi)) if l < 2 else 1.


def amplitudes(mol, shell):
    # bas_ctr_coeff omits the radial primitive normalization.
    return mol._libcint_ctr_coeff(shell)*sp(mol.bas_angular(shell))


def sources(mol):
    out = []
    for atom in mol._atm:
        model = atom[gto.NUC_MOD_OF]
        charge = (mol._env[atom[gto.PTR_FRAC_CHARGE]] if model == gto.NUC_FRAC_CHARGE
                  else abs(float(atom[gto.CHARGE_OF])))
        zeta = mol._env[atom[gto.PTR_ZETA]] if model == gto.NUC_GAUSS else 0.
        if charge:
            out.append((charge, mol._env[atom[gto.PTR_COORD]:atom[gto.PTR_COORD]+3], zeta))
    return out


def moment(n, mu, v):
    return sum(mp.mpf(math.factorial(n))/(math.factorial(n-2*j)*math.factorial(j)*2**j)
               * v**j * mu**(n-2*j) for j in range(n//2+1))


def laplace(alpha, A, C, k, angular, d, zeta=0., dps=75, subdivided=False):
    """Raw primitive, unit charge, direct integral of +grad(-1/r)."""
    with mp.workdps(dps):
        alpha, zeta = mp.mpf(float(alpha)), mp.mpf(float(zeta))
        A, C, k = [list(map(lambda x: mp.mpf(float(x)), v)) for v in (A, C, k)]
        r2 = sum((a-c)**2 for a, c in zip(A, C))
        k2 = sum(q*q for q in k)

        def integrand(t):
            at = alpha+t*t
            bc = [(alpha*(a-c)+1j*q/2)/at for a, c, q in zip(A, C, k)]
            ba = [(t*t*(c-a)+1j*q/2)/at for a, c, q in zip(A, C, k)]
            v = 1/(2*at)
            exponent = -alpha*t*t/at*r2-k2/(4*at)+1j*sum(
                q*(alpha*a+t*t*c)/at for a, c, q in zip(A, C, k))
            factor = bc[d]*moment(angular[d], ba[d], v)
            if angular[d]:
                factor += angular[d]*v*moment(angular[d]-1, ba[d], v)
            for axis in range(3):
                if axis != d:
                    factor *= moment(angular[axis], ba[axis], v)
            return 4*t*t/mp.sqrt(mp.pi)*(mp.pi/at)**mp.mpf('1.5')*mp.exp(exponent)*factor

        end = mp.sqrt(zeta) if zeta > 0 else mp.inf
        if subdivided:
            grid = [0, end/5, end/2, end] if zeta > 0 else [0, mp.mpf('.3'), 2, 7, mp.inf]
        else:
            grid = [0, end] if zeta > 0 else [0, 1, mp.inf]
        return mp.quad(integrand, grid)


def s_formula(alpha, A, C, k, zeta=0., dps=75, subdivided=False):
    """Closed s formula with a combined exponent, safe even at Q=800."""
    with mp.workdps(dps):
        a = mp.mpf(float(alpha))
        A, C, k = [list(map(lambda x: mp.mpf(float(x)), v)) for v in (A, C, k)]
        tau2 = mp.mpf(float(zeta))/(a+float(zeta)) if zeta > 0 else mp.mpf(1)
        D = [x-y+1j*q/(2*a) for x, y, q in zip(A, C, k)]
        T, Q = a*sum(v*v for v in D), sum(q*q for q in k)/(4*a)
        phase = 1j*sum(q*x for q, x in zip(k, A))
        grid = [0, mp.mpf('.2'), mp.mpf('.8'), mp.mpf('.99'), 1] if subdivided else [0, .5, 1]
        f = mp.quad(lambda u: u*u*mp.exp(-Q+phase-tau2*T*u*u), grid)
        return [4*mp.pi*tau2**mp.mpf('1.5')*v*f for v in D]


def element(mol, shell, contraction, component, direction, k, dps=75, subdivided=False):
    with mp.workdps(dps):
        A = mol.atom_coord(mol.bas_atom(shell))
        angular = powers(mol.bas_angular(shell))[component]
        value = mp.mpc(0)
        for alpha, amp in zip(mol.bas_exp(shell), amplitudes(mol, shell)[:, contraction]):
            for charge, C, zeta in sources(mol):
                value += mp.mpf(float(amp))*mp.mpf(charge)*laplace(
                    alpha, A, C, k, angular, direction, zeta, dps, subdivided)
        return value


def stock_zero(mol):
    """Exact exponent split: original amplitude / (normalized l/2 * s/2).

    Each pair includes the normalized split s angular factor 1/sqrt(4*pi).
    Ghost/source separation is retained by copying the original atom table.
    """
    blocks = []
    for shell in range(mol.nbas):
        l = mol.bas_angular(shell)
        nf = len(powers(l))
        block = np.zeros((3, mol.bas_nctr(shell), nf))
        for ip, alpha in enumerate(mol.bas_exp(shell)):
            ref = mol.copy()
            offset = len(ref._env)
            nl, ns = gto.gto_norm(l, alpha/2), gto.gto_norm(0, alpha/2)
            ref._env = np.r_[ref._env, alpha/2, nl, alpha/2, ns]
            ref._bas = np.array([[mol.bas_atom(shell), l, 1, 1, 0, offset, offset+1, 0],
                                 [mol.bas_atom(shell), 0, 1, 1, 0, offset+2, offset+3, 0]],
                                dtype=np.int32)
            D = ref.intor('int1e_ipnuc_cart', comp=3, hermi=0)
            G = -(D+D.swapaxes(-1, -2))[:, :nf, nf]
            pair_amplitude = nl*sp(l)*ns*sp(0)
            block += G[:, None, :]*(amplitudes(mol, shell)[ip]/pair_amplitude)[None, :, None]
        blocks.append(block.reshape(3, -1))
    return np.concatenate(blocks, axis=-1)


def ao_values(mol, points):
    """Raw polynomial reconstruction for checking amplitude/order conventions."""
    blocks = []
    for shell in range(mol.nbas):
        dr = points-mol.atom_coord(mol.bas_atom(shell))
        radial = np.exp(-np.sum(dr*dr, axis=1)[:, None]*mol.bas_exp(shell)) @ amplitudes(mol, shell)
        polynomial = np.array([np.prod(dr**p, axis=1) for p in powers(mol.bas_angular(shell))]).T
        blocks.append((radial[:, :, None]*polynomial[:, None, :]).reshape(len(points), -1))
    return np.concatenate(blocks, axis=1)
