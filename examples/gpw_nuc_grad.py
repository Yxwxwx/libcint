"""AO–PW +grad(V_nuc), Hermitian partner, and mixed-continuum contraction.

Bare P_k = exp(+i k.r); atomic units. This supplies GP/PG, not the PP block.
A full HHG expectation may also need GG and PP, and a tapered PW needs its
envelope treated by the application. No propagation/CAP/spectrum is computed.
"""
from pathlib import Path
import sys

import numpy as np
from pyscf import gto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
import cint_gpw as gpw


def main():
    mol = gto.M(atom='O 0 0 .117790; H 0 .755453 -.471161; H 0 -.755453 -.471161',
                unit='Angstrom', basis='cc-pvdz', verbose=0)
    k = np.array([[0., 0., 0.], [.3, -.2, .5], [1.2, .4, -.7]])
    with gpw.prepare(mol) as opt:
        grad = gpw.nuc_grad(mol, k, opt=opt)  # (nk, 3, nao): +grad(V), not force
        shell = gpw.nuc_grad_by_shell(mol, (0,), k, opt=opt)
    np.testing.assert_allclose(shell, grad[:, :, :mol.ao_loc_nr()[1]], atol=1e-12)
    G_GP = grad.transpose(1, 2, 0)             # (3, nao, nk), <AO|grad(V)|PW>
    G_PG = G_GP.conj().swapaxes(-1, -2)        # (3, nk, nao), <PW|grad(V)|AO>
    D = mol.intor('int1e_ipnuc', comp=3, hermi=0)  # derivative on the bra
    G_GG = -(D+D.conj().swapaxes(-1, -2))

    # Use orthonormal trial MO coefficients to avoid an unrelated SCF calculation.
    e, U = np.linalg.eigh(mol.intor('int1e_ovlp'))
    C = (U/np.sqrt(e))[:, :4].astype(complex)
    C *= np.exp(1j*np.arange(C.shape[1])*.2)
    G_MO_PW = np.einsum('am,dak->dmk', C.conj(), G_GP)
    rng = np.random.default_rng(20261208)
    A = (rng.normal(size=(mol.nao, 2))+1j*rng.normal(size=(mol.nao, 2)))*.1
    B = (rng.normal(size=(len(k), 2))+1j*rng.normal(size=(len(k), 2)))*.1
    # chi = G*A + P*B. B uses the SAME bare P as the integral; no second factor.
    G_MO_chi = np.einsum('am,dab,bq->dmq', C.conj(), G_GG, A)+G_MO_PW@B
    stacked = np.concatenate((G_GG, G_GP), axis=2)
    direct = np.stack([C.conj().T @ block @ np.vstack((A, B)) for block in stacked])
    np.testing.assert_allclose(G_MO_chi, direct, atol=1e-12, rtol=1e-11)

    cG, cP = A[:, 0], B[:, 0]
    cross = 2*np.real(np.einsum('a,dak,k->d', cG.conj(), G_GP, cP))
    pair = np.einsum('a,dak,k->d', cG.conj(), G_GP, cP)+np.einsum('k,dka,a->d', cP.conj(), G_PG, cG)
    np.testing.assert_allclose(cross, pair, atol=1e-12)
    assert np.isrealobj(cross)
    print('nuc_grad:', grad.shape, 'MO-PW:', G_MO_PW.shape, 'MO-chi:', G_MO_chi.shape)
    print('Cross contribution to +grad(V):', cross)
    print('Electron force contribution:', -cross)
    # For fixed nuclei and a local all-electron H with +E(t).sum(r_i):
    # d²<sum r>/dt² = -<sum grad(V)> - N*E; electronic dipole has opposite sign.
    # A finite-basis double commutator need not equal this integrated operator.
    return mol, k, G_GP, C, A, B, G_MO_chi


if __name__ == '__main__':
    main()
