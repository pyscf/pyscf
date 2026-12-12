#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
Density-fitted restricted CCSD for real or complex orbitals.

This module is to rccsd.py what dfccsd.py is to ccsd.py.  The equations are
those of rccsd.py.  The ovvv and vvvv integrals are not built; the terms
that involve them are evaluated with the three-index integrals.

Ref: Hirata et al., J. Chem. Phys. 120, 2581 (2004)
'''

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.ao2mo import _ao2mo
from pyscf import df
from pyscf.cc import ccsd
from pyscf.cc import rccsd
from pyscf.cc import df_rintermediates as imd


def update_amps(cc, t1, t2, eris):
    # Ref: Hirata et al., J. Chem. Phys. 120, 2581 (2004) Eqs.(35)-(36)
    assert (isinstance(eris, ccsd._ChemistsERIs))
    if cc.cc2:
        raise NotImplementedError('CC2 with density-fitted RCCSD')
    eris.max_memory = cc.max_memory
    nocc, nvir = t1.shape
    naux = eris.naux
    fock = eris.fock
    mo_e_o = eris.mo_energy[:nocc]
    mo_e_v = eris.mo_energy[nocc:] + cc.level_shift

    fov = fock[:nocc,nocc:].copy()

    Foo = imd.cc_Foo(t1,t2,eris)
    Fvv = imd.cc_Fvv(t1,t2,eris)
    Fov = imd.cc_Fov(t1,t2,eris)

    # Move energy terms to the other side
    Foo[np.diag_indices(nocc)] -= mo_e_o
    Fvv[np.diag_indices(nvir)] -= mo_e_v

    tau = t2 + np.einsum('ia,jb->ijab', t1, t1)
    eris_Loo = eris.Loo
    eris_Lov = eris.Lov
    eris_Lvo = eris_Lov.conj()          # (L|ai) as [L,i,a]
    # (L|kc) t1[k,c], (L|kc) t1[i,c] and (L|ad) t1[i,d]
    Lov_t1 = np.einsum('Lkc,kc->L', eris_Lov, t1)
    Loo_t1 = lib.einsum('Lkc,ic->Lki', eris_Lov, t1)
    Lvo_t1 = np.empty((naux,nvir,nocc), dtype=t1.dtype)

    # T1 equation
    t1new  =-2*np.einsum('kc,ka,ic->ia', fov, t1, t1)
    t1new +=   np.einsum('ac,ic->ia', Fvv, t1)
    t1new +=  -np.einsum('ki,ka->ia', Foo, t1)
    t1new += 2*np.einsum('kc,kica->ia', Fov, t2)
    t1new +=  -np.einsum('kc,ikca->ia', Fov, t2)
    t1new +=   np.einsum('kc,ic,ka->ia', Fov, t1, t1)
    t1new += fov.conj()
    # ovvv terms: (2 (kd|ac) - (kc|ad)) tau[i,k,c,d]
    Lov_tau = lib.einsum('Lkd,ikcd->Lic', eris_Lov, 2*tau - tau.transpose(0,1,3,2))
    for p0, p1, eris_Lvv in eris.loop_Lvv():
        t1new += lib.einsum('Lac,Lic->ia', eris_Lvv, Lov_tau[p0:p1])
        Lvo_t1[p0:p1] = lib.einsum('Lad,id->Lai', eris_Lvv, t1)
    Lov_tau = None
    # 2 (kc|ai) t1[k,c] - (ki|ac) t1[k,c]
    t1new += 2*np.einsum('Lia,L->ia', eris_Lvo, Lov_t1)
    t1new +=  -lib.einsum('Lki,Lak->ia', eris_Loo, Lvo_t1)
    eris_ovoo = np.asarray(eris.ovoo, order='C')
    t1new +=-2*lib.einsum('lcki,klac->ia', eris_ovoo, tau)
    t1new +=   lib.einsum('kcli,klac->ia', eris_ovoo, tau)

    # T2 equation
    # (- (ki|bc) t1[k,a] + (ia|cb)^*) t1[j,c]
    tmp2 = eris_Lvo - lib.einsum('Lki,ka->Lia', eris_Loo, t1)
    tmp = lib.einsum('Lia,Lbj->ijab', tmp2, Lvo_t1)
    t2new = tmp + tmp.transpose(1,0,3,2)
    # ((kc|ai) t1[j,c] + (ia|jk)^*) t1[k,b]
    tmp2 = lib.einsum('Lkj,kb->Ljb', eris_Loo + Loo_t1, t1)
    tmp = lib.einsum('Lia,Ljb->ijab', eris_Lvo, tmp2)
    t2new -= tmp + tmp.transpose(1,0,3,2)
    t2new += np.asarray(eris.ovov).conj().transpose(0,2,1,3)
    Lvo_t1 = Loo_t1 = tmp2 = None

    Loo = imd.Loo(t1, t2, eris)
    Lvv = imd.Lvv(t1, t2, eris)
    Loo[np.diag_indices(nocc)] -= mo_e_o
    Lvv[np.diag_indices(nvir)] -= mo_e_v

    Woooo = imd.cc_Woooo(t1, t2, eris)
    Wvoov = imd.cc_Wvoov(t1, t2, eris)
    Wvovo = imd.cc_Wvovo(t1, t2, eris)

    t2new += lib.einsum('klij,klab->ijab', Woooo, tau)
    # Wvvvv * tau
    t2new += cc._add_vvvv(t1, t2, eris)
    tmp = lib.einsum('ac,ijcb->ijab', Lvv, t2)
    t2new += (tmp + tmp.transpose(1,0,3,2))
    tmp = lib.einsum('ki,kjab->ijab', Loo, t2)
    t2new -= (tmp + tmp.transpose(1,0,3,2))
    tmp  = lib.einsum('akic,kjcb->ijab', Wvoov, 2*t2 - t2.transpose(0,1,3,2))
    tmp -= lib.einsum('akci,kjcb->ijab', Wvovo, t2)
    t2new += (tmp + tmp.transpose(1,0,3,2))
    tmp = lib.einsum('bkci,kjac->ijab', Wvovo, t2)
    t2new -= (tmp + tmp.transpose(1,0,3,2))

    eia = mo_e_o[:,None] - mo_e_v
    eijab = lib.direct_sum('ia,jb->ijab',eia,eia)
    t1new /= eia
    t2new /= eijab

    return t1new, t2new


def _add_vvvv(mycc, t1, t2, eris):
    '''Ht2 = einsum('abcd,ijcd->ijab', Wvvvv, tau)

    with Wvvvv of rintermediates.cc_Wvvvv and tau = t2 + t1 t1.  Wvvvv is
    not built.  The contraction is carried out with

        V[a,c,b,d] = sum_L Lvv_t1[L,a,c] Lvv_t1[L,b,d],
        Lvv_t1[L,a,c] = (L|ac) - sum_k t1[k,a] (L|kc),

    which is Wvvvv[a,b,c,d] + t1[k,a] t1[l,b] (kc|ld); the contribution of
    the last term is subtracted at the end.  Since tau[i,j,c,d] =
    tau[j,i,d,c], Ht2[j,i,b,a] = Ht2[i,j,a,b], and only b < a1 is computed
    for each block [a0:a1] of a.

    Args:
        t1 : (nocc,nvir) array
        t2 : (nocc,nocc,nvir,nvir) array
        eris : _ChemistsERIs

    Returns:
        Ht2 : (nocc,nocc,nvir,nvir) array
    '''
    log = logger.Logger(mycc.stdout, mycc.verbose)
    cput0 = (logger.process_clock(), logger.perf_counter())
    nocc, nvir = t1.shape
    dtype = np.result_type(t2, eris.dtype)
    tau = t2 + np.einsum('ia,jb->ijab', t1, t1)

    # Small blocks of a are needed to skip the b > a half.  Per virtual a:
    # V[a] and one copy of it inside the contraction.
    mem_avail = mycc.max_memory - lib.current_memory()[0]
    mem_per_a = 2 * nvir**3 * tau.itemsize / 1e6
    blksize = min(max(4, nvir//8), int(0.4 * mem_avail / mem_per_a))
    if blksize <= 0:
        raise MemoryError('%.0f MB are needed for one block of vvvv integrals, '
                          '%.0f MB available. Increase max_memory.'
                          % (mem_per_a / 0.4, mem_avail))

    Lvv_t1 = None
    if isinstance(eris.Lvv, np.ndarray):
        Lvv_t1 = eris.Lvv - lib.einsum('ka,Lkc->Lac', t1, eris.Lov)

    Ht2 = np.zeros((nocc,nocc,nvir,nvir), dtype=dtype)
    for a0, a1 in lib.prange(0, nvir, blksize):
        if Lvv_t1 is not None:
            eris_vvvv = lib.einsum('Lac,Lbd->abcd', Lvv_t1[:,a0:a1], Lvv_t1[:,:a1])
        else:
            eris_vvvv = 0
            for p0, p1, eris_Lvv in eris.loop_Lvv():
                Lvv_blk = eris_Lvv - lib.einsum('ka,Lkc->Lac', t1, eris.Lov[p0:p1])
                eris_vvvv += lib.einsum('Lac,Lbd->abcd', Lvv_blk[:,a0:a1], Lvv_blk[:,:a1])
                Lvv_blk = None
        Ht2[:,:,a0:a1,:a1] = lib.einsum('ijcd,abcd->ijab', tau, eris_vvvv)
        eris_vvvv = None
        cput0 = log.timer_debug1('vvvv [%d:%d]' % (a0, a1), *cput0)
    Lvv_t1 = None
    for a0, a1 in lib.prange(0, nvir, blksize):
        Ht2[:,:,:a0,a0:a1] = Ht2[:,:,a0:a1,:a0].transpose(1,0,3,2)

    eris_ovov = np.asarray(eris.ovov)
    tmp = lib.einsum('kcld,ijcd->klij', eris_ovov, tau)
    tmp = lib.einsum('klij,ka->alij', tmp, t1)
    Ht2 -= lib.einsum('alij,lb->ijab', tmp, t1)
    return Ht2


class RCCSD(rccsd.RCCSD):
    '''Density-fitted restricted CCSD for real or complex orbitals.

    Attributes are those of :class:`rccsd.RCCSD` and

        with_df : DF object
            Density-fitting object providing the three-index integrals.  By
            default it is taken from the mean-field object.

    EOM methods, lambda equations, (T) and CC2 are not available because
    they need the ovvv or vvvv integrals.

    Examples:

    >>> mol = gto.M(atom='H 0 0 0; F 0 0 1.1', basis='ccpvdz')
    >>> mf = scf.RHF(mol).density_fit().run()
    >>> mycc = dfrccsd.RCCSD(mf).run()
    '''

    _keys = {'with_df'}

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None):
        rccsd.RCCSD.__init__(self, mf, frozen, mo_coeff, mo_occ)
        if getattr(mf, 'with_df', None):
            self.with_df = mf.with_df
        else:
            self.with_df = df.DF(mf.mol)
            self.with_df.auxbasis = df.make_auxbasis(mf.mol, mp2fit=True)

    def reset(self, mol=None):
        self.with_df.reset(mol)
        return rccsd.RCCSD.reset(self, mol)

    def ao2mo(self, mo_coeff=None):
        return _make_df_eris(self, mo_coeff)

    update_amps = update_amps
    _add_vvvv = _add_vvvv

DFRCCSD = RCCSD


class _ChemistsERIs(ccsd._ChemistsERIs):
    '''Three-index integrals and the (pq|rs) blocks of the size of t2 or
    smaller.

    Attributes:
        Loo, Lov : arrays of shape (naux,nocc,nocc) and (naux,nocc,nvir)
        Lvv : array or HDF5 dataset of shape (naux,nvir,nvir)
            On disk if it does not fit in memory.
        oooo, ovoo, ovov : arrays
        naux : int
        dtype :
            Data type of the integrals.
        max_memory : float
            Memory limit in MB for the contractions of Lvv.
    '''
    def loop_Lvv(self):
        '''Loop over Lvv in blocks of auxiliary functions.

        Yields:
            (p0, p1, Lvv[p0:p1]).  One block if Lvv is held in memory.
        '''
        naux, nvir = self.Lvv.shape[:2]
        if isinstance(self.Lvv, np.ndarray):
            yield 0, naux, self.Lvv
        else:
            # the block and two arrays of the same size in the contractions
            mem_avail = self.max_memory - lib.current_memory()[0]
            mem_per_aux = 3 * nvir**2 * np.dtype(self.dtype).itemsize / 1e6
            blksize = max(1, min(naux, int(0.4 * mem_avail / mem_per_aux)))
            for p0, p1 in lib.prange(0, naux, blksize):
                yield p0, p1, np.asarray(self.Lvv[p0:p1])

    def get_ovvv(self, *slices):
        raise NotImplementedError('ovvv integrals are not stored in DF-RCCSD')


def _loop_cderi_mo(with_df, mo_coeff, blksize):
    '''Transform the three-index integrals to the MO basis block by block.

    Yields:
        (p0, p1, Lpq) with Lpq[L,p,q] = sum_{mu,nu} C_{mu p}^* (L|mu nu) C_{nu q}
        for the auxiliary functions p0 <= L < p1.
    '''
    nmo = mo_coeff.shape[1]
    mo = np.asarray(mo_coeff, order='F')
    ijslice = (0, nmo, 0, nmo)
    p1 = 0
    for cderi in with_df.loop(blksize=blksize):
        p0, p1 = p1, p1 + cderi.shape[0]
        if mo.dtype == np.double:
            Lpq = _ao2mo.nr_e2(cderi, mo, ijslice, aosym='s2')
        else:
            cderi = lib.unpack_tril(cderi).astype(np.complex128)
            Lpq = _ao2mo.r_e2(cderi, mo, ijslice, [], None, aosym='s1')
        yield p0, p1, Lpq.reshape(p1-p0,nmo,nmo)


def _make_df_eris(cc, mo_coeff=None, loop_cderi_mo=_loop_cderi_mo):
    '''Build the integrals of DF-RCCSD.

    Args:
        cc : RCCSD
        mo_coeff : (nao,nmo) array

    Kwargs:
        loop_cderi_mo : function
            loop_cderi_mo(with_df, mo_coeff, blksize) yields (p0, p1, Lpq),
            the three-index integrals in the MO basis in blocks of auxiliary
            functions, see :func:`_loop_cderi_mo`.  (pq|rs) is the sum over
            L of Lpq[L,p,q] Lpq[L,r,s].

    Returns:
        eris : _ChemistsERIs
    '''
    cput0 = (logger.process_clock(), logger.perf_counter())
    log = logger.new_logger(cc)
    eris = _ChemistsERIs()
    eris._common_init_(cc, mo_coeff)
    nocc = eris.nocc
    nmo = eris.fock.shape[0]
    nvir = nmo - nocc
    nao = eris.mo_coeff.shape[0]
    with_df = cc.with_df
    naux = eris.naux = with_df.get_naoaux()
    dtype = eris.dtype = eris.mo_coeff.dtype
    dsize = eris.mo_coeff.itemsize
    eris.max_memory = cc.max_memory

    # Loo, Lov and the (pq|rs) blocks are kept in memory
    mem_avail = cc.max_memory - lib.current_memory()[0]
    mem_incore = (naux*nocc*nmo + 2*nocc**2*nvir**2) * dsize / 1e6
    if mem_incore > 0.5 * mem_avail:
        raise MemoryError('%.0f MB are needed for the DF-RCCSD integrals, '
                          '%.0f MB available. Increase max_memory.'
                          % (mem_incore / 0.5, mem_avail))
    mem_Lvv = naux * nvir**2 * dsize / 1e6
    if mem_incore + 3*mem_Lvv < 0.5 * mem_avail:
        eris.Lvv = np.empty((naux,nvir,nvir), dtype=dtype)
    else:
        log.debug('Lvv (%.0f MB) is stored on disk', mem_Lvv)
        eris.feri = lib.H5TmpFile()
        eris.Lvv = eris.feri.create_dataset('Lvv', (naux,nvir,nvir), dtype)
    # AO block, its unpacked copy and the MO block
    mem_per_aux = (2 * nao**2 + nmo**2) * 16 / 1e6
    auxblk = max(1, min(naux, int(0.3 * mem_avail / mem_per_aux)))

    eris.Loo = np.empty((naux,nocc,nocc), dtype=dtype)
    eris.Lov = np.empty((naux,nocc,nvir), dtype=dtype)
    p1 = 0
    for p0, p1, Lpq in loop_cderi_mo(with_df, eris.mo_coeff, auxblk):
        eris.Loo[p0:p1] = Lpq[:,:nocc,:nocc]
        eris.Lov[p0:p1] = Lpq[:,:nocc,nocc:]
        eris.Lvv[p0:p1] = Lpq[:,nocc:,nocc:]
        Lpq = None
    if p1 < naux:
        # fewer auxiliary functions than get_naoaux() (linear dependency)
        eris.Loo[p1:] = 0
        eris.Lov[p1:] = 0
        eris.Lvv[p1:] = 0

    eris.oooo = lib.einsum('Lij,Lkl->ijkl', eris.Loo, eris.Loo)
    eris.ovoo = lib.einsum('Lia,Ljk->iajk', eris.Lov, eris.Loo)
    eris.ovov = lib.einsum('Lia,Ljb->iajb', eris.Lov, eris.Lov)
    log.timer('DF-RCCSD integral transformation', *cput0)
    return eris


if __name__ == '__main__':
    from pyscf import gto
    from pyscf import scf

    mol = gto.Mole()
    mol.atom = [
        [8 , (0. , 0.     , 0.)],
        [1 , (0. , -0.757 , 0.587)],
        [1 , (0. , 0.757  , 0.587)]]
    mol.basis = 'cc-pvdz'
    mol.build()
    mf = scf.RHF(mol).density_fit('weigend').run()
    mycc = RCCSD(mf).run()
    print(mycc.e_corr - -0.21337100025961622)
