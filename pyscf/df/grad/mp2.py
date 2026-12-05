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
Density-fitting MP2 analytical nuclear gradients

Copied from pyscf.grad.mp2.py.  The four-index ERI derivatives are replaced by
the derivatives of the three-index integrals and of the fitting metric, as in
pyscf.df.grad.ccsd.py.  The 2-PDM is kept in its three-index form and is
contracted with the integrals one block of auxiliary functions at a time.

Ref:
Theor. Chem. Acc. 97, 331 (1997); DOI:10.1007/s002140050269
'''

from functools import reduce
import numpy
from pyscf import lib
from pyscf import df
from pyscf.lib import logger
from pyscf.mp import mp2
from pyscf.ao2mo import _ao2mo
from pyscf.ao2mo.outcore import balance_partition
from pyscf.grad import rhf as rhf_grad
from pyscf.grad import mp2 as mp2_grad
from pyscf.grad.mp2 import _index_frozen_active, has_frozen_orbitals
from pyscf.df.grad.rhf import _int3c_wrapper, _gen_metric_solver
from pyscf.df.grad.ccsd import _auxmol, _pair_weights


def make_df_rdm2(mp_grad, t2, orbo, orbv, max_memory=None):
    '''Build the three-index 2-PDM of DF-MP2 in the MO basis.

    Args:
        mp_grad : DF-MP2 gradients method object
        t2 : ndarray of shape (nocc,nocc,nvir,nvir)
        orbo, orbv : coefficients of the active occupied and virtual orbitals

    Returns:
        dfdm2 : ndarray of shape (naux,nocc*nvir)
            dfdm2[P,ia] = sum_jb (4 t2[i,j,a,b] - 2 t2[i,j,b,a]) dferi[P,jb],
            where dferi[P,jb] = (P|Q)^-1 (Q|jb)
        metric : ndarray of shape (naux,naux)
            metric[P,Q] = 2 sum_ia dferi[P,ia] dfdm2[Q,ia]
    '''
    mol = mp_grad.mol
    auxmol = _auxmol(mp_grad.base)[1]
    nao, nocc = orbo.shape
    nvir = orbv.shape[1]
    nbas = mol.nbas
    naux = auxmol.nao
    nao_pair = nao * (nao+1) // 2
    aux_loc = auxmol.ao_loc
    if max_memory is None:
        max_memory = mp_grad.max_memory

    mo = numpy.asarray(numpy.hstack((orbo,orbv)), order='F')
    ijslice = (0, nocc, nocc, nocc+nvir)
    dferi = numpy.empty((naux, nocc*nvir))
    get_int3c = _int3c_wrapper(mol, auxmol, 'int3c2e', 's2ij')
    blksize = max(1, min(int(max_memory*.3e6/8/max(nao_pair*2, 1)), naux))
    for shl0, shl1, nL in balance_partition(aux_loc, blksize):
        p0, p1 = aux_loc[shl0], aux_loc[shl1]
        int3c = lib.transpose(get_int3c((0, nbas, 0, nbas, shl0, shl1)))
        dferi[p0:p1] = _ao2mo.nr_e2(int3c, mo, ijslice, aosym='s2')
        int3c = None

    solve_j2c = _gen_metric_solver(auxmol.intor('int2c2e', aosym='s1'))
    dferi = solve_j2c(dferi).reshape(naux,nocc,nvir)

    dfdm2 = numpy.empty((naux,nocc,nvir))
    blksize = max(1, min(int(max_memory*.3e6/8/max(nocc*nvir**2*2, 1)), nocc))
    for i0, i1 in lib.prange(0, nocc, blksize):
        dm2 = t2[i0:i1] * 4 - t2[i0:i1].transpose(0,1,3,2) * 2
        dfdm2[:,i0:i1] = lib.einsum('ijab,pjb->pia', dm2, dferi)
        dm2 = None

    dferi = dferi.reshape(naux,-1)
    dfdm2 = dfdm2.reshape(naux,-1)
    metric = lib.dot(dferi, dfdm2.T) * 2
    return dfdm2, metric

def _contract_dfdm2(mp_grad, dfdm2, metric, orbo, orbv, atmlst, max_memory=None):
    '''Contract the DF 2-PDM with the three-index integral derivatives.

    This is the DF counterpart of the four-index 2-PDM contraction in
    :func:`pyscf.grad.mp2.grad_elec`.  :func:`pyscf.df.grad.ccsd._contract_dfdm2`
    is not reused because it holds the AO-basis three-index 2-PDM and
    integrals in memory.  Here only one block of auxiliary functions is in
    the AO basis at a time.

    Returns:
        de : ndarray of shape (len(atmlst),3)
            d/dX of 0.5 sum_pqrs Gamma_pq,rs (pq|rs)_DF
        Imat : ndarray of shape (nao,nao)
            Imat[p,q] = sum_{i,kl} (ip|kl)_DF Gamma_iq,kl
    '''
    mol = mp_grad.mol
    auxmol = _auxmol(mp_grad.base)[1]
    nao, nocc = orbo.shape
    nvir = orbv.shape[1]
    nbas = mol.nbas
    naux = auxmol.nao
    aux_loc = auxmol.ao_loc
    wpair = _pair_weights(nao)
    if max_memory is None:
        max_memory = mp_grad.max_memory

    Imat = numpy.zeros((nao, nao))
    de = numpy.zeros((len(atmlst), 3))
    dvec = numpy.zeros((3, nao))
    aux_de = numpy.zeros((3, naux))
    get_int3c = _int3c_wrapper(mol, auxmol, 'int3c2e', 's2ij')
    get_int3c_ip1 = _int3c_wrapper(mol, auxmol, 'int3c2e_ip1', 's1')
    get_int3c_ip2 = _int3c_wrapper(mol, auxmol, 'int3c2e_ip2', 's2ij')
    blksize = max(1, min(int(max_memory*.5e6/8/max(nao**2*8, 1)), naux))
    for shl0, shl1, nL in balance_partition(aux_loc, blksize):
        p0, p1 = aux_loc[shl0], aux_loc[shl1]
        shls_slice = (0, nbas, 0, nbas, shl0, shl1)
        d_blk = lib.einsum('ui,pia,va->puv', orbo,
                           dfdm2[p0:p1].reshape(-1,nocc,nvir), orbv)
        d_blk = d_blk + d_blk.transpose(0,2,1)
        c_blk = lib.unpack_tril(lib.transpose(get_int3c(shls_slice)))
        Imat += lib.dot(c_blk.reshape(-1,nao).T, d_blk.reshape(-1,nao))
        c_blk = None
        int3c_ip1 = get_int3c_ip1(shls_slice)
        dvec -= numpy.einsum('xijp,ijp->xi', int3c_ip1,
                             numpy.ascontiguousarray(d_blk.transpose(1,2,0))) * 2
        int3c_ip1 = None
        if mp_grad.auxbasis_response:
            int3c_ip2 = get_int3c_ip2(shls_slice)
            aux_de[:,p0:p1] -= numpy.einsum('xyp,py->xp', int3c_ip2,
                                            lib.pack_tril(d_blk) * wpair) * 2
            int3c_ip2 = None
        d_blk = None

    aoslices = mol.aoslice_by_atom()
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia,2:]
        de[k] += dvec[:,p0:p1].sum(axis=1)

    if mp_grad.auxbasis_response:
        aux_de += lib.einsum('xpq,pq->xp', auxmol.intor('int2c2e_ip1'), metric)
        auxslices = auxmol.aoslice_by_atom()
        for k, ia in enumerate(atmlst):
            p0, p1 = auxslices[ia,2:]
            de[k] += aux_de[:,p0:p1].sum(axis=1)
    return de, Imat

def _contract_vhf1(mp_grad, mf_grad, hf_dm1, dm1p, atmlst):
    '''Contract the SCF J and K derivatives with hf_dm1 and dm1p via get_jk.

    This is the vhf1 term of :func:`pyscf.grad.mp2.grad_elec`.

    Args:
        mf_grad : gradients method object of the SCF reference
        hf_dm1 : ndarray of shape (nao,nao), the RHF density matrix
        dm1p : ndarray of shape (nao,nao), symmetric

    Returns:
        de : ndarray of shape (len(atmlst),3)
    '''
    mol = mp_grad.mol
    # auxbasis response of the SCF part exists only for DF-SCF reference
    scf_aux_response = False
    if isinstance(mp_grad.base._scf, df.df_jk._DFHF):
        mf_grad.auxbasis_response = mp_grad.auxbasis_response
        scf_aux_response = mp_grad.auxbasis_response
    vj, vk = mf_grad.get_jk(mol, (hf_dm1, dm1p))
    vhf0 = vj[0] - vk[0] * .5
    vhfp = vj[1] - vk[1] * .5
    if scf_aux_response:
        vaux = vj.aux - vk.aux * .5
        de_aux = (vaux[0,1] + vaux[1,0]) * .5

    de = numpy.zeros((len(atmlst), 3))
    aoslices = mol.aoslice_by_atom()
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia,2:]
        de[k] += numpy.einsum('xij,ij->x', vhfp[:,p0:p1], hf_dm1[p0:p1])
        de[k] += numpy.einsum('xij,ij->x', vhf0[:,p0:p1], dm1p[p0:p1])
        if scf_aux_response:
            de[k] += de_aux[ia]
    return de

def _contract_dfvhf1(mp_grad, hf_dm1, dm1p, atmlst, max_memory=None):
    '''Contract the DF J and K derivatives with hf_dm1 and dm1p block-wise.

    This is the DF counterpart of the vhf1 term in
    :func:`pyscf.grad.mp2.grad_elec`.  mf_grad.get_jk is not used because it
    holds (naux,nao,nao) arrays in memory for a density matrix like dm1p which
    is not of low rank.  Only the terms that mix hf_dm1 and dm1p are needed.
    They are computed with two (naux,nocc,nao) arrays.

    Args:
        hf_dm1 : ndarray of shape (nao,nao), the RHF density matrix of the
            occupied orbitals in mp.mo_coeff
        dm1p : ndarray of shape (nao,nao), symmetric

    Returns:
        de : ndarray of shape (len(atmlst),3)
            d/dX of 0.5 sum_pqrs hf_dm1[p,q] dm1p[r,s] [(pq|rs) - .5 (pr|qs)]_DF
    '''
    mol = mp_grad.mol
    mp = mp_grad.base
    auxmol = _auxmol(mp._scf)[1]
    orbo = mp.mo_coeff[:,mp.mo_occ>0]
    nao, nocc = orbo.shape
    nbas = mol.nbas
    naux = auxmol.nao
    aux_loc = auxmol.ao_loc
    wpair = _pair_weights(nao)
    if max_memory is None:
        max_memory = mp_grad.max_memory

    # rhoj[P] = (P|Q)^-1 (Q|uv) dm[u,v] for hf_dm1 and dm1p
    # dferi[P,i,v] = (P|Q)^-1 (Q|uv) orbo[u,i]
    dm_tril = lib.pack_tril(numpy.array((hf_dm1, dm1p))) * wpair * 2
    rhoj = numpy.empty((naux, 2))
    dferi = numpy.empty((naux, nocc, nao))
    get_int3c = _int3c_wrapper(mol, auxmol, 'int3c2e', 's2ij')
    get_int3c_ip1 = _int3c_wrapper(mol, auxmol, 'int3c2e_ip1', 's1')
    get_int3c_ip2 = _int3c_wrapper(mol, auxmol, 'int3c2e_ip2', 's2ij')
    blksize = max(1, min(int(max_memory*.5e6/8/max(nao**2*8, 1)), naux))
    for shl0, shl1, nL in balance_partition(aux_loc, blksize):
        p0, p1 = aux_loc[shl0], aux_loc[shl1]
        int3c = lib.transpose(get_int3c((0, nbas, 0, nbas, shl0, shl1)))
        rhoj[p0:p1] = lib.dot(int3c, dm_tril.T)
        dferi[p0:p1] = lib.einsum('puv,ui->piv', lib.unpack_tril(int3c), orbo)
        int3c = None

    solve_j2c = _gen_metric_solver(auxmol.intor('int2c2e', aosym='s1'))
    rhoj = solve_j2c(rhoj)
    dferi = solve_j2c(dferi.reshape(naux,-1))
    # dfdm1[P,i,v] = dferi[P,i,u] dm1p[u,v]
    dfdm1 = lib.dot(dferi.reshape(-1,nao), dm1p).reshape(naux,-1)
    metric = lib.dot(dferi, dfdm1.T)
    metric = rhoj[:,:1] * rhoj[:,1] - metric
    metric = metric + metric.T
    dferi = None
    dfdm1 = dfdm1.reshape(naux,nocc,nao)

    dvec = numpy.zeros((3, nao))
    aux_de = numpy.zeros((3, naux))
    for shl0, shl1, nL in balance_partition(aux_loc, blksize):
        p0, p1 = aux_loc[shl0], aux_loc[shl1]
        shls_slice = (0, nbas, 0, nbas, shl0, shl1)
        # The J part minus the K part
        d_blk = lib.einsum('ui,piv->puv', orbo, dfdm1[p0:p1])
        d_blk = d_blk + d_blk.transpose(0,2,1)
        d_blk = (lib.einsum('p,uv->puv', rhoj[p0:p1,1], hf_dm1) +
                 lib.einsum('p,uv->puv', rhoj[p0:p1,0], dm1p) - d_blk)
        int3c_ip1 = get_int3c_ip1(shls_slice)
        dvec -= numpy.einsum('xijp,ijp->xi', int3c_ip1,
                             numpy.ascontiguousarray(d_blk.transpose(1,2,0))) * 2
        int3c_ip1 = None
        if mp_grad.auxbasis_response:
            int3c_ip2 = get_int3c_ip2(shls_slice)
            aux_de[:,p0:p1] -= numpy.einsum('xyp,py->xp', int3c_ip2,
                                            lib.pack_tril(d_blk) * wpair) * 2
            int3c_ip2 = None
        d_blk = None

    de = numpy.zeros((len(atmlst), 3))
    aoslices = mol.aoslice_by_atom()
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia,2:]
        de[k] += dvec[:,p0:p1].sum(axis=1)

    if mp_grad.auxbasis_response:
        aux_de += lib.einsum('xpq,pq->xp', auxmol.intor('int2c2e_ip1'), metric)
        auxslices = auxmol.aoslice_by_atom()
        for k, ia in enumerate(atmlst):
            p0, p1 = auxslices[ia,2:]
            de[k] += aux_de[:,p0:p1].sum(axis=1)
    return de * .5


def grad_elec(mp_grad, t2, atmlst=None, verbose=logger.INFO):
    mp = mp_grad.base
    log = logger.new_logger(mp, verbose)
    time0 = logger.process_clock(), logger.perf_counter()

    hf_dm1 = mp._scf.make_rdm1(mp.mo_coeff, mp.mo_occ)
    fock = reduce(numpy.dot, (mp.mo_coeff.T, mp._scf.get_fock(dm=hf_dm1), mp.mo_coeff))
    if abs(fock - numpy.diag(fock.diagonal())).max() > 1e-3:
        raise RuntimeError('DF-MP2 gradients does not support NHF (non-canonical HF)')

    log.debug('Build mp2 rdm1 intermediates')
    d1 = mp2._gamma1_intermediates(mp, t2)
    doo, dvv = d1
    time1 = log.timer_debug1('rdm1 intermediates', *time0)

# Set nocc, nvir for the 2pdm.  Frozen orbitals are excluded.
# nocc, nvir should be updated to include the frozen orbitals when proceeding
# the 1-particle quantities later.
    mol = mp_grad.mol
    with_frozen = has_frozen_orbitals(mp)
    OA, VA, OF, VF = _index_frozen_active(mp.get_frozen_mask(), mp.mo_occ)
    orbo = mp.mo_coeff[:,OA]
    orbv = mp.mo_coeff[:,VA]

    if atmlst is None:
        atmlst = range(mol.natm)

# 2pdm contracted with the derivatives of the three-index integrals and of the
# fitting metric
    max_memory = max(0, mp.max_memory - lib.current_memory()[0])
    dfdm2, metric = make_df_rdm2(mp_grad, t2, orbo, orbv, max_memory)
    time1 = log.timer_debug1('rdm2 intermediates', *time1)
    de, Imat = _contract_dfdm2(mp_grad, dfdm2, metric, orbo, orbv, atmlst,
                               max_memory)
    dfdm2 = metric = None
    time1 = log.timer_debug1('2e-part grad', *time1)

# Recompute nocc, nvir to include the frozen orbitals and make contraction for
# the 1-particle quantities, see also the kernel function in ccsd_grad module.
    mo_coeff = mp.mo_coeff
    mo_energy = mp._scf.mo_energy
    nao, nmo = mo_coeff.shape
    nocc = numpy.count_nonzero(mp.mo_occ > 0)
    Imat = reduce(numpy.dot, (mo_coeff.T, Imat, mp._scf.get_ovlp(), mo_coeff)) * -1

    dm1mo = numpy.zeros((nmo,nmo))
    if with_frozen:
        dco = Imat[OF[:,None],OA] / (mo_energy[OF,None] - mo_energy[OA])
        dfv = Imat[VF[:,None],VA] / (mo_energy[VF,None] - mo_energy[VA])
        dm1mo[OA[:,None],OA] = doo + doo.T
        dm1mo[OF[:,None],OA] = dco
        dm1mo[OA[:,None],OF] = dco.T
        dm1mo[VA[:,None],VA] = dvv + dvv.T
        dm1mo[VF[:,None],VA] = dfv
        dm1mo[VA[:,None],VF] = dfv.T
    else:
        dm1mo[:nocc,:nocc] = doo + doo.T
        dm1mo[nocc:,nocc:] = dvv + dvv.T

    dm1 = reduce(numpy.dot, (mo_coeff, dm1mo, mo_coeff.T))
    vhf = mp._scf.get_veff(mp.mol, dm1) * 2
    Xvo = reduce(numpy.dot, (mo_coeff[:,nocc:].T, vhf, mo_coeff[:,:nocc]))
    Xvo+= Imat[:nocc,nocc:].T - Imat[nocc:,:nocc]

    dm1mo += mp2_grad._response_dm1(mp, Xvo)
    time1 = log.timer_debug1('response_rdm1 intermediates', *time1)

    Imat[nocc:,:nocc] = Imat[:nocc,nocc:].T
    im1 = reduce(numpy.dot, (mo_coeff, Imat, mo_coeff.T))
    time1 = log.timer_debug1('response_rdm1', *time1)

    log.debug('h1 and JK1')
    # Initialize hcore_deriv with the underlying SCF object because some
    # extensions (e.g. QM/MM, solvent) modifies the SCF object only.
    mf_grad = mp._scf.nuc_grad_method()
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)

    zeta = lib.direct_sum('i+j->ij', mo_energy, mo_energy) * .5
    zeta[nocc:,:nocc] = mo_energy[:nocc]
    zeta[:nocc,nocc:] = mo_energy[:nocc].reshape(-1,1)
    zeta = reduce(numpy.dot, (mo_coeff, zeta*dm1mo, mo_coeff.T))

    dm1 = reduce(numpy.dot, (mo_coeff, dm1mo, mo_coeff.T))
    p1 = numpy.dot(mo_coeff[:,:nocc], mo_coeff[:,:nocc].T)
    vhf_s1occ = reduce(numpy.dot, (p1, mp._scf.get_veff(mol, dm1+dm1.T), p1))
    time1 = log.timer_debug1('h1 and JK1', *time1)

    # Hartree-Fock part contribution
    dm1p = hf_dm1 + dm1*2
    dm1 += hf_dm1
    # The relaxed one-particle density (AO basis, SCF part included) that the
    # Hellmann-Feynman term below contracts with h1: it is dE/dh, so one-electron
    # properties such as the dipole moment follow from it without a second solve.
    mp_grad.rdm1_relaxed = dm1
    zeta += rhf_grad.make_rdm1e(mo_energy, mo_coeff, mp.mo_occ)

    # The derivative of the separable part of the 2-PDM.  In the conventional
    # algorithm this is the vhf1 term.
    if isinstance(mp._scf, df.df_jk._DFHF) and not mp._scf.only_dfj:
        max_memory = max(0, mp.max_memory - lib.current_memory()[0])
        de += _contract_dfvhf1(mp_grad, hf_dm1, dm1p, atmlst, max_memory)
    else:
        de += _contract_vhf1(mp_grad, mf_grad, hf_dm1, dm1p, atmlst)
    time1 = log.timer_debug1('vhf1', *time1)

    aoslices = mol.aoslice_by_atom()
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia,2:]
# s[1] dot I, note matrix im1 is not hermitian
        de[k] += numpy.einsum('xij,ij->x', s1[:,p0:p1], im1[p0:p1])
        de[k] += numpy.einsum('xji,ij->x', s1[:,p0:p1], im1[:,p0:p1])
# h[1] \dot DM, contribute to f1
        h1ao = hcore_deriv(ia)
        de[k] += numpy.einsum('xij,ji->x', h1ao, dm1)
# -s[1]*e \dot DM,  contribute to f1
        de[k] -= numpy.einsum('xij,ij->x', s1[:,p0:p1], zeta[p0:p1]  )
        de[k] -= numpy.einsum('xji,ij->x', s1[:,p0:p1], zeta[:,p0:p1])
# -vhf[s_ij[1]],  contribute to f1, *2 for s1+s1.T
        de[k] -= numpy.einsum('xij,ij->x', s1[:,p0:p1], vhf_s1occ[p0:p1]) * 2

    log.timer('%s gradients' % mp.__class__.__name__, *time0)
    return de


class Gradients(mp2_grad.Gradients):
    '''Restricted density-fitting MP2 gradients'''

    _keys = {'auxbasis_response'}

    # Whether to include the response of the DF auxiliary basis
    auxbasis_response = True

    grad_elec = grad_elec

Grad = Gradients
