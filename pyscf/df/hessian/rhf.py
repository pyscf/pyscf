#!/usr/bin/env python
#
# This code was copied from the data generation program of Tencent Alchemy
# project (https://github.com/tencent-alchemy).
#

#
# Copyright 2019 Tencent America LLC. All Rights Reserved.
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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

'''
Non-relativistic RHF analytical Hessian with density-fitting approximation

Ref:
[1] Efficient implementation of the analytic second derivatives of
    Hartree-Fock and hybrid DFT energies: a detailed analysis of different
    approximations.  Dmytro Bykov, Taras Petrenko, Robert Izsak, Simone
    Kossmann, Ute Becker, Edward Valeev, Frank Neese. Mol. Phys. 113, 1961 (2015)
'''


import numpy
import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf import ao2mo
from pyscf.hessian import rhf as rhf_hess
from pyscf.df.grad.rhf import (_int3c_wrapper, _gen_metric_solver,
                               _make_auxmol, LINEAR_DEP_THRESHOLD)

def partial_hess_elec(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
                      atmlst=None, max_memory=4000, verbose=None):
    e1, ej, ek = _partial_hess_ejk(hessobj, mo_energy, mo_coeff, mo_occ,
                                   atmlst, max_memory, verbose, True)
    return e1 + ej - ek

def _partial_hess_ejk(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
                      atmlst=None, max_memory=4000, verbose=None, with_k=True):
    '''Partial derivative
    '''
    log = logger.new_logger(hessobj, verbose)
    time0 = (logger.process_clock(), logger.perf_counter())

    mol = hessobj.mol
    mf = hessobj.base
    if mo_energy is None: mo_energy = mf.mo_energy
    if mo_occ is None:    mo_occ = mf.mo_occ
    if mo_coeff is None:  mo_coeff = mf.mo_coeff
    if atmlst is None: atmlst = range(mol.natm)

    mocc = mo_coeff[:,mo_occ>0]
    mocc_2 = np.einsum('pi,i->pi', mocc, mo_occ[mo_occ>0]**.5)
    dm0 = numpy.dot(mocc, mocc.T) * 2
    # Energy weighted density matrix
    dme0 = numpy.einsum('pi,qi,i->pq', mocc, mocc, mo_energy[mo_occ>0]) * 2

    e1, ej, ek = _get_e1_ej_ek(hessobj, dm0, dme0, [mocc_2], atmlst, with_k)
    log.timer('RHF partial hessian', *time0)
    # E_K of _get_ej_ek is 1/2 tr(D K). The exchange energy of RHF is half of it
    return e1, ej, ek * .5

def _get_e1_ej_ek(hessobj, dm0, dme0, mocc, atmlst, with_k):
    # One-electron, J and K terms. See _get_ej_ek for mocc.
    mol = hessobj.mol
    natm = len(atmlst)
    aoslices = mol.aoslice_by_atom()
    hcore_deriv = hessobj.hcore_generator(mol)
    s1aa, s1ab = rhf_hess.get_ovlp(mol)[:2]
    e1 = numpy.zeros((natm,natm,3,3))
    for i0, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia,2:]
        e1[i0,i0] -= numpy.einsum('xypq,pq->xy', s1aa[:,:,p0:p1], dme0[p0:p1])*2
        for j0, ja in enumerate(atmlst[:i0+1]):
            q0, q1 = aoslices[ja,2:]
            e1[i0,j0] -= numpy.einsum('xypq,pq->xy', s1ab[:,:,p0:p1,q0:q1], dme0[p0:p1,q0:q1])*2
            h1ao = hcore_deriv(ia, ja)
            e1[i0,j0] += numpy.einsum('xypq,pq->xy', h1ao, dm0)
        for j0 in range(i0):
            e1[j0,i0] = e1[i0,j0].T
    s1aa = s1ab = None

    # The response of the density fitting couples all atoms
    ej, ek = _get_ej_ek(hessobj, mocc, with_k)
    idx = numpy.ix_(atmlst, atmlst)
    return e1, ej[idx], ek[idx]

def _get_ej_ek(hessobj, mocc, with_k=True):
    r'''Second order derivatives, with frozen orbital coefficients, of

    E_J = 1/2 \sum_PQ d_P (P|Q)^-1 d_Q,        d_P = \sum_ij D_ij (ij|P)
    E_K = 1/2 \sum_PQ b_Poo' (P|Q)^-1 b_Qoo',  b_Poo' = (oo'|P)

    For a general vector b and c = J^-1 b,

    E^{xy} = b^{xy} c + (b^x - J^x c) J^-1 (b^y - J^y c) - 1/2 c J^{xy} c

    where x and y are displacements of the atoms. auxbasis_response = 0 only
    moves the orbital basis (J^x = 0), 2 moves also the auxiliary basis, 1
    takes half of the terms that are first order in both.

    d and b are stored as columns of the same array: d in the column 0, then
    the pairs o >= o' of the occupied orbitals.

    nabla is the derivative with respect to the electron coordinates. The
    derivative with respect to the position of an atom is -nabla, for the
    functions on that atom. Integrals do not change if all functions are
    moved together. nabla on P is therefore obtained from the other functions:
    (ij|nabla P) = -(nabla i j|P) - (i nabla j|P), (nabla P|Q) = -(P|nabla Q).

    Args:
        mocc : list of (nao,nocc) arrays
            Occupied orbitals multiplied by the square root of the occupancy.
            E_K is summed over the items of the list.

    Returns:
        ej and ek for all atoms, in the shape (natm,natm,3,3)
    '''
    mol = hessobj.mol
    natm = mol.natm
    nao = mol.nao
    auxmol = _make_auxmol(hessobj.base.with_df, mol)
    naux = auxmol.nao
    aoslices = mol.aoslice_by_atom()
    auxslices = auxmol.aoslice_by_atom()
    max_memory = hessobj.max_memory
    response = hessobj.auxbasis_response
    pairs = _OccPairs(mocc, with_k)
    ncol = pairs.ncol
    with_k = ncol > 1  # False if there are no electrons

    # Step 1: c = J^-1 b
    get_int3c = _int3c_wrapper(mol, auxmol, 'int3c2e', 's1')
    b = np.zeros((naux,ncol))
    for ia in range(natm):
        i0, i1 = aoslices[ia,2:]
        for shls_slice, p0, p1 in _aux_blocks(mol, auxmol, aoslices[ia], max_memory, 3):
            b[p0:p1] += pairs.contract(get_int3c(shls_slice).T, i0, i1)
    # J^-1 = linv^T linv
    linv = _inv_sqrt_metric(auxmol.intor('int2c2e', aosym='s1'))
    b = lib.dot(linv, b)
    c = lib.dot(linv.T, b)
    b = None

    # Step 2: derivatives of the orbital basis. The second derivatives are
    # contracted with c at once, the first derivatives are saved in d1 and h1

    # s[A,xy,P] = \sum_{i in A} \sum_j (nabla_x nabla (i j)|P), where the second
    # nabla works on both i and j. It equals to -(nabla_x i j|nabla P). The
    # sum over all atoms A is (ij|nabla nabla P)
    sj = np.zeros((natm,9,naux))
    sk = np.zeros((natm,9,naux))
    ej = np.zeros((natm,natm,9))
    ek = np.zeros((natm,natm,9))

    # Derivatives of d with respect to the orbital basis
    d1 = np.zeros((natm*3,naux))
    # (nabla i o|P) for each item of mocc, after the transformation with linv.
    # Their size is only O(N^3). They are stored for each atom, in memory or on
    # disk. dw are the derivatives of b with respect to the orbital basis, summed
    # over all atoms.
    size = sum(naux*3*nao*x.shape[1] for x in pairs.mocc) * 8e-6
    if with_k and size > (max_memory - lib.current_memory()[0]) * .4:
        h1 = lib.H5TmpFile()
    else:
        h1 = {}
    if response:
        dw = np.zeros((3,naux,ncol-1))

    transpose_xy = np.arange(9).reshape(3,3).T.ravel()
    def add_pairs(e, s, ia, p0, p1, v):
        v = _sum_by_atom(v, aoslices[:ia+1])
        s[ia,:,p0:p1] += v.sum(axis=2)
        e[ia,:ia+1] += v.sum(axis=1).T
        v = v[transpose_xy,:,:ia]
        s[:ia,:,p0:p1] += v.transpose(2,0,1)
        e[:ia,ia] += v.sum(axis=1).T

    get_ip1 = _int3c_wrapper(mol, auxmol, 'int3c2e_ip1', 's1')
    get_ipip1 = _int3c_wrapper(mol, auxmol, 'int3c2e_ipip1', 's1')
    get_ipvip1 = _int3c_wrapper(mol, auxmol, 'int3c2e_ipvip1', 's1')
    for ia in range(natm):
        i0, i1 = aoslices[ia,2:]
        dm0 = pairs.dm0[:,i0:i1]
        h1a = [np.empty((naux,3,i1-i0,x.shape[1])) for x in pairs.mocc]
        # ipip1 and ipvip1 have 9 components
        ncomp = 14 if with_k else 10
        for shls_slice, p0, p1 in _aux_blocks(mol, auxmol, aoslices[ia], max_memory, ncomp):
            nk = p1 - p0
            int3c = get_ip1(shls_slice).transpose(0,3,2,1)
            d1[ia*3:ia*3+3,p0:p1] = -2 * int3c.reshape(3*nk,-1).dot(
                dm0.ravel()).reshape(3,nk)
            for x, h in zip(pairs.mocc, h1a):
                h[p0:p1] = lib.einsum('xpji,jm->pxim', int3c, x)

            cj = c[p0:p1,0]
            if with_k:
                gamma = pairs.back_transform(c[p0:p1], i0, i1)
            int3c = get_ipip1(shls_slice).transpose(0,3,2,1)
            s1 = np.einsum('xpji,ji->xp', int3c, dm0) * cj * 2
            sj[ia,:,p0:p1] += s1
            ej[ia,ia] += s1.sum(axis=1)
            if with_k:
                s1 = np.einsum('xpji,pji->xp', int3c, gamma) * 2
                sk[ia,:,p0:p1] += s1
                ek[ia,ia] += s1.sum(axis=1)
            int3c = None

            # (nabla_x i nabla_y j|P). The pairs of atoms A < B are obtained by
            # exchanging i and j
            shls_slice = (*shls_slice[:2], 0, *shls_slice[1:2], *shls_slice[4:])
            int3c = get_ipvip1(shls_slice).transpose(0,3,2,1)
            v = np.einsum('xpji,ji->xpj', int3c, dm0[:i1]) * cj[:,None] * 2
            add_pairs(ej, sj, ia, p0, p1, v)
            if with_k:
                v = np.einsum('xpji,pji->xpj', int3c, gamma[:,:i1]) * 2
                add_pairs(ek, sk, ia, p0, p1, v)
            int3c = gamma = v = None
        if with_k and response:
            for x in range(3):
                dw[x] -= 2 * pairs.pack([lib.einsum('pim,in->pmn', h[:,x], c0[i0:i1])
                                         for c0, h in zip(pairs.mocc, h1a)])
        for k, h in enumerate(h1a):
            h1[f'{k}/{ia}'] = lib.dot(linv, h.reshape(naux,-1)).reshape(h.shape)
    h1a = h = None
    ej = ej.reshape(natm,natm,3,3)
    ek = ek.reshape(natm,natm,3,3)
    terms = [(ej, sj, c[:,:1])]
    if with_k:
        terms.append((ek, sk, c[:,1:]))

    # Step 3: second derivatives which move the auxiliary basis, from the
    # translational invariance
    if response:
        int2c_ip1 = auxmol.intor('int2c2e_ip1', aosym='s1')
        weight = 1 if response > 1 else .5
        for e, s, _ in terms:
            # (nabla i j|nabla P)
            v = _sum_by_atom(s, auxslices).reshape(natm,3,3,natm)
            v = v.transpose(0,3,1,2) * -weight
            e += v + v.transpose(1,0,3,2)
            if response > 1:
                # (ij|nabla nabla P)
                v = _sum_by_atom(s.sum(axis=0), auxslices)
                e[np.arange(natm),np.arange(natm)] += v.T.reshape(natm,3,3)

    if response > 1:
        for ia, (k0, k1, p0, p1) in enumerate(auxslices):
            # (nabla nabla P|Q) = -(nabla P|nabla Q)
            int2c = auxmol.intor('int2c2e_ipip1', shls_slice=(k0,k1,0,auxmol.nbas))
            for e, _, cc in terms:
                v = np.einsum('xpq,pq->xq', int2c, lib.dot(cc[p0:p1], cc.T))
                v = _sum_by_atom(v, auxslices).T.reshape(natm,3,3)
                # P and Q on the same atom cancel out
                e[ia] += v
                e[ia,ia] -= v.sum(axis=0)

    # Step 4: (b^x - J^x c) J^-1 (b^y - J^y c), for J and then for K
    if response:
        jx = _aux_response(int2c_ip1, c[:,0], d1, auxslices)
    if response > 1:
        d1 += jx
    d1 = lib.dot(d1, linv.T)
    v = lib.dot(d1, d1.T)
    if response == 1:
        v1 = lib.dot(lib.dot(jx, linv.T), d1.T) * .5
        v += v1 + v1.T
    ej += v.reshape(natm,3,natm,3).transpose(0,2,1,3)
    if not with_k:
        return ej, ek

    if response:
        # For the functions P on one atom, dw is the derivative of b - J c
        # due to P. jl are the other contributions of J^x.
        for x in range(3):
            dw[x] = lib.dot(int2c_ip1[x], c[:,1:]) - dw[x]
            int2c_ip1[x] = lib.dot(int2c_ip1[x], linv.T)
        jl = int2c_ip1
    # The metric is diagonal after the transformation with linv
    ncomp = natm*3 * (ncol-1) * (4 if response == 1 else 3)
    blksize = _aux_blksize(max_memory, ncomp, minblk=1)
    for p0, p1 in lib.prange(0, naux, blksize):
        nk = p1 - p0
        bx = np.zeros((natm,3,nk,ncol-1))
        jx = np.zeros_like(bx) if response == 1 else bx
        for ia in range(natm):
            i0, i1 = aoslices[ia,2:]
            q0, q1 = auxslices[ia,2:]
            if i1 > i0:
                v = [lib.einsum('pxim,in->xpmn', h1[f'{k}/{ia}'][p0:p1], c0[i0:i1])
                     for k, c0 in enumerate(pairs.mocc)]
                v = pairs.pack([x.reshape(3*nk,*x.shape[2:]) for x in v])
                bx[ia] = -2 * v.reshape(3,nk,ncol-1)
            if response and q1 > q0:
                for x in range(3):
                    jx[ia,x] += lib.dot(linv[p0:p1,q0:q1], dw[x,q0:q1])
                    jx[ia,x] += lib.dot(jl[x,q0:q1,p0:p1].T, c[q0:q1,1:])
        bx = bx.reshape(natm*3,-1)
        v = lib.dot(bx, bx.T)
        if response == 1:
            v1 = lib.dot(jx.reshape(natm*3,-1), bx.T) * .5
            v += v1 + v1.T
        ek += v.reshape(natm,3,natm,3).transpose(0,2,1,3)
        bx = jx = None
    return ej, ek

def _inv_sqrt_metric(int2c, lindep=LINEAR_DEP_THRESHOLD):
    '''X such that (P|Q)^-1 = X^T X'''
    try:
        low = scipy.linalg.cholesky(int2c, lower=True)
        return scipy.linalg.solve_triangular(
            low, np.eye(len(low), order='F'), lower=True, overwrite_b=True)
    except scipy.linalg.LinAlgError:
        w, v = scipy.linalg.eigh(int2c)
        # Keep the shape. The rows of the discarded vectors are zero
        w[w <= lindep] = np.inf
        return np.asarray((v * w**-.5).T, order='C')

def _aux_response(int2c_ip1, c, bx, auxslices):
    '''Contributions of the auxiliary functions to d^x - J^x c.

    bx, in the shape (natm*3,naux), are the derivatives of d with respect to
    the orbital basis. Their sum over all atoms and the derivatives with
    respect to the auxiliary basis cancel out.
    '''
    naux = len(c)
    natm = len(auxslices)
    jx = np.empty((natm,3,naux))
    for ia, (p0, p1) in enumerate(auxslices[:,2:]):
        jx[ia] = np.einsum('xqp,q->xp', int2c_ip1[:,p0:p1], c[p0:p1])
    v = int2c_ip1.dot(c)
    v -= bx.reshape(natm,3,naux).sum(axis=0)
    for ia, (p0, p1) in enumerate(auxslices[:,2:]):
        jx[ia,:,p0:p1] += v[:,p0:p1]
    return jx.reshape(natm*3,naux)

class _OccPairs:
    '''Contractions of (P|ij) with the density matrix (column 0) and with the
    pairs of occupied orbitals'''
    def __init__(self, mocc, with_k=True):
        self.dm0 = sum(lib.dot(x, x.T) for x in mocc)
        # UHF may not have any beta electrons
        self.mocc = [x for x in mocc if x.shape[1] > 0] if with_k else []
        self.ncol = 1 + sum(x.shape[1]*(x.shape[1]+1)//2 for x in self.mocc)

    def contract(self, int3c, i0, i1):
        '''int3c is C-contiguous (naux,nao,i1-i0). For the pairs of orbitals,
        returns the symmetric part'''
        naux, nao, ni = int3c.shape
        out = np.empty((naux,self.ncol))
        out[:,0] = int3c.reshape(naux,-1).dot(self.dm0[:,i0:i1].ravel())
        if self.mocc:
            v = [lib.einsum('pji,jm->pim', int3c, x) for x in self.mocc]
            out[:,1:] = self.pack([lib.einsum('pim,in->pmn', h, x[i0:i1])
                                   for h, x in zip(v, self.mocc)])
        return out

    def pack(self, vs):
        '''Symmetric part of the pairs of orbitals. The dot product of two
        packed vectors runs over all pairs.'''
        out = []
        for v in vs:
            diag = np.arange(v.shape[1])
            v = lib.pack_tril(lib.hermi_sum(v, axes=(0,2,1)))
            v *= .5**.5
            v[:,diag*(diag+1)//2+diag] *= .5**.5
            out.append(v)
        return np.hstack(out)

    def back_transform(self, c, i0, i1):
        '''\\sum_mn C_jm c_Pmn C_in, summed over the items of mocc'''
        out = 0
        col = 1
        for mocc in self.mocc:
            nocc = mocc.shape[1]
            npair = nocc*(nocc+1)//2
            v = c[:,col:col+npair] * .5**.5
            diag = np.arange(nocc)
            v[:,diag*(diag+1)//2+diag] *= 2**.5
            v = lib.einsum('pmn,in->pmi', lib.unpack_tril(v), mocc[i0:i1])
            out = out + lib.einsum('pmi,jm->pji', v, mocc)
            col += npair
        return out

def _gen_vj_vk(hessobj, mocc, atmlst=None, with_k=True):
    '''First order derivatives of the J and K matrices with frozen orbitals.

    mocc is the same list as in _get_ej_ek. Yields (atom_id, vj, vks) for each
    atom, vks has one matrix for each item of mocc.
    '''
    mol = hessobj.mol
    natm = mol.natm
    nbas = mol.nbas
    nao = mol.nao
    if atmlst is None:
        atmlst = range(natm)
    auxmol = _make_auxmol(hessobj.base.with_df, mol)
    naux = auxmol.nao
    aux_loc = auxmol.ao_loc
    aoslices = mol.aoslice_by_atom()
    auxslices = auxmol.aoslice_by_atom()
    max_memory = hessobj.max_memory
    response = hessobj.auxbasis_response
    dm0 = sum(lib.dot(x, x.T) for x in mocc)
    nvk = len(mocc)
    # UHF may not have any beta electrons
    occ_ids = [i for i in range(nvk) if with_k and mocc[i].shape[1] > 0]
    mocc = [mocc[i] for i in occ_ids]

    # J^-1 (P|ij) D_ij and J^-1 (P|ij) C_jo
    get_int3c = _int3c_wrapper(mol, auxmol, 'int3c2e', 's1')
    solve_j2c = _gen_metric_solver(auxmol.intor('int2c2e', aosym='s1'))
    cj = np.zeros(naux)
    ck = [np.empty((naux,nao,x.shape[1])) for x in mocc]
    for ia in range(natm):
        i0, i1 = aoslices[ia,2:]
        for shls_slice, p0, p1 in _aux_blocks(mol, auxmol, aoslices[ia], max_memory, 3):
            int3c = get_int3c(shls_slice).T
            cj[p0:p1] += int3c.reshape(p1-p0,-1).dot(dm0[:,i0:i1].ravel())
            for x, v in zip(mocc, ck):
                v[p0:p1,i0:i1] = lib.einsum('pji,jm->pim', int3c, x)
            int3c = None
        for v in ck:
            v1 = np.array(v[:,i0:i1].reshape(naux,(i1-i0)*v.shape[2]), order='F')
            if v1.size > 0:
                v[:,i0:i1] = solve_j2c(v1).reshape(naux,i1-i0,v.shape[2])
            v1 = None
    cj = solve_j2c(cj)

    # Derivatives of d_P = (P|ij) D_ij and (nabla i j|P) c_P
    get_ip1 = _int3c_wrapper(mol, auxmol, 'int3c2e_ip1', 's1')
    bx = np.zeros((natm*3,naux))
    vj_ip1 = np.zeros((3,nao,nao))
    for ia in range(natm):
        i0, i1 = aoslices[ia,2:]
        for shls_slice, p0, p1 in _aux_blocks(mol, auxmol, aoslices[ia], max_memory, 5):
            int3c = get_ip1(shls_slice).transpose(0,3,2,1)
            v = int3c.reshape(3*(p1-p0),-1).dot(dm0[:,i0:i1].ravel())
            bx[ia*3:ia*3+3,p0:p1] = -2 * v.reshape(3,p1-p0)
            for x in range(3):
                v = cj[p0:p1].dot(int3c[x].reshape(p1-p0,-1))
                vj_ip1[x,i0:i1] += v.reshape(nao,i1-i0).T
            int3c = None
    if response:
        int2c_ip1 = auxmol.intor('int2c2e_ip1', aosym='s1')
        bx += _aux_response(int2c_ip1, cj, bx, auxslices)
    cx = solve_j2c(np.array(bx.T, order='F')).T

    get_int3c_s2 = _int3c_wrapper(mol, auxmol, 'int3c2e', 's2ij')
    get_ip2 = _int3c_wrapper(mol, auxmol, 'int3c2e_ip2', 's1')
    nao_pair = nao*(nao+1)//2
    atmlst = list(atmlst)
    # The integrals are computed again for each group of atoms
    natm_blk = _aux_blksize(max_memory, nao_pair*6, max_blk=natm, minblk=4)
    for a0, a1 in lib.prange(0, len(atmlst), natm_blk):
        # (ij|P) J^-1 (d^x - J^x c)
        cx_blk = np.vstack([cx[ia*3:ia*3+3] for ia in atmlst[a0:a1]])
        vj_blk = np.zeros((len(cx_blk),nao_pair))
        blksize = _aux_blksize(max_memory, nao_pair*2)
        for k0, k1, nk in ao2mo.outcore.balance_partition(aux_loc, blksize):
            int3c = get_int3c_s2((0,nbas,0,nbas,k0,k1))
            lib.dot(cx_blk[:,aux_loc[k0]:aux_loc[k1]], int3c.T, 1, vj_blk, 1)
            int3c = None

        for i, ia in enumerate(atmlst[a0:a1]):
            i0, i1 = aoslices[ia,2:]
            vj1 = np.zeros((3,nao,nao))
            vj1[:,i0:i1] = -vj_ip1[:,i0:i1]
            vk1 = np.zeros((nvk,3,nao,nao))
            if mocc:
                for shls_slice, p0, p1 in _aux_blocks(mol, auxmol, aoslices[ia], max_memory, 7):
                    int3c = get_ip1(shls_slice).transpose(0,3,2,1)
                    for x, c, vk in zip(mocc, ck, [vk1[k] for k in occ_ids]):
                        v = lib.einsum('xpji,jm->xpim', int3c, x)
                        vk[:,i0:i1] -= lib.einsum('xpim,plm->xil', v, c[p0:p1])
                        v = lib.einsum('plm,im->pli', c[p0:p1], x[i0:i1])
                        vk -= lib.einsum('xpji,pli->xjl', int3c, v)
                    int3c = v = None

            k0, k1 = auxslices[ia,:2]
            if response and k1 > k0:
                blksize = _aux_blksize(max_memory, nao**2*(7 if mocc else 4))
                for k0, k1, nk in ao2mo.outcore.balance_partition(aux_loc, blksize, k0, k1):
                    p0, p1 = aux_loc[k0], aux_loc[k1]
                    int3c = get_ip2((0,nbas,0,nbas,k0,k1)).transpose(0,3,2,1)
                    for x in range(3):
                        v = cj[p0:p1].dot(int3c[x].reshape(p1-p0,-1))
                        vj1[x] -= .5 * v.reshape(nao,nao)
                    for x, c, vk in zip(mocc, ck, [vk1[k] for k in occ_ids]):
                        v = lib.einsum('xpq,qim->xpim', int2c_ip1[:,p0:p1], c)
                        v -= lib.einsum('xpji,jm->xpim', int3c, x)
                        vk += lib.einsum('xpim,plm->xil', v, c[p0:p1])
                    int3c = v = None

            vj1 = vj1 + vj1.transpose(0,2,1)
            vj1 += lib.unpack_tril(vj_blk[i*3:i*3+3])
            if mocc:
                vk1 = vk1 + vk1.transpose(0,1,3,2)
            yield ia, vj1, vk1

def _sum_by_atom(v, slices):
    '''Sum the last axis over the basis functions of each atom'''
    return np.stack([v[...,p0:p1].sum(axis=-1) for p0, p1 in slices[:,2:]], axis=-1)

def _aux_blocks(mol, auxmol, aoslice, max_memory, ncomp):
    '''Loop over the blocks of auxiliary functions for the integrals (ij|P),
    where i runs over the functions of one atom. ncomp is the number of arrays
    with the size of (ij|P) which are in memory at the same time.'''
    shl0, shl1, i0, i1 = aoslice
    if i0 == i1:  # atoms without basis functions
        return
    aux_loc = auxmol.ao_loc
    blksize = _aux_blksize(max_memory, (i1-i0)*mol.nao*ncomp)
    for k0, k1, nk in ao2mo.outcore.balance_partition(aux_loc, blksize):
        yield (shl0, shl1, 0, mol.nbas, k0, k1), aux_loc[k0], aux_loc[k1]

def _aux_blksize(max_memory, size, max_blk=240, minblk=16):
    '''Number of auxiliary functions (or atoms) in a block, if an array of the
    given size is needed for each of them'''
    # Tiny blocks are slow. Use some memory even if max_memory is exhausted
    mem = max(400, max_memory*.8 - lib.current_memory()[0])
    return max(minblk, min(max_blk, int(mem*1e6/8/size)))

def make_h1(hessobj, mo_coeff, mo_occ, chkfile=None, atmlst=None, verbose=None):
    mol = hessobj.mol
    h1ao = [None] * mol.natm
    for ia, h1, vj1, vk1 in _gen_jk(hessobj, mo_coeff, mo_occ, chkfile,
                                    atmlst, verbose, True):
        h1 += vj1 - vk1 * .5
        h1ao[ia] = h1
    return h1ao

def _gen_jk(hessobj, mo_coeff, mo_occ, chkfile=None, atmlst=None,
            verbose=None, with_k=True):
    mocc = mo_coeff[:,mo_occ>0]
    mocc_2 = np.einsum('pi,i->pi', mocc, mo_occ[mo_occ>0]**.5)
    hcore_deriv = hessobj.base.nuc_grad_method().hcore_generator(hessobj.mol)
    for ia, vj1, vk1 in _gen_vj_vk(hessobj, [mocc_2], atmlst, with_k):
        yield ia, hcore_deriv(ia), vj1, vk1[0]


class Hessian(rhf_hess.Hessian):
    '''Non-relativistic restricted Hartree-Fock hessian'''

    _keys = {'auxbasis_response',}

    def __init__(self, mf):
        rhf_hess.Hessian.__init__(self, mf)

    auxbasis_response = 2
    partial_hess_elec = partial_hess_elec
    make_h1 = make_h1

#TODO: Insert into DF class
