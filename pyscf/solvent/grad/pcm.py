#!/usr/bin/env python
# Copyright 2014-2023 The PySCF Developers. All Rights Reserved.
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
# Author: Xiaojie Wu <wxj6000@gmail.com>
#

'''
Gradient of PCM family solvent models, copied from GPU4PySCF with modifications
'''

import numpy
from scipy.special import erf
from pyscf import lib
from pyscf.lib import logger
from pyscf import gto, df
from pyscf.solvent.pcm import PI, switch_h, PCM
from pyscf.grad import rhf as rhf_grad

def grad_switch_h(x):
    ''' first derivative of h(x)'''
    dy = 30.0*x**2 - 60.0*x**3 + 30.0*x**4
    dy[x<0] = 0.0
    dy[x>1] = 0.0
    return dy

def get_dF_dA(surface, surface_discretization_method = "SWIG"):
    '''
    J. Chem. Phys. 133, 244111 (2010), Appendix C
    '''

    atom_coords = surface['atom_coords']
    grid_coords = surface['grid_coords']
    switch_fun  = surface['switch_fun']
    area        = surface['area']
    if surface_discretization_method.upper() == "SWIG":
        R_in_J = surface['R_in_J']
        R_sw_J = surface['R_sw_J']
    elif surface_discretization_method.upper() == "ISWIG":
        charge_exp = surface['charge_exp']
        R_J = surface['R_J']

    ngrids = grid_coords.shape[0]
    natom = atom_coords.shape[0]
    dF = numpy.zeros([ngrids, natom, 3])
    dA = numpy.zeros([ngrids, natom, 3])

    for ia in range(natom):
        p0,p1 = surface['gslice_by_atom'][ia]
        coords = grid_coords[p0:p1]
        ri_rJ = numpy.expand_dims(coords, axis=1) - atom_coords
        riJ = numpy.linalg.norm(ri_rJ, axis=-1)
        ri_rJ[:,ia,:] = 0.0

        if surface_discretization_method.upper() == "SWIG":
            diJ = (riJ - R_in_J) / R_sw_J
            diJ[:,ia] = 1.0
            diJ[diJ < 1e-8] = 0.0
            ri_rJ[diJ < 1e-8] = 0.0

            fiJ = switch_h(diJ)
            dfiJ = grad_switch_h(diJ) / (fiJ * riJ * R_sw_J)
            dfiJ = numpy.expand_dims(dfiJ, axis=-1) * ri_rJ
        elif surface_discretization_method.upper() == "ISWIG":
            xi = charge_exp[p0:p1]
            erf_input_p = xi[:, None] * (R_J[None, :] + riJ)
            erf_input_m = xi[:, None] * (R_J[None, :] - riJ)
            fiJ = 1 - 0.5 * (erf(erf_input_m) + erf(erf_input_p))
            fiJ[:,ia] = 1.0

            dfiJ = 1/numpy.sqrt(numpy.pi) * xi[:, None] * \
                   (numpy.exp(-erf_input_m**2) - numpy.exp(-erf_input_p**2)) / (fiJ * riJ)
            dfiJ = numpy.expand_dims(dfiJ, axis=-1) * ri_rJ

            dfiJ[:, ia, :] = -numpy.sum(dfiJ, axis=1) # Translation invariance for diagonal terms
        else:
            raise NotImplementedError(f"surface_discretization_method = {surface_discretization_method} not recognized")

        Fi = switch_fun[p0:p1]
        Ai = area[p0:p1]

        # grids response
        Fi = numpy.expand_dims(Fi, axis=-1)
        Ai = numpy.expand_dims(Ai, axis=-1)
        dFi_grid = numpy.sum(dfiJ, axis=1)

        dF[p0:p1,ia,:] += Fi * dFi_grid
        dA[p0:p1,ia,:] += Ai * dFi_grid

        # atom response
        Fi = numpy.expand_dims(Fi, axis=-2)
        Ai = numpy.expand_dims(Ai, axis=-2)
        dF[p0:p1,:,:] -= Fi * dfiJ
        dA[p0:p1,:,:] -= Ai * dfiJ

    return dF, dA

def get_dD_dS(surface, dF, with_S=True, with_D=False):
    '''
    derivative of D and S w.r.t grids, partial_i D_ij = -partial_j D_ij
    S is symmetric, D is not
    '''
    grid_coords = surface['grid_coords']
    exponents   = surface['charge_exp']
    norm_vec    = surface['norm_vec']
    switch_fun  = surface['switch_fun']

    xi_i, xi_j = numpy.meshgrid(exponents, exponents, indexing='ij')
    xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5
    ri_rj = numpy.expand_dims(grid_coords, axis=1) - grid_coords
    rij = numpy.linalg.norm(ri_rj, axis=-1)
    xi_r_ij = xi_ij * rij
    numpy.fill_diagonal(rij, 1)

    dS_dr = -(erf(xi_r_ij) - 2.0*xi_r_ij/PI**0.5*numpy.exp(-xi_r_ij**2))/rij**2
    numpy.fill_diagonal(dS_dr, 0)

    dS_dr= numpy.expand_dims(dS_dr, axis=-1)
    drij = ri_rj/numpy.expand_dims(rij, axis=-1)
    dS = dS_dr * drij

    dD = None
    if with_D:
        nj_rij = numpy.sum(ri_rj * norm_vec, axis=-1)
        dD_dri = 4.0*xi_r_ij**2 * xi_ij / PI**0.5 * numpy.exp(-xi_r_ij**2) * nj_rij / rij**3
        numpy.fill_diagonal(dD_dri, 0.0)

        rij = numpy.expand_dims(rij, axis=-1)
        nj_rij = numpy.expand_dims(nj_rij, axis=-1)
        nj = numpy.expand_dims(norm_vec, axis=0)
        dD_dri = numpy.expand_dims(dD_dri, axis=-1)

        dD = dD_dri * drij + dS_dr * (-nj/rij + 3.0*nj_rij/rij**2 * drij)

    dSii_dF = -exponents * (2.0/PI)**0.5 / switch_fun**2
    dSii = numpy.expand_dims(dSii_dF, axis=(1,2)) * dF

    return dD, dS, dSii

def _get_dSii(surface, dF):
    '''Diagonal derivative of S w.r.t. switching function.'''
    exponents  = surface['charge_exp']
    switch_fun = surface['switch_fun']
    dSii_dF = -exponents * (2.0/PI)**0.5 / switch_fun**2
    return numpy.expand_dims(dSii_dF, axis=(1,2)) * dF

def _dSdD_row_chunk(surface, p0, p1, with_D=False):
    '''Compute rows [p0:p1] of dS (and optionally dD) without full N×N arrays.

    Returns dS_chunk of shape (p1-p0, ngrids, 3) and optionally dD_chunk.
    '''
    grid_coords = surface['grid_coords']
    exponents   = surface['charge_exp']
    ngrids = grid_coords.shape[0]
    blk = p1 - p0

    xi_i = exponents[p0:p1, None]
    xi_j = exponents[None, :]
    xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5

    ri_rj = grid_coords[p0:p1, None, :] - grid_coords[None, :, :]
    rij = numpy.linalg.norm(ri_rj, axis=-1)
    xi_r_ij = xi_ij * rij

    diag_local = numpy.arange(p0, min(p1, ngrids)) - p0
    diag_global = numpy.arange(p0, min(p1, ngrids))
    rij[diag_local, diag_global] = 1.0

    dS_dr = -(erf(xi_r_ij) - 2.0*xi_r_ij/PI**0.5*numpy.exp(-xi_r_ij**2))/rij**2
    dS_dr[diag_local, diag_global] = 0.0

    drij = ri_rj / rij[:, :, None]
    dS_chunk = dS_dr[:, :, None] * drij

    dD_chunk = None
    if with_D:
        norm_vec = surface['norm_vec']
        nj_rij = numpy.sum(ri_rj * norm_vec[None, :, :], axis=-1)
        del ri_rj

        dD_dri = (4.0*xi_r_ij**2 * xi_ij / PI**0.5
                  * numpy.exp(-xi_r_ij**2) * nj_rij / rij**3)
        dD_dri[diag_local, diag_global] = 0.0
        del xi_ij, xi_r_ij

        # Column-by-column to avoid (blk, N, 3) temporaries at peak
        factor = 3.0 * dS_dr * nj_rij / (rij * rij)
        dS_dr_over_rij = dS_dr / rij
        del nj_rij, dS_dr, rij
        dD_chunk = numpy.empty((blk, ngrids, 3))
        for ix in range(3):
            dD_chunk[:, :, ix] = (dD_dri * drij[:, :, ix]
                                  + factor * drij[:, :, ix]
                                  - dS_dr_over_rij * norm_vec[:, ix])
        del dD_dri, factor, dS_dr_over_rij, drij
    else:
        del ri_rj, xi_ij, xi_r_ij, drij, dS_dr, rij

    return dS_chunk, dD_chunk

def _contract_dSdD_rows(surface, contractions_S, contractions_D,
                        contractions_DT, gridslice, max_memory):
    '''Compute dS/dD contractions row-by-row to avoid O(N^2) peak memory.

    Each contraction in contractions_S and contractions_D is (a, b) for:
        result[j,x] = 0.5*a[j]*sum_i dM[j,i,x]*b[i]
                     - 0.5*b[j]*sum_i a[i]*dM[i,j,x]
    summed per atom via gridslice.

    Each contraction in contractions_DT is (a, b) for the -dD^T pattern:
        result[j,x] = -0.5*a[j]*sum_i dD[i,j,x]*b[i]
                     + 0.5*b[j]*sum_i a[i]*dD[j,i,x]
    summed per atom.
    '''
    ngrids = surface['grid_coords'].shape[0]
    with_D = len(contractions_D) > 0 or len(contractions_DT) > 0

    if ngrids == 0:
        n_S = len(contractions_S)
        n_D = len(contractions_D)
        n_DT = len(contractions_DT)
        natm = len(gridslice)
        z = numpy.zeros((natm, 3))
        return [z.copy() for _ in range(n_S)], \
               [z.copy() for _ in range(n_D)], \
               [z.copy() for _ in range(n_DT)]

    # Peak concurrent arrays in _dSdD_row_chunk, in units of chunk*ngrids*8:
    #   without D: xi_ij(1) + ri_rj(3) + rij(1) + xi_r_ij(1) + dS_dr(1) +
    #              drij(3) + dS_chunk(3) + expression temps(~2) = ~15
    #   with D:    above plus nj_rij(1) + dD_dri(1) + factor(1) +
    #              dS_dr_over_rij(1) + dD_chunk(3) + temps(~2) = ~20
    _PEAK_ARRAYS_S = 15
    _PEAK_ARRAYS_SD = 20
    peak_arrays = _PEAK_ARRAYS_SD if with_D else _PEAK_ARRAYS_S
    bytes_per_row = ngrids * 8 * peak_arrays
    chunk_size = max(1, int(max(0, max_memory) * 1e6 / max(bytes_per_row, 1)))
    chunk_size = min(chunk_size, ngrids)

    n_S = len(contractions_S)
    n_D = len(contractions_D)
    n_DT = len(contractions_DT)
    natm = len(gridslice)

    row_S = [numpy.zeros((ngrids, 3)) for _ in range(n_S)]
    col_S = [numpy.zeros((ngrids, 3)) for _ in range(n_S)]
    row_D = [numpy.zeros((ngrids, 3)) for _ in range(n_D)]
    col_D = [numpy.zeros((ngrids, 3)) for _ in range(n_D)]
    row_DT = [numpy.zeros((ngrids, 3)) for _ in range(n_DT)]
    col_DT = [numpy.zeros((ngrids, 3)) for _ in range(n_DT)]

    for p0 in range(0, ngrids, chunk_size):
        p1 = min(p0 + chunk_size, ngrids)
        dS_chunk, dD_chunk = _dSdD_row_chunk(surface, p0, p1, with_D=with_D)

        for k, (a, b) in enumerate(contractions_S):
            Mb = numpy.einsum('ijx,j->ix', dS_chunk, b)
            row_S[k][p0:p1] += a[p0:p1, None] * Mb
            aM = numpy.einsum('i,ijx->jx', a[p0:p1], dS_chunk)
            col_S[k] += aM * b[:, None]
        del dS_chunk

        for k, (a, b) in enumerate(contractions_D):
            Mb = numpy.einsum('ijx,j->ix', dD_chunk, b)
            row_D[k][p0:p1] += a[p0:p1, None] * Mb
            aM = numpy.einsum('i,ijx->jx', a[p0:p1], dD_chunk)
            col_D[k] += aM * b[:, None]

        for k, (a, b) in enumerate(contractions_DT):
            col_sum = numpy.einsum('j,jix->ix', b[p0:p1], dD_chunk)
            col_DT[k] -= a[:, None] * col_sum
            row_sum = numpy.einsum('jix,i->jx', dD_chunk, a)
            row_DT[k][p0:p1] += b[p0:p1, None] * row_sum
        del dD_chunk

    def _sum_to_atoms(row_arr, col_arr, sign_col=-1):
        de = 0.5 * row_arr + sign_col * 0.5 * col_arr
        return numpy.asarray(
            [numpy.sum(de[p0:p1], axis=0) for p0, p1 in gridslice])

    results_S = [_sum_to_atoms(row_S[k], col_S[k]) for k in range(n_S)]
    results_D = [_sum_to_atoms(row_D[k], col_D[k]) for k in range(n_D)]
    results_DT = [_sum_to_atoms(col_DT[k], row_DT[k], sign_col=1)
                  for k in range(n_DT)]

    return results_S, results_D, results_DT

def grad_nuc(pcmobj, dm, q_sym = None):
    mol = pcmobj.mol
    log = logger.new_logger(mol, mol.verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    if not pcmobj._intermediates:
        pcmobj.build()
    dm_cache = pcmobj._intermediates.get('dm', None)
    if dm_cache is not None and numpy.linalg.norm(dm_cache - dm) < 1e-10:
        pass
    else:
        pcmobj._get_vind(dm)

    mol = pcmobj.mol
    if q_sym is None:
        q_sym = pcmobj._intermediates['q_sym']
    gridslice    = pcmobj.surface['gslice_by_atom']
    grid_coords  = pcmobj.surface['grid_coords']
    exponents    = pcmobj.surface['charge_exp']

    atom_coords = mol.atom_coords(unit='B')
    atom_charges = numpy.asarray(mol.atom_charges(), dtype=numpy.float64)
    fakemol_nuc = gto.fakemol_for_charges(atom_coords)
    fakemol = gto.fakemol_for_charges(grid_coords, expnt=exponents**2)

    int2c2e_ip1 = mol._add_suffix('int2c2e_ip1')

    v_ng_ip1 = gto.mole.intor_cross(int2c2e_ip1, fakemol_nuc, fakemol)

    dv_g = numpy.einsum('g,xng->nx', q_sym, v_ng_ip1)
    de = -numpy.einsum('nx,n->nx', dv_g, atom_charges)

    v_ng_ip1 = gto.mole.intor_cross(int2c2e_ip1, fakemol, fakemol_nuc)

    dv_g = numpy.einsum('n,xgn->gx', atom_charges, v_ng_ip1)
    dv_g = numpy.einsum('gx,g->gx', dv_g, q_sym)

    de -= numpy.asarray([numpy.sum(dv_g[p0:p1], axis=0) for p0,p1 in gridslice])
    t1 = log.timer_debug1('grad nuc', *t1)
    return de

def grad_qv(pcmobj, dm, q_sym = None):
    '''
    contributions due to integrals
    '''
    if not pcmobj._intermediates:
        pcmobj.build()
    dm_cache = pcmobj._intermediates.get('dm', None)
    if dm_cache is not None and numpy.linalg.norm(dm_cache - dm) < 1e-10:
        pass
    else:
        pcmobj._get_vind(dm)
    mol = pcmobj.mol
    nao = mol.nao
    log = logger.new_logger(mol, mol.verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    gridslice    = pcmobj.surface['gslice_by_atom']
    if q_sym is None:
        q_sym = pcmobj._intermediates['q_sym']
    grid_coords  = pcmobj.surface['grid_coords']
    exponents    = pcmobj.surface['charge_exp']

    max_memory = pcmobj.max_memory - lib.current_memory()[0]
    blksize = int(max(max_memory*.9e6/8/nao**2/3, 8))
    ngrids = q_sym.shape[0]
    int3c2e_ip1 = mol._add_suffix('int3c2e_ip1')
    cintopt = gto.moleintor.make_cintopt(mol._atm, mol._bas, mol._env, int3c2e_ip1)
    dvj = numpy.zeros([3,nao])
    for p0, p1 in lib.prange(0, ngrids, blksize):
        fakemol = gto.fakemol_for_charges(grid_coords[p0:p1], expnt=exponents[p0:p1]**2)
        fakemol.cart = mol.cart
        v_nj = df.incore.aux_e2(mol, fakemol, intor=int3c2e_ip1, aosym='s1', cintopt=cintopt)
        dvj += numpy.einsum('xijk,ij,k->xi', v_nj, dm, q_sym[p0:p1])
        # Free up v_nj to stay within mem limits
        del v_nj

    int3c2e_ip2 = mol._add_suffix('int3c2e_ip2')
    cintopt = gto.moleintor.make_cintopt(mol._atm, mol._bas, mol._env, int3c2e_ip2)
    dq = numpy.empty([3,ngrids])
    for p0, p1 in lib.prange(0, ngrids, blksize):
        fakemol = gto.fakemol_for_charges(grid_coords[p0:p1], expnt=exponents[p0:p1]**2)
        fakemol.cart = mol.cart
        q_nj = df.incore.aux_e2(mol, fakemol, intor=int3c2e_ip2, aosym='s1', cintopt=cintopt)
        dq[:,p0:p1] = numpy.einsum('xijk,ij,k->xk', q_nj, dm, q_sym[p0:p1])
        # Free up q_nj to stay within mem limits
        del q_nj

    aoslice = mol.aoslice_by_atom()
    dq = numpy.asarray([numpy.sum(dq[:,p0:p1], axis=1) for p0,p1 in gridslice])
    dvj= 2.0 * numpy.asarray([numpy.sum(dvj[:,p0:p1], axis=1) for p0,p1 in aoslice[:,2:]])
    de = dq + dvj
    t1 = log.timer_debug1('grad qv', *t1)
    return de


def grad_solver(pcmobj, dm):
    '''
    dE = 0.5*v* d(K^-1 R) *v + q*dv
    v^T* d(K^-1 R)v = v^T*K^-1(dR - dK K^-1R)v = v^T K^-1(dR - dK q)
    '''
    mol = pcmobj.mol
    log = logger.new_logger(mol, mol.verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    if not pcmobj._intermediates:
        pcmobj.build()
    dm_cache = pcmobj._intermediates.get('dm', None)
    if dm_cache is not None and numpy.linalg.norm(dm_cache - dm) < 1e-10:
        pass
    else:
        pcmobj._get_vind(dm)

    gridslice    = pcmobj.surface['gslice_by_atom']
    v_grids      = pcmobj._intermediates['v_grids']
    A            = pcmobj._intermediates['A']
    D            = pcmobj._intermediates['D']
    S            = pcmobj._intermediates['S']
    K            = pcmobj._intermediates['K']
    q            = pcmobj._intermediates['q']

    vK_1 = numpy.linalg.solve(K.T, v_grids)

    dF, dA = get_dF_dA(pcmobj.surface, pcmobj.surface_discretization_method)
    dSii = _get_dSii(pcmobj.surface, dF)
    dSii_t = dSii.transpose([2,0,1])
    dA_t = dA.transpose([2,0,1])

    if pcmobj.method.upper() in ['IEF-PCM', 'IEFPCM', 'SS(V)PE']:
        DA = D*A

    max_memory = pcmobj.max_memory - lib.current_memory()[0]
    epsilon = pcmobj.eps

    de = numpy.zeros([pcmobj.mol.natm,3])
    if pcmobj.method.upper() in ['C-PCM', 'CPCM', 'COSMO']:
        results_S, _, _ = _contract_dSdD_rows(
            pcmobj.surface,
            contractions_S=[(vK_1, q)],
            contractions_D=[],
            contractions_DT=[],
            gridslice=gridslice,
            max_memory=max_memory)
        de -= results_S[0]
        de -= 0.5*numpy.einsum('i,xij->jx', vK_1*q, dSii_t)

    elif pcmobj.method.upper() in ['IEF-PCM', 'IEFPCM']:
        f_epsilon = (epsilon - 1.0)/(epsilon + 1.0)
        fac = f_epsilon/(2.0*PI)

        Av = A*v_grids
        vK_1_DA = numpy.dot(vK_1, DA)
        Sq = numpy.dot(S, q)
        ASq = A * Sq

        results_S, results_D, _ = _contract_dSdD_rows(
            pcmobj.surface,
            contractions_S=[(vK_1, q), (vK_1_DA, q)],
            contractions_D=[(vK_1, Av), (vK_1, ASq)],
            contractions_DT=[],
            gridslice=gridslice,
            max_memory=max_memory)

        de_dR = fac * results_D[0]
        vK_1_D = vK_1.dot(D)
        vK_1_Dv = vK_1_D * v_grids
        de_dR += 0.5*fac * numpy.einsum('j,xjn->nx', vK_1_Dv, dA_t)

        de_dS0 = results_S[0]
        de_dS0 += 0.5*numpy.einsum('i,xin->nx', vK_1*q, dSii_t)

        de_dS1 = results_S[1]
        de_dS1 += 0.5*numpy.einsum('j,xjn->nx', vK_1_DA*q, dSii_t)

        de_dD = results_D[1]
        de_dA = 0.5*numpy.einsum('j,xjn->nx', vK_1_D*Sq, dA_t)

        de_dK = de_dS0 - fac * (de_dD + de_dA + de_dS1)
        de += de_dR - de_dK

    elif pcmobj.method.upper() in ['SS(V)PE']:
        f_epsilon = (epsilon - 1.0)/(epsilon + 1.0)
        fac_R = f_epsilon/(2.0*PI)

        Av = A*v_grids
        vK_1_DA = numpy.dot(vK_1, DA)
        Sq = numpy.dot(S, q)
        ASq = A * Sq
        DT_q = numpy.dot(D.T, q)
        ADT_q = A * DT_q
        vK_1_S = numpy.dot(vK_1, S)
        vK_1_SA = vK_1_S * A

        results_S, results_D, results_DT = _contract_dSdD_rows(
            pcmobj.surface,
            contractions_S=[(vK_1, q), (vK_1_DA, q), (vK_1, ADT_q)],
            contractions_D=[(vK_1, Av), (vK_1, ASq)],
            contractions_DT=[(vK_1_SA, q)],
            gridslice=gridslice,
            max_memory=max_memory)

        de_dR = fac_R * results_D[0]
        vK_1_D = vK_1.dot(D)
        vK_1_Dv = vK_1_D * v_grids
        de_dR += 0.5*fac_R * numpy.einsum('j,xjn->nx', vK_1_Dv, dA_t)

        de_dS0 = results_S[0]
        de_dS0 += 0.5*numpy.einsum('i,xin->nx', vK_1*q, dSii_t)

        de_dS1 = results_S[1]
        de_dS1 += 0.5*numpy.einsum('j,xjn->nx', vK_1_DA*q, dSii_t)

        de_dS1_T = results_S[2]
        de_dS1_T += 0.5*numpy.einsum('j,xjn->nx', vK_1*ADT_q, dSii_t)

        de_dD = results_D[1]
        de_dD_T = results_DT[0]

        de_dA = 0.5*numpy.einsum('j,xjn->nx', vK_1_D*Sq, dA_t)
        de_dA_T = 0.5*numpy.einsum('j,xjn->nx', vK_1_S*DT_q, dA_t)

        fac_K = f_epsilon/(4.0*PI)
        de_dK = de_dS0 - fac_K * (de_dD + de_dA + de_dS1 + de_dD_T + de_dA_T + de_dS1_T)
        de += de_dR - de_dK

    else:
        raise RuntimeError(f"Unknown implicit solvent model: {pcmobj.method}")
    t1 = log.timer_debug1('grad solver', *t1)
    return de

def make_grad_object(base_method):
    '''Create nuclear gradients object with solvent contributions for the given
    solvent-attached method based on its gradients method in vacuum
    '''
    from pyscf.solvent._attach_solvent import _Solvation
    if isinstance(base_method, rhf_grad.GradientsBase):
        # For backward compatibility. The input argument is a gradient object in
        # previous implementations.
        base_method = base_method.base

    # Must be a solvent-attached method
    assert isinstance(base_method, _Solvation)
    with_solvent = base_method.with_solvent
    if with_solvent.frozen:
        raise RuntimeError('Frozen solvent model is not available for energy gradients')

    # create the Gradients in vacuum. Cannot call super().Gradients() here
    # because other dynamic corrections might be applied to the base_method.
    # Calling super().Gradients might discard these corrections.
    vac_grad = base_method.undo_solvent().Gradients()
    # The base method for vac_grad discards the with_solvent. Change its base to
    # the solvent-attached base method
    vac_grad.base = base_method
    name = with_solvent.__class__.__name__ + vac_grad.__class__.__name__
    return lib.set_class(WithSolventGrad(vac_grad),
                         (WithSolventGrad, vac_grad.__class__), name)

class WithSolventGrad:
    _keys = {'de_solvent', 'de_solute'}

    def __init__(self, grad_method):
        self.__dict__.update(grad_method.__dict__)
        self.de_solvent = None
        self.de_solute = None

    def undo_solvent(self):
        cls = self.__class__
        name_mixin = self.base.with_solvent.__class__.__name__
        obj = lib.view(self, lib.drop_class(cls, WithSolventGrad, name_mixin))
        del obj.de_solvent
        del obj.de_solute
        return obj

    def to_gpu(self):
        from pyscf.lib.misc import to_gpu
        from pyscf.tdscf.rhf import TDBase
        # Only PCM and SMD are available on GPU.
        # FIXME: The SMD class is a child class of PCM now. Additional check for
        # SMD should be made if SMD is refactored as an independent class
        assert isinstance(self.base.with_solvent, PCM)
        if isinstance(self, TDBase):
            raise NotImplementedError('.to_gpu() for PCM-TDDFT')
        return to_gpu(self, self.base.to_gpu().Gradients())

    def kernel(self, *args, dm=None, atmlst=None, **kwargs):
        logger.debug(self, 'Compute gradients from solutes')
        self.de_solute = super().kernel(*args, **kwargs)

        if dm is None:
            dm = self.base.make_rdm1(ao_repr=True)
        if dm.ndim == 3:
            dm = dm[0] + dm[1]

        logger.debug(self, 'Compute gradients from solvents')
        self.de_solvent = self.base.with_solvent.grad(dm)
        self.de = self.de_solute + self.de_solvent

        if self.verbose >= logger.NOTE:
            logger.note(self, '--------------- %s (+%s) gradients ---------------',
                        self.base.__class__.__name__,
                        self.base.with_solvent.__class__.__name__)
            rhf_grad._write(self, self.mol, self.de, self.atmlst)
            logger.note(self, '----------------------------------------------')
        return self.de

    def _finalize(self):
        # disable _finalize. It is called in grad_method.kernel method
        # where self.de was not yet initialized.
        pass
