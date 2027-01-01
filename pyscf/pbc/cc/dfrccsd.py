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
Density-fitted restricted CCSD for a single k-point (Gamma point or a twisted
k-point) of a periodic system.

This module is to pyscf/cc/dfrccsd.py what pyscf/pbc/cc/ccsd.py is to
pyscf/cc/rccsd.py: the amplitude equations are those of the molecular code,
only the integrals are built differently.
'''

import numpy
from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.cc import dfrccsd
from pyscf.pbc import tools
from pyscf.pbc import df
from pyscf.pbc.cc.ccsd import _adjust_occ


class RCCSD(dfrccsd.RCCSD):
    '''Density-fitted restricted CCSD for a single k-point.

    The mean-field object must use Gaussian density fitting, GDF
    (mf.density_fit()) or RSDF (mf.rs_density_fit()).  The three-index
    integrals are those of the pair (kpt, kpt) of the k-point of the
    mean-field object.  MDF is not supported because its integrals have a
    plane-wave part in addition to the three-index integrals.

    Examples:

    >>> cell = gto.M(atom='He 0 0 0; He 1.2 0.9 0.7', a=numpy.eye(3)*3, basis='6-31g')
    >>> kpt = cell.get_abs_kpts([.25, .25, .25])
    >>> mf = scf.RHF(cell, kpt=kpt).density_fit().run()
    >>> mycc = dfrccsd.RCCSD(mf).run()
    '''

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None):
        with_df = getattr(mf, 'with_df', None)
        if not isinstance(with_df, df.GDF) or isinstance(with_df, df.MDF):
            raise NotImplementedError(
                'DF-RCCSD for periodic systems requires the density fitting '
                'GDF or RSDF. Call mf.density_fit() or mf.rs_density_fit() '
                'before the SCF calculation.')
        dfrccsd.RCCSD.__init__(self, mf, frozen, mo_coeff, mo_occ)

    def ccsd(self, t1=None, t2=None, eris=None, mbpt2=False):
        from pyscf.pbc.df.df_ao2mo import warn_pbc2d_eri
        warn_pbc2d_eri(self._scf)
        return dfrccsd.RCCSD.ccsd(self, t1, t2, eris, mbpt2)

    def ao2mo(self, mo_coeff=None):
        kpt = self._scf.kpt

        def loop_cderi_mo(with_df, mo_coeff, blksize):
            return _loop_cderi_mo(with_df, kpt, mo_coeff, blksize)

        # _scf.exxdiv affects eris.fock. HF exchange correction should be
        # excluded from the Fock matrix.
        with lib.temporary_env(self._scf, exxdiv=None):
            eris = dfrccsd._make_df_eris(self, mo_coeff, loop_cderi_mo)

        # Add the HFX correction of Ewald probe charge method to the orbital
        # energies of the denominators, see pyscf/pbc/cc/ccsd.py
        madelung = tools.madelung(self._scf.cell, kpt)
        eris.mo_energy = _adjust_occ(eris.mo_energy, eris.nocc, -madelung)
        return eris

DFRCCSD = RCCSD


def _loop_cderi_mo(with_df, kpt, mo_coeff, blksize):
    '''Transform the three-index integrals of the k-point pair (kpt, kpt) to
    the MO basis block by block.

    Args:
        with_df : GDF object
        kpt : (3,) array
            k-point of the orbitals, absolute value.
        mo_coeff : (nao,nmo) array
        blksize : int
            Number of auxiliary functions in a block.

    Yields:
        (p0, p1, Lpq) with Lpq[L,p,q] = sum_{mu,nu} C_{mu p}^* (L|mu nu) C_{nu q}
        for the auxiliary functions p0 <= L < p1.
    '''
    nmo = mo_coeff.shape[1]
    mo = numpy.asarray(mo_coeff, order='F')
    ijslice = (0, nmo, 0, nmo)
    kpti_kptj = numpy.array((kpt, kpt))
    p1 = 0
    for LpqR, LpqI, sign in with_df.sr_loop(kpti_kptj, compact=False, blksize=blksize):
        if sign != 1:
            # The update of the amplitudes assumes (pq|rs) = sum_L Lpq Lrs
            raise NotImplementedError(
                'DF-RCCSD with the non-positive-definite Coulomb operator of '
                'low-dimensional systems')
        p0, p1 = p1, p1 + LpqR.shape[0]
        if mo.dtype == numpy.double:
            Lpq = _ao2mo.nr_e2(LpqR, mo, ijslice, aosym='s1')
        else:
            Lpq = _ao2mo.r_e2(LpqR + 1j*LpqI, mo, ijslice, [], None, aosym='s1')
        LpqR = LpqI = None
        yield p0, p1, Lpq.reshape(p1-p0,nmo,nmo)
