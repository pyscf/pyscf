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

import unittest
import numpy

from pyscf import lib
from pyscf.pbc import gto
from pyscf.pbc import scf
from pyscf.pbc.cc import ccsd
from pyscf.pbc.cc import dfrccsd

def setUpModule():
    global cell, mf_gamma, mf_kpt
    cell = gto.Cell()
    cell.atom = 'He 0 0 0; He 1.2 0.9 0.7'
    cell.a = numpy.eye(3) * 3.0
    cell.unit = 'A'
    cell.basis = '6-31g'
    cell.verbose = 7
    cell.output = '/dev/null'
    cell.build()

    mf_gamma = scf.RHF(cell).density_fit(auxbasis='weigend')
    mf_gamma.conv_tol = 1e-10
    mf_gamma.kernel()

    kpt = cell.get_abs_kpts([.25, .25, .25])
    mf_kpt = scf.RHF(cell, kpt=kpt).density_fit(auxbasis='weigend')
    mf_kpt.conv_tol = 1e-10
    mf_kpt.kernel()

def tearDownModule():
    global cell, mf_gamma, mf_kpt
    cell.stdout.close()
    del cell, mf_gamma, mf_kpt

class KnownValues(unittest.TestCase):
    def test_gamma_point(self):
        mycc = dfrccsd.RCCSD(mf_gamma).run(conv_tol=1e-10)
        self.assertEqual(mycc.t2.dtype, numpy.double)
        self.assertAlmostEqual(mycc.e_corr, -0.03148332098476973, 7)
        # four-index integrals of the same DF object
        mycc_ref = ccsd.RCCSD(mf_gamma).run(conv_tol=1e-10)
        self.assertAlmostEqual(mycc.e_corr, mycc_ref.e_corr, 7)

    def test_twisted_kpt(self):
        mycc = dfrccsd.RCCSD(mf_kpt).run(conv_tol=1e-10)
        self.assertEqual(mycc.t2.dtype, numpy.complex128)
        self.assertAlmostEqual(mycc.e_corr, -0.03002785814403104, 7)
        mycc_ref = ccsd.RCCSD(mf_kpt).run(conv_tol=1e-10)
        self.assertAlmostEqual(mycc.e_corr, mycc_ref.e_corr, 7)

    def test_ao2mo(self):
        mycc = dfrccsd.RCCSD(mf_kpt)
        eris = mycc.ao2mo()
        eris_ref = ccsd.RCCSD(mf_kpt).ao2mo()
        self.assertAlmostEqual(abs(eris.fock - eris_ref.fock).max(), 0, 9)
        self.assertAlmostEqual(abs(eris.mo_energy - eris_ref.mo_energy).max(), 0, 9)
        self.assertAlmostEqual(abs(eris.oooo - eris_ref.oooo).max(), 0, 9)
        self.assertAlmostEqual(abs(eris.ovoo - eris_ref.ovoo).max(), 0, 9)
        self.assertAlmostEqual(abs(eris.ovov - eris_ref.ovov).max(), 0, 9)
        Lvv = numpy.asarray(eris.Lvv)
        eris_ovvv = lib.einsum('Lia,Lbc->iabc', eris.Lov, Lvv)
        eris_vvvv = lib.einsum('Lab,Lcd->abcd', Lvv, Lvv)
        self.assertAlmostEqual(abs(eris_ovvv - eris_ref.ovvv).max(), 0, 9)
        self.assertAlmostEqual(abs(eris_vvvv - eris_ref.vvvv).max(), 0, 9)

    def test_rsdf(self):
        mf = scf.RHF(cell, kpt=mf_kpt.kpt).rs_density_fit(auxbasis='weigend')
        mf.conv_tol = 1e-10
        mf.kernel()
        mycc = dfrccsd.RCCSD(mf).run(conv_tol=1e-10)
        self.assertAlmostEqual(mycc.e_corr, -0.03002785813624700, 7)
        mycc_ref = ccsd.RCCSD(mf).run(conv_tol=1e-10)
        self.assertAlmostEqual(mycc.e_corr, mycc_ref.e_corr, 7)

    def test_unsupported_df(self):
        # FFTDF
        mf = scf.RHF(cell)
        self.assertRaises(NotImplementedError, dfrccsd.RCCSD, mf)
        # MDF
        mf = scf.RHF(cell).mix_density_fit(auxbasis='weigend')
        self.assertRaises(NotImplementedError, dfrccsd.RCCSD, mf)


if __name__ == "__main__":
    print("Full Tests for DF-RCCSD at a single k-point")
    unittest.main()
