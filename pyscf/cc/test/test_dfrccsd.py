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
from unittest import mock
import numpy
import scipy.linalg

from pyscf import gto, lib
from pyscf import scf
from pyscf import cc
from pyscf.cc import rccsd, dfccsd, dfrccsd

def make_mo_complex():
    '''Complex, non-canonical orbitals: unitary rotations inside the occupied
    and inside the virtual space of the RHF orbitals.'''
    no = mol.nelectron // 2
    n = mf.mo_coeff.shape[1]
    numpy.random.seed(7)
    rot = numpy.zeros((n,n), dtype=numpy.complex128)
    for p0, p1 in ((0, no), (no, n)):
        kappa = numpy.random.random((p1-p0,p1-p0)) + 1j * numpy.random.random((p1-p0,p1-p0))
        rot[p0:p1,p0:p1] = scipy.linalg.expm(.1 * (kappa - kappa.conj().T))
    return mf.mo_coeff.dot(rot)

def setUpModule():
    global mol, mf, mo_complex, cc1, cc1_complex
    mol = gto.Mole()
    mol.verbose = 7
    mol.output = '/dev/null'
    mol.atom = [
        [8 , (0. , 0.     , 0.)],
        [1 , (0. , -0.757 , 0.587)],
        [1 , (0. , 0.757  , 0.587)]]

    mol.basis = '631g'
    mol.build()
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    mo_complex = make_mo_complex()

    cc1 = dfrccsd.RCCSD(mf).run(conv_tol=1e-10)
    cc1_complex = cc.RCCSD(mf, mo_coeff=mo_complex).run(conv_tol=1e-10)

def tearDownModule():
    global mol, mf, mo_complex, cc1, cc1_complex
    mol.stdout.close()
    del mol, mf, mo_complex, cc1, cc1_complex

class KnownValues(unittest.TestCase):
    def test_with_df(self):
        # the reference energy is that of test_dfccsd.py
        self.assertAlmostEqual(cc1.e_tot, -76.118403942938741, 6)
        self.assertEqual(cc1.t2.dtype, numpy.double)

        # cc.RCCSD selects the DF code that matches the orbital type
        self.assertTrue(isinstance(cc.RCCSD(mf), dfccsd.RCCSD))
        self.assertTrue(isinstance(cc1_complex, dfrccsd.RCCSD))
        self.assertTrue(cc1_complex.with_df is mf.with_df)
        self.assertAlmostEqual(cc1_complex.e_tot.real, -76.118403942938741, 6)

    def test_density_fit(self):
        # density_fit() of a CC object selects the DF code in the same way
        mf_nodf = scf.RHF(mol).run(conv_tol_grad=1e-8)
        mycc_real = rccsd.RCCSD(mf_nodf).density_fit(auxbasis='weigend')
        self.assertTrue(isinstance(mycc_real, dfccsd.RCCSD))
        mycc_real.run(conv_tol=1e-10)

        numpy.random.seed(5)
        mo_phase = mf_nodf.mo_coeff * numpy.exp(2j * numpy.pi * numpy.random.random(mol.nao_nr()))
        mycc = rccsd.RCCSD(mf_nodf, mo_coeff=mo_phase).density_fit(auxbasis='weigend')
        self.assertTrue(isinstance(mycc, dfrccsd.RCCSD))
        self.assertEqual(mycc.with_df.auxbasis, 'weigend')
        mycc.run(conv_tol=1e-10)
        self.assertAlmostEqual(mycc.e_tot.real, mycc_real.e_tot, 8)
        self.assertAlmostEqual(mycc.e_tot.real, -76.119207113317, 6)

    def test_frozen(self):
        # complex phases only, so that orbital 0 remains the core orbital
        numpy.random.seed(5)
        mo_phase = mf.mo_coeff * numpy.exp(2j * numpy.pi * numpy.random.random(mol.nao_nr()))
        mycc = cc.RCCSD(mf, frozen=1, mo_coeff=mo_phase).run(conv_tol=1e-10)
        self.assertTrue(isinstance(mycc, dfrccsd.RCCSD))
        e_ref = dfccsd.RCCSD(mf, frozen=1).run(conv_tol=1e-10).e_corr
        self.assertAlmostEqual(mycc.e_corr.real, e_ref, 8)

    def test_update_amps(self):
        # reference: rccsd.RCCSD with the four-index integrals of the DF tensor
        cderi = lib.unpack_tril(mf.with_df._cderi)
        eri_ao = lib.einsum('Lpq,Lrs->pqrs', cderi, cderi)
        def ao2mofn(mo):
            return lib.einsum('pqrs,pi,qj,rk,sl->ijkl', eri_ao, mo.conj(), mo, mo.conj(), mo)
        mycc_ref = rccsd.RCCSD(mf, mo_coeff=mo_complex)
        eris_ref = rccsd._make_eris_incore(mycc_ref, mo_complex, ao2mofn=ao2mofn)

        no = mol.nelectron // 2
        nv = mol.nao_nr() - no
        numpy.random.seed(12)
        t1 = .1 * (numpy.random.random((no,nv)) + 1j * numpy.random.random((no,nv)))
        t2 = .1 * (numpy.random.random((no,no,nv,nv)) + 1j * numpy.random.random((no,no,nv,nv)))
        t2 = t2 + t2.transpose(1,0,3,2)
        t1ref, t2ref = mycc_ref.update_amps(t1, t2, eris_ref)

        mycc = dfrccsd.RCCSD(mf, mo_coeff=mo_complex)
        eris = mycc.ao2mo(mo_complex)
        t1new, t2new = mycc.update_amps(t1, t2, eris)
        self.assertAlmostEqual(abs(t1new - t1ref).max(), 0, 12)
        self.assertAlmostEqual(abs(t2new - t2ref).max(), 0, 12)

        # 0.45 MB hold Loo, Lov and the (pq|rs) blocks but not Lvv, which is
        # then stored on disk and read in blocks of auxiliary functions
        mycc.max_memory = 0.45
        with mock.patch.object(lib, 'current_memory', return_value=(0, 0)):
            eris = mycc.ao2mo(mo_complex)
            self.assertFalse(isinstance(eris.Lvv, numpy.ndarray))
            t1new, t2new = mycc.update_amps(t1, t2, eris)
        self.assertAlmostEqual(abs(t1new - t1ref).max(), 0, 12)
        self.assertAlmostEqual(abs(t2new - t2ref).max(), 0, 12)

        mycc.cc2 = True
        self.assertRaises(NotImplementedError, mycc.update_amps, t1, t2, eris)

    def test_ao2mo(self):
        numpy.random.seed(2)
        mo = numpy.random.random(mf.mo_coeff.shape) + 1j * numpy.random.random(mf.mo_coeff.shape)
        mycc = dfrccsd.RCCSD(mf, mo_coeff=mo)
        eri_df = mycc.ao2mo(mo)
        self.assertAlmostEqual(lib.fp(eri_df.oooo), -983.8879816173662-1309.3372403963835j, 9)
        self.assertAlmostEqual(lib.fp(eri_df.ovoo), -1277.928825034712-89.93102657041594j, 9)
        self.assertAlmostEqual(lib.fp(eri_df.ovov), 368.6173274871919+613.0781353921354j, 9)
        self.assertAlmostEqual(lib.fp(eri_df.Loo), 3.999674108828528-10.649693356129525j, 9)
        self.assertAlmostEqual(lib.fp(eri_df.Lov), 27.917492681016164+5.841336288705458j, 9)
        self.assertAlmostEqual(lib.fp(eri_df.Lvv), 0.6694566680106737+6.5888689722847085j, 9)

        # Lvv on disk
        mycc.max_memory = 0.45
        with mock.patch.object(lib, 'current_memory', return_value=(0, 0)):
            eri_df = mycc.ao2mo(mo)
        self.assertFalse(isinstance(eri_df.Lvv, numpy.ndarray))
        self.assertAlmostEqual(lib.fp(numpy.asarray(eri_df.Lvv)), 0.6694566680106737+6.5888689722847085j, 9)


if __name__ == "__main__":
    print("Full Tests for DF-RCCSD with real and complex orbitals")
    unittest.main()
