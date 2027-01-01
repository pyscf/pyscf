#!/usr/bin/env python
# Copyright 2021 The PySCF Developers. All Rights Reserved.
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

import unittest
import numpy as np
from pyscf import lib, gto, scf, tdscf

def setUpModule():
    global mol, mf, nstates
    mol = gto.Mole()
    mol.verbose = 7
    mol.output = '/dev/null'
    mol.atom = [
        ['H' , (0. , 0. , .917)],
        ['F' , (0. , 0. , 0.)], ]
    mol.basis = '631g'
    mol.symmetry = True
    mol.build()
    mf = scf.RHF(mol).run()
    nstates = 5 # make sure first 3 states are converged

def tearDownModule():
    global mol, mf
    mol.stdout.close()
    del mol, mf

class KnownValues(unittest.TestCase):
    def test_tda_singlet(self):
        td = mf.TDA().set(nstates=nstates)
        td.max_memory = 1e-3
        e = td.kernel()[0]
        ref = [11.90276464, 11.90276464, 16.86036434]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 5)
        dip = td.transition_dipole()
        self.assertAlmostEqual(lib.fp(np.linalg.norm(dip, axis=1)), -0.65616659, 5)

    def test_tda_triplet(self):
        td = mf.TDA().set(nstates=nstates)
        td.singlet = False
        e = td.kernel()[0]
        ref = [11.01747918, 11.01747918, 13.16955056]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 5)
        dip = td.transition_dipole()
        self.assertAlmostEqual(abs(dip).max(), 0, 8)

    def test_tdhf_singlet(self):
        td = mf.TDHF().set(nstates=nstates)
        e = td.kernel()[0]
        ref = [11.83487199, 11.83487199, 16.66309285]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 5)
        dip = td.transition_dipole()
        self.assertAlmostEqual(lib.fp(np.linalg.norm(dip, axis=1)), -0.64009191, 5)

    def test_tdhf_triplet(self):
        td = mf.TDHF().set(nstates=nstates)
        td.singlet = False
        e = td.kernel()[0]
        ref = [10.8919234, 10.8919234, 12.63440705]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 5)
        dip = td.transition_dipole()
        self.assertAlmostEqual(abs(dip).max(), 0, 8)

    def test_symmetry_init_guess(self):
        mol = gto.M(atom='N 0 0 0; N 0 0 1.2', basis='631g', symmetry='D2h')
        mf = mol.RHF.run()
        td = mf.TDA().run(nstates=1)
        self.assertAlmostEqual(td.e[0], 0.22349707455528, 7)
        mo_coeff = mf.mo_coeff
        mo_occ = mf.mo_occ
        orbsym = tdscf.rhf.hf_symm.get_orbsym(mol, mo_coeff)
        x_sym = tdscf.rhf.symm.direct_prod(orbsym[mo_occ==2], orbsym[mo_occ==0], mol.groupname)
        wfnsym = tdscf.rhf._analyze_wfnsym(td, x_sym, td.xy[0][0])
        self.assertEqual(wfnsym, 'Au')

        mol = gto.M(atom='N 0 0 0; N 0 0 1.2', basis='631g', symmetry=True)
        mf = mol.RHF.run()
        td = mf.TDA().run(nstates=1, singlet=False)
        self.assertAlmostEqual(td.e[0], 0.14147328219131602, 7)
        mo_coeff = mf.mo_coeff
        mo_occ = mf.mo_occ
        orbsym = tdscf.rhf.hf_symm.get_orbsym(mol, mo_coeff)
        x_sym = tdscf.rhf.symm.direct_prod(orbsym[mo_occ==2], orbsym[mo_occ==0], mol.groupname)
        wfnsym = tdscf.rhf._analyze_wfnsym(td, x_sym, td.xy[0][0])
        self.assertEqual(wfnsym, 'A1u')

    def test_set_frozen(self):
        td = mf.TDA()
        td.frozen = 1
        mask = td.get_frozen_mask()
        self.assertEqual(mask.sum(), 10)
        td.set_frozen()
        mask = td.get_frozen_mask()
        self.assertEqual(mask.sum(), 10)
        td.frozen = [0,1]
        mask = td.get_frozen_mask()
        self.assertEqual(mask.sum(), 9)
        td.frozen = [1,9]
        mask = td.get_frozen_mask()
        self.assertEqual(mask.sum(), 9)

        td.frozen = 0
        td.run()
        ref = [11.90276464, 11.90276464, 16.86036434]
        self.assertAlmostEqual(abs(td.e[:len(ref)] * 27.2114 - ref).max(), 0, 5)

        td.frozen = np.array([0])
        td.run()
        ref = [11.90287121, 11.90287121, 16.86054863]
        self.assertAlmostEqual(abs(td.e[:len(ref)] * 27.2114 - ref).max(), 0, 5)

    def test_init_guess_missing_roots(self):
        # Issue #3755: the lowest gap of formamide is pi->pi*, while the lowest
        # state is n->pi*. A guess with the nstates lowest gaps missed it.
        mol = gto.M(atom='''C -0.158  0.388 0; O -1.198 -0.247 0; N 1.076 -0.170 0
                             H -0.150  1.486 0; H  1.180 -1.170 0; H 1.900  0.400 0''',
                    basis='631g', symmetry=True, verbose=0)
        mf = mol.RHF().run()
        a, b = mf.TDA().get_ab()
        nov = a.shape[0] * a.shape[1]
        a = a.reshape(nov, nov)
        b = b.reshape(nov, nov)
        e_tda = np.linalg.eigvalsh(a)[0]
        e_tdhf = np.sqrt(np.linalg.eigvals((a - b).dot(a + b)).real.min())
        self.assertAlmostEqual(e_tda * 27.2114, 6.18328021, 5)

        td = mf.TDA().run(nstates=1)
        self.assertTrue(td.converged[0])
        self.assertAlmostEqual(td.e[0], e_tda, 7)
        td = mf.TDHF().run(nstates=1)
        self.assertTrue(td.converged[0])
        self.assertAlmostEqual(td.e[0], e_tdhf, 7)

    def test_init_guess_large_deg_eia_thresh(self):
        # Issue #3757: a large deg_eia_thresh must not drop the lowest states
        mol = gto.M(atom='O 0 0 0.11779; H 0 0.75545 -0.47116; H 0 -0.75545 -0.47116',
                    basis='sto-3g', verbose=0)
        mf = mol.RHF().run()
        e_ref = mf.TDA().run(nstates=3).e
        td = mf.TDA().run(nstates=3, deg_eia_thresh=0.3)
        self.assertAlmostEqual(abs(td.e - e_ref).max(), 0, 7)
        a = mf.TDA().get_ab()[0]
        nov = a.shape[0] * a.shape[1]
        e_full = np.linalg.eigvalsh(a.reshape(nov, nov))[:3]
        self.assertAlmostEqual(abs(td.e - e_full).max(), 0, 7)

    def test_get_init_guess_nguess_extra(self):
        mol = gto.M(atom='O 0 0 0.11779; H 0 0.75545 -0.47116; H 0 -0.75545 -0.47116',
                    basis='sto-3g', verbose=0)
        mf = mol.RHF().run()
        td = mf.TDA()
        self.assertEqual(len(td.get_init_guess(mf, 1)), 1 + td.nguess_extra)
        td.nguess_extra = 0
        self.assertEqual(len(td.get_init_guess(mf, 1)), 1)
        # Never more vectors than particle-hole pairs
        td.nguess_extra = 100
        self.assertEqual(len(td.get_init_guess(mf, 1)), 10)
        # Negative or non-integer values are rejected
        for bad in (-1, -20, True, 1.5):
            td.nguess_extra = bad
            with self.assertRaises(ValueError):
                td.get_init_guess(mf, 1)


if __name__ == "__main__":
    print("Full Tests for rhf-TDA and rhf-TDHF")
    unittest.main()
