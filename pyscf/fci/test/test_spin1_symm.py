#!/usr/bin/env python
# Copyright 2014-2018 The PySCF Developers. All Rights Reserved.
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

import math
import unittest
import numpy
from pyscf import gto, lib
from pyscf import scf
from pyscf import ao2mo
from pyscf import fci
from pyscf.fci import cistring, direct_spin1, direct_spin1_symm
from pyscf import mcscf

def setUpModule():
    global mol, m, h1e, g2e, ci0, cis
    global norb, nelec, orbsym
    mol = gto.Mole()
    mol.verbose = 0
    mol.atom = '''
        O    0.  0.      0.
        H    0.  -0.757  0.587
        H    0.  0.757   0.587'''
    mol.basis = 'sto-3g'
    mol.symmetry = 1
    mol.build()
    m = scf.RHF(mol)
    m.conv_tol = 1e-15
    ehf = m.scf()
    c = m.mo_coeff
    idx = numpy.argmax(abs(c.real), axis=0)
    c[:,c[idx,numpy.arange(c.shape[1])].real<0] *= -1
    norb = m.mo_coeff.shape[1]
    nelec = mol.nelectron
    h1e = m.mo_coeff.T.dot(scf.hf.get_hcore(mol)).dot(m.mo_coeff)
    g2e = ao2mo.incore.full(m._eri, m.mo_coeff)
    orbsym = m.orbsym
    cis = direct_spin1_symm.FCISolver(mol)
    cis.orbsym = orbsym

    numpy.random.seed(15)
    na = cistring.num_strings(norb, nelec//2)
    ci0 = numpy.random.random((na,na))

def tearDownModule():
    global mol, m, h1e, g2e, ci0, cis
    del mol, m, h1e, g2e, ci0, cis

class KnownValues(unittest.TestCase):
    def test_contract(self):
        ci1 = fci.addons.symmetrize_wfn(ci0, norb, nelec, orbsym, wfnsym=0)
        ci1ref = direct_spin1.contract_2e(g2e, ci1, norb, nelec)
        ci1 = cis.contract_2e(g2e, ci1, norb, nelec, wfnsym=0)
        self.assertAlmostEqual(abs(ci1ref - ci1).max(), 0, 9)
        self.assertAlmostEqual(numpy.linalg.norm(ci1), 83.34942416226386, 9)

        ci1 = fci.addons.symmetrize_wfn(ci0, norb, nelec, orbsym, wfnsym=1)
        ci1ref = direct_spin1.contract_2e(g2e, ci1, norb, nelec)
        ci1 = cis.contract_2e(g2e, ci1, norb, nelec, wfnsym=1)
        self.assertAlmostEqual(abs(ci1ref - ci1).max(), 0, 9)
        self.assertAlmostEqual(numpy.linalg.norm(ci1), 86.37854251195876, 9)

        ci1 = fci.addons.symmetrize_wfn(ci0, norb, nelec, orbsym, wfnsym=3)
        ci1ref = direct_spin1.contract_2e(g2e, ci1, norb, nelec)
        ci1 = cis.contract_2e(g2e, ci1, norb, nelec, wfnsym=3)
        self.assertAlmostEqual(abs(ci1ref - ci1).max(), 0, 9)
        self.assertAlmostEqual(numpy.linalg.norm(ci1), 81.66462802026825, 9)

        ci1 = fci.addons.symmetrize_wfn(ci0, norb, nelec, orbsym, wfnsym=2)
        ci1ref = direct_spin1.contract_2e(g2e, ci1, norb, nelec)
        ci1 = cis.contract_2e(g2e, ci1, norb, nelec, wfnsym=2)
        self.assertAlmostEqual(abs(ci1ref - ci1).max(), 0, 9)
        self.assertAlmostEqual(numpy.linalg.norm(ci1), 85.0041171928957, 9)

    def test_kernel(self):
        e, c = fci.direct_spin1_symm.kernel(h1e, g2e, norb, nelec, orbsym=orbsym)
        self.assertAlmostEqual(e, -84.200905534209554, 8)
        e = fci.direct_spin1_symm.energy(h1e, g2e, c, norb, nelec)
        self.assertAlmostEqual(e, -84.200905534209554, 8)

    def test_fci_spin_square_nroots(self):
        mol = gto.M(
            verbose = 0,
            atom = '''
            O    0.  0.      0.
            H    0.  -0.757  0.587
            H    0.  0.757   0.587''',
            basis = '631g',
            symmetry = 1)
        m = scf.RHF(mol).set(conv_tol=1e-15).run()
        mc = mcscf.casci_symm.CASCI(m, 4, (2, 0))
        mc.fcisolver.nroots = 2
        mc.kernel()[0]
        self.assertTrue(len(mc.e_tot) == 1)
        ss = mc.fcisolver.spin_square(mc.ci[0], mc.ncas, mc.nelecas)
        self.assertAlmostEqual(ss[0], 2, 9)

        mc = mcscf.casci.CASCI(m, 4, (2, 0))
        mc.fcisolver.nroots = 2
        mc.kernel()[0]
        ss = mc.fcisolver.spin_square(mc.ci[1], mc.ncas, mc.nelecas)
        self.assertAlmostEqual(ss[0], 2, 9)

    def test_guess_wfnsym(self):
        self.assertEqual(cis.guess_wfnsym(norb, nelec), 0)
        self.assertEqual(cis.guess_wfnsym(norb, nelec, ci0), 3)
        self.assertEqual(cis.guess_wfnsym(norb, nelec, ci0, wfnsym=0), 0)
        self.assertEqual(cis.guess_wfnsym(norb, nelec, ci0, wfnsym='B2'), 3)
        self.assertRaises(RuntimeError, cis.guess_wfnsym, norb, nelec, numpy.zeros_like(ci0), wfnsym=1)

    def test_csf2civec(self):
        def check(ci_str, orbsym, degen_mapping):
            norb = orbsym.size
            nelec = bin(ci_str).count('1')
            strs = numpy.asarray(cistring.make_strings(range(norb), nelec))
            addr = numpy.where(strs == ci_str)[0][0]
            ci1 = direct_spin1_symm._cyl_sym_csf2civec(strs, addr, orbsym, degen_mapping)

            u = direct_spin1_symm._cyl_sym_orbital_rotation(orbsym, degen_mapping)
            ref = numpy.zeros((1, strs.size))
            ref[0, addr] = 1.
            ref = fci.addons.transform_ci(ref, (0, nelec), u).ravel()
            self.assertAlmostEqual(abs(ref-ci1).max(), 0, 14)

        orbsym = numpy.array([6, 7, 0, 2, 3, 11, 10, 16, 17, 5, 22, 23])
        degen_mapping = numpy.array([1, 0, 2, 4, 3, 6, 5, 8, 7, 9, 11, 10])

        check(0b101000111, orbsym, degen_mapping)
        check(0b110100001000, orbsym, degen_mapping)
        check(0b100110000010, orbsym, degen_mapping)
        check(0b100011010001, orbsym, degen_mapping)
        check(0b100100101010, orbsym, degen_mapping)
        check(0b10110100110, orbsym, degen_mapping)

        numpy.random.seed(2)
        idx = numpy.arange(orbsym.size)
        numpy.random.shuffle(idx)
        rank = idx.argsort()
        orbsym = orbsym[idx]
        degen_mapping[rank] = rank[degen_mapping]
        check(0b101000111, orbsym, degen_mapping)
        check(0b110100001000, orbsym, degen_mapping)
        check(0b100110000010, orbsym, degen_mapping)
        check(0b100011010001, orbsym, degen_mapping)
        check(0b100100101010, orbsym, degen_mapping)
        check(0b10110100110, orbsym, degen_mapping)

    def test_linearmole(self):
        mol = gto.M(
            atom = 'Li 0 0 0; Li 0 0 2.913',
            basis = '''
#BASIS SET: (9s,4p,1d) -> [3s,2p,1d]
Li    S
   1469.0000000              0.0007660             -0.0001200        
    220.5000000              0.0058920             -0.0009230        
     50.2600000              0.0296710             -0.0046890        
     14.2400000              0.1091800             -0.0176820        
      4.5810000              0.2827890             -0.0489020        
      1.5800000              0.4531230             -0.0960090        
      0.5640000              0.2747740             -0.1363800        
      0.0734500              0.0097510              0.5751020        
Li    P
      1.5340000              0.0227840        
      0.2749000              0.1391070        
      0.0736200              0.5003750        
Li    P
      0.0240300              1.0000000        
''',
            symmetry = True,
        )
        mf = mol.RHF().run()
        mci = fci.FCI(mol, mf.mo_coeff, singlet=False)
        ex, ci_x = mci.kernel(wfnsym='E2ux')
        ey, ci_y = mci.kernel(wfnsym='E2uy')
        self.assertAlmostEqual(ex - ey, 0, 7)
        self.assertAlmostEqual(ex - -14.70061197088, 0, 7)
        ss, sz = mci.spin_square(ci_x, mf.mo_energy.size, mol.nelec)
        self.assertAlmostEqual(ss, 2, 6)

        swap_xy = numpy.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 1],
        ])
        mo_swapxy = mol.ao_rotation_matrix(swap_xy).dot(mf.mo_coeff)
        u = mf.mo_coeff.T.dot(mf.get_ovlp()).dot(mo_swapxy)
        ci1 = fci.addons.transform_ci(ci_x, (3,3), u.T)
        self.assertAlmostEqual(ci_x.ravel().dot(ci_y.ravel()), 0, 9)
        self.assertAlmostEqual(abs(ci1.ravel().dot(ci_x.ravel())), 1, 9)
        ci1 = fci.addons.transform_ci(ci_y, (3,3), u.T)
        self.assertAlmostEqual(abs(ci1.ravel().dot(ci_y.ravel())), 1, 9)

    def test_incomplete_orbsym(self):
        mol = gto.Mole()
        mol.groupname = 'Dooh'
        sol = direct_spin1_symm.FCI(mol)
        no, ne = 2, 2
        h1 = numpy.ones((no,no))
        h2 = numpy.ones((no,no,no,no))
        orbsym = lib.tag_array(numpy.array([0,3]), degen_mapping=[0,2])
        with self.assertRaises(lib.exceptions.PointGroupSymmetryError):
            sol.kernel(h1, h2, no, ne, orbsym=orbsym)

    def test_many_roots(self):
        norb = 4
        nelec = (2, 2)
        nroots = 36
        h1 = numpy.eye(norb) * -.5
        h2 = numpy.zeros((norb, norb, norb, norb))
        orbsym = numpy.array([0, 5, 3, 2])
        for i in range(norb):
            h2[i,i,i,i] = .1
        obj = direct_spin1_symm.FCI()
        e, fcivec = obj.kernel(h1, h2, norb, nelec, nroots=nroots,
                               davidson_only=True, orbsym=orbsym)
        self.assertAlmostEqual(e[0], -1.8, 9)

    def test_guess_wfnsym_cyl_sym(self):
        mol = gto.M(atom='C 0 0 0; C 0 0 1.5', basis='6-31g', symmetry=True)
        mf = mol.RHF().run()
        mc = mcscf.CASCI(mf, 8, 4)
        mc.fcisolver.wfnsym = 'A1g'
        ncas = {'A1g':2, 'A1u':2, 'E1gx':1, 'E1gy':1, 'E1ux':1, 'E1uy':1}
        mo = mcscf.sort_mo_by_irrep(mc, mf.mo_coeff, ncas)
        na = math.comb(8, 2)
        ci0 = numpy.zeros((na, na))
        ci0[1,1] = ci0[2,2] = .5**.5 # corresponding to (E+)(E-') + (E-)(E+') => A1
        mc.kernel(mo, ci0=ci0)
        self.assertAlmostEqual(mc.e_cas, -4.205889578214524, 9)

    def test_csf2civec_large_orbital_space(self):
        # For 64 or more orbitals, make_strings lists the occupied orbitals of
        # each string instead of packing them in an int64
        for norb in (63, 64, 65):
            # sigma orbitals, then degenerate pairs that reach the last orbital
            orbsym = numpy.array([0]*(norb-12) + [2, 3, 7, 6, 10, 11]*2)
            degen_mapping = numpy.arange(norb)
            for i in range(norb-12, norb, 2):
                degen_mapping[i:i+2] = i+1, i
            strs = cistring.make_strings(range(norb), 2)
            u = direct_spin1_symm._cyl_sym_orbital_rotation(orbsym, degen_mapping)
            p, q = numpy.asarray(cistring.gen_occslst(range(norb), 2)).T
            for i, j in ((norb-2, norb-1), (0, norb-1)):
                addr = cistring.str2addr(norb, 2, (1 << i) | (1 << j))
                civec = direct_spin1_symm._cyl_sym_csf2civec(strs, addr, orbsym, degen_mapping)
                # a two-electron determinant transforms with the 2x2 minors of u
                ref = u[i,p]*u[j,q] - u[i,q]*u[j,p]
                self.assertAlmostEqual(abs(ref-civec).max(), 0, 12,
                                       f'norb={norb}, occupied orbitals {i} and {j}')

    def test_sv_associated_det_large_orbital_space(self):
        # Orbitals 63 and 64 are an (Ex, Ey) pair
        norb = 66
        degen_mapping = numpy.arange(norb)
        degen_mapping[63], degen_mapping[64] = 64, 63
        strs = cistring.make_strings(range(norb), 2)
        # occupied orbitals, those of the associated determinant, sign
        for occ, occ1, sign in (((63, 64), (63, 64), -1),  # the whole pair
                                ((0, 63), (0, 64), 1),
                                ((0, 64), (0, 63), 1)):
            addr, s = direct_spin1_symm._sv_associated_det(
                numpy.array(occ, dtype=numpy.int32), degen_mapping)
            i, j = occ1
            self.assertEqual(addr, j*(j-1)//2 + i, occ)
            self.assertEqual(list(strs[addr]), list(occ1), occ)
            self.assertEqual(s, sign, occ)

    def test_large_orbital_space(self):
        # H3+ with 69 orbitals (issue #3511). The references are the lowest
        # eigenvalues of the two-electron Hamiltonian, diagonalized densely
        # without using symmetry.
        refs = {(2, 0): (-1.0639959320, 5), (1, 1): (-1.2694275077, 0)}
        for symmetry, nelecs in ((True, ((2, 0), (1, 1))), ('D2h', ((2, 0),))):
            mol = gto.M(atom='H 0 0 -1.757; H 0 0 0; H 0 0 1.757', unit='Bohr',
                        basis='aug-cc-pvtz', charge=1, spin=2, symmetry=symmetry,
                        verbose=0)
            mf = scf.RHF(mol).run()
            norb = mf.mo_coeff.shape[1]
            h1 = mf.mo_coeff.T.dot(mf.get_hcore()).dot(mf.mo_coeff)
            eri = ao2mo.kernel(mol, mf.mo_coeff)
            for nelec in nelecs:
                eref, wfnsym = refs[nelec]
                sol = direct_spin1_symm.FCI(mol)
                e, c = sol.kernel(h1, eri, norb, nelec, orbsym=mf.orbsym,
                                  ecore=mol.energy_nuc())
                case = f'symmetry={symmetry}, nelec={nelec}'
                self.assertTrue(sol.converged, case)
                self.assertAlmostEqual(e, eref, 8, case)
                self.assertEqual(sol.guess_wfnsym(norb, nelec, c), wfnsym, case)
                # Passing wfnsym takes the branch that checks it against c
                self.assertEqual(sol.guess_wfnsym(norb, nelec, c, wfnsym=wfnsym), wfnsym, case)
                if wfnsym != 0:
                    with self.assertRaises(lib.exceptions.WfnSymmetryError, msg=case):
                        sol.guess_wfnsym(norb, nelec, c, wfnsym=0)

if __name__ == "__main__":
    print("Full Tests for spin1-symm")
    unittest.main()
