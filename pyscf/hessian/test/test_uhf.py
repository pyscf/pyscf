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

import io
import unittest
import numpy
from pyscf import gto, scf, lib
from pyscf import grad, hessian
try:
    from pyscf.dispersion import dftd3, dftd4
except (ImportError, OSError):
    dftd3 = dftd4 = None

def setUpModule():
    global mol
    mol = gto.Mole()
    mol.verbose = 5
    mol.output = '/dev/null'
    mol.atom.extend([
        ["O" , (0. , 0.     , 0.)],
        [1   , (0. , -0.757 , 0.587)],
        [1   , (0. , 0.757  , 0.587)] ])
    mol.basis = '6-31g'
    mol.spin = 2
    mol.build()

def tearDownModule():
    global mol
    mol.stdout.close()
    del mol

class KnownValues(unittest.TestCase):
    def test_empty_occupied_spin(self):
        def hessian_for_spin(spin):
            ion = gto.M(atom='H 0 0 0; H 0 0 1', basis='6-31g', charge=1,
                        spin=spin, verbose=0)
            return scf.UHF(ion).run().Hessian().kernel()

        h = hessian_for_spin(1)
        self.assertEqual(h.shape, (2, 2, 3, 3))
        numpy.testing.assert_allclose(h, hessian_for_spin(-1), atol=1e-10)

    def test_cphf_iterations_are_logged(self):
        # solve_mo1 passes the Hessian's logger to the CPHF solver, so its Krylov cycles reach the Hessian's stdout
        mf = scf.UHF(mol).run()
        hobj = mf.Hessian()
        hobj.verbose = 5
        hobj.stdout = io.StringIO()
        hobj.kernel()
        self.assertIn('krylov cycle', hobj.stdout.getvalue())

    def test_uhf_hess(self):
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-14
        e0 = mf.kernel()
        hobj = mf.Hessian()
        hobj.level_shift = .05
        hess = hobj.kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.20243405976628576, 4)

    def test_uhf_hess_atmlst(self):
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-14
        e0 = mf.kernel()

        atmlst = [0, 1]
        hess_1 = mf.Hessian().kernel()[atmlst][:, atmlst]
        hess_2 = mf.Hessian().kernel(atmlst=atmlst)
        self.assertAlmostEqual(abs(hess_1-hess_2).max(), 0.0, 4)

    def test_finite_diff_uhf_hess(self):
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-14
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.20243405976628576, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 4)

    def test_finite_diff_uhf_hess1(self):
        mol = gto.Mole()
        mol.verbose = 0
        mol.output = None
        mol.atom = [
            [1 , (1. ,  0.     , 0.000)],
            [1 , (0. ,  1.     , 0.000)],
            [1 , (0. , -1.517  , 1.177)],
            [1 , (0. ,  1.517  , 1.177)] ]
        mol.basis = '631g'
        mol.unit = 'B'
        mol.build()
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-14
        mf.scf()
        n3 = mol.natm * 3
        hobj = mf.Hessian()
        e2 = hobj.kernel().transpose(0,2,1,3).reshape(n3,n3)
        self.assertAlmostEqual(lib.fp(e2), -0.50693144355876429, 6)

        mol.spin = 2
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-14
        mf.scf()
        n3 = mol.natm * 3
        hobj = mf.Hessian()
        e2 = hobj.kernel().transpose(0,2,1,3).reshape(n3,n3)

        def grad_full(ia, inc):
            coord = mol.atom_coord(ia).copy()
            ptr = mol._atm[ia,gto.PTR_COORD]
            de = []
            for i in range(3):
                mol._env[ptr+i] = coord[i] + inc
                mf = scf.UHF(mol).run(conv_tol=1e-14)
                e1a = mf.nuc_grad_method().kernel()
                mol._env[ptr+i] = coord[i] - inc
                mf = scf.UHF(mol).run(conv_tol=1e-14)
                e1b = mf.nuc_grad_method().kernel()
                mol._env[ptr+i] = coord[i]
                de.append((e1a-e1b)/(2*inc))
            return de
        e2ref = [grad_full(ia, .5e-3) for ia in range(mol.natm)]
        e2ref = numpy.asarray(e2ref).reshape(n3,n3)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)

# \partial^2 E / \partial R \partial R'
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(mol)
        e2 = e2.transpose(0,2,1,3).reshape(n3,n3)
        def grad_partial_R(ia, inc):
            coord = mol.atom_coord(ia).copy()
            ptr = mol._atm[ia,gto.PTR_COORD]
            de = []
            for i in range(3):
                mol._env[ptr+i] = coord[i] + inc
                e1a = mf.nuc_grad_method().kernel()
                mol._env[ptr+i] = coord[i] - inc
                e1b = mf.nuc_grad_method().kernel()
                mol._env[ptr+i] = coord[i]
                de.append((e1a-e1b)/(2*inc))
            return de
        e2ref = [grad_partial_R(ia, .5e-4) for ia in range(mol.natm)]
        e2ref = numpy.asarray(e2ref).reshape(n3,n3)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 8)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_finite_diff_uhf_d3_hess(self):
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-14
        mf.disp = 'd3bj'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 4)

    @unittest.skipIf(dftd4 is None, "requires the dftd4 library")
    def test_finite_diff_uhf_d4_hess(self):
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-14
        mf.disp = 'd4'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 4)

    def test_hessian_vector_product(self):
        mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        mf = mf.to_uhf()
        obj = mf.Hessian()
        tensor = obj.kernel()
        matrix = tensor.transpose(0, 2, 1, 3).reshape(6, 6)
        hop, _ = obj.gen_hop()
        for displacement in numpy.random.default_rng(9).normal(size=(3, 6)):
            numpy.testing.assert_allclose(hop(displacement), matrix @ displacement, atol=1e-8)
        for displacement in numpy.tile(numpy.eye(3), (1, 2)):
            numpy.testing.assert_allclose(hop(displacement), 0, atol=1e-8)

if __name__ == "__main__":
    print("Full Tests for UHF Hessian")
    unittest.main()
