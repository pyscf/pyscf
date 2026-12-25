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

import unittest
import numpy
from pyscf import gto, dft, lib
from pyscf import grad, hessian
from pyscf.hessian import uks as uks_hess
try:
    from pyscf.dispersion import dftd3, dftd4
except (ImportError, OSError):
    dftd3 = dftd4 = None

def setUpModule():
    global mol, h4
    mol = gto.Mole()
    mol.verbose = 5
    mol.output = '/dev/null'
    mol.atom.extend([
        ["O" , (0. , 0.     , 0.)],
        [1   , (0. , -0.757 , 0.587)],
        [1   , (0. , 0.757  , 0.587)] ])
    mol.basis = '6-31g'
    mol.charge = 1
    mol.spin = 1
    mol.build()

    h4 = gto.Mole()
    h4.verbose = 0
    h4.output = '/dev/null'
    h4.atom = [
        [1 , (1. ,  0.     , 0.000)],
        [1 , (0. ,  1.     , 0.000)],
        [1 , (0. , -1.517  , 1.177)],
        [1 , (0. ,  1.517  , 1.177)]]
    h4.basis = '631g'
    h4.spin = 2
    h4.unit = 'B'
    h4.build()

def tearDownModule():
    global mol, h4
    mol.stdout.close()
    h4.stdout.close()
    del mol, h4

def finite_diff(mf):
    mol = mf.mol
    mfs = mf.Gradients().set(grid_response=True).as_scanner()
    def grad_full(ia, inc):
        coord = mol.atom_coord(ia).copy()
        ptr = mol._atm[ia,gto.PTR_COORD]
        de = []
        for i in range(3):
            mol._env[ptr+i] = coord[i] + inc
            e1a = mfs(mol.copy())[1]
            mol._env[ptr+i] = coord[i] - inc
            e1b = mfs(mol.copy())[1]
            mol._env[ptr+i] = coord[i]
            de.append((e1a-e1b)/(2*inc))
        return de
    natm = mol.natm
    e2ref = [grad_full(ia, .5e-3) for ia in range(mol.natm)]
    e2ref = numpy.asarray(e2ref).reshape(natm,3,natm,3).transpose(0,2,1,3)
    return e2ref

def finite_partial_diff(mf):
    # \partial^2 E / \partial R \partial R'
    mol = mf.mol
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
    natm = mol.natm
    e2ref = [grad_partial_R(ia, .5e-3) for ia in range(mol.natm)]
    e2ref = numpy.asarray(e2ref).reshape(natm,3,natm,3).transpose(0,2,1,3)
    return e2ref

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_uks_hess_atmlst(self):
        mf = dft.UKS(mol)
        mf.xc = 'pbe0'
        mf.conv_tol = 1e-14
        e0 = mf.kernel()

        atmlst = [0, 1]
        hess_1 = mf.Hessian().kernel()[atmlst][:, atmlst]
        hess_2 = mf.Hessian().kernel(atmlst=atmlst)
        self.assertAlmostEqual(abs(hess_1-hess_2).max(), 0.0, 4)

    def test_vxc_deriv2(self):
        # _get_vxc_deriv2 is kept for external packages; check it against _get_exc_deriv2
        for xc in ('lda,vwn', 'pbe,pbe', 'm06l'):
            mf = mol.UKS(xc=xc)
            mf.grids.level = 0
            mf.max_cycle = 1
            mf.kernel()
            hobj = mf.Hessian()
            dm = mf.make_rdm1()
            vxc = uks_hess._get_vxc_deriv2(hobj, mf.mo_coeff, mf.mo_occ, 2000)
            de = uks_hess._get_exc_deriv2(hobj, mf.mo_coeff, mf.mo_occ, range(mol.natm), 2000)
            for ia in range(mol.natm):
                for ja, (q0, q1) in enumerate(mol.aoslice_by_atom()[:ia+1,2:]):
                    ref = sum(numpy.einsum('xypq,pq->xy', v[ia][:,:,q0:q1], d[q0:q1])
                              for v, d in zip(vxc, dm)) * 2
                    self.assertAlmostEqual(abs(de[ia,ja] - ref).max(), 0, 9)

    def test_finite_diff_lda_hess(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8503072107510495, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    def test_finite_diff_b3lyp_hess(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp5'
        e0 = mf.kernel()
        mf.conv_tol_cpscf = 1e-9
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8208641727673912, 5)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_finite_diff_b3lyp_d3_hess_high_cost(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp'
        mf.disp = 'd3bj'
        mf.kernel()
        hess = mf.Hessian().kernel()

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    @unittest.skipIf(dftd4 is None, "requires the dftd4 library")
    def test_finite_diff_b3lyp_d4_hess_high_cost(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp'
        mf.disp = 'd4'
        mf.kernel()
        hess = mf.Hessian().kernel()

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    def test_finite_diff_wb97x_hess(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'wb97x'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8207572641132195, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 2)

    def test_finite_diff_m06l_hess_high_cost(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'm06l'
        # Note MGGA hessian is sensitive to grids level
        mf.grids.level = 4
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8108006455574677, 6)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 1)

    def test_finite_diff_lda_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'lda,vwn'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), -0.058957876613586674, 3)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 4)

    def test_finite_diff_b3lyp_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'b3lyp5'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), -0.12571388626848667, 4)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 4)

    def test_finite_diff_m06l_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), -0.1846235372107723, 3)
        e2ref = finite_diff(mf)
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 2)

    def test_finite_diff_lda_partial_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'lda,vwn'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)

    def test_finite_diff_b3lyp_partial_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'b3lyp'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)

    def test_finite_diff_m06l_partial_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)

    def make_mgga_reference(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='6-31g', verbose=0)
        mf = dft.RKS(mol, xc='m06l')
        mf.grids.level = 1
        mf.conv_tol = 1e-12
        mf.kernel()
        return mf

    def test_mgga_closed_shell_hessian(self):
        mf = self.make_mgga_reference()
        rh = mf.Hessian().kernel()
        uh = mf.to_uks().Hessian().kernel()
        numpy.testing.assert_allclose(uh, rh, atol=1e-8)
        numpy.testing.assert_allclose(uh, uh.transpose(1, 0, 3, 2), atol=1e-10)

    def test_mgga_fixed_grid_force_derivative(self):
        mf = self.make_mgga_reference().to_uks()
        hess = mf.Hessian().kernel()
        coords = mf.mol.atom_coords()
        eps = 1e-4
        forces = []
        for sign in (1, -1):
            displaced = coords.copy()
            displaced[1, 2] += sign*eps
            mol = mf.mol.set_geom_(displaced, unit='Bohr', inplace=False)
            other = dft.UKS(mol, xc=mf.xc)
            # The analytic Hessian differentiates with quadrature points fixed.
            other.grids.coords = mf.grids.coords.copy()
            other.grids.weights = mf.grids.weights.copy()
            other.conv_tol = 1e-12
            other.kernel(dm0=mf.make_rdm1())
            forces.append(other.nuc_grad_method().kernel())
        numpy.testing.assert_allclose(hess[1, :, 2, :], (forces[0]-forces[1])/(2*eps), atol=2e-6)

    def test_vxc_deriv1_inactive_orbitals(self):
        # The molecules are separated along x because grids are sorted by x first.
        # In most blocks, all orbitals of one molecule are negligible.
        mol = gto.M(atom='''
            O 0 0     0; H 0 -.757   .587; H 0 .757   .587
            O 12 0    0; H 12 -.757  .587; H 12 .757  .587''',
            basis='6-31g', spin=4)
        # The orbitals of the two molecules are degenerate. With spin=4, both
        # orbitals of each pair are occupied, and the density is well defined.
        h1e = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
        for xc, ref in (('svwn', 1.0037333746253), ('b88,p86', 1.2242199388805),
                        ('tpss', 0.5441411539347)):
            mf = dft.KS(mol, xc=xc)
            mf.grids.level = 1
            mo_energy, mo_coeff = mf.eig(numpy.array([h1e, h1e]), mol.intor('int1e_ovlp'))
            mo_occ = mf.get_occ(mo_energy, mo_coeff)
            v1 = uks_hess._get_vxc_deriv1(mf.Hessian(), mo_coeff, mo_occ, 2000)
            self.assertAlmostEqual(lib.fp(numpy.array(v1)), ref, 6)
            # Compare to the results without removing any orbitals
            mf._numint.fxc_ao_cutoff = -1
            v0 = uks_hess._get_vxc_deriv1(mf.Hessian(), mo_coeff, mo_occ, 2000)
            self.assertAlmostEqual(abs(numpy.array(v1)-numpy.array(v0)).max(), 0, 11)
            # The response of the XC potential disappears without any orbitals
            mf._numint.fxc_ao_cutoff = 1e9
            v0 = uks_hess._get_vxc_deriv1(mf.Hessian(), mo_coeff, mo_occ, 2000)
            self.assertTrue(abs(numpy.array(v1)-numpy.array(v0)).max() > 1e-2)


if __name__ == "__main__":
    print("Full Tests for UKS Hessian")
    unittest.main()
