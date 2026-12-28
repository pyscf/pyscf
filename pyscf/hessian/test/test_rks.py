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
from pyscf.hessian import rks as rks_hess
from pyscf.hessian import thermo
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
    # The grids do not move here. Moving one atom away from its own grids is not
    # accurate. Move all the other atoms in the opposite direction instead.
    for ia in range(natm):
        e2ref[ia,ia] = 0
        diag = -e2ref[:,ia].sum(axis=0)
        e2ref[ia,ia] = (diag + diag.T) * .5
    return e2ref

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_unsupported_grid_response(self):
        for cls in (dft.RKS, dft.UKS):
            mf = cls(mol)
            for method in (mf, mf.density_fit()):
                with self.subTest(method=type(method).__name__):
                    hess = method.Hessian().set(grid_response=True)
                    with self.assertRaisesRegex(NotImplementedError, 'grid response'):
                        hess.partial_hess_elec()
                    with self.assertRaisesRegex(NotImplementedError, 'grid response'):
                        hess.make_h1(None, None)

    def test_rks_hess_atmlst(self):
        mf = dft.RKS(mol)
        mf.xc = 'pbe0'
        mf.conv_tol = 1e-14
        e0 = mf.kernel()

        atmlst = [0, 1]
        hess_1 = mf.Hessian().kernel()[atmlst][:, atmlst]
        hess_2 = mf.Hessian().kernel(atmlst=atmlst)
        self.assertAlmostEqual(abs(hess_1-hess_2).max(), 0.0, 4)

    def test_nlc_partial_hess_atmlst(self):
        mf = mol.RKS(xc='wb97m_v')
        mf.grids.level = 0
        mf.nlcgrids.level = 0
        mf.kernel()
        hobj = mf.Hessian()
        ref = hobj.partial_hess_elec()
        atmlst = [2, 0]
        e2 = hobj.partial_hess_elec(atmlst=atmlst)
        self.assertAlmostEqual(abs(e2 - ref[numpy.ix_(atmlst,atmlst)]).max(), 0, 9)

    def test_vxc_deriv2(self):
        # _get_vxc_deriv2 is kept for external packages; check it against _get_exc_deriv2
        for xc in ('lda,vwn', 'pbe,pbe', 'm06l'):
            mf = mol.RKS(xc=xc)
            mf.grids.level = 0
            mf.max_cycle = 1
            mf.kernel()
            hobj = mf.Hessian()
            dm = mf.make_rdm1()
            vxc = rks_hess._get_vxc_deriv2(hobj, mf.mo_coeff, mf.mo_occ, 2000)
            de = rks_hess._get_exc_deriv2(hobj, mf.mo_coeff, mf.mo_occ, range(mol.natm), 2000)
            for ia in range(mol.natm):
                for ja, (q0, q1) in enumerate(mol.aoslice_by_atom()[:ia+1,2:]):
                    ref = numpy.einsum('xypq,pq->xy', vxc[ia][:,:,q0:q1], dm[q0:q1]) * 2
                    self.assertAlmostEqual(abs(de[ia,ja] - ref).max(), 0, 9)

    def test_vxc_diag(self):
        # _get_vxc_diag is kept for external packages. On dense grids it agrees with
        # the diagonal blocks obtained from translational invariance.
        for xc in ('lda,vwn', 'pbe,pbe', 'tpss'):
            mf = mol.RKS(xc=xc)
            mf.grids.level = 7
            mf.max_cycle = 1
            mf.kernel()
            hobj = mf.Hessian()
            dm = mf.make_rdm1()
            args = hobj, mf.mo_coeff, mf.mo_occ
            vxc = rks_hess._get_vxc_diag(*args, 2000)
            de = rks_hess._get_exc_deriv2(*args, range(mol.natm), 2000)
            e2 = rks_hess._get_exc_hess(*args, range(mol.natm), 2000, rks_hess._get_exc_deriv2)
            for ia, (p0, p1) in enumerate(mol.aoslice_by_atom()[:,2:]):
                ref = de[ia,ia] + numpy.einsum('xypq,pq->xy', vxc[:,:,p0:p1], dm[p0:p1]) * 2
                self.assertAlmostEqual(abs(e2[ia,ia] - ref).max(), 0, 3)

    def test_heavy_atom_hess(self):
        # Without grid response, the diagonal blocks of heavy atoms were not accurate
        mol = gto.M(atom='Br 0 0 0; H 0 0 1.41', basis='sto-3g', verbose=0)
        for mf in (mol.RKS(xc='tpss'), mol.RKS(xc='tpss').density_fit()):
            mf.conv_tol = 1e-12
            mf.kernel()
            hess = mf.Hessian().kernel()
            g_scanner = mf.nuc_grad_method().set(grid_response=True).as_scanner()
            e1 = g_scanner(mol.set_geom_('Br 0 0 0.001; H 0 0 1.41', inplace=False))[1]
            e2 = g_scanner(mol.set_geom_('Br 0 0 -.001; H 0 0 1.41', inplace=False))[1]
            self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-3*lib.param.BOHR).max(), 0, 3)

    def test_finite_diff_lda_hess(self):
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7830243692, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        self.assertLess(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 1e-4)

    def test_second_grids_hess(self):
        mf = dft.RKS(mol)
        mf.xc = 'b3lyp5'
        mf.conv_tol = 1e-14
        mf.kernel()
        hess = mf.Hessian().kernel()

        # second_grids == grids reproduces the default hessian
        mf.second_grids = mf.grids
        hess1 = mf.Hessian().kernel()
        self.assertAlmostEqual(abs(hess - hess1).max(), 0, 7)
        mf.second_grids = None

        # A coarse (level-1) secondary grid changes the CPHF response only
        mf.set_second_grids(1)
        hess2 = mf.Hessian().kernel()
        self.assertAlmostEqual(abs(hess - hess2).max(), 0, 4)
        mf.second_grids = None

    def test_finite_diff_b3lyp_hess(self):
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp5'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7592307952, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        self.assertLess(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 1e-4)

    def test_b3lyp_hess_hard(self):
        # Regression for issue #2702: the CPHF Krylov solver must not
        # silently return an inaccurate response for near-parallel
        # right-hand sides (symmetric Hessian perturbations), which would
        # corrupt the analytical Hessian and its harmonic frequencies.
        # Reference frequencies are the most strict analytical values,
        # recorded with the per-root fallback driven to tol = 1e-9.  The
        # default solver reproduces them (its per-RHS fallback refines to
        # tol), while the pre-fix solver is ~3e-3 cm^-1 off, caught by
        # atol=2e-3.
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        freqs = thermo.harmonic_analysis(mol, hess)['freq_wavenumber'].real
        freqs = numpy.sort(freqs[freqs > 100])
        numpy.testing.assert_allclose(
            freqs, [1613.101051, 3874.949861, 4006.008673], atol=2e-3)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_finite_diff_b3lyp_d3_hess_high_cost(self):
        mf = dft.RKS(mol)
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

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_consistency_b3lyp_d3_hess(self):
        mf1 = dft.RKS(mol)
        mf1.conv_tol = 1e-14
        mf1.xc = 'b3lyp'
        mf1.disp = 'd3bj'
        mf1.kernel()
        hess1 = mf1.Hessian().kernel()

        mf2 = dft.RKS(mol)
        mf2.conv_tol = 1e-14
        mf2.xc = 'b3lyp-d3bj'
        mf2.kernel()
        hess2 = mf2.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess1), lib.fp(hess2), 4)

    @unittest.skipIf(dftd4 is None, "requires the dftd4 library")
    def test_finite_diff_b3lyp_d4_hess(self):
        mf = dft.RKS(mol)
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
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'wb97x'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7641925251, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 2)

    def test_finite_diff_m06l_hess_high_cost(self):
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'm06l'
        # Note MGGA hessian is sensitive to grids level
        mf.grids.level = 4
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7671113269563008, 6)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 2)

    def test_finite_diff_lda_hess_high_cost(self):
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'lda,vwn'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), 0.5586943599, 6)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 3)

    def test_finite_diff_b3lyp_hess_high_cost(self):
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'b3lyp5'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), 0.5755835089, 6)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 4)

    def test_finite_diff_m06l_hess_high_cost(self):
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), 0.5479703026, 6)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 3)

    def test_finite_diff_lda_partial_hess_high_cost(self):
        mf = dft.RKS(h4)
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
        mf = dft.RKS(h4)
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
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_d3_hessian(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 1; H 0 1 0', verbose=0)
        mf = mol.RKS(xc='pbe')
        coords = mol.atom_coords()
        eps = 1e-4
        for version in ['d3bj', 'd3cso', 'd3bjatm']:
            with self.subTest(version=version):
                mf.disp = version
                analytic = mf.Hessian().get_dispersion()
                self.assertEqual(analytic.shape, (3, 3, 3, 3))
                numerical = numpy.zeros_like(analytic)
                for i in range(mol.natm):
                    for j in range(3):
                        coords1 = coords.copy()
                        coords1[i,j] += eps
                        mol1 = mol.set_geom_(coords1, unit='Bohr', inplace=False)
                        mf1 = mol1.RKS(xc='pbe')
                        mf1.disp = version
                        g1 = mf1.nuc_grad_method().get_dispersion()
                        coords1[i,j] -= 2*eps
                        mol1 = mol.set_geom_(coords1, unit='Bohr', inplace=False)
                        mf1 = mol1.RKS(xc='pbe')
                        mf1.disp = version
                        g2 = mf1.nuc_grad_method().get_dispersion()
                        numerical[i,:,j,:] = (g1 - g2)/(2*eps)
                numpy.testing.assert_allclose(analytic, numerical, atol=1e-7, rtol=0)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_get_gcp_hessian(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 1; H 0 1 0', verbose=0)
        mf = mol.RKS()
        coords = mol.atom_coords()
        eps = 1e-4
        for method in ['b973c', 'r2scan3c']:
            with self.subTest(method=method):
                mf.gcp = method
                analytic = mf.Hessian().get_gcp()
                self.assertEqual(analytic.shape, (3, 3, 3, 3))
                numerical = numpy.zeros_like(analytic)
                for i in range(mol.natm):
                    for j in range(3):
                        coords1 = coords.copy()
                        coords1[i,j] += eps
                        mol1 = mol.set_geom_(coords1, unit='Bohr', inplace=False)
                        mf1 = mol1.RKS()
                        mf1.gcp = method
                        g1 = mf1.nuc_grad_method().get_gcp()
                        coords1[i,j] -= 2*eps
                        mol1 = mol.set_geom_(coords1, unit='Bohr', inplace=False)
                        mf1 = mol1.RKS()
                        mf1.gcp = method
                        g2 = mf1.nuc_grad_method().get_gcp()
                        numerical[i,:,j,:] = (g1 - g2)/(2*eps)
                numpy.testing.assert_allclose(analytic, numerical, atol=1e-7, rtol=0)

    @unittest.skipIf(dftd3 is None or dftd4 is None, "requires the dftd3 and dftd4 libraries")
    def test_dispersion_ghost_atoms(self):
        mol = gto.M(atom='ghost-H 2 0 0; O 0 0 0; X-H 0 2 0; H 0 0 1; H 0 1 0', verbose=0)
        real_mol = gto.M(atom='O 0 0 0; H 0 0 1; H 0 1 0', verbose=0)
        mf = mol.RKS(xc='pbe')
        real_mf = real_mol.RKS(xc='pbe')
        atom_idx = [1,3,4]
        for version in ['d3bj', 'd4']:
            with self.subTest(version=version):
                mf.disp = real_mf.disp = version
                expected = numpy.zeros([5,5,3,3])
                expected[numpy.ix_(atom_idx,atom_idx)] = real_mf.Hessian().get_dispersion()
                numpy.testing.assert_allclose(mf.Hessian().get_dispersion(), expected, atol=1e-10, rtol=0)


if __name__ == "__main__":
    print("Full Tests for RKS Hessian")
    unittest.main()
