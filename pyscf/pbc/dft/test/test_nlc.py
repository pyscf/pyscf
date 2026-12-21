#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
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
import numpy as np
import scipy.integrate
from pyscf import lib
from pyscf.dft import libxc
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import dft as pbcdft
from pyscf.pbc import tools
from pyscf.pbc.dft import gen_grid, numint, vv10, vdwdf


def setUpModule():
    global cell, grids, rho
    cell = pbcgto.M(atom='He 0 0 0; He 1.5 1.3 1.1', a=np.eye(3)*5., unit='B',
                    basis=[[0, [1.2, 1.]], [0, [.4, 1.]], [1, [.6, 1.]]],
                    mesh=[12]*3, verbose=0)
    grids = gen_grid.UniformGrids(cell).build()
    ao = cell.pbc_eval_gto('GTOval_sph_deriv1', grids.coords)
    dm = cell.RKS().get_init_guess()
    rho = np.einsum('xgi,ij,gj->xg', ao, dm, ao[0])
    rho[1:4] *= 2

def tearDownModule():
    global cell, grids, rho
    del cell, grids, rho


def _model_density(separation):
    '''Two He-like Gaussian densities on the z axis of a 7x7x9 Bohr cell, and
    their analytic gradient, on a 48x48x60 grid'''
    cell = pbcgto.M(atom='He 0 0 0', a=np.diag([7., 7., 9.]), unit='B',
                    basis=[[0, [1., 1.]]], mesh=[48, 48, 60], verbose=0)
    grids = gen_grid.UniformGrids(cell)
    coords = grids.coords
    rho = np.zeros((4, len(coords)))
    centers = [[3.5, 3.5, 4.5 - separation/2], [3.5, 3.5, 4.5 + separation/2]]
    images = lib.cartesian_prod([[-1, 0, 1]] * 3).dot(cell.lattice_vectors())
    for center in centers:
        for L in images:
            dr = coords - (np.asarray(center) + L)
            r2 = np.einsum('gx,gx->g', dr, dr)
            for alpha in [.5, 1.5]:
                g = (alpha/np.pi)**1.5 * np.exp(-alpha*r2)
                rho[0] += g
                rho[1:4] -= 2*alpha * dr.T * g
    return cell, grids, rho

class KnownValues(unittest.TestCase):
    def test_dion_kernel(self):
        # Regression values of the converged quadrature; the asymptote and the
        # sum rule are checked against exact properties below
        phi = vdwdf.dion_kernel([1e-3, .5, 1., 1.], [1e-3, .5, 1., 3.])
        self.assertAlmostEqual(phi[0], 4.1669971, 6)
        self.assertAlmostEqual(phi[1], 0.38000683, 7)
        self.assertAlmostEqual(phi[2], 0.11747329, 7)
        self.assertAlmostEqual(phi[3], 0.0023708552, 9)

    def test_dion_kernel_asymptote(self):
        # Just below the switch to the asymptotic form, the quadrature result
        # must agree with -C/(d1^2 d2^2 (d1^2+d2^2))
        d1 = np.array([11.9, 11.9])
        d2 = np.array([11.9, 15.])
        asymptote = -vdwdf.C_ASYM / (d1**2 * d2**2 * (d1**2 + d2**2))
        phi = vdwdf.dion_kernel(d1, d2)
        self.assertAlmostEqual(abs(phi/asymptote - 1).max(), 0, 3)

    def test_vdwdf_kernel_sum_rule(self):
        # int d^3d phi(d, d) = 0: no nonlocal correlation for a uniform gas.
        # F0 is a spline in ln(kappa), so F0(0.) is F_0 at kappa = 1, the
        # scale of the kernel.
        F0_at_zero, F0 = vdwdf._kernel_table()[0]
        self.assertAlmostEqual(F0_at_zero / F0(0.), 0, 4)

    def test_vdwdf_kernel_interpolation(self):
        # Interpolated phi_{q q'}(k) vs the transform for the exact (q, q')
        q1, q2 = .37, 1.9
        k = np.array([0., .3, 1., 3.])
        exact = vdwdf._radial_transform(q2/q1, k/q1) / q1**3
        p1 = vdwdf.vv10._spline_basis(np.array([q1]), vdwdf.Q_MESH)[0][:,0]
        p2 = vdwdf.vv10._spline_basis(np.array([q2]), vdwdf.Q_MESH)[0][:,0]
        interpolated = sum(p1[a] * p2[b] * vdwdf._kernel_G(a, b, k)
                           for a in range(vdwdf.NQ) for b in range(vdwdf.NQ))
        self.assertAlmostEqual(abs(interpolated - exact).max() / abs(exact).max(), 0, 3)

    def test_vdwdf_uniform_density(self):
        uniform = np.zeros_like(rho)
        uniform[0] = .1
        exc = vdwdf.vdwdf_nlc(uniform, cell, cell.mesh, vdwdf.ZAB['VDW-DF2'])[0]
        e_nl = np.dot(uniform[0] * grids.weights, exc)
        # Scale of the cancelling contributions, n^2 vol q0^-3
        scale = .1**2 * cell.vol / (3*np.pi**2*.1)
        self.assertAlmostEqual(e_nl / scale, 0, 5)

    def test_vdwdf_energy(self):
        exc = vdwdf.vdwdf_nlc(rho, cell, cell.mesh, vdwdf.ZAB['VDW-DF'])[0]
        self.assertAlmostEqual(np.dot(rho[0]*grids.weights, exc), 0.0412394397, 8)
        exc = vdwdf.vdwdf_nlc(rho, cell, cell.mesh, vdwdf.ZAB['VDW-DF2'])[0]
        self.assertAlmostEqual(np.dot(rho[0]*grids.weights, exc), 0.0351712760, 8)

    def test_vdwdf_potential(self):
        zab = vdwdf.ZAB['VDW-DF2']
        drho = rho * .05 * np.random.default_rng(1).standard_normal(rho.shape)
        def energy(rho):
            return np.dot(rho[0]*grids.weights, vdwdf.vdwdf_nlc(rho, cell, cell.mesh, zab)[0])
        step = 1e-4
        de_fd = (energy(rho + step*drho) - energy(rho - step*drho)) / (2*step)
        vxc = vdwdf.vdwdf_nlc(rho, cell, cell.mesh, zab)[1]
        dsigma = 2 * np.einsum('xg,xg->g', rho[1:4], drho[1:4])
        de_analytic = np.dot(grids.weights, vxc[0]*drho[0] + vxc[1]*dsigma)
        self.assertAlmostEqual(de_analytic, de_fd, 10)


    def test_vdwdf_vs_libvdwxc(self):
        # Reference values computed with libvdwxc 0.5.0 (vdwxc_calculate) for
        # the same density and sigma on the same grid
        ref_nl = {3.5: {'vdw-df': 0.0407197541, 'vdw-df2': 0.0335804876},
                  4.5: {'vdw-df': 0.0407431672, 'vdw-df2': 0.0334506514}}
        e_nl = {}
        for separation in (3.5, 4.5):
            cell, grids, rho = _model_density(separation)
            for xc in ('vdw-df', 'vdw-df2'):
                exc = vdwdf.vdwdf_nlc(rho, cell, grids.mesh,
                                      vdwdf.ZAB[xc.upper()])[0]
                e_nl[separation, xc] = np.dot(exc * rho[0], grids.weights)

        for xc in ('vdw-df', 'vdw-df2'):
            # libvdwxc uses QE's kernel table (see the vdwdf module docstring):
            # the total nonlocal energies differ by 0.2%, their change wrt
            # larger separation agrees to 1e-6 Ha
            self.assertAlmostEqual(e_nl[3.5, xc], ref_nl[3.5][xc], delta=1.5e-4)
            de = e_nl[3.5, xc] - e_nl[4.5, xc]
            de_ref = ref_nl[3.5][xc] - ref_nl[4.5][xc]
            self.assertAlmostEqual(de, de_ref, delta=5e-6)

    def test_vdwdf_scf_vs_cp2k_high_cost(self):
        # Reference values computed with CP2K 2026.2 for the same basis and
        # pseudopotentials (DZVP-MOLOPT-SR-GTH, GTH-PBE), 200 Ry cutoff,
        # vdW-DF on a 150 Ry grid. CP2K uses QE's kernel table, so the nonlocal contributions
        # E(PBE + vdW-DF) - E(PBE) differ by 4e-4 Ha (see the module
        # docstring); their change between the two geometries is compared.
        e_nl = []
        for separation in (3.5, 4.5):
            z0 = 4.5 - separation / 2
            cell = pbcgto.M(a=np.diag([6., 6., 9.]),
                            atom=[['Ar', [3., 3., z0]],
                                  ['Ar', [3., 3., z0 + separation]]],
                            basis='gth-dzvp-molopt-sr', pseudo='gth-pbe',
                            ke_cutoff=100., verbose=0)
            mf = cell.RKS(xc='pbe')
            mf.conv_tol = 1e-9
            e_pbe = mf.kernel()
            dm = mf.make_rdm1()
            mf = cell.RKS(xc='pbe')
            mf.nlc = 'vdw-df'
            mf.conv_tol = 1e-9
            e_nl.append(mf.kernel(dm) - e_pbe)
        self.assertAlmostEqual(e_nl[0] - e_nl[1], -8.9167295e-4, 7)
        self.assertAlmostEqual(e_nl[0] - e_nl[1], -8.9432060e-4, delta=5e-6)

    def test_rvv10_kernel_G(self):
        # Analytic Fourier transform vs 4 pi/G int_0^inf R sin(GR) phi(R) dR
        def phi(R, qa, qb):
            return -1.5 / ((qa*R*R+1) * (qb*R*R+1) * ((qa+qb)*R*R+2))
        for qa, qb in [(0.2, 0.2), (0.05, 0.08), (0.01, 0.3)]:
            for G in (0., 0.3, 1.):
                if G == 0:
                    ref = scipy.integrate.quad(
                        lambda R: 4*np.pi*R*R*phi(R, qa, qb), 0, np.inf)[0]
                else:
                    ref = 4*np.pi/G * scipy.integrate.quad(
                        lambda R: R*phi(R, qa, qb), 0, np.inf, weight='sin', wvar=G)[0]
                val = vv10._kernel_G(qa, qb, np.array([G]))[0]
                self.assertAlmostEqual(val / ref, 1, 7, msg=f'q={qa},{qb} G={G}')

    def test_rvv10_potential(self):
        kpts = cell.make_kpts([2,1,1])
        grids = gen_grid.UniformGrids(cell)
        ni = numint.KNumInt()
        ni.nlc_pars = (5.9, 0.0093)
        dm = cell.KRKS(kpts=kpts).get_init_guess()
        # Regression value
        n, e, v = ni.nr_nlc_vxc(cell, grids, 'rvv10', dm, kpts=kpts)
        self.assertAlmostEqual(e, 0.0171267715, 9)

        ddm = np.random.default_rng(5).standard_normal(dm.shape) * (1+.5j)
        ddm = (ddm + ddm.conj().transpose(0,2,1)) * 1e-2
        step = 1e-4
        e_plus = ni.nr_nlc_vxc(cell, grids, 'rvv10', dm + step*ddm, kpts=kpts)[1]
        e_minus = ni.nr_nlc_vxc(cell, grids, 'rvv10', dm - step*ddm, kpts=kpts)[1]
        # The energy is per cell: sum_k Tr(dm_k S_k) = nkpts * nelec
        de_analytic = np.einsum('kij,kji->', v, ddm).real / len(kpts)
        self.assertAlmostEqual(de_analytic, (e_plus - e_minus) / (2*step), 10)

    def test_rvv10_kpts_band(self):
        kpt = cell.make_kpts([2,1,1])[1]
        grids = gen_grid.UniformGrids(cell)
        ni = numint.NumInt()
        dm = cell.RKS(kpt=kpt).get_init_guess()
        v_kpt = ni.nr_nlc_vxc(cell, grids, 'rvv10', dm, kpt=kpt)[2]
        bands = np.vstack([kpt, cell.make_kpts([3,1,1])])
        v_band = ni.nr_nlc_vxc(cell, grids, 'rvv10', dm, kpt=kpt, kpts_band=bands)[2]
        self.assertEqual(v_band.shape, (4,) + dm.shape)
        self.assertAlmostEqual(abs(v_band[0] - v_kpt).max(), 0, 12)
        self.assertAlmostEqual(lib.fp(v_band), 0.0078892568+0.0000616141j, 8)

    def test_rvv10_becke_grids_error(self):
        ni = numint.NumInt()
        grids = gen_grid.BeckeGrids(cell)
        grids.level = 0
        with self.assertRaises(ValueError):
            ni.nr_nlc_vxc(cell, grids, 'rvv10', cell.RKS().get_init_guess())

    def test_named_nlc_functionals(self):
        # A named functional is its semilocal part plus its nonlocal kernel
        mf = cell.RKS(xc='rvv10')
        mf.conv_tol = 1e-10
        e_named = mf.kernel()
        mf = cell.RKS(xc='gga_x_rpw86,gga_c_pbe')
        mf.nlc = 'rvv10'
        mf.conv_tol = 1e-10
        self.assertAlmostEqual(mf.kernel(), e_named, 9)

        # wB97X-rV: the semilocal part of wB97X-V, rVV10 with b = 6.2, C = 0.01
        self.assertEqual(libxc.parse_xc('wb97x-rv'),
                         libxc.parse_xc('wb97x_v'))
        grids = gen_grid.UniformGrids(cell)
        dm = cell.RKS().get_init_guess()
        ni = numint.NumInt()
        e_named = ni.nr_nlc_vxc(cell, grids, 'wb97x-rv', dm)[1]
        ni.nlc_pars = (6.2, 0.01)
        e_pars = ni.nr_nlc_vxc(cell, grids, 'rvv10', dm)[1]
        self.assertAlmostEqual(e_named, e_pars, 12)

    def test_rvv10_kpt_vs_supercell(self):
        # The rVV10 kernel with the parameters of VV10 (b = 5.9)
        kmf = cell.KRKS(xc='pbe', kpts=cell.make_kpts([2,1,1]))
        kmf.nlc = 'rvv10'
        kmf._numint.nlc_pars = (5.9, 0.0093)
        kmf.conv_tol = 1e-10
        e_kpts = kmf.kernel()

        supcell = tools.super_cell(cell, [2,1,1])
        supcell.mesh = [24,12,12]
        smf = supcell.RKS(xc='pbe')
        smf.nlc = 'rvv10'
        smf._numint.nlc_pars = (5.9, 0.0093)
        smf.conv_tol = 1e-10
        e_supcell = smf.kernel() / 2
        self.assertAlmostEqual(e_kpts, -4.9972299443, 8)
        self.assertAlmostEqual(e_kpts, e_supcell, 8)

    def test_rvv10_ksymm(self):
        # The k-point symmetry adapted KRKS gives the energy of the full k-mesh
        he = pbcgto.M(atom='He 0 0 0', a=np.eye(3)*3., unit='B',
                      basis=[[0, [1.2, 1.]], [0, [.4, 1.]], [1, [.6, 1.]]],
                      mesh=[12]*3, space_group_symmetry=True, verbose=0)
        kpts = he.make_kpts([2,2,2])
        e_full = pbcdft.KRKS(he, kpts, xc='pbe').set(nlc='rvv10', conv_tol=1e-10).kernel()
        kpts = he.make_kpts([2,2,2], space_group_symmetry=True, time_reversal_symmetry=True)
        e_ksymm = pbcdft.KRKS(he, kpts, xc='pbe').set(nlc='rvv10', conv_tol=1e-10).kernel()
        self.assertAlmostEqual(e_ksymm, e_full, 9)

    def test_rvv10_vs_cp2k_high_cost(self):
        # Reference values computed with CP2K 2026.2 for the same basis and
        # pseudopotentials (DZVP-MOLOPT-SR-GTH, GTH-PBE), 300 Ry cutoff and
        # 8 k-points; rVV10 (b = 6.3, C = 0.0093) added to PBE, on a 200 Ry
        # grid
        cell = pbcgto.M(a=np.array([[0., 1.7835, 1.7835],
                                    [1.7835, 0., 1.7835],
                                    [1.7835, 1.7835, 0.]]),
                        atom='C 0 0 0; C 0.89175 0.89175 0.89175',
                        basis='gth-dzvp-molopt-sr', pseudo='gth-pbe',
                        ke_cutoff=150., verbose=0)
        kpts = cell.make_kpts([2,2,2])
        mf = pbcdft.KRKS(cell, kpts, xc='pbe')
        mf.conv_tol = 1e-10
        e_pbe = mf.kernel()
        dm = mf.make_rdm1()
        self.assertAlmostEqual(e_pbe, -11.2660539439, delta=1e-5)

        mf = pbcdft.KRKS(cell, kpts, xc='pbe')
        mf.nlc = 'rvv10'
        mf.conv_tol = 1e-10
        e_rvv10 = mf.kernel(dm)
        self.assertAlmostEqual(e_rvv10 - e_pbe, 0.0084391285, delta=3e-5)

    def test_vv10_potential(self):
        kpts = cell.make_kpts([2,1,1])
        grids = gen_grid.UniformGrids(cell)
        ni = numint.KNumInt()
        dm = cell.KRKS(kpts=kpts).get_init_guess()
        # Regression value
        n, e, v = ni.nr_nlc_vxc(cell, grids, 'vv10', dm, kpts=kpts)
        self.assertAlmostEqual(e, 0.0171640506, 9)

        ddm = np.random.default_rng(5).standard_normal(dm.shape) * (1+.5j)
        ddm = (ddm + ddm.conj().transpose(0,2,1)) * 1e-2
        step = 1e-4
        e_plus = ni.nr_nlc_vxc(cell, grids, 'vv10', dm + step*ddm, kpts=kpts)[1]
        e_minus = ni.nr_nlc_vxc(cell, grids, 'vv10', dm - step*ddm, kpts=kpts)[1]
        de_analytic = np.einsum('kij,kji->', v, ddm).real / len(kpts)
        self.assertAlmostEqual(de_analytic, (e_plus - e_minus) / (2*step), 10)


if __name__ == '__main__':
    print("Full Tests for pbc.dft nonlocal correlation (vdW-DF, VV10, rVV10)")
    unittest.main()
