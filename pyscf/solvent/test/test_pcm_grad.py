# Copyright 2023 The GPU4PySCF Authors. All Rights Reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import unittest
import numpy
from pyscf import scf, gto, mcscf, solvent, cc, lib, tddft, tdscf
from pyscf.solvent import pcm
from pyscf.solvent.grad import pcm as pcm_grad

def setUpModule():
    global mol, epsilon, lebedev_order
    mol = gto.Mole()
    mol.atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
    '''
    mol.basis = 'sto3g'
    mol.output = '/dev/null'
    mol.build(verbose=6)
    mol.nelectron = mol.nao * 2
    epsilon = 35.9
    lebedev_order = 3

    global dx, mol0, mol1, mol2
    dx = 1e-4
    mol0 = gto.M(atom='H 0 0 0; H 0 1 1.2; H 1. .1 0; H .5 .5 1', unit='B', verbose=0)
    mol1 = gto.M(atom='H 0 0 %g; H 0 1 1.2; H 1. .1 0; H .5 .5 1'%(-dx), unit='B', verbose=0)
    mol2 = gto.M(atom='H 0 0 %g; H 0 1 1.2; H 1. .1 0; H .5 .5 1'%dx, unit='B', verbose=0)
    dx = 2.0*dx

def tearDownModule():
    global mol, mol0, mol1, mol2
    mol.stdout.close()
    del mol, mol0, mol1, mol2

def _grad_with_solvent(method, unrestricted=False):
    cm = pcm.PCM(mol)
    cm.eps = epsilon
    cm.verbose = 0
    cm.lebedev_order = 3
    cm.method = method
    if unrestricted:
        mf = scf.UHF(mol).PCM(cm)
    else:
        mf = scf.RHF(mol).PCM(cm)
    mf.verbose = 0
    mf.conv_tol = 1e-12
    mf.kernel()

    g = mf.nuc_grad_method()
    grad = g.kernel()
    return grad

class KnownValues(unittest.TestCase):
    def test_dA_dF(self):
        cm = pcm.PCM(mol)
        cm.lebedev_order = 3
        cm.method = 'IEF-PCM'
        cm.build()

        dF, dA = pcm_grad.get_dF_dA(cm.surface)
        dD, dS, dSii = pcm_grad.get_dD_dS(cm.surface, dF, with_S=True, with_D=True)

        def get_FADS(mol):
            mol.build()
            cm = pcm.PCM(mol)
            cm.lebedev_order = 3
            cm.method = 'IEF-PCM'
            cm.build()
            F = cm.surface['switch_fun']
            A = cm._intermediates['A']
            D = cm._intermediates['D']
            S = cm._intermediates['S']
            return F, A, D, S

        eps = 1e-5
        for ia in range(mol.natm):
            p0,p1 = cm.surface['gslice_by_atom'][ia]
            for j in range(3):
                coords = mol.atom_coords(unit='B')
                coords[ia,j] += eps
                mol.set_geom_(coords, unit='B')
                mol.build()
                F0, A0, D0, S0 = get_FADS(mol)

                coords[ia,j] -= 2.0*eps
                mol.set_geom_(coords, unit='B')
                mol.build()
                F1, A1, D1, S1 = get_FADS(mol)

                coords[ia,j] += eps
                mol.set_geom_(coords, unit='B')
                dF0 = (F0 - F1)/(2.0*eps)
                dA0 = (A0 - A1)/(2.0*eps)
                dD0 = (D0 - D1)/(2.0*eps)
                dS0 = (S0 - S1)/(2.0*eps)

                assert numpy.linalg.norm(dF0 - dF[:,ia,j]) < 1e-8
                assert numpy.linalg.norm(dA0 - dA[:,ia,j]) < 1e-8

                # the diagonal entries are calculated separately
                assert numpy.linalg.norm(dSii[:,ia,j] - numpy.diag(dS0)) < 1e-8
                numpy.fill_diagonal(dS0, 0)

                dS_ia = numpy.zeros_like(dS0)
                dS_ia[p0:p1] = dS[p0:p1,:,j]
                dS_ia[:,p0:p1] -= dS[:,p0:p1,j]
                assert numpy.linalg.norm(dS0 - dS_ia) < 1e-8

                dD_ia = numpy.zeros_like(dD0)
                dD_ia[p0:p1] = dD[p0:p1,:,j]
                dD_ia[:,p0:p1] -= dD[:,p0:p1,j]
                assert numpy.linalg.norm(dD0 - dD_ia) < 1e-8

    def test_grad_CPCM(self):
        grad = _grad_with_solvent('C-PCM')
        g0 = numpy.asarray(
            [[ 4.65578319e-15,  5.62862593e-17, -1.61722589e+00],
            [ 1.07512481e+00,  5.66523976e-17,  8.08612943e-01],
            [-1.07512481e+00, -7.81228374e-17,  8.08612943e-01]]
        )
        print(f"Gradient error in RHF with CPCM: {numpy.linalg.norm(g0 - grad)}")
        assert numpy.linalg.norm(g0 - grad) < 1e-6

    def test_grad_COSMO(self):
        grad = _grad_with_solvent('COSMO')
        g0 = numpy.asarray(
            [[-8.53959617e-16, -4.87015595e-16, -1.61739114e+00],
            [ 1.07538942e+00,  7.78180254e-16,  8.08695569e-01],
            [-1.07538942e+00, -1.70254021e-16,  8.08695569e-01]])
        print(f"Gradient error in RHF with COSMO: {numpy.linalg.norm(g0 - grad)}")
        assert numpy.linalg.norm(g0 - grad) < 1e-6

    def test_grad_IEFPCM(self):
        grad = _grad_with_solvent('IEF-PCM')
        g0 = numpy.asarray(
            [[-4.41438069e-15,  2.20049192e-16, -1.61732554e+00],
             [ 1.07584098e+00, -5.28912700e-16,  8.08662770e-01],
            [-1.07584098e+00,  2.81699314e-16,  8.08662770e-01]]
        )
        print(f"Gradient error in RHF with IEFPCM: {numpy.linalg.norm(g0 - grad)}")
        assert numpy.linalg.norm(g0 - grad) < 1e-6

    def test_grad_SSVPE(self):
        grad = _grad_with_solvent('SS(V)PE')
        # Note: This reference value is obtained via finite difference with dx = 1e-5
        #       QChem 6.1 has a bug in SSVPE gradient, they use the IEFPCM gradient algorithm
        #       to compute SSVPE gradient, which is wrong.
        g0 = numpy.asarray([
            [ 0.00000000e+00, -7.10542736e-10, -1.63195623e+00],
            [ 1.07705138e+00,  2.13162821e-09,  8.15978117e-01],
            [-1.07705138e+00, -2.13162821e-09,  8.15978116e-01],
        ])
        print(f"Gradient error in RHF with SS(V)PE: {numpy.linalg.norm(g0 - grad)}")
        assert numpy.linalg.norm(g0 - grad) < 1e-6

    def test_uhf_grad_IEFPCM(self):
        grad = _grad_with_solvent('IEF-PCM', unrestricted=True)
        g0 = numpy.asarray(
            [[-5.46822686e-16, -3.41150050e-17, -1.61732554e+00],
            [ 1.07584098e+00, -1.52839767e-16,  8.08662770e-01],
            [-1.07584098e+00,  1.51295204e-16,  8.08662770e-01]]
        )
        print(f"Gradient error in UHF with IEFPCM: {numpy.linalg.norm(g0 - grad)}")
        assert numpy.linalg.norm(g0 - grad) < 1e-6

    def test_casci_grad(self):
        mf = scf.RHF(mol0).PCM().run()
        mc = solvent.PCM(mcscf.CASCI(mf, 2, 2))
        e, de = mc.nuc_grad_method().as_scanner()(mol0)

        mf = scf.RHF(mol1).run()
        mc1 = solvent.PCM(mcscf.CASCI(mf, 2, 2)).run()
        e1 = mc1.e_tot
        mf = scf.RHF(mol2).run()
        mc2 = solvent.PCM(mcscf.CASCI(mf, 2, 2)).run()
        e2 = mc2.e_tot
        self.assertAlmostEqual((e2-e1)/dx, de[0,2], 3)


    def test_casscf_grad(self):
        mf = scf.RHF(mol0).PCM().run()
        mc = solvent.PCM(mcscf.CASSCF(mf, 2, 2)).set(conv_tol=1e-9)
        mc_g = mc.nuc_grad_method().as_scanner()
        e, de = mc_g(mol0)

        mf = scf.RHF(mol1).run()
        mc1 = solvent.PCM(mcscf.CASSCF(mf, 2, 2)).run(conv_tol=1e-9)
        e1 = mc1.e_tot
        mf = scf.RHF(mol2).run()
        mc2 = solvent.PCM(mcscf.CASSCF(mf, 2, 2)).run(conv_tol=1e-9)
        e2 = mc2.e_tot

        self.assertAlmostEqual((e2-e1)/dx, de[0,2], 2)

    def test_ccsd_grad(self):
        mf = scf.RHF(mol0).PCM()
        mf.conv_tol = 1e-12
        mf.kernel()
        mycc = cc.CCSD(mf).PCM()
        mycc.with_solvent.conv_tol = 1e-12
        mycc.conv_tol = 1e-12
        mycc.kernel()
        e, de = mycc.nuc_grad_method().as_scanner()(mol0)

        mf = scf.RHF(mol1)
        mf.conv_tol = 1e-12
        mf.kernel()
        mycc1 = solvent.PCM(cc.CCSD(mf))
        mycc1.with_solvent.conv_tol = 1e-12
        mycc1.conv_tol = 1e-12
        mycc1.kernel()
        e1 = mycc1.e_tot

        mf = scf.RHF(mol2)
        mf.conv_tol = 1e-12
        mf.run()
        mycc2 = solvent.PCM(cc.CCSD(mf))
        mycc2.with_solvent.conv_tol = 1e-12
        mycc2.conv_tol = 1e-12
        mycc2.kernel()
        e2 = mycc2.e_tot

        self.assertAlmostEqual((e2-e1)/dx, de[0,2], 3)

    @unittest.skip('PCM-TDDFT gradients not available')
    def test_scanner(self):
        mol = gto.M(atom='H  0.  0.  1.804; F  0.  0.  0.', verbose=0, unit='B')
        td = mol.RHF().PCM().TDA(equilibrium_solvation=True).Gradients()
        scan = td.as_scanner()
        e, de = scan('H 0 0 0; F .1 0 2.1')

        mol0 = gto.M(atom='H 0 0 0; F .1 0 2.1', verbose=0, unit='B')
        td_ref = mol0.RHF().PCM().run(conf_tol=1e-12).TDA(equilibrium_solvation=True).run(conf_tol=1e-10)
        ref = td_ref.Gradients().kernel()
        assert abs(e - -98.20379057832794) < 1e-8
        assert abs(e - td_ref.e_tot[0]) < 1e-8
        assert abs(de[0,0] - 0.011132973) < 1e-5
        assert abs(abs(ref - de).max()) < 1e-5

        mol1 = gto.M(atom='H 0 0 -0.001; F .1 0 2.1', verbose=0, unit='B')
        td1 = mol1.RHF().PCM().run(conf_tol=1e-12).TDA(equilibrium_solvation=True).run(conf_tol=1e-10)
        mol2 = gto.M(atom='H 0 0  0.001; F .1 0 2.1', verbose=0, unit='B')
        td2 = mol2.RHF().PCM().run(conf_tol=1e-12).TDA(equilibrium_solvation=True).run(conf_tol=1e-10)
        assert abs((td2.e_tot[0]-td1.e_tot[0])/0.002- de[0,2]) < 1e-5

    def test_grad_lazy_run(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='631g', verbose=0)
        g = mol.RHF().PCM().Gradients().run()
        assert abs(lib.fp(g.de) - 0.06742803540514217) < 1e-6

    def test_iswig_grad(self):
        mol = gto.M(
            atom = """
                H 0 0 0
                F 1 0 0.1
            """,
            basis = "6-31g",
            verbose = 0,
        )

        mf = mol.RHF().PCM()
        mf.with_solvent.method = 'C-PCM'
        mf.with_solvent.lebedev_order = 7
        mf.with_solvent.eps = 78
        mf.with_solvent.surface_discretization_method = "iswig"
        mf.conv_tol = 1e-12
        mf.kernel()
        assert mf.converged

        test_gradient = mf.Gradients().kernel()

        # ref_gradient = numpy.empty([mol.natm, 3])

        # def get_e(mol):
        #     mf = mol.RHF().PCM()
        #     mf.with_solvent.method = 'C-PCM'
        #     mf.with_solvent.lebedev_order = 7
        #     mf.with_solvent.eps = 78
        #     mf.with_solvent.surface_discretization_method = "iswig"
        #     mf.conv_tol = 1e-12
        #     e = mf.kernel()
        #     assert mf.converged
        #     return e

        # dx = 4e-5
        # mol_copy = mol.copy()
        # for i_atom in range(mol.natm):
        #     for i_xyz in range(3):
        #         xyz_p = mol.atom_coords()
        #         xyz_p[i_atom, i_xyz] += dx
        #         mol_copy.set_geom_(xyz_p, unit='Bohr')
        #         mol_copy.build()
        #         e_p = get_e(mol_copy)

        #         xyz_m = mol.atom_coords()
        #         xyz_m[i_atom, i_xyz] -= dx
        #         mol_copy.set_geom_(xyz_m, unit='Bohr')
        #         mol_copy.build()
        #         e_m = get_e(mol_copy)

        #         ref_gradient[i_atom, i_xyz] = (e_p - e_m) / (2 * dx)
        # print(repr(ref_gradient))

        ref_gradient = numpy.array([
            [-6.76381013e-02,  8.88178420e-10, -6.88678181e-03],
            [ 6.76381010e-02,  0.00000000e+00,  6.88678217e-03]
        ])

        assert numpy.max(numpy.abs(test_gradient - ref_gradient)) < 1e-7

    def test_cartesian_basis_grad(self):
        mol = gto.M(
            atom = """
                H 0 0 0
                F 1 0 0.1
            """,
            basis = "def2-tzvp",
            cart = 1,
            verbose = 0,
        )
        mf = scf.RHF(mol).PCM()
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = 35.9

        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged

        test_gradient = mf.Gradients().kernel()

        ref_gradient = numpy.array([
            [ -0.090575,     -0.000000,     -0.009052],
            [  0.090575,      0.000000,      0.009052],
        ])

        assert numpy.max(numpy.abs(test_gradient - ref_gradient)) < 1e-6

    def test_chunked_dSdD_vs_full(self):
        '''Verify chunked row-by-row contractions match full-matrix get_dD_dS.'''
        cm = pcm.PCM(mol)
        cm.lebedev_order = 3
        cm.method = 'IEF-PCM'
        cm.eps = epsilon
        cm.build()

        mf = scf.RHF(mol).PCM(cm)
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        cm._get_vind(mf.make_rdm1())

        dF, dA = pcm_grad.get_dF_dA(cm.surface)
        dD_full, dS_full, dSii_full = pcm_grad.get_dD_dS(
            cm.surface, dF, with_S=True, with_D=True)

        gridslice = cm.surface['gslice_by_atom']
        q = cm._intermediates['q']
        v_grids = cm._intermediates['v_grids']
        A = cm._intermediates['A']
        K = cm._intermediates['K']
        vK_1 = numpy.linalg.solve(K.T, v_grids)

        dS_t = dS_full.transpose([2,0,1])
        dD_t = dD_full.transpose([2,0,1])
        ref_S = 0.5*(vK_1 * dS_t.dot(q)).T
        ref_S -= 0.5*numpy.einsum('i,xij,j->jx', vK_1, dS_t, q)
        ref_S = numpy.asarray(
            [numpy.sum(ref_S[p0:p1], axis=0) for p0, p1 in gridslice])

        Av = A * v_grids
        ref_D = 0.5*numpy.einsum('i,xij,j->ix', vK_1, dD_t, Av)
        ref_D -= 0.5*numpy.einsum('i,xij,j->jx', vK_1, dD_t, Av)
        ref_D = numpy.asarray(
            [numpy.sum(ref_D[p0:p1], axis=0) for p0, p1 in gridslice])

        results_S, results_D, _ = pcm_grad._contract_dSdD_rows(
            cm.surface,
            contractions_S=[(vK_1, q)],
            contractions_D=[(vK_1, Av)],
            contractions_DT=[],
            gridslice=gridslice,
            max_memory=0.5)

        self.assertLess(numpy.linalg.norm(results_S[0] - ref_S), 1e-12)
        self.assertLess(numpy.linalg.norm(results_D[0] - ref_D), 1e-12)

    def test_grad_solver_low_memory(self):
        '''Verify grad_solver produces correct results with tiny max_memory.'''
        for method in ['C-PCM', 'IEF-PCM', 'SS(V)PE']:
            cm = pcm.PCM(mol)
            cm.lebedev_order = 3
            cm.method = method
            cm.eps = epsilon
            cm.verbose = 0
            cm.build()

            mf = scf.RHF(mol).PCM(cm)
            mf.verbose = 0
            mf.conv_tol = 1e-12
            mf.kernel()
            dm = mf.make_rdm1()

            cm.max_memory = 100000
            ref = pcm_grad.grad_solver(cm, dm)

            cm.max_memory = 0.1
            low = pcm_grad.grad_solver(cm, dm)

            self.assertLess(numpy.linalg.norm(ref - low), 1e-12,
                            msg=f'{method} grad mismatch with low memory')

    def test_rks_grad_low_memory(self):
        '''Verify RKS gradient is unaffected by small max_memory.'''
        from pyscf import dft
        mol_h2o = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                        basis='sto-3g', verbose=0)
        mf = dft.RKS(mol_h2o)
        mf.xc = 'pbe'
        mf.conv_tol = 1e-12
        mf.kernel()
        ref = mf.nuc_grad_method().kernel()

        mf2 = dft.RKS(mol_h2o)
        mf2.xc = 'pbe'
        mf2.conv_tol = 1e-12
        mf2.kernel()
        g2 = mf2.nuc_grad_method()
        g2.max_memory = 50
        low = g2.kernel()

        self.assertLess(numpy.linalg.norm(ref - low), 1e-10,
                        msg='RKS-PBE gradient changed with low max_memory')

    def test_empty_surface(self):
        '''ngrids == 0 returns zeros without error.'''
        results_S, results_D, results_DT = pcm_grad._contract_dSdD_rows(
            {'grid_coords': numpy.zeros((0, 3)), 'charge_exp': numpy.zeros(0)},
            contractions_S=[(numpy.zeros(0), numpy.zeros(0))],
            contractions_D=[(numpy.zeros(0), numpy.zeros(0))],
            contractions_DT=[],
            gridslice=[[0,0], [0,0]],
            max_memory=1.0)
        self.assertEqual(results_S[0].shape, (2, 3))
        self.assertTrue(numpy.allclose(results_S[0], 0))
        self.assertTrue(numpy.allclose(results_D[0], 0))

    def test_contract_dSdD_peak_memory(self):
        '''tracemalloc: peak memory stays within budget with uneven final chunk.'''
        import tracemalloc
        mol_t = gto.M(atom='O 0 0 0.117; H -0.757 0 -0.470; H 0.757 0 -0.470',
                      basis='sto3g', verbose=0)
        cm = pcm.PCM(mol_t)
        cm.lebedev_order = 17
        cm.method = 'IEF-PCM'
        cm.eps = epsilon
        cm.build()

        mf = scf.RHF(mol_t).PCM(cm)
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        cm._get_vind(mf.make_rdm1())

        surface = cm.surface
        ngrids = surface['grid_coords'].shape[0]
        gridslice = surface['gslice_by_atom']
        q = cm._intermediates['q']
        v_grids = cm._intermediates['v_grids']
        A = cm._intermediates['A']
        K = cm._intermediates['K']
        vK_1 = numpy.linalg.solve(K.T, v_grids)
        Av = A * v_grids

        max_memory_mb = 0.3
        # Verify uneven final chunk: chunk_size should not divide ngrids evenly
        peak_arrays = 20
        chunk_size = max(1, int(max_memory_mb * 1e6 / (ngrids * 8 * peak_arrays)))
        self.assertGreater(ngrids % chunk_size, 0,
                           msg=f'ngrids={ngrids} chunk={chunk_size}: need uneven final chunk')

        tracemalloc.start()
        results_S, results_D, _ = pcm_grad._contract_dSdD_rows(
            surface,
            contractions_S=[(vK_1, q)],
            contractions_D=[(vK_1, Av)],
            contractions_DT=[],
            gridslice=gridslice,
            max_memory=max_memory_mb)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Verify correctness
        ref_S, ref_D, _ = pcm_grad._contract_dSdD_rows(
            surface,
            contractions_S=[(vK_1, q)],
            contractions_D=[(vK_1, Av)],
            contractions_DT=[],
            gridslice=gridslice,
            max_memory=100000)
        self.assertLess(numpy.linalg.norm(results_S[0] - ref_S[0]), 1e-12)
        self.assertLess(numpy.linalg.norm(results_D[0] - ref_D[0]), 1e-12)

        # Peak memory: chunk allocation + accumulator arrays + Python overhead
        accum_bytes = 4 * ngrids * 3 * 8
        budget = max_memory_mb * 1e6 + accum_bytes + 200_000
        self.assertLess(peak, budget,
                        msg=f'Peak {peak/1e6:.3f} MB > budget {budget/1e6:.3f} MB '
                            f'(ngrids={ngrids}, chunk={chunk_size})')

    def test_rks_grid_response_low_memory(self):
        '''get_vxc_full_response output matches with low max_memory.'''
        from pyscf import dft
        mol_t = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                      basis='sto-3g', verbose=0)
        mf = dft.RKS(mol_t)
        mf.xc = 'pbe'
        mf.conv_tol = 1e-12
        mf.kernel()

        g = mf.nuc_grad_method()
        g.grid_response = True
        ref = g.kernel()

        mf2 = dft.RKS(mol_t)
        mf2.xc = 'pbe'
        mf2.conv_tol = 1e-12
        mf2.kernel()
        g2 = mf2.nuc_grad_method()
        g2.grid_response = True
        g2.max_memory = 0.5
        low = g2.kernel()

        self.assertLess(numpy.linalg.norm(ref - low), 1e-10,
                        msg='RKS-PBE grid_response gradient changed with low max_memory')

if __name__ == "__main__":
    print("Full Tests for Gradient of PCMs")
    unittest.main()
