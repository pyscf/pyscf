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
import numpy as np
from pyscf import scf, gto, solvent, mcscf, cc, dft
from pyscf.data import radii
from pyscf.solvent import ddcosmo, pcm

def setUpModule():
    global mol, mol0, epsilon
    mol0 = gto.Mole()
    mol0.atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
    '''
    mol0.basis = 'sto3g'
    mol0.output = '/dev/null'
    mol0.build(verbose=0)
    mol = mol0.copy()
    mol.nelectron = mol.nao * 2
    epsilon = 35.9

def diagonalize(a, b, nroots=5):
    nocc, nvir = a.shape[:2]
    nov = nocc * nvir
    a = a.reshape(nov, nov)
    b = b.reshape(nov, nov)
    h = np.block([[a        , b       ],
                  [-b.conj(),-a.conj()]])
    e, xy = np.linalg.eig(np.asarray(h))
    sorted_indices = np.argsort(e)

    e_sorted = e[sorted_indices]
    xy_sorted = xy[:, sorted_indices]

    e_sorted_final = e_sorted[e_sorted > 1e-3]
    xy_sorted = xy_sorted[:, e_sorted > 1e-3]
    return e_sorted_final[:nroots], xy_sorted[:, :nroots]

def tearDownModule():
    global mol, mol0
    mol.stdout.close()
    mol0.stdout.close()
    del mol, mol0

def _energy_with_solvent(mf, method):
    cm = pcm.PCM(mf.mol)
    cm.eps = epsilon
    cm.verbose = 0
    cm.lebedev_order = 29
    cm.method = method
    mf = mf.PCM(cm)
    e_tot = mf.kernel()
    return e_tot

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_CPCM(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'C-PCM')
        print(f"Energy error in RHF with C-PCM: {numpy.abs(e_tot - -71.19244927767662)}")
        assert numpy.abs(e_tot - -71.19244927767662) < 1e-5

    def test_COSMO(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'COSMO')
        print(f"Energy error in RHF with COSMO: {numpy.abs(e_tot - -71.16259314943571)}")
        assert numpy.abs(e_tot - -71.16259314943571) < 1e-5

    def test_IEFPCM(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'IEF-PCM')
        print(f"Energy error in RHF with IEF-PCM: {numpy.abs(e_tot - -71.19244457024647)}")
        assert numpy.abs(e_tot - -71.19244457024647) < 1e-5

    def test_SSVPE(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'SS(V)PE')
        print(f"Energy error in RHF with SS(V)PE: {numpy.abs(e_tot - -71.13576912425178)}")
        assert numpy.abs(e_tot - -71.13576912425178) < 1e-5

    def test_uhf(self):
        e_tot = _energy_with_solvent(scf.UHF(mol), 'IEF-PCM')
        print(f"Energy error in UHF with IEF-PCM: {numpy.abs(e_tot - -71.19244457024645)}")
        assert numpy.abs(e_tot - -71.19244457024645) < 1e-5

    def test_rks(self):
        e_tot = _energy_with_solvent(dft.RKS(mol, xc='b3lyp'), 'IEF-PCM')
        print(f"Energy error in RKS with IEF-PCM: {numpy.abs(e_tot - -71.67007402042326)}")
        assert numpy.abs(e_tot - -71.67007402042326) < 1e-5

    def test_uks(self):
        e_tot = _energy_with_solvent(dft.UKS(mol, xc='b3lyp'), 'IEF-PCM')
        print(f"Energy error in UKS with IEF-PCM: {numpy.abs(e_tot - -71.67007402042326)}")
        assert numpy.abs(e_tot - -71.67007402042326) < 1e-5

    def test_dfrks(self):
        e_tot = _energy_with_solvent(dft.RKS(mol, xc='b3lyp').density_fit(), 'IEF-PCM')
        print(f"Energy error in DFRKS with IEF-PCM: {numpy.abs(e_tot - -71.67135250643568)}")
        assert numpy.abs(e_tot - -71.67135250643568) < 1e-5

    def test_dfuks(self):
        e_tot = _energy_with_solvent(dft.UKS(mol, xc='b3lyp').density_fit(), 'IEF-PCM')
        print(f"Energy error in DFUKS with IEF-PCM: {numpy.abs(e_tot - -71.67135250643567)}")
        assert numpy.abs(e_tot - -71.67135250643567) < 1e-5

    def test_reset(self):
        mol1 = gto.M(atom='H 0 0 0; H 0 0 .9', basis='cc-pvdz')
        mf = scf.RHF(mol).density_fit().PCM().newton()
        mf = mf.reset(mol1)
        self.assertTrue(mf.mol is mol1)
        self.assertTrue(mf.with_df.mol is mol1)
        self.assertTrue(mf.with_solvent.mol is mol1)
        self.assertTrue(mf._scf.with_df.mol is mol1)
        self.assertTrue(mf._scf.with_solvent.mol is mol1)

        td = mf.TDA()
        td.reset(mol1)
        assert td.mol is mol1
        assert td.with_solvent.mol is mol1
        assert td._scf.mol is mol1
        assert td._scf.with_solvent.mol is mol1

        #tdg = td.Gradients()
        #tdg.reset(mol1)
        #assert tdg.mol is mol1
        #assert tdg.base.mol is mol1
        #assert tdg.base.with_solvent.mol is mol1
        #assert tdg.base._scf.mol is mol1
        #assert tdg.base._scf.with_solvent.mol is mol1

    def test_casci(self):
        mf = scf.RHF(mol0).PCM().run()
        mc = solvent.PCM(mcscf.CASCI(mf,2,2)).run()
        assert numpy.abs(mc.e_tot - -74.97040819700919) < 1e-8

    def test_memory_blocking(self):
        # gh-3266: in the block loops of PCM, the intermediate 3c-integral
        # buffer v_nj must be released before the next block is computed,
        # and the block size must respect the remaining memory budget even
        # when it is tiny (no 400-grids hard floor).
        import weakref
        from pyscf import df
        mol1 = gto.M(atom='''
O  0.  0.  0.
H  0. -0.757 0.587
H  0. 0.757  0.587''', basis='sto3g')
        dm = scf.RHF(mol1).run(conv_tol=1e-9).make_rdm1()
        cm = pcm.PCM(mol1)
        cm.eps = epsilon
        cm.verbose = 0
        cm.max_memory = 0

        refs = []
        n_alive = []
        blk_grids = []
        orig_aux_e2 = df.incore.aux_e2
        def counting_aux_e2(mol_, fakemol_, **kwargs):
            n_alive.append(sum(r() is not None for r in refs))
            blk_grids.append(fakemol_._bas.shape[0])
            out = orig_aux_e2(mol_, fakemol_, **kwargs)
            refs.append(weakref.ref(out))
            return out

        df.incore.aux_e2 = counting_aux_e2
        try:
            epcm_blk, vmat_blk = cm._get_vind(dm[None])
        finally:
            df.incore.aux_e2 = orig_aux_e2

        self.assertGreater(len(blk_grids), 1, 'single block, test ineffective')
        self.assertEqual(max(n_alive), 0, 'v_nj of previous block still alive')
        self.assertLessEqual(max(blk_grids), 8, 'block size exceeds budget')

        cm.max_memory = 2000
        epcm_ref, vmat_ref = cm._get_vind(dm[None])
        self.assertAlmostEqual(epcm_blk, epcm_ref, 12)
        self.assertAlmostEqual(abs(vmat_blk - vmat_ref).max(), 0, 12)

    def test_casscf(self):
        mf = scf.RHF(mol0).run()
        mc1 = solvent.PCM(mcscf.CASSCF(mf, 2, 2)).run(conv_tol=1e-9)
        e1 = mc1.e_tot
        assert numpy.abs(e1 - -74.9704130833207) < 1e-8

    def test_ccsd(self):
        mf = scf.RHF(mol0).PCM()
        mf.conv_tol = 1e-12
        mf.kernel()
        mycc = cc.CCSD(mf).PCM()
        mycc.kernel()
        assert numpy.abs(mycc.e_tot - -75.0172322934944) < 1e-8

    def test_tdhf(self):
        mol = gto.Mole(
            verbose = 5,
            output = '/dev/null',
            atom = [
            ['O', (0. , 0., 0.)],
            ['H', (0. , -0.757, 0.587)],
            ['H', (0. , 0.757, 0.587)], ],
            basis = 'def2svp')

        mf = mol.RHF().PCM()
        mf.with_solvent.method = 'C-PCM'
        mf.with_solvent.lebedev_order = 29 # 302 Lebedev grids
        mf.with_solvent.eps = 78
        mf.run(conv_tol=1e-10)

        td = mf.TDHF()
        es = td.kernel(nstates=5)[0]
        es_gound = es + mf.e_tot
        ref = np.array([-75.61072291, -75.54419399, -75.51949191, -75.45219025, -75.40975027])
        assert abs(es_gound - ref).max() < 1e-6

    def test_with_ecp(self):
        mol = gto.M(
            atom = """
                Al      0.000000    0.000000    0.000000
                F       1.650000    0.000000    0.000000
                F      -0.825000    1.428941    0.000000
                F      -0.825000   -1.428941    0.000000
            """,
            basis = "CRENBL",
            ecp = "CRENBL",
            verbose = 0,
        )

        mf = mol.RHF().PCM()
        mf.with_solvent.method = 'C-PCM'
        mf.with_solvent.lebedev_order = 3
        mf.with_solvent.eps = 78
        mf.conv_tol = 1e-10

        test_energy = mf.kernel()
        test_gradient = mf.Gradients().kernel()

        ### Q-Chem reference input
        # $rem
        # JOBTYPE force
        # METHOD HF
        # BASIS CRENBL
        # ECP CRENBL
        # ECP_FIT false
        # ECP_QUAD true
        # solvent_method          pcm
        # SYMMETRY      FALSE
        # SYM_IGNORE    TRUE
        # MAX_SCF_CYCLES 100
        # PURECART 1111
        # SCF_CONVERGENCE 10
        # THRESH        14
        # $end

        # $pcm
        # Theory CPCM
        # Method SWIG
        # Solver INVERSION
        # HeavyPoints 6
        # $end

        # $solvent
        # Dielectric 78
        # $end
        ref_energy = -73.8339216743
        ref_gradient = numpy.array([
            [ -0.006814,     -0.000000,     -0.000000],
            [ -0.006077,      0.000000,      0.000000],
            [  0.006446,     -0.013978,      0.000000],
            [  0.006446,      0.013978,      0.000000],
        ])

        assert abs(test_energy - ref_energy) < 2e-6
        assert numpy.max(numpy.abs(test_gradient - ref_gradient)) < 1e-5

    def test_iswig(self):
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
        mf.conv_tol = 1e-10

        test_energy = mf.kernel()
        assert mf.converged

        ### Q-Chem reference input
        # $rem
        # JOBTYPE sp
        # METHOD HF
        # BASIS 6-31g
        # solvent_method          pcm
        # SYMMETRY      FALSE
        # SYM_IGNORE    TRUE
        # MAX_SCF_CYCLES 100
        # PURECART 1111
        # SCF_CONVERGENCE 10
        # THRESH        14
        # $end

        # $pcm
        # Theory CPCM
        # Method iSWIG
        # Solver INVERSION
        # HeavyPoints 26
        # HPoints 26
        # $end

        # $solvent
        # Dielectric 78
        # $end

        ### SWIG instead of iSWIG: -99.9889787249
        ref_energy = -99.9890988749

        assert abs(test_energy - ref_energy) < 1e-8

    def test_cartesian_basis(self):
        ### Q-Chem reference input
        # $rem
        # JOBTYPE freq
        # METHOD HF
        # BASIS def2-tzvp
        # solvent_method          pcm
        # SYMMETRY      FALSE
        # SYM_IGNORE    TRUE
        # MAX_SCF_CYCLES 100
        # PURECART 2222
        # SCF_CONVERGENCE 10
        # THRESH        14
        # $end

        # $pcm
        # Theory CPCM
        # Method SWIG
        # Solver INVERSION
        # HeavyPoints 302
        # HPoints 302
        # $end

        # $solvent
        # Dielectric 35.9
        # $end
        mol = gto.M(
            atom = """
                H 0 0 0
                F 1 0 0.1
            """,
            basis = "def2-tzvp",
            cart = 1,
            verbose = 0,
        )
        e_tot = _energy_with_solvent(scf.RHF(mol), 'C-PCM')
        assert numpy.abs(e_tot - -100.0632200433) < 1e-10

class NamedSolvent(unittest.TestCase):
    def test_solvent_name(self):
        # issue #3413
        cm = pcm.PCM(mol0, 'toluene')
        self.assertEqual(cm.solvent, 'toluene')
        self.assertAlmostEqual(cm.eps, 2.3741, 12)
        self.assertAlmostEqual(cm.eps_optical, 1.4961**2, 12)
        self.assertAlmostEqual(cm.get_eps_optical(), 1.4961**2, 12)

    def test_default_solvent(self):
        cm = pcm.PCM(mol0)
        self.assertEqual(cm.solvent, '')
        self.assertAlmostEqual(cm.eps, 78.3553, 12)
        self.assertIsNone(cm.eps_optical)

    def test_water_matches_default_eps(self):
        # Naming water must not change eps away from the default
        cm = pcm.PCM(mol0, 'water')
        self.assertAlmostEqual(cm.eps, ddcosmo.EPS_WATER, 12)

    def test_assign_solvent(self):
        cm = pcm.PCM(mol0)
        cm.solvent = 'acetonitrile'
        self.assertAlmostEqual(cm.eps, 35.688, 12)
        self.assertAlmostEqual(cm.eps_optical, 1.3442**2, 12)
        # eps and eps_optical can be overwritten afterwards
        cm.eps = 35.9
        self.assertAlmostEqual(cm.eps, 35.9, 12)
        self.assertEqual(cm.solvent, 'acetonitrile')

    def test_solvent_name_matching(self):
        for name, ref in (('Water', 'water'),
                          ('DMSO', 'dimethylsulfoxide'),
                          ('thf', 'tetrahydrofuran'),
                          ('hexane', 'n-hexane'),
                          ('N,N-DiMethylFormamide', 'N,N-dimethylformamide'),
                          ('carbontetrachloride', 'carbon tetrachloride')):
            self.assertEqual(pcm.PCM(mol0, name).solvent, ref)

    def test_unknown_solvent(self):
        self.assertRaises(RuntimeError, pcm.PCM, mol0, 'unobtainium')

    def test_solvent_energy(self):
        cm = pcm.PCM(mol0, 'acetonitrile')
        cm.lebedev_order = 29
        e_tot = scf.RHF(mol0).PCM(cm).kernel()

        cm_ref = pcm.PCM(mol0)
        cm_ref.eps = 35.688
        cm_ref.lebedev_order = 29
        e_ref = scf.RHF(mol0).PCM(cm_ref).kernel()
        self.assertAlmostEqual(e_tot, e_ref, 12)

    def test_solvent_name_in_constructor(self):
        e_tot = scf.RHF(mol0).PCM('acetonitrile').kernel()
        e_ref = scf.RHF(mol0).PCM(pcm.PCM(mol0, 'acetonitrile')).kernel()
        self.assertAlmostEqual(e_tot, e_ref, 12)
        e_ref = solvent.PCM(scf.RHF(mol0), 'acetonitrile').kernel()
        self.assertAlmostEqual(e_tot, e_ref, 12)

    def test_solvent_updated_after_build(self):
        cm = pcm.PCM(mol0, 'water')
        cm.build()
        f_epsilon = cm._intermediates['f_epsilon']
        cm.solvent = 'toluene'
        # The intermediates were computed for water. They have to be discarded.
        self.assertFalse(cm._intermediates)
        cm.build()
        self.assertNotAlmostEqual(cm._intermediates['f_epsilon'], f_epsilon, 6)
        eps = cm.eps
        self.assertAlmostEqual(cm._intermediates['f_epsilon'], (eps-1)/eps, 12)

    def test_settings_updated_after_kernel(self):
        # K, R and the surface are cached by the first kernel() call. They must
        # be discarded when a setting they depend on is modified.
        def solvated_rhf():
            cm = pcm.PCM(mol0)
            cm.lebedev_order = 11
            return scf.RHF(mol0).PCM(cm)

        settings = {
            'eps': 4.,
            'method': 'IEF-PCM',
            'lebedev_order': 17,
            'vdw_scale': 1.1,
            'r_probe': .1,
            'radii_table': 1.1 * radii.VDW,
            'surface_discretization_method': 'ISWIG',
        }
        for key, val in settings.items():
            with self.subTest(key=key):
                mf = solvated_rhf()
                e0 = mf.kernel()
                setattr(mf.with_solvent, key, val)
                e_tot = mf.kernel()

                mf_ref = solvated_rhf()
                setattr(mf_ref.with_solvent, key, val)
                e_ref = mf_ref.kernel()
                self.assertGreater(abs(e_ref - e0), 1e-6)
                self.assertAlmostEqual(e_tot, e_ref, 8)

if __name__ == "__main__":
    print("Full Tests for PCMs")
    unittest.main()
