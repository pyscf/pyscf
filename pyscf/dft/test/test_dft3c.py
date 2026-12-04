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

import io
import unittest

from pyscf import dft, gto
from pyscf.lib import logger

try:
    import basis_set_exchange
except ImportError:
    basis_set_exchange = None

try:
    from pyscf.dispersion import gcp as disp_gcp
except ImportError:
    disp_gcp = None

_HAS_GCP = disp_gcp is not None

skip_gcp = unittest.skipIf(not _HAS_GCP, 'pyscf-dispersion not installed')
skip_bse = unittest.skipIf(basis_set_exchange is None,
                           'basis_set_exchange not installed')


class TestDFT3C(unittest.TestCase):
    @skip_gcp
    @skip_bse
    def test_dft3c_b97_3c_energy(self):
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                    basis='def2mtzvp', verbose=0)
        mf = dft.RKS(mol).dft3c('b97-3c').density_fit()
        mf.conv_tol = 1e-10
        e = mf.kernel()
        self.assertAlmostEqual(e, -76.398062389227, 8)
        self.assertAlmostEqual(mf.scf_summary['dispersion'], -0.0008472063436585, 8)
        self.assertAlmostEqual(mf.scf_summary['gcp'], -0.005630371832, 8)

    @skip_gcp
    @skip_bse
    def test_dft3c_r2scan_3c_energy(self):
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                    basis='def2mtzvpp', verbose=0)
        mf = dft.RKS(mol).dft3c('r2scan-3c').density_fit()
        mf.conv_tol = 1e-10
        e = mf.kernel()
        self.assertAlmostEqual(e, -76.418888685035, 8)
        self.assertAlmostEqual(mf.scf_summary['dispersion'], -8.574981232398e-05, 8)
        self.assertAlmostEqual(mf.scf_summary['gcp'], 0.001801492550, 8)

    @skip_gcp
    def test_r2scan_3c_d4_custom_charge_model(self):
        # The D4 correction of r2SCAN-3c uses a custom EEQ charge model
        # (ga=2.0, gc=1.0) and s9=2.0.  This is a special case of the dftd4
        # program (app/driver.f90) that is not encoded in the damping
        # parameter table.  The reference is test_r2scan3c of dftd4
        # (python/dftd4/test_interface.py).
        from pyscf.dispersion import dftd4

        from pyscf.scf import dispersion as disp_mod
        mol = gto.M(atom='''
            H  -2.14132037405479 -1.34402701877044 -2.32492500904728
            F   4.46671289205392 -2.04800110524830  0.44422406067087
            P  -4.92212517643478 -1.73734240529793  0.96890323821450
            Al -1.30966093045696 -0.52977363497805  3.44453452239668
            H  -4.34208759006189 -4.30470270977329  0.39887431726215
            H   0.61788392767516  2.62484136683297 -3.28228926932647
            Al  4.23562873444840 -1.68839322682951 -3.53824299552792
            B   2.23130060612446  1.93579813100155 -1.80384647554323
            Li -2.32285463652832  2.90603947535842 -1.39684847191937
            P   2.34557941578250  2.86074312333371  1.82827238641666
            O  -3.66431367659153 -0.42910188232667 -1.81957402856634
            H  -0.34927881505446 -1.75988134003940  5.98017466326572
            H   0.29500802281217 -2.00226104143537  0.53023447931897
            B   2.10449364205058 -0.56741404446633  0.30975625014335
            S  -1.59355304432499  3.69176153150419  2.87878226787916
            H   4.34858700256050  2.39171478113440 -2.61802993563738''',
                    unit='Bohr', verbose=0)
        model = disp_mod._make_d4_model(mol, 'r2scan-3c', True)
        e = model.get_dispersion()['energy']
        self.assertAlmostEqual(e, -0.008016697276824889, 8)
        # the default charge model and s9=1 give a different (incorrect) value
        default_model = dftd4.DFTD4Dispersion(mol, xc='r2scan-3c', atm=True)
        self.assertNotAlmostEqual(default_model.get_dispersion()['energy'], e, 6)

    @skip_bse
    def test_dft3c_def2_ecp_from_rb(self):
        # def2-mTZVP(P) are valence-only from Rb on and need the def2 ECPs.
        # The def2 ECP of I replaces 28 core electrons.
        mol = gto.M(atom='C 0 0 0; I 0 0 2.14', basis='def2mtzvpp', spin=1, verbose=0)
        for method in ('b97-3c', 'r2scan-3c'):
            mf = dft.UKS(mol.copy()).dft3c(method)
            self.assertEqual(sorted(mf.mol.ecp), ['I'], f'ECP atoms for {method}')
            self.assertEqual(mf.mol.nelectron, 6 + 53 - 28, f'electron count for {method}')

    @skip_bse
    def test_dft3c_def2_ecp_labeled_atom(self):
        # Atom labels such as I1 get the ECP of the element
        mol = gto.M(atom='C 0 0 0; I1 0 0 2.14', basis='def2mtzvpp', spin=1, verbose=0)
        mf = dft.UKS(mol).dft3c('r2scan-3c')
        self.assertEqual(mf.mol.atom_nelec_core(1), 28)

    @skip_bse
    def test_dft3c_def2_ecp_lanthanide(self):
        # PySCF's bundled def2 ECP file has no ECPs for Ce-Lu. They are
        # taken from basis_set_exchange (28-electron core for Ce).
        mol = gto.M(atom='Ce 0 0 0; O 0 0 1.8', basis='def2mtzvpp', verbose=0)
        mf = dft.RKS(mol).dft3c('r2scan-3c')
        self.assertEqual(sorted(mf.mol.ecp), ['Ce'])
        self.assertEqual(mf.mol.nelectron, 58 + 8 - 28)

    @skip_bse
    def test_dft3c_actinide_not_supported(self):
        mol = gto.M(atom='U 0 0 0; O 0 0 1.8', basis='def2mtzvpp', verbose=0)
        with self.assertRaisesRegex(NotImplementedError, 'no def2 ECPs for Th-Lr'):
            dft.RKS(mol).dft3c('r2scan-3c')

    @skip_bse
    def test_dft3c_rij_fallback_is_reported(self):
        # def2-mTZVPP-RIJ covers H-Ar and Fe.  Br falls back to
        # def2-universal-jfit with a warning, in both orders of density_fit
        # and dft3c.
        expected = {'H': 'def2-mTZVPP-RIJ', 'Br': 'def2-universal-jfit'}
        mol = gto.M(atom='H 0 0 0; Br 0 0 1.4', basis='def2mtzvpp', verbose=0)
        mf = dft.RKS(mol).dft3c('r2scan-3c')
        mf.mol.verbose = logger.WARN
        mf.mol.stdout = io.StringIO()
        self.assertEqual(mf.density_fit().with_df.auxbasis, expected)
        self.assertIn('def2-universal-jfit is used', mf.mol.stdout.getvalue())

        mol = gto.M(atom='H 0 0 0; Br 0 0 1.4', basis='def2mtzvpp', verbose=0)
        mf = dft.RKS(mol).density_fit().dft3c('r2scan-3c')
        self.assertEqual(mf.with_df.auxbasis, expected)

    @skip_bse
    def test_dft3c_rij_fallback_labeled_atoms(self):
        # The fallback dict is keyed by element, so it also covers atom labels
        # that were not in the molecule it was made for (here after a reset).
        mol = gto.M(atom='H 0 0 0; I 0 0 1.61; I1 0 0 4.5', spin=1, verbose=0)
        mf = dft.UKS(mol).dft3c('r2scan-3c').density_fit()
        self.assertEqual(mf.with_df.auxbasis,
                         {'H': 'def2-mTZVPP-RIJ', 'I': 'def2-universal-jfit'})
        mf.reset(gto.M(atom='H 0 0 0; I2 0 0 1.61', verbose=0))
        mf.with_df.build()
        auxmol = mf.with_df.auxmol
        nbas = [sum(auxmol._bas[:, 0] == i) for i in range(auxmol.natm)]
        self.assertGreater(nbas[1], 0, 'I2 got no auxiliary basis')

    @skip_gcp
    @skip_bse
    def test_dft3c_r2scan_3c_iodine_energy(self):
        mol = gto.M(atom='''
            C  0.     0.     0.
            I  0.     0.     2.14
            H  1.027  0.    -0.363
            H -0.513  0.889 -0.363
            H -0.513 -0.889 -0.363''', basis='def2mtzvpp', verbose=0)
        mf = dft.RKS(mol).dft3c('r2scan-3c').density_fit()
        mf.conv_tol = 1e-10
        e = mf.kernel()
        # The reference comes from a separate r2SCAN-3c setup built on
        # PySCF 2.15.1 (BSE def2-mTZVPP, def2 ECP for I, def2-mTZVPP-RIJ
        # with def2-universal-jfit for I, D4 with s9=2.0, ga=2.0, gc=1.0,
        # gCP).  It checks how dft3c assembles these parts.  It does not
        # check the r2SCAN functional or the grids, which both setups share.
        self.assertAlmostEqual(e, -337.629680155128, 8)

    @skip_bse
    def test_dft3c_basis(self):
        # B97-3c -> def2-mTZVP, r2SCAN-3c -> def2-mTZVPP
        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvp', verbose=0)
        mf = dft.RKS(mol).dft3c('b97-3c')
        self.assertEqual(mf.method3c, 'b97-3c')
        self.assertEqual(mf.mol.basis, 'def2mtzvp')
        self.assertEqual(mf.xc, 'b97-3c')

        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvpp', verbose=0)
        mf = dft.RKS(mol).dft3c('r2scan-3c')
        self.assertEqual(mf.method3c, 'r2scan-3c')
        self.assertEqual(mf.mol.basis, 'def2mtzvpp')
        self.assertEqual(mf.xc, 'r2scan-3c')

        with self.assertRaises(NotImplementedError):
            dft.RKS(mol).dft3c('pbeh-3c')

    @skip_gcp
    @skip_bse
    def test_dft3c_density_fit_order(self):
        # density fitting can be applied before or after dft3c
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                    basis='def2mtzvp', verbose=0)
        mf1 = dft.RKS(mol).dft3c('b97-3c').density_fit()
        mf1.conv_tol = 1e-10
        e1 = mf1.kernel()

        mol2 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                     basis='def2mtzvp', verbose=0)
        mf2 = dft.RKS(mol2).density_fit().dft3c('b97-3c')
        mf2.conv_tol = 1e-10
        e2 = mf2.kernel()
        self.assertEqual(mf2.with_df.auxbasis, 'def2-mTZVPP-RIJ')
        self.assertAlmostEqual(e1, e2, 8)

    @skip_gcp
    @skip_bse
    def test_dft3c_wb97x_3c_density_fit_order(self):
        # wB97X-3c density fitting uses the bundled universal JK-fit basis
        # in both orderings and gives the same energy
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', verbose=0)
        mf1 = dft.RKS(mol).dft3c('wb97x-3c').density_fit()
        mf1.conv_tol = 1e-10
        e1 = mf1.kernel()

        mol2 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', verbose=0)
        mf2 = dft.RKS(mol2).density_fit().dft3c('wb97x-3c')
        mf2.conv_tol = 1e-10
        e2 = mf2.kernel()
        self.assertEqual(mf2.with_df.auxbasis, 'def2-universal-jkfit')
        self.assertAlmostEqual(e1, e2, 8)
        self.assertAlmostEqual(e1, -17.270931628544, 8)

    def test_dft3c_rejects_existing_ecp(self):
        mol = gto.M(atom='Na 0 0 0', basis='lanl2dz', ecp='lanl2dz',
                    spin=1, verbose=0)
        mf = dft.UKS(mol)
        with self.assertRaisesRegex(RuntimeError, 'ECP overwritten'):
            mf.dft3c('b97-3c')
        self.assertEqual(mol.ecp, 'lanl2dz')

    def test_dft3c_undo(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvp', verbose=0)
        mf = dft.RKS(mol).dft3c('b97-3c')
        obj = mf.undo_dft3c()
        self.assertFalse(hasattr(obj, 'method3c'))
        # applying dft3c twice raises
        with self.assertRaises(RuntimeError):
            dft.RKS(mol).dft3c('b97-3c').dft3c('r2scan-3c')

    def test_mol_rks3c(self):
        # mol.RKS3C() convenience, like mol.RKS()
        mol = gto.M(atom='H 0 0 0; H 0 0 1', verbose=0)
        mf = mol.RKS3C()
        self.assertEqual(mf.method, 'b97-3c')
        self.assertEqual(mf.mol.basis, 'def2mtzvp')
        self.assertEqual(mf.xc, 'b97-3c')
        # the method kwarg goes through the mol dispatch
        mf = mol.RKS3C(method='r2scan-3c')
        self.assertEqual(mf.method, 'r2scan-3c')
        self.assertEqual(mf.mol.basis, 'def2mtzvpp')
        self.assertEqual(mf.xc, 'r2scan-3c')

        # module factory with positional method
        self.assertEqual(dft.RKS3C(mol, 'r2scan-3c').method, 'r2scan-3c')

        # UKS3C on an open-shell molecule
        o = gto.M(atom='O 0 0 0', spin=2, verbose=0)
        mu = o.UKS3C()
        self.assertEqual(mu.method, 'b97-3c')
        self.assertEqual(mu.xc, 'b97-3c')

        # RKS3C on an open-shell molecule dispatches to ROKS internally
        self.assertIn('ROKS', type(o.RKS3C()).__name__)
        self.assertEqual(o.ROKS3C().method, 'b97-3c')
        self.assertEqual(o.GKS3C().method, 'b97-3c')

    @skip_gcp
    @skip_bse
    def test_dft3c_wb97x_3c(self):
        # wB97X-3c: wB97X-V + D4 in the ECP-based Grimme vDZP basis, no gCP
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', verbose=0)
        mf = mol.RKS3C(method='wb97x-3c')
        self.assertEqual(mf.method, 'wb97x-3c')
        self.assertEqual(mf.mol.basis, 'Grimme vDZP')
        self.assertEqual(mf.xc, 'wb97x-3c')
        # ECPs are set per element; light elements without an ECP are skipped
        self.assertNotIn('H', mf.mol.ecp)
        self.assertTrue(mf.mol.ecp)
        # VV10 NLC is replaced by D4; no gCP/SRB correction
        self.assertFalse(mf.do_nlc())
        self.assertTrue(mf.do_disp())
        self.assertFalse(mf.do_gcp())

        mf.conv_tol = 1e-10
        e = mf.kernel()
        self.assertAlmostEqual(e, -17.270909745768, 8)
        self.assertAlmostEqual(mf.scf_summary['dispersion'], -0.000263630665, 8)
        self.assertNotIn('gcp', mf.scf_summary)

        # switching to an all-electron 3c method clears the ECPs
        mf.method = 'b97-3c'
        self.assertEqual(mf.mol.ecp, {})
        self.assertEqual(mf.mol.basis, 'def2mtzvp')

    @skip_bse
    def test_dft3c_auto_auxbasis(self):
        # density_fit() without explicit auxbasis picks def2-mTZVPP-RIJ
        # through the DEFAULT_AUXBASIS_JFIT_BSE record
        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvp', verbose=0)
        mf = dft.RKS(mol)
        mf.xc = 'b97-3c'
        mf = mf.density_fit()
        self.assertEqual(mf.auxbasis, 'def2-mTZVPP-RIJ')

        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvpp', verbose=0)
        self.assertEqual(dft.RKS(mol).dft3c('r2scan-3c').density_fit().auxbasis,
                         'def2-mTZVPP-RIJ')

    def test_dft3c_no_bse_fallback(self):
        # Without basis_set_exchange, the RI-J auxiliary basis falls back
        # to the even-tempered basis instead of failing.
        from pyscf.df.addons import predefined_auxbasis
        from pyscf.gto.basis import bse

        saved = bse.basis_set_exchange
        bse.basis_set_exchange = None
        try:
            # the manual density_fit path falls back to the even-tempered basis
            mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvp', verbose=0)
            self.assertIsNone(predefined_auxbasis(mol, 'def2mtzvp', 'b97-3c'))
            # the hybrid path still uses the bundled JK-fit basis
            self.assertEqual(predefined_auxbasis(mol, 'def2mtzvp', 'b3lyp'),
                             'def2-tzvp-jkfit')
            # density_fit after dft3c builds with the etb fallback
            mf = dft.RKS(mol).dft3c('b97-3c').density_fit()
            mf.with_df.build()
            self.assertIsNotNone(mf.with_df.auxmol)
            # density_fit before dft3c rebuilds with_df with the etb fallback
            mol2 = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvp', verbose=0)
            mf2 = dft.RKS(mol2).density_fit().dft3c('b97-3c')
            mf2.with_df.build()
            self.assertIsNotNone(mf2.with_df.auxmol)
        finally:
            bse.basis_set_exchange = saved

    def test_predefined_auxbasis_jfit_pure_only(self):
        # The BSE-only J-fit basis must not be used for hybrid functionals
        from pyscf.df.addons import DEFAULT_AUXBASIS, predefined_auxbasis
        from pyscf.gto.basis import bse
        if bse.basis_set_exchange is None:
            raise unittest.SkipTest('basis_set_exchange not installed')

        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvp', verbose=0)
        # Remove the basis from DEFAULT_AUXBASIS to exercise the
        # DEFAULT_AUXBASIS_JFIT_BSE branch directly
        saved = DEFAULT_AUXBASIS.pop('def2mtzvp')
        try:
            self.assertEqual(predefined_auxbasis(mol, 'def2mtzvp', 'b97-3c'),
                             'def2-mTZVPP-RIJ')
            # hybrids fall through to bse_predefined_auxbasis (no jkfit record)
            self.assertIsNone(predefined_auxbasis(mol, 'def2mtzvp', 'b3lyp'))
        finally:
            DEFAULT_AUXBASIS['def2mtzvp'] = saved

    def test_dft3c_switches(self):
        # disp=gcp=False gives the XC-only energy
        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='def2mtzvp', verbose=0)
        mf = dft.RKS(mol).dft3c('b97-3c')
        mf.disp = False
        mf.gcp = False
        mf.conv_tol = 1e-10
        e = mf.kernel()
        self.assertAlmostEqual(e, -1.150635605714, 6)


if __name__ == "__main__":
    print("Full Tests")
    unittest.main()
