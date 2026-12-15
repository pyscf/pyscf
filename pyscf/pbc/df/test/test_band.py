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
from unittest import mock
import h5py
import numpy
from pyscf import lib
from pyscf.dft import radi
from pyscf.pbc import gto, scf, df, dft
from pyscf.pbc.df import rsdf

def setUpModule():
    global cell, kband
    cell = gto.M(atom='H 1 2 1; H 1 1 1', basis=[[0, (.8, 1)], [1, (0.5, 1)]],
                 a=numpy.eye(3)*2.5, verbose=0, mesh=[11]*3)
    numpy.random.seed(1)
    kband = numpy.random.random((2,3))

def tearDownModule():
    global cell
    del cell

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_fft_band(self):
        mf = scf.RHF(cell)
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.9966435479483238, 7)

    def test_aft_band(self):
        mf = scf.RHF(cell)
        mf.with_df = df.AFTDF(cell)
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.9966027703000777, 4)

    def test_df_band(self):
        mf = scf.RHF(cell)
        mf.with_df = df.DF(cell).set(auxbasis='weigend')
        mf.with_df.exp_to_discard = 0.518490303352116
        mf.with_df.kpts_band = kband[0]
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.992205011752425, 7)

    def test_rsdf_band(self):
        mf = scf.RHF(cell)
        mf.with_df = df.RSDF(cell).set(auxbasis='weigend')
        mf.with_df.exp_to_discard = 0.518490303352116
        mf.with_df.kpts_band = kband[0]
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.992205011752425, 7)

    def test_mdf_band(self):
        mf = scf.RHF(cell)
        mf.with_df = df.MDF(cell).set(auxbasis='weigend')
        mf.with_df.kpts_band = kband[0]
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.9966027693492583, 7)

    def test_fft_bands(self):
        mf = scf.KRHF(cell)
        mf.kpts = cell.make_kpts([2]*3)
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.758544475679261, 7)
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband)[0]), 0.76562781841701533, 7)

    def test_aft_bands(self):
        mf = scf.KRHF(cell)
        mf.with_df = df.AFTDF(cell)
        mf.kpts = cell.make_kpts([2,1,1])
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.968506055533682, 4)
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband)[0]), 1.0538585525613609, 4)

    def test_df_bands(self):
        mf = scf.KRHF(cell)
        mf.with_df = df.DF(cell).set(auxbasis='weigend')
        mf.with_df.kpts_band = kband
        mf.with_df.exp_to_discard = 0.518490303352116
        mf.kpts = cell.make_kpts([2,1,1])
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.9648945030342437, 7)
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband)[0]), 1.0455025876245683, 7)

    def test_rsdf_bands(self):
        mf = scf.KRHF(cell)
        mf.with_df = df.RSDF(cell).set(auxbasis='weigend')
        mf.with_df.kpts_band = kband
        mf.with_df.exp_to_discard = 0.518490303352116
        mf.kpts = cell.make_kpts([2,1,1])
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.9648945030342437, 7)
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband)[0]), 1.0455025876245683, 7)

    def test_mdf_bands_high_cost(self):
        mf = scf.KRHF(cell)
        mf.with_df = df.MDF(cell).set(auxbasis='weigend')
        mf.with_df.kpts_band = kband
        mf.kpts = cell.make_kpts([2,1,1])
        mf.kernel()
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband[0])[0]), 1.9685060546389677, 6)
        self.assertAlmostEqual(lib.fp(mf.get_bands(kband)[0]), 1.0538585514926302, 6)


class VcutBands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.M(
            atom='H 0 0 0; H 0.75 0 0', a=numpy.eye(3)*3,
            basis={'H': [[0, (.5, 1.)], [1, (.3, 1.)]]}, verbose=0)
        cls.kpts = cls.cell.make_kpts([2, 1, 1])
        mf = scf.KRHF(cls.cell, cls.kpts, exxdiv=None).density_fit(
            auxbasis='aug-cc-pvqz')
        mf.kernel()
        cls.dm = mf.make_rdm1()

    def test_get_jk_bands(self):
        band_kpts = numpy.array([[0., 0., 0.], [1e-3, 0., 0.],
                                 [2e-6, 0., 0.], [.173, .117, 0.]])
        fft = df.FFTDF(self.cell, self.kpts)
        fft.mesh = [31]*3
        _, kref = fft.get_jk(self.dm, kpts=self.kpts, kpts_band=band_kpts,
                             with_j=False, exxdiv='vcut_sph')
        for mydf in (df.GDF(self.cell, self.kpts), rsdf.RSGDF(self.cell, self.kpts)):
            with self.subTest(df=mydf.__class__.__name__):
                mydf = mydf.set(auxbasis='aug-cc-pvqz')
                j0 = mydf.get_jk(self.dm, kpts=self.kpts, kpts_band=band_kpts,
                                 with_k=False)[0]
                vj, vk = mydf.get_jk(self.dm, kpts=self.kpts,
                                     kpts_band=band_kpts, exxdiv='vcut_sph')
                self.assertLess(abs(vj - j0).max(), 1e-12)
                self.assertLess(abs(vk - kref).max(), 5e-5)
                vk_again = mydf.get_jk(self.dm, kpts=self.kpts,
                                       kpts_band=band_kpts, with_j=False,
                                       exxdiv='vcut_sph')[1]
                self.assertLess(abs(vk_again - vk).max(), 1e-12)
                vk_upper = mydf.get_jk(self.dm, kpts=self.kpts,
                                       kpts_band=band_kpts, with_j=False,
                                       exxdiv='VCUT_SPH')[1]
                self.assertLess(abs(vk_upper - vk).max(), 1e-12)
                # Three sampling pairs, six sampling-band pairs, and three
                # band diagonals. Reverse pairs are handled by the loader.
                with h5py.File(mydf._vcut_df._cderi, 'r') as feri:
                    self.assertEqual(len(feri['j3c-vcut']), 12)

    def test_close_band_kpt(self):
        band_kpts = numpy.array([[5e-7, 0., 0.]])
        fft = df.FFTDF(self.cell, self.kpts)
        fft.mesh = [31]*3
        _, kref = fft.get_jk(self.dm, kpts=self.kpts, kpts_band=band_kpts,
                             with_j=False, exxdiv='vcut_sph')
        for mydf in (df.GDF(self.cell, self.kpts), rsdf.RSGDF(self.cell, self.kpts)):
            mydf = mydf.set(auxbasis='aug-cc-pvqz')
            vk = mydf.get_jk(self.dm, kpts=self.kpts, kpts_band=band_kpts,
                             with_j=False, exxdiv='vcut_sph')[1]
            vgamma = mydf.get_jk(self.dm, kpts=self.kpts,
                                 kpts_band=[[0, 0, 0]], with_j=False,
                                 exxdiv='vcut_sph')[1]
            self.assertLess(abs(vk[0] - kref[0]).max(), 2e-4)
            self.assertGreater(abs(vk[0] - vgamma[0]).max(), 1e-6)

    def test_vcut_cache_build_count(self):
        mydf = rsdf.RSGDF(self.cell, self.kpts).set(auxbasis='weigend')
        mf = scf.KRHF(self.cell, self.kpts, exxdiv='vcut_sph')
        mf.with_df = mydf
        mf.conv_tol = 1e-7
        original_build = rsdf.RSGDF.build
        with mock.patch.object(rsdf.RSGDF, 'build', autospec=True,
                               side_effect=original_build) as build:
            mf.kernel()
        # One ordinary RSGDF build and one vcut build.
        self.assertEqual(build.call_count, 2)

        mydf.omega = .5
        with mock.patch.object(rsdf.RSGDF, 'build', autospec=True,
                               side_effect=original_build) as build:
            mydf.get_jk(self.dm, kpts=self.kpts, with_j=False,
                        exxdiv='vcut_sph')
        self.assertEqual(build.call_count, 1)

    def test_vcut_mesh_estimate(self):
        from pyscf.pbc.df.df import _estimate_vcut_mesh
        cell = self.cell.copy()
        cell.precision = 1e-4
        kpts0 = self.kpts
        corner = cell.get_abs_kpts([[.5, .5, .5]])
        mesh0 = _estimate_vcut_mesh(cell, kpts0)
        mesh1 = _estimate_vcut_mesh(
            cell, numpy.vstack([kpts0, corner]))
        self.assertGreater(mesh1.max(), mesh0.max())
        self.assertTrue(numpy.all(mesh1 >= mesh0))

        mesh_tight = _estimate_vcut_mesh(
            cell, kpts0, precision=1e-10)
        self.assertTrue(numpy.all(mesh_tight >= mesh0))

        mydf = df.GDF(cell, self.kpts).set(auxbasis='weigend')
        mydf.get_jk(self.dm, kpts=self.kpts, kpts_band=corner,
                    with_j=False, exxdiv='vcut_sph')
        self.assertEqual(tuple(mydf._vcut_df.mesh_compact),
                         tuple(int(n) for n in mesh1))

    def test_hf_bands(self):
        band_kpts = self.cell.get_abs_kpts([[0, 0, 0], [.173, .117, 0]])
        ref = scf.KRHF(self.cell, self.kpts, exxdiv='vcut_sph')
        ref.with_df = df.FFTDF(self.cell, self.kpts)
        ref.with_df.mesh = [31]*3
        ref.conv_tol = 1e-9
        ref.kernel()
        self.assertTrue(ref.converged)
        for mydf in (df.GDF(self.cell, self.kpts), rsdf.RSGDF(self.cell, self.kpts)):
            with self.subTest(df=mydf.__class__.__name__):
                mf = scf.KRHF(self.cell, self.kpts, exxdiv='vcut_sph')
                mf.with_df = mydf.set(auxbasis='weigend')
                mf.conv_tol = 1e-9
                mf.kernel()
                self.assertTrue(mf.converged)
                dm_mf = mf.make_rdm1()
                bands = mf.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                ref_bands = ref.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                self.assertLess(abs(bands - ref_bands).max(), 5e-3)

    def test_hybrid_bands(self):
        band_kpts = self.cell.get_abs_kpts([[0, 0, 0], [.173, .117, 0]])
        ref = dft.KRKS(self.cell, self.kpts, xc='pbe0', exxdiv='vcut_sph')
        ref.with_df = df.FFTDF(self.cell, self.kpts)
        ref.with_df.mesh = [31]*3
        ref.conv_tol = 1e-9
        ref.kernel()
        self.assertTrue(ref.converged)
        for mydf in (df.GDF(self.cell, self.kpts), rsdf.RSGDF(self.cell, self.kpts)):
            with self.subTest(df=mydf.__class__.__name__):
                mf = dft.KRKS(self.cell, self.kpts, xc='pbe0', exxdiv='vcut_sph')
                mf.with_df = mydf.set(auxbasis='weigend')
                mf.conv_tol = 1e-9
                mf.kernel()
                self.assertTrue(mf.converged)
                dm_mf = mf.make_rdm1()
                bands = mf.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                ref_bands = ref.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                self.assertLess(abs(bands - ref_bands).max(), 7e-3)

    def test_sanity_check(self):
        for mydf in (df.GDF(self.cell, self.kpts), rsdf.RSGDF(self.cell, self.kpts)):
            mf = dft.KRKS(self.cell, self.kpts, xc='pbe0', exxdiv='vcut_sph')
            mf.with_df = mydf
            with mock.patch('pyscf.pbc.scf.hf.logger.warn') as warn:
                mf.check_sanity()
            warn.assert_not_called()

    def test_unsupported(self):
        mydf = df.GDF(self.cell, self.kpts)
        with self.assertRaises(NotImplementedError):
            mydf.get_jk(self.dm, kpts=self.kpts, omega=.2,
                        exxdiv='vcut_sph')
        cell2 = self.cell.copy()
        cell2.dimension = 2
        with self.assertRaises(NotImplementedError):
            df.GDF(cell2, self.kpts).get_jk(self.dm, kpts=self.kpts,
                                            exxdiv='vcut_sph')
        cell3 = self.cell.copy()
        cell3.omega = .2
        with self.assertRaises(NotImplementedError):
            df.GDF(cell3, self.kpts).get_jk(self.dm, kpts=self.kpts,
                                            exxdiv='vcut_sph')

        band_kpts = self.cell.reciprocal_vectors()[0][None]
        for mydf in (df.GDF(self.cell, self.kpts), rsdf.RSGDF(self.cell, self.kpts)):
            with self.assertRaisesRegex(NotImplementedError,
                                        'reciprocal lattice image'):
                mydf.set(auxbasis='weigend').get_jk(
                    self.dm, kpts=self.kpts, kpts_band=band_kpts,
                    with_j=False, exxdiv='vcut_sph')


if __name__ == '__main__':
    print("Full Tests for bands")
    unittest.main()
