#!/usr/bin/env python
# Copyright 2020-2021 The PySCF Developers. All Rights Reserved.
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
import scipy.linalg
from pyscf import lib
from pyscf.gto.mole import classical_coulomb_energy
from pyscf.pbc.gto import Cell
from pyscf.pbc.df import FFTDF
from pyscf.pbc.lib.kpts_helper import KPT_DIFF_TOL
from pyscf.pbc.tools import k2gamma
from pyscf.pbc.scf import rsjk
from pyscf.pbc import scf, dft

class KnownValues(unittest.TestCase):
    def test_get_j_low_memory_fft_dd_block(self) -> None:
        cell = Cell().build(
            a = np.eye(3)*7,
            atom = 'He 0 0 0',
            basis = {'He': [[0, [0.1, 1]]]},
            unit = 'Bohr',
            precision = 1e-9,
            verbose = 0,
        )
        dm = np.eye(cell.nao)
        jk_builder = rsjk.RangeSeparatedJKBuilder(cell)
        jk_builder.max_memory = lib.current_memory()[0] + 4000
        jref = jk_builder.get_jk(dm, with_k=False)[0]

        with lib.temporary_env(lib, current_memory=lambda: (4000, 0)):
            for max_memory in (3999, 4000, 4000.0001):
                with self.subTest(max_memory=max_memory):
                    jk_builder.max_memory = max_memory
                    vj, vk = jk_builder.get_jk(dm, with_k=False)
                    self.assertIsNone(vk)
                    self.assertAlmostEqual(abs(vj - jref).max(), 0, 9)

    def test_get_jk(self):
        cell = Cell().build(
             a = np.eye(3)*1.8,
             atom = '''He     0.      0.      0.
                       He     0.4917  0.4917  0.4917''',
             basis = {'He': [[0, [2.5, 1]]]},
             precision = 1e-9,
        )

        kpts = cell.make_kpts([3,1,1])
        np.random.seed(1)
        dm = (np.random.rand(len(kpts), cell.nao, cell.nao) +
              np.random.rand(len(kpts), cell.nao, cell.nao) * 1j)
        dm = dm + dm.transpose(0,2,1).conj()
        kmesh = k2gamma.kpts_to_kmesh(cell, kpts)
        phase = k2gamma.get_phase(cell, kpts, kmesh)[1]
        dm = np.einsum('Rk,kuv,Sk->RSuv', phase.conj().T, dm, phase.T)
        dm = np.einsum('Rk,RSuv,Sk->kuv', phase, dm.real, phase.conj())

        mf = cell.KRHF(kpts=kpts)
        jref, kref = mf.get_jk(cell, dm, kpts=kpts)
        ej = np.einsum('kij,kji->', jref, dm)
        ek = np.einsum('kij,kji->', kref, dm) * .5

        jk_builder = rsjk.RangeSeparatedJKBuilder(cell, kpts)
        jk_builder.allow_drv_nodddd = False
        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_j=False)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv, with_j=False)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        vj, vk = mf.jk_method('RS').get_jk(cell, dm)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        mf = cell.KUHF(kpts=kpts)
        jref, kref = mf.get_jk(cell, np.array([dm, dm]))
        vj, vk = mf.jk_method('RS').get_jk(cell, np.array([dm, dm]))
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        mf = cell.KROHF(kpts=kpts)
        jref, kref = mf.get_jk(cell, dm)
        vj, vk = mf.jk_method('RS').get_jk(cell, dm)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        mf = cell.RHF(kpt=kpts[0])
        jref, kref = mf.get_jk(cell, dm[0])
        vj, vk = mf.jk_method('RS').get_jk(cell, dm[0])
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        mf = cell.UHF(kpt=kpts[0])
        jref, kref = mf.get_jk(cell, dm[[0,0]])
        vj, vk = mf.jk_method('RS').get_jk(cell, dm[[0,0]])
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

        mf = cell.ROHF(kpt=kpts[0])
        jref, kref = mf.get_jk(cell, dm[0])
        vj, vk = mf.jk_method('RS').get_jk(cell, dm[0])
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 8)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 8)

    def test_get_jk_fft_dd_block(self):
        cell1 = Cell().build(
            a = np.eye(3)*2.6,
            atom = '''He     0.4917  0.4917  0.4917''',
            basis = {'He': [[0, [4.8, 1, -.1],
                             [1.1, .3, .5],
                             [0.1, .2, .8]],
                            [1, [0.8, 1]],]})
        kpts = cell1.make_kpts([3,1,1])
        np.random.seed(1)
        dm = (np.random.rand(len(kpts), cell1.nao, cell1.nao) +
              np.random.rand(len(kpts), cell1.nao, cell1.nao) * 1j)
        dm = dm + dm.transpose(0,2,1).conj()
        kmesh = k2gamma.kpts_to_kmesh(cell1, kpts)
        phase = k2gamma.get_phase(cell1, kpts, kmesh)[1]
        dm = np.einsum('Rk,kuv,Sk->RSuv', phase.conj().T, dm, phase.T)
        dm = np.einsum('Rk,RSuv,Sk->kuv', phase, dm.real, phase.conj())

        mf = cell1.KRHF(kpts=kpts)
        jref, kref = mf.get_jk(cell1, dm, kpts=kpts)
        ej = np.einsum('kij,kji->', jref, dm)
        ek = np.einsum('kij,kji->', kref, dm) * .5

        jk_builder = rsjk.RangeSeparatedJKBuilder(cell1, kpts)
        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 6)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 6)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 6)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_j=False)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 6)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 6)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 6)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 6)

        jk_builder.max_memory = 0
        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv, with_j=False)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 6)

    def test_get_jk_sr_without_dddd(self):
        cell1 = Cell().build(
            a = np.eye(3)*2.6,
            atom = '''He     0.4917  0.4917  0.4917''',
            basis = {'He': [[0, [4.8, 1, -.1],
                             [1.1, .3, .5],
                             [0.1, .2, .8]],]})
        kpts = cell1.make_kpts([3,1,1])
        np.random.seed(1)
        dm = (np.random.rand(len(kpts), cell1.nao, cell1.nao) +
              np.random.rand(len(kpts), cell1.nao, cell1.nao) * 1j)
        dm = dm + dm.transpose(0,2,1).conj()
        kmesh = k2gamma.kpts_to_kmesh(cell1, kpts)
        phase = k2gamma.get_phase(cell1, kpts, kmesh)[1]
        dm = np.einsum('Rk,kuv,Sk->RSuv', phase.conj().T, dm, phase.T)
        dm = np.einsum('Rk,RSuv,Sk->kuv', phase, dm.real, phase.conj())

        mf = cell1.KRHF(kpts=kpts)
        jref, kref = mf.get_jk(cell1, dm, kpts=kpts)
        ej = np.einsum('kij,kji->', jref, dm)
        ek = np.einsum('kij,kji->', kref, dm) * .5

        jk_builder = rsjk.RangeSeparatedJKBuilder(cell1, kpts)
        jk_builder.exclude_dd_block = True
        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_j=False)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)

    def test_2d(self):
        a = np.eye(3) * 2.5
        a[2,2] = 7.
        cell1 = Cell().build(
            dimension = 2,
            a = a,
            atom = '''He 0.5 0.5 0.2''',
            basis = {'He': [[0, [4.0, 1, -.1],
                             [1.1, .3, .5]],]})
        kpts = cell1.make_kpts([3,1,1])
        np.random.seed(1)
        dm = (np.random.rand(len(kpts), cell1.nao, cell1.nao) +
              np.random.rand(len(kpts), cell1.nao, cell1.nao) * 1j)
        dm = dm + dm.transpose(0,2,1).conj()
        kmesh = k2gamma.kpts_to_kmesh(cell1, kpts)
        phase = k2gamma.get_phase(cell1, kpts, kmesh)[1]
        dm = np.einsum('Rk,kuv,Sk->RSuv', phase.conj().T, dm, phase.T)
        dm = np.einsum('Rk,RSuv,Sk->kuv', phase, dm.real, phase.conj())

        mf = cell1.KRHF(kpts=kpts)
        jref, kref = mf.get_jk(cell1, dm, kpts=kpts)
        ej = np.einsum('kij,kji->', jref, dm)
        ek = np.einsum('kij,kji->', kref, dm) * .5

        jk_builder = rsjk.RangeSeparatedJKBuilder(cell1, kpts)
        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, kpts=kpts, exxdiv=mf.exxdiv, with_j=False)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)
        self.assertAlmostEqual(abs(vk - kref).max(), 0, 7)

        vj, vk = jk_builder.get_jk(dm, hermi=0, kpts=kpts, exxdiv=mf.exxdiv, with_k=False)
        self.assertAlmostEqual(abs(vj - jref).max(), 0, 7)

    def test_update_vk_high_cost(self):
        L = 5.
        cell = Cell()
        np.random.seed(1)
        cell.a = np.diag([L,L,L]) + np.random.rand(3,3)
        cell.mesh = np.array([27]*3)
        cell.atom = '''H    1.8   2.       .4
                       Li    1.    1.       1.'''
        cell.basis = {'H': [[0, (1.0, 1)],
                            [1, (0.8, 1)]],
                      'Li': [[0, (1.0, 1)],
                             [0, (0.6, 1)],
                             [1, (0.8, 1)]]}
        cell.build()
        kmesh = [6,1,1]
        kpts = cell.make_kpts(kmesh)
        mf = cell.KRHF(kpts=kpts)
        mf.run()
        mf.mo_coeff = np.array(mf.mo_coeff)

        dm = mf.make_rdm1()
        refj, refk = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts)
        self.assertAlmostEqual(lib.fp(refk), -7.614964681516531, 8)

        mf.jk_method('RS')
        vj, vk = mf.rsjk.get_jk(dm, kpts=kpts, exxdiv=None)
        self.assertAlmostEqual(abs(vj-refj).max(), 0, 7)
        self.assertAlmostEqual(abs(vk-refk).max(), 0, 7)

        mf.rsjk.reset()
        mf.rsjk.exclude_dd_block = True
        mf.rsjk.allow_drv_nodddd = False
        vj, vk = mf.rsjk.get_jk(dm, kpts=kpts, exxdiv=None)
        self.assertAlmostEqual(abs(vj-refj).max(), 0, 7)
        self.assertAlmostEqual(abs(vk-refk).max(), 0, 7)

        mf.rsjk.reset()
        mf.rsjk.exclude_dd_block = False
        mf.rsjk.allow_drv_nodddd = True
        vj, vk = mf.rsjk.get_jk(dm, kpts=kpts, exxdiv=None)
        self.assertAlmostEqual(abs(vj-refj).max(), 0, 7)
        self.assertAlmostEqual(abs(vk-refk).max(), 0, 7)

        mf.rsjk.reset()
        mf.rsjk.exclude_dd_block = False
        mf.rsjk.allow_drv_nodddd = False
        vj, vk = mf.rsjk.get_jk(dm, kpts=kpts, exxdiv=None)
        self.assertAlmostEqual(abs(vj-refj).max(), 0, 7)
        self.assertAlmostEqual(abs(vk-refk).max(), 0, 7)

    def test_build_rsjk_roundoff(self):
        cell = Cell().build(a=np.eye(3)*3, atom='He 0 0 0', basis='sto-3g', verbose=0)
        kpts = cell.make_kpts([2, 1, 1])
        for mf in (scf.RHF(cell), scf.KRHF(cell, kpts), dft.KRKS(cell, kpts), dft.KUKS(cell, kpts)):
            with self.subTest(method=type(mf)):
                builder = mf.rsjk = rsjk.RangeSeparatedJKBuilder(cell, mf.kpts + 1e-16)
                builder.purify = False
                builder.supmol_sr = object()
                mf.build(cell)
                self.assertIs(mf.rsjk, builder)
                self.assertFalse(builder.purify)
                self.assertIsNotNone(builder.supmol_sr)

    def test_build_rsjk_changed_kpts(self):
        cell = Cell().build(a=np.eye(3)*3, atom='He 0 0 0', basis='sto-3g', verbose=0)
        kpts = cell.make_kpts([2, 1, 1])
        mf = scf.KRHF(cell, kpts)
        shifted = kpts.copy()
        shifted[1, 0] += 2 * KPT_DIFF_TOL
        for old in (cell.make_kpts([3, 1, 1]), kpts[::-1], shifted):
            with self.subTest(kpts=old):
                builder = mf.rsjk = rsjk.RangeSeparatedJKBuilder(cell, old)
                builder.purify = False
                builder.supmol_sr = object()
                mf.build()
                self.assertIs(mf.rsjk, builder)
                self.assertFalse(builder.purify)
                self.assertIsNone(builder.supmol_sr)
                np.testing.assert_array_equal(builder.kpts, mf.kpts)

    def test_set_rsjk_kpts(self):
        cell = Cell().build(a=np.eye(3)*3, atom='He 0 0 0', basis='sto-3g', verbose=0)
        kpts = cell.make_kpts([2, 1, 1])
        for mf, attr, value in ((scf.RHF(cell), 'kpt', kpts[1]), (scf.KRHF(cell), 'kpts', kpts)):
            with self.subTest(attr=attr):
                builder = mf.rsjk = rsjk.RangeSeparatedJKBuilder(cell)
                builder.supmol_sr = object()
                setattr(mf, attr, value)
                self.assertIsNone(builder.supmol_sr)
                np.testing.assert_array_equal(builder.kpts, mf.kpts)

    def test_krks_rsjk(self):
        cell = Cell().build(
             a = np.eye(3)*1.8,
             atom = '''He     0.      0.      0.
                       He     0.4917  0.4917  0.4917''',
             basis = {'He': [[0, [2.5, 1]]]},
             precision = 1e-9,
             verbose = 0,
        )
        kpts = cell.make_kpts([2, 1, 1])
        kmf = cell.KRKS(kpts=kpts).jk_method('RS')
        kmf.run()

    def test_rks_rsjk(self):
        cell = Cell().build(
             a = np.eye(3)*1.8,
             atom = '''He     0.      0.      0.
                       He     0.4917  0.4917  0.4917''',
             basis = {'He': [[0, [2.5, 1]]]},
             precision = 1e-9,
             verbose = 0,
        )
        kmf = cell.RKS().jk_method('RS')
        kmf.run()

    def test_krhf_rsjk(self):
        cell = Cell().build(
             a = np.eye(3)*1.8,
             atom = '''He     0.      0.      0.
                       He     0.4917  0.4917  0.4917''',
             basis = {'He': [[0, [2.5, 1]]]},
             precision = 1e-9,
             verbose = 0,
        )
        kpts = cell.make_kpts([2, 1, 1])
        kmf = cell.KRHF(kpts=kpts).jk_method('RS')
        kmf.run()

    def test_rhf_rsjk(self):
        cell = Cell().build(
             a = np.eye(3)*1.8,
             atom = '''He     0.      0.      0.
                       He     0.4917  0.4917  0.4917''',
             basis = {'He': [[0, [2.5, 1]]]},
             precision = 1e-9,
             verbose = 0,
        )
        kmf = cell.RHF().jk_method('RS')
        kmf.run()

    def test_energy_nuc(self):
        '''Periodic systems must use the Ewald lattice sum for the nuclear
        repulsion when the RSJK builder is enabled (issue #3371). Only a 0D
        cell uses the real-space Coulomb energy.
        '''
        cell = Cell().build(
             a = np.eye(3)*1.8,
             atom = '''He     0.      0.      0.
                       He     0.4917  0.4917  0.4917''',
             basis = {'He': [[0, [2.5, 1]]]},
             precision = 1e-9,
             verbose = 0,
        )
        self.assertAlmostEqual(cell.enuc, -3.743066102133448, 9)
        mf = cell.RHF().jk_method('RS')
        self.assertAlmostEqual(mf.energy_nuc(), cell.enuc, 9)
        kmf = cell.KRHF(kpts=cell.make_kpts([2,1,1])).jk_method('RS')
        self.assertAlmostEqual(kmf.energy_nuc(), cell.enuc, 9)

        cell0 = Cell().build(
             a = np.eye(3)*8,
             atom = 'He 0. 0. 0.; He 0. 0. 1.5',
             basis = {'He': [[0, [2.5, 1]]]},
             dimension = 0,
             precision = 1e-9,
             verbose = 0,
        )
        mf0 = cell0.RHF().jk_method('RS')
        self.assertAlmostEqual(mf0.energy_nuc(),
                               classical_coulomb_energy(cell0), 9)

    def test_rhf_rsjk_vs_fftdf(self):
        '''RSJK must reproduce the total energy of the default JK builder
        (issue #3371).
        '''
        cell = Cell().build(
             a = np.eye(3)*1.8,
             atom = '''He     0.      0.      0.
                       He     0.4917  0.4917  0.4917''',
             basis = {'He': [[0, [2.5, 1]]]},
             precision = 1e-9,
             verbose = 0,
        )
        e_rs = cell.RHF().jk_method('RS').run().e_tot
        e_ref = cell.RHF().run().e_tot
        self.assertAlmostEqual(e_rs, e_ref, 7)
        self.assertAlmostEqual(e_rs, -1.642545959039, 7)


    def test_diffuse_pair_partition(self):
        cell = Cell().build(atom='He 0 0 0', a=np.eye(3)*3,
                     basis=[[0, [1.2, 1]], [0, [.15, 1]]],
                     mesh=[25]*3, precision=1e-8, verbose=0)
        kpts = cell.make_kpts([2, 1, 1])
        rng = np.random.default_rng(24)
        c = rng.normal(size=(2, cell.nao, 1))
        dm = c @ c.transpose(0, 2, 1)
        refj, refk = FFTDF(cell, kpts).get_jk(dm, kpts=kpts, exxdiv=None)
        for exclude in (False, True):
            with self.subTest(exclude_diffuse_pairs=exclude):
                builder = rsjk.RangeSeparatedJKBuilder(cell, kpts)
                builder.exclude_dd_block = exclude
                builder.allow_drv_nodddd = False
                builder.omega = .5
                j, k = builder.get_jk(dm, kpts=kpts, exxdiv=None)
                np.testing.assert_allclose(j, refj, atol=2e-7)
                np.testing.assert_allclose(k, refk, atol=2e-7)
                # An updated density also checks the incremental short-range build.
                j, k = builder.get_jk(dm*.9, kpts=kpts, exxdiv=None)
                np.testing.assert_allclose(j, refj*.9, atol=2e-7)
                np.testing.assert_allclose(k, refk*.9, atol=2e-7)

    def test_tagged_spin_density(self):
        cell = Cell().build(atom='He 0 0 0', a=np.eye(3)*3,
                     basis=[[0, [1.2, 1]], [0, [.15, 1]]],
                     mesh=[25]*3, precision=1e-8, verbose=0)
        kpts = cell.make_kpts([3, 1, 1])
        mf = scf.KRHF(cell, kpts, exxdiv=None).run(conv_tol=1e-10).to_uhf()
        dm = mf.make_rdm1()
        refj, refk = mf.get_jk(dm_kpts=dm, exxdiv=None)
        builder = rsjk.RangeSeparatedJKBuilder(cell, kpts)
        builder.exclude_dd_block = False
        builder.allow_drv_nodddd = True
        builder.omega = .5
        for density in (dm, mf.make_rdm1(mf.mo_coeff, np.asarray(mf.mo_occ)*.9)):
            j, k = builder.get_jk(density, kpts=kpts, exxdiv=None)
            scale = 1 if density is dm else .9
            np.testing.assert_allclose(j, refj*scale, atol=2e-7)
            np.testing.assert_allclose(k, refk*scale, atol=2e-7)
        builder.reset()
        builder.time_reversal_symmetry = False
        j, k = builder.get_jk(dm, kpts=kpts, exxdiv=None)
        np.testing.assert_allclose(j, refj, atol=2e-7)
        np.testing.assert_allclose(k, refk, atol=2e-7)

if __name__ == '__main__':
    print("Full Tests for rsjk")
    unittest.main()
