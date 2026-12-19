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

import unittest
import numpy
from pyscf import gto
from pyscf import scf
from pyscf import mp
from pyscf import df
from pyscf.df.grad import mp2 as dfmp2_grad
from pyscf.mp import dfmp2_native

AUXBASIS = 'ccpvdz-jkfit'
RIBASIS = 'ccpvdz-ri'


def make_mol(coords=None, basis='6-31g', **kwargs):
    # By default a water molecule without symmetry, so that all components
    # of the gradients are tested.
    if coords is None:
        atom = 'O 0 0 0; H 0.1 -0.8 0.55; H 0 0.7 0.6'
        unit = 'Angstrom'
    else:
        atom = [('O', coords[0]), ('H', coords[1]), ('H', coords[2])]
        unit = 'Bohr'
    return gto.M(atom=atom, basis=basis, unit=unit, verbose=0, **kwargs)

def make_mp(mol, frozen=None, ribasis=None, df_scf=True, only_dfj=False):
    mf = scf.RHF(mol)
    if df_scf:
        mf = mf.density_fit(auxbasis=AUXBASIS, only_dfj=only_dfj)
    mf.conv_tol = 1e-13
    mf.kernel()
    pt = mp.dfmp2.DFMP2(mf, frozen=frozen)
    if ribasis is not None:
        # A fitting basis for the correlation energy only.
        pt.with_df = df.DF(mol, auxbasis=ribasis)
    return pt

def numeric_grad(efunc, mol, step=1e-3):
    coords = mol.atom_coords()
    de = numpy.zeros_like(coords)
    for i in range(mol.natm):
        for x in range(3):
            cp = coords.copy()
            cp[i,x] += step
            cm = coords.copy()
            cm[i,x] -= step
            de[i,x] = (efunc(cp) - efunc(cm)) / (2 * step)
    return de


class KnownValues(unittest.TestCase):
    def test_nuc_grad_method_is_df_aware(self):
        mol = make_mol()
        pt = mp.MP2(scf.RHF(mol).density_fit(auxbasis=AUXBASIS).run())
        self.assertTrue(isinstance(pt.nuc_grad_method(), dfmp2_grad.Gradients))

    def test_df_mp2_grad(self):
        mol = make_mol()
        pt = make_mp(mol).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_mp(make_mol(c)).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_frozen(self):
        # The core orbital and the highest virtual orbital are frozen.
        mol = make_mol()
        frozen = [0, mol.nao-1]
        pt = make_mp(mol, frozen=frozen).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_mp(make_mol(c), frozen=frozen).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_ri_basis(self):
        # The SCF reference and the correlation energy are fitted in two
        # different auxiliary basis sets.  Both respond to the nuclei.
        mol = make_mol()
        pt = make_mp(mol, ribasis=RIBASIS).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_mp(make_mol(c), ribasis=RIBASIS).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_conventional_scf(self):
        # Exact ERIs in the SCF reference, fitted ERIs in the correlation energy
        mol = make_mol()
        pt = make_mp(mol, df_scf=False).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_mp(make_mol(c), df_scf=False).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_only_dfj(self):
        # Fitted Coulomb and exact exchange integrals in the SCF reference
        mol = make_mol()
        pt = make_mp(mol, only_dfj=True).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_mp(make_mol(c), only_dfj=True).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_dfvhf1_agrees_with_get_jk(self):
        # The block-wise contraction of the vhf1 term against the same term
        # from the get_jk function of the DF-SCF gradients
        mol = make_mol()
        pt = make_mp(mol).run()
        mp_grad = pt.nuc_grad_method()
        mf_grad = pt._scf.nuc_grad_method()
        hf_dm1 = pt._scf.make_rdm1()
        dm1p = hf_dm1 + pt.make_rdm1(ao_repr=True)
        atmlst = [2, 0]
        de = dfmp2_grad._contract_dfvhf1(mp_grad, hf_dm1, dm1p, atmlst)
        ref = dfmp2_grad._contract_vhf1(mp_grad, mf_grad, hf_dm1, dm1p, atmlst)
        self.assertAlmostEqual(abs(de - ref).max(), 0, 9)

    def test_df_mp2_grad_symmetry(self):
        # Symmetry-adapted orbitals give the gradient of the same molecule
        # without symmetry
        coords = numpy.array([[0, 0, .22], [0, 1.43, -.88], [0, -1.43, -.88]])
        mol = make_mol(coords, symmetry=True)
        g1 = make_mp(mol).run().nuc_grad_method().kernel()
        ref = make_mp(make_mol(mol.atom_coords())).run().nuc_grad_method().kernel()
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 8)

    def test_df_mp2_grad_cart_gto(self):
        # Cartesian d functions in the orbital and in the auxiliary basis
        mol = make_mol(basis='6-31g*', cart=True)
        pt = make_mp(mol).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_mp(make_mol(c, basis='6-31g*', cart=True)).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_ecp(self):
        # The derivatives of the ECP enter through hcore_generator
        def make_hbr(coords):
            return gto.M(atom=[('H', coords[0]), ('Br', coords[1])], basis='lanl2dz',
                         ecp={'Br': 'lanl2dz'}, unit='Bohr', verbose=0)
        mol = make_hbr([[0, 0, 0], [.05, .02, 2.7]])
        pt = make_mp(mol).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_mp(make_hbr(c)).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_qmmm(self):
        # Point charges in the Hamiltonian of the SCF reference, added to
        # the density-fitted SCF object
        from pyscf import qmmm
        def make_qmmm_mp(mol):
            mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS)
            mf = qmmm.add_mm_charges(mf, [(0.5, 0.6, 0.1)], [-0.1], unit='Angstrom')
            mf.conv_tol = 1e-13
            mf.kernel()
            return mp.dfmp2.DFMP2(mf)
        mol = make_mol()
        pt = make_qmmm_mp(mol).run()
        g1 = pt.nuc_grad_method().kernel()
        ref = numeric_grad(lambda c: make_qmmm_mp(make_mol(c)).run().e_tot, mol)
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_small_blocks(self):
        # max_memory = 0 forces the smallest blocks
        mol = make_mol()
        pt = make_mp(mol, ribasis=RIBASIS).run()
        ref = numeric_grad(lambda c: make_mp(make_mol(c), ribasis=RIBASIS).run().e_tot, mol)
        pt.max_memory = 0
        g1 = pt.nuc_grad_method().kernel()
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_df_mp2_grad_without_auxbasis_response(self):
        mol = make_mol()
        pt = make_mp(mol).run()
        ref = pt.nuc_grad_method().kernel()
        mp_grad = pt.nuc_grad_method()
        mp_grad.auxbasis_response = False
        g1 = mp_grad.kernel()
        self.assertTrue(abs(g1 - ref).max() > 1e-5)

    def test_rdm1_relaxed_against_dfmp2_native(self):
        # dfmp2_native solves its own response equations for the relaxed
        # density; both sides use a conventional SCF and the same RI basis.
        mol = make_mol()
        pt = make_mp(mol, ribasis=RIBASIS, df_scf=False)
        pt.kernel()
        g = pt.nuc_grad_method()
        g.kernel()
        ref = dfmp2_native.DFMP2(pt._scf, auxbasis=RIBASIS)
        ref.kernel()
        # The agreement is limited by the CPHF tolerance on both sides.
        self.assertAlmostEqual(abs(g.make_rdm1_relaxed() - ref.make_rdm1_relaxed()).max(), 0, 7)
        self.assertAlmostEqual(abs(g.make_rdm1_relaxed(ao_repr=True)
                                   - ref.make_rdm1_relaxed(ao_repr=True)).max(), 0, 7)

    def test_rdm1_relaxed_frozen_against_dfmp2_native(self):
        mol = make_mol()
        pt = make_mp(mol, frozen=1, ribasis=RIBASIS, df_scf=False)
        pt.kernel()
        g = pt.nuc_grad_method()
        g.kernel()
        ref = dfmp2_native.DFMP2(pt._scf, frozen=1, auxbasis=RIBASIS)
        ref.kernel()
        self.assertAlmostEqual(abs(g.make_rdm1_relaxed() - ref.make_rdm1_relaxed()).max(), 0, 7)

    def test_dip_moment_against_finite_field(self):
        # The DF-MP2 energy in a field F added to the core Hamiltonian as F.r
        # gives mu = sum_A Z_A R_A - dE/dF.
        mol = make_mol()
        pt = make_mp(mol)
        pt.kernel()
        g = pt.nuc_grad_method()
        g.kernel()
        dip = g.dip_moment(unit='AU', verbose=0)

        r = mol.intor('int1e_r')
        def energy(field):
            mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS)
            h = mf.get_hcore()
            mf.get_hcore = lambda *args: h + numpy.einsum('x,xij->ij', field, r)
            mf.conv_tol = 1e-13
            # The MP2 energy is not variational in the orbitals and the step
            # below scales energy errors by 5000, so the orbitals are converged too.
            mf.conv_tol_grad = 1e-9
            mf.kernel()
            return mp.dfmp2.DFMP2(mf).run().e_tot
        step = 1e-4
        nuc = numpy.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords())
        for x in range(3):
            f = numpy.zeros(3)
            f[x] = step
            ref = nuc[x] - (energy(f) - energy(-f)) / (2 * step)
            self.assertAlmostEqual(dip[x], ref, 6, msg='dipole component %d' % x)

    def test_rdm1_relaxed_before_kernel(self):
        g = make_mp(make_mol()).nuc_grad_method()
        with self.assertRaises(RuntimeError):
            g.make_rdm1_relaxed()

    def test_df_mp2_grad_scanner(self):
        mol = make_mol()
        mol1 = make_mol(mol.atom_coords() + numpy.array([[0, 0, 0], [0, .1, -.1], [.1, 0, .1]]))
        ref = make_mp(mol1, ribasis=RIBASIS).run().nuc_grad_method().kernel()
        mp_scanner = make_mp(mol, ribasis=RIBASIS).nuc_grad_method().as_scanner()
        mp_scanner(mol)
        g1 = mp_scanner(mol1)[1]
        self.assertAlmostEqual(abs(g1 - ref).max(), 0, 6)

    def test_gradients_alias(self):
        mol = make_mol()
        pt = make_mp(mol).run()
        self.assertTrue(isinstance(pt.Gradients(), dfmp2_grad.Gradients))

    def test_requires_canonical_orbitals(self):
        # Two occupied orbitals mixed: the Fock matrix in these orbitals is
        # not diagonal
        mol = make_mol()
        mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS).run(conv_tol=1e-13)
        mo_coeff = mf.mo_coeff.copy()
        c, s = numpy.cos(.3), numpy.sin(.3)
        mo_coeff[:,[3,4]] = mf.mo_coeff[:,[3,4]].dot([[c, -s], [s, c]])
        pt = mp.dfmp2.DFMP2(mf, mo_coeff=mo_coeff).run()
        self.assertRaises(RuntimeError, pt.nuc_grad_method().kernel)

    def test_df_ump2_grad_not_implemented(self):
        mol = gto.M(atom='H 0 0 0; F 0 0 1.1', basis='sto-3g', verbose=0)
        mf = scf.UHF(mol).density_fit(auxbasis=AUXBASIS).run()
        self.assertRaises(NotImplementedError, mp.MP2(mf).nuc_grad_method)


if __name__ == '__main__':
    print('Full Tests for DF-MP2 gradients')
    unittest.main()
