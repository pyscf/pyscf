#!/usr/bin/env python

'''
DF-MP2 analytical nuclear gradients.

Relevant examples:
10-dfmp2.py 11-dfmp2-density.py
'''

import pyscf
from pyscf import df

mol = pyscf.M(
atom = '''
O   0.000   0.000   0.000
H   0.000  -0.757   0.587
H   0.000   0.757   0.587
''',
basis = 'cc-pVDZ')

# When the mean-field calculation is a density fitting HF method, .MP2()
# returns the DF-MP2 method.  Its gradients include the response of the
# auxiliary basis.
mf = mol.RHF().density_fit(auxbasis='cc-pvdz-jkfit').run()
pt = mf.MP2().run()
mp_grad = pt.nuc_grad_method()
mp_grad.kernel()
# The gradient evaluation forms the relaxed density; the dipole needs no extra solve.
mp_grad.dip_moment()

# Use a different auxiliary basis for the correlation energy, and freeze the
# lowest occupied orbital.  Assign a new DF object. Changing pt.with_df.auxbasis
# would change the auxiliary basis of the mean-field object as well.
pt = mf.MP2(frozen=1)
pt.with_df = df.DF(mol, auxbasis='cc-pvdz-ri')
pt.run()
pt.nuc_grad_method().kernel()

# The mean-field calculation can also use the exact integrals.
mf = mol.RHF().run()
pt = mf.DFMP2().run()
pt.nuc_grad_method().kernel()

# The response of the auxiliary basis can be skipped.  The result is then not
# the derivative of the DF-MP2 energy.
mp_grad = pt.nuc_grad_method()
mp_grad.auxbasis_response = False
mp_grad.kernel()

# The gradients scanner for geometry optimization
mp_scanner = pt.nuc_grad_method().as_scanner()
e_tot, grad = mp_scanner(mol)
e_tot, grad = mp_scanner(mol.set_geom_('O 0 0 0; H 0 -0.8 0.6; H 0 0.8 0.6', inplace=False))
