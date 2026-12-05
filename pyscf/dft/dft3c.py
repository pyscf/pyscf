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
#
# Author: Shirong Wang <srwang20@fudan.edu.cn>
#

'''
Composite 3c methods: B97-3c, r2SCAN-3c and wB97X-3c
'''

from pyscf import lib
from pyscf import gto
from pyscf.data import elements
from pyscf.lib import logger

# method name -> (basis, xc, ecp, auxbasis)
_DFT3C_METHODS = {
    # def2-mTZVP and def2-mTZVPP are valence-only from Rb on and use the def2
    # ECPs, which basis_set_exchange stores with the def2-TZVP basis.
    'b97-3c': ('def2mtzvp', 'b97-3c', 'def2-TZVP', 'def2-mTZVPP-RIJ'),
    'r2scan-3c': ('def2mtzvpp', 'r2scan-3c', 'def2-TZVP', 'def2-mTZVPP-RIJ'),
    # wB97X-3c uses the ECP-based Grimme vDZP basis.  Density fitting uses
    # the bundled universal JK-fit basis (as in gpu4pyscf).
    'wb97x-3c': ('Grimme vDZP', 'wb97x-3c', 'Grimme vDZP', 'def2-universal-jkfit'),
}

def dft3c(mf, method='b97-3c'):
    '''Apply a composite 3c method to the Kohn-Sham object.

    The composite 3c methods combine an XC functional with a dispersion
    correction and, for B97-3c and r2SCAN-3c, the gCP/SRB correction,
    together with a tailored basis set:

    B97-3c
        B97 functional (libxc GGA_XC_B97_3C) with the D3(BJ) dispersion
        correction and the SRB correction, in the def2-mTZVP basis with
        the def2 ECPs from Rb on.
        J. G. Brandenburg et al., J. Chem. Phys. 148, 064104 (2018).

    r2SCAN-3c
        r2SCAN functional with the D4 dispersion correction and the gCP
        correction, in the def2-mTZVPP basis with the def2 ECPs from Rb on.
        S. Grimme et al., J. Chem. Phys. 154, 064103 (2021).

    wB97X-3c
        wB97X-V functional (range-separated hybrid) with the D4 dispersion
        correction, in the ECP-based Grimme vDZP basis.  The VV10 NLC of
        wB97X-V is replaced by the D4 correction and no gCP/SRB correction
        is applied.
        M. Mueller, A. Hansen, S. Grimme, J. Chem. Phys. 158, 014103 (2023).

    The molecular basis and ECPs are set to those of the method and
    ``mf.xc`` is set to the method name, from which the dispersion and
    gCP/SRB corrections are derived automatically.

    def2-mTZVP and def2-mTZVPP are valence-only basis sets from Rb on and
    are used with the def2 ECPs.  B97-3c and r2SCAN-3c support H-Rn.
    Th-Lr raise NotImplementedError because basis_set_exchange has no def2
    ECPs for them.

    The RI-J auxiliary basis (def2-mTZVPP-RIJ) of B97-3c and r2SCAN-3c is
    resolved from the basis_set_exchange package at runtime when density
    fitting is enabled.  It covers H-Ar and Fe only.  Other elements use
    def2-universal-jfit, and a warning lists them.  Without
    basis_set_exchange, density fitting falls back to even-tempered
    functions.  wB97X-3c has
    no dedicated auxiliary basis and density fitting always falls back to
    even-tempered functions (an auto-aux basis can be requested
    explicitly).

    The method returns a new DFT3C object; the input SCF object itself is
    not modified.  Note however that the underlying Mole object is rebuilt
    in place with the basis and ECPs of the method, since the returned
    object shares ``mf.mol``.  Density fitting can be applied
    before or after the 3c setup:

    >>> mf = dft.RKS(mol).dft3c('b97-3c').density_fit().run()
    >>> mf = dft.RKS(mol).density_fit().dft3c('b97-3c').run()
    >>> mf = dft.UKS(mol).dft3c('r2scan-3c').run()
    >>> mf = dft.RKS(mol).dft3c('wb97x-3c').run()

    The dispersion and gCP/SRB corrections require the pyscf-dispersion
    package (``pip install pyscf-dispersion``).  The Grimme vDZP basis,
    the def2 ECPs and the RI-J auxiliary basis are resolved from the
    basis_set_exchange package at runtime
    (``pip install basis-set-exchange``).

    Note:
        DFT3C is not intended for use with relativistic methods such as X2C.
        For simplicity, this restriction is not checked at runtime. Users must
        avoid applying relativistic methods with dft3c().
    '''
    mf_class = mf.__class__
    name = mf_class.__name__
    if issubclass(mf_class, DFT3C):
        raise RuntimeError('Object %s already has the DFT3C mixin' % name)
    cls = lib.make_class((DFT3C, mf_class))
    return cls(mf, method)

# 1. A tag to label the derived SCF class
# 2. A hook to register DFT3C specific methods
class DFT3C:
    '''
    Composite 3c method class

    Attributes for the composite 3c methods:
        method3c : str
            The name of the composite 3c method
            (b97-3c, r2scan-3c or wb97x-3c).
    '''

    __name_mixin__ = 'DFT3C'

    _keys = {'method3c'}

    def __init__(self, mf, method='b97-3c'):
        if mf.mol.ecp:
            raise RuntimeError('ECP overwritten by 3c method initialization')
        self.__dict__.update(mf.__dict__)
        self._apply_dft3c(method)

    def dump_flags(self, verbose=None):
        logger = lib.logger.new_logger(self, verbose)
        logger.info('******** %s flags ********', self.__class__.__name__)
        logger.info('method3c = %s', self.method3c)
        return super().dump_flags(verbose)

    def _apply_dft3c(self, method):
        self.method3c = method
        method_lower = method.lower().replace('_', '-')
        if method_lower not in _DFT3C_METHODS:
            raise NotImplementedError(
                f'Unknown 3c method {method}. Supported methods: '
                f'b97-3c, r2scan-3c, wb97x-3c.')
        basis, xc, ecp, auxbasis = _DFT3C_METHODS[method_lower]
        mol = self.mol
        dft3c_basis_sets = [x[0] for x in _DFT3C_METHODS.values()]
        if (mol.basis == 'sto-3g' # the default basis of Mole class
            or mol.basis in dft3c_basis_sets):
            pass
        else:
            raise RuntimeError('Basis overwritten by 3c method initialization')
        if mol.basis != basis:
            # Existing orbital coefficients are used to construct initial guess
            # DM. Invalidate this initial guess if basis set not matched.
            self.mo_coeff = self.mo_occ = None
        mol = mol.copy()
        mol.basis = basis
        atoms = sorted({elements._std_symbol_without_ghost(a[0]) for a in mol._atom})
        if ecp == 'def2-TZVP':
            atoms = [a for a in atoms if gto.charge(a) > 36]
            if any(gto.charge(a) > 86 for a in atoms):
                raise NotImplementedError(
                    f'{method} is not available for elements beyond Rn: '
                    'basis_set_exchange has no def2 ECPs for Th-Lr.')
        if ecp is None or not atoms:
            # Clear any ECPs left over from a previous 3c method so that
            # switching e.g. wb97x-3c -> b97-3c does not keep the ECPs of
            # the Grimme vDZP basis.
            mol.ecp = {}
        else:
            # The ECPs of the basis are defined only for the heavy elements,
            # so the ECP is set per element from the BSE record instead of
            # as a single string for the whole molecule.  The whole-molecule
            # form `mol.ecp = ecp` does not work here: `load_ecp` resolves
            # the name through basis_set_exchange, and its BSE fallback
            # raises BasisNotFoundError for elements without an ECP (the
            # file-based path would return None and be skipped by
            # format_ecp).  Setting the ECP per element only for the atoms
            # that have one avoids that error and any "ECP not found"
            # stderr noise.  The ECP data is set rather than the name since
            # the bundled def2 ECP file has no ECPs for Ce-Lu.
            from pyscf.gto.basis import bse as bse_mod
            if bse_mod.basis_set_exchange is None:
                raise RuntimeError('basis_set_exchange is required for the '
                                   'ECPs of the %s basis' % ecp)
            bse_obj = bse_mod.basis_set_exchange.api.get_basis(ecp, elements=atoms)
            ecp_basis = bse_mod._ecp_basis(bse_obj)
            mol.ecp = ecp_basis
        mol.build(False, False)
        self.xc = xc
        if getattr(self, 'with_df', None) is not None:
            if auxbasis == 'def2-mTZVPP-RIJ':
                from pyscf.df.addons import predefined_auxbasis
                auxbasis = predefined_auxbasis(mol, basis, xc)
                if auxbasis is None:
                    logger.warn(self, 'basis_set_exchange not available; density '
                                'fitting falls back to the even-tempered auxiliary '
                                'basis.')
            # Preserve DF settings without resetting the input object's DF.
            self.with_df = self.with_df.copy()
            self.with_df.auxbasis = auxbasis
        self.reset(mol)

    @property
    def method(self):
        return self.method3c
    @method.setter
    def method(self, value):
        self._apply_dft3c(value)

    def undo_dft3c(self):
        '''Remove the DFT3C mixin

        Note the molecular basis and ECPs set by the 3c method are not
        restored to the state before ``dft3c`` was applied.
        '''
        obj = lib.view(self, lib.drop_class(self.__class__, DFT3C))
        del obj.method3c
        return obj
