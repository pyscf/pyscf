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
# Author: Xiaojie Wu <wxj6000@gmail.com>
# modified by Jiashu Liang <jsliang25@gmail.com>
#

'''
dispersion correction for HF and DFT
'''

import warnings
import numpy as np
from functools import lru_cache
from pyscf.lib import logger
from pyscf import scf
from pyscf import __config__

try:
    from pyscf import dispersion
    from pyscf.dispersion import dftd3, dftd4
except ImportError:
    dispersion = dftd3 = dftd4 = None

DFTD4_RECOMMENDATIONS = getattr(__config__, 'DFTD4_RECOMMENDATIONS', False)

# supported dispersion corrections
DISP_VERSIONS = ['d3bj', 'd3zero', 'd3bjm', 'd3zerom', 'd3op', 'd3cso', 'd4']
# XC names for dftd3 and dftd4 inputs
XC_MAP = {'wb97m-d3bj': 'wb97m',
          'b97m-d3bj': 'b97m',
          'wb97x-d3bj': 'wb97x',
          'wb97x_d3': 'wb97x',
          'wb97m-v': 'wb97m',
          'b97m-v': 'b97m',
          'wb97x-v': 'wb97x'
          }

# special cases:
# - wb97x-d is not supported yet
# - wb97*-d3bj is wb97*-v with d3bj
# - 3c methods: b97-3c, r2scan-3c and wb97x-3c are supported; other 3c
#   methods are not supported yet

# These xc functionals need special treatments
_white_list = {
    'wb97m-d3bj': ('wb97m-v', False, 'd3bj'),
    'b97m-d3bj': ('b97m-v', False, 'd3bj'),
    'wb97x-d3bj': ('wb97x-v', False, 'd3bj'),
    # wB97X-D3: libxc hyb_gga_xc_wb97x_d3 XC (Lin et al., JCTC 2013, 9, 263)
    # + zero-damped D3, two-body; simple-dftd3 keys the parameters as 'wb97x'
    'wb97x-d3': ('wb97x_d3', False, 'd3zero:wb97x'),
    'wb97x_d3': ('wb97x_d3', False, 'd3zero:wb97x'),
    'wb97x-3c': ('wb97x-v', False, 'd4:wb97x-3c'),
    'wb97x_3c': ('wb97x-v', False, 'd4:wb97x-3c'),
    # B97-3c is parameterized together with its D3(BJ) dispersion correction
    # (including the ATM three-body term, as specified in the B97-3c paper)
    # and the SRB correction.  The full libxc canonical name behaves the same
    # as the shorthand spellings.
    'b97-3c': ('b97-3c', False, 'd3bjatm:b97-3c'),
    'b97_3c': ('b97-3c', False, 'd3bjatm:b97-3c'),
    'gga_xc_b97_3c': ('b97-3c', False, 'd3bjatm:b97-3c'),
    # r2SCAN-3c is parameterized together with its D4 dispersion correction
    # and the gCP correction.
    'r2scan-3c': ('r2scan', False, 'd4:r2scan-3c'),
    'r2scan_3c': ('r2scan', False, 'd4:r2scan-3c'),
    # CF22D is parameterized together with its D3 (zero-damping) dispersion
    # correction, so it is enabled by default. The cf22d damping parameters
    # are shipped with simple-dftd3 (>=1.2.1) under zero damping.
    'cf22d': ('cf22d', '', 'd3zero'),
    # COACH combines VV10 with an ATM-only D4 correction.
    'coach': ('coach', '', 'd4:coach'),
    'b97m-d4': ('b97m_v', False, 'd4:b97m'),
    'wb97m-d4': ('wb97m_v', False, 'd4:wb97m'),
    'wb97x-d4': ('wb97x_v', False, 'd4:wb97x'),
}

# Nonlocal-correlation functionals that Libxc does not define: the semilocal
# part, the nonlocal kernel and, for rVV10, its (b, C). VV10 functionals
# (wb97x-v, ...) are not listed because Libxc defines them completely. The
# vdW-DF kernels are only implemented for periodic systems (pyscf.pbc.dft).
_nlc_functionals = {
    # Sabatini et al., PRB 87, 041108 (2013)
    'rvv10': ('gga_x_rpw86,gga_c_pbe', 'rvv10', (6.3, 0.0093)),
    # Mardirossian et al., JPCL 8, 35 (2017): the -V functionals with rVV10
    'wb97x-rv': ('wb97x_v', 'rvv10', (6.2, 0.01)),
    'wb97m-rv': ('wb97m_v', 'rvv10', (6.2, 0.01)),
    'b97m-rv': ('b97m_v', 'rvv10', (6.0, 0.01)),
    # Dion et al., PRL 92, 246401 (2004)
    'vdw-df': ('gga_x_pbe_r,lda_c_pw', 'vdw-df', None),
    'vdw-df1': ('gga_x_pbe_r,lda_c_pw', 'vdw-df', None),
    # Lee et al., PRB 82, 081101 (2010)
    'vdw-df2': ('gga_x_rpw86,lda_c_pw', 'vdw-df2', None),
    # Berland and Hyldgaard, PRB 89, 035412 (2014)
    'vdw-df-cx': ('gga_x_lv_rpw86,lda_c_pw', 'vdw-df', None),
    # Klimes et al., J. Phys.: Condens. Matter 22, 022201 (2010)
    'optb88-vdw': ('gga_x_optb88_vdw,lda_c_pw', 'vdw-df', None),
    # Wellendorff et al., PRB 85, 235149 (2012). gga_xc_beefvdw of Libxc is
    # the semilocal part of BEEF-vdW.
    'beef-vdw': ('gga_xc_beefvdw', 'vdw-df2', None),
}
_nlc_functionals.update([(key.replace('-', '_'), _nlc_functionals[key])
                         for key in _nlc_functionals if '-' in key])
# parse_dft returns (xc, nlc, disp)
_white_list.update([(key, (xc, kernel, None))
                    for key, (xc, kernel, nlc_pars) in _nlc_functionals.items()])

# These xc functionals are not supported yet
_black_list = {
    'wb97x-d', 'wb97x_d',
    'wb97m-d3bj2b', 'wb97m-d3bjatm',
    'b97m-d3bj2b', 'b97m-d3bjatm',
}

@lru_cache(128)
def parse_dft(xc_code):
    '''
    Extract (xc, nlc, disp) from xc_code
    '''
    if not isinstance(xc_code, str):
        return xc_code, '', None
    method_lower = xc_code.lower()

    if method_lower in _black_list:
        raise NotImplementedError(f'{method_lower} is not supported yet.')

    if method_lower.endswith(('-3c', '_3c')):
        if method_lower in _white_list:
            return _white_list[method_lower]
        raise NotImplementedError('Only wb97x-3c, b97-3c and r2scan-3c are '
                                  'supported for now. Other 3c methods are not '
                                  'supported yet.')

    if method_lower == 'wb97x-d4' and not DFTD4_RECOMMENDATIONS:
        xc, nlc, disp = _white_list[method_lower]
        warnings.warn('''
You are seeing this warning because `wb97x-d4` may produce different results from other packages.
PySCF currently evaluates the XC functional using `wb97x`, following the behavior of PySCF
v2.13 and earlier releases. This differs from the DFT-D4 recommendation, which uses wb97x_v and
replaces the VV10 part with the D4 dispersion correction.

To use the DFT-D4 recommended convention, set

mf.xc = 'wb97x_v'
mf.nlc = False
mf.disp = 'd4:wb97x'

or enable it globally via

DFTD4_RECOMMENDATIONS = True

in ~/pyscf_conf.py`, or at runtime via

pyscf.scf.dispersion.DFTD4_RECOMMENDATIONS = True

The default behavior will change to the DFT-D4 recommended convention in PySCF v2.16.
''', FutureWarning, stacklevel=2)
        return 'wb97x', False, 'd4:wb97x-2008'

    if method_lower in _white_list:
        return _white_list[method_lower]

    if '-d3' in method_lower:
        xc, _, disp_suffix = method_lower.partition('-d3')
        disp = f'd3{disp_suffix}'
    elif '-d4' in method_lower:
        xc, _, disp_suffix = method_lower.partition('-d4')
        disp = f'd4{disp_suffix}'
    else:
        xc, disp = method_lower, None

    return xc, '', disp

@lru_cache(128)
def parse_disp(dft_method=None, disp=None):
    '''Decode the disp parameters based on the xc code.

    The logic for determining the dispersion parameters is as follows:
    1. If `disp` is specified, it takes precedence.
       - If `disp` contains ':', it is parsed as `disp_version:method`.
       - Otherwise, the method is derived from `dft_method`.
    2. If `disp` is not specified, the dispersion settings are inferred from `dft_method`.

    The `with_3body` flag is determined by the dispersion version suffix:
    - '2b' suffix -> False (2-body only)
    - 'atm' suffix -> True (Axilrod-Teller-Muto 3-body term)
    - 'd4' -> True (D4 always includes 3-body)
    - 'd3' (without suffix) -> False

    Args:
        dft_method (str): The DFT method name (e.g., 'b3lyp', 'wb97x-d3bj').
        disp (str): Explicit dispersion version (e.g., 'd3bj', 'd3bjatm').

    Returns:
        tuple: (disp_method, disp_version, with_3body)

    Examples:
        >>> parse_disp('b3lyp-d3bj2b')
        ('b3lyp', 'd3bj', False)
        >>> parse_disp('b3lyp-d3bjatm')
        ('b3lyp', 'd3bj', True)
        >>> parse_disp('wb97x-d3bj')
        ('wb97x', 'd3bj', False)
        >>> parse_disp(None, 'd4:wb97x-3c')
        ('wb97x-3c', 'd4', True)
    '''

    # If anything not specified, return None
    if dft_method is None and disp is None:
        return None, None, False

    def process_3body(disp_version):
        if not disp_version:
            return disp_version, False
        if disp_version.endswith('2b'):
            return disp_version[:-2], False
        elif disp_version.endswith('atm'):
            return disp_version[:-3], True
        elif 'd4' in disp_version:
            return disp_version, True
        elif 'd3' in disp_version:
            return disp_version, False
        else:
            raise ValueError(f"Unknown dispersion version {disp_version} in parse_disp.")

    if dft_method is not None:
        dft_lower = dft_method.lower()
        xc, nlc, disp_from_dft = parse_dft(dft_lower)
        if xc in XC_MAP:
            xc = XC_MAP[xc]

    # Use disp if specified
    # returned method will be the latter part of disp if disp is a string with colon, otherwise, use xc
    if disp is not None:
        if ":" in disp:
            disp_version, method = disp.split(':')
            disp_version, with_3body = process_3body(disp_version)
            return method, disp_version, with_3body
        elif dft_method is not None:
            disp, with_3body = process_3body(disp)
            return xc, disp, with_3body
        else:
            raise ValueError(f"the method used in dispersion {disp} is not specified.")

    # otherwise, use disp_from_dft
    if disp_from_dft is None:
        return None, None, False

    if ":" in disp_from_dft:
        disp_version, method = disp_from_dft.split(':')
        disp_version, with_3body = process_3body(disp_version)
        return method, disp_version, with_3body

    disp_from_dft, with_3body = process_3body(disp_from_dft)
    return xc, disp_from_dft, with_3body


def check_disp(mf, disp=None):
    '''Check if dispersion correction should be applied and if the version is supported.

    The function determines the dispersion method from the SCF object (`mf`) or the
    explicit `disp` argument. It then verifies if the determined dispersion version
    is supported in `DISP_VERSIONS`.

    Args:
        mf (scf.hf.SCF): The SCF object (HF or DFT).
        disp (str or bool, optional): Dispersion version to check.
            If None, uses `mf.disp`.
            If False, returns False immediately.

    Returns:
        bool: True if dispersion is enabled and supported.
              False if dispersion is disabled (disp=False) or not specified/implied.

    Raises:
        ValueError: If the dispersion version is not supported.
    '''
    if disp is None:
        disp = getattr(mf, 'disp', None)
    if disp is False or disp == 0:
        return False

    # To prevent mf.do_disp() triggering the SCF.__getattr__ method, do not use
    # method = getattr(mf, 'xc', 'hf').
    if isinstance(mf, scf.hf.KohnShamDFT):
        method = mf.xc
    else:
        # Set the disp method for both HF and MCSCF to 'hf'
        method = 'hf'
    disp_version = parse_disp(method, disp)[1]

    if disp_version is None:
        return False

    if disp_version not in DISP_VERSIONS:
        raise ValueError(f"Unknown dispersion version {disp_version}.")
    return True

def _get_dispersion_mol(mol):
    '''Return the dispersion molecule and original indices of non-ghost atoms.

    Atoms with zero effective nuclear charge are excluded. The input molecule
    is not modified. For a mixture of real and ghost atoms, return a copy
    without ghosts. If all atoms are ghosts, return the input molecule and an
    empty index array; callers must skip the correction.
    '''
    atom_idx = np.where(mol.atom_charges() != 0)[0]
    if 0 < len(atom_idx) < mol.natm:
        coords = mol.atom_coords()[atom_idx]
        if getattr(mol, 'fractional', False):
            coords = np.linalg.solve(mol.lattice_vectors().T, coords.T).T
        atoms = [(mol.atom_symbol(i), r) for i, r in zip(atom_idx, coords)]
        mol = mol.set_geom_(atoms, unit='Bohr', symmetry=False, inplace=False)
    return mol, atom_idx

def _make_d4_model(mol, method, with_3body):
    '''Construct a D4 model with the same parameters for all derivatives.'''
    if dftd4 is None:
        raise RuntimeError('dftd4 not available. Install it with `pip install pyscf-dispersion`')
    if method.lower() == 'r2scan-3c':
        # r2SCAN-3c uses a custom EEQ charge model and s9=2.0, which are not
        # encoded in the D4 damping parameter table.  The dftd4 program sets
        # both for r2SCAN-3c (app/driver.f90, assets/parameters.toml).
        model = dftd4.DFTD4Dispersion(mol, xc=method, atm=with_3body, ga=2.0, gc=1.0)
        model.set_param(s8=0.0, a1=0.42, a2=5.65, s9=2.0 if with_3body else 0.0)
        return model
    if method.lower() == 'coach':
        # D4_PARAMS in the COACH authors' reference implementation:
        # https://github.com/JiashuLiang/COACH/blob/main/FunctionalCOACH/coach_pyscf.py
        # Reference: J. Liang and M. Head-Gordon, "Reaching for the performance
        # limit of hybrid density functional theory for molecular chemistry" (2026)
        #
        # Initialize with a known method, then replace all damping parameters.
        model = dftd4.DFTD4Dispersion(mol, xc='hf', atm=with_3body)
        model.set_param(s6=0.0, s8=0.0, s9=float(with_3body),
                        a1=0.215, a2=5.8, alp=16.0)
        return model
    return dftd4.DFTD4Dispersion(mol, xc=method, atm=with_3body)


def get_dispersion(mf, disp=None, with_3body=None, verbose=None):
    '''
    Calculate the dispersion correction energy.

    Ghost atoms are excluded from the dispersion model, including coordination
    number evaluation. A molecule containing only ghosts has zero correction.

    Args:
        mf : SCF object
            The SCF object.
        disp : str, optional
            The dispersion correction version. Default is None.
            Format examples: "d3", "d3bj", "d4", "d3bj2b", "d3bjatm", "d4:wb97x-3c", etc.
            Note: In "d4:wb97x-3c", the latter part follows the method id of simple-dftd3 and dftd4 repo.
        with_3body : bool, optional
            Whether to include the 3-body term. Default is None.
        verbose : int, optional
            The verbose level. Default is None.

    Returns:
        float
            The dispersion correction energy.

    Note:
        Priority of `disp` and `with_3body`:
        1. Function arguments (disp, with_3body)
        2. mf.disp (if available)
        3. mf.xc (parsed from the functional name)
    '''
    if not check_disp(mf, disp):
        return 0.

    if disp is None:
        disp = getattr(mf, 'disp', None)

    dft_method = getattr(mf, 'xc', 'hf')
    method, disp_version, disp_with_3body = parse_disp(dft_method, disp)
    if with_3body is None:
        with_3body = disp_with_3body

    mol, atom_idx = _get_dispersion_mol(mf.mol)
    if len(atom_idx) == 0:
        mf.scf_summary['dispersion'] = 0.
        return 0.

    # for dftd3
    if disp_version[:2].upper() == 'D3':
        if dftd3 is None:
            raise RuntimeError('dftd3 not available. Install them with `pip install pyscf-dispersion`')
        logger.info(mf, "Calc dispersion correction with DFTD3.")
        logger.info(mf, f"Parameters: xc={method}, version={disp_version}, atm={with_3body}")
        d3_model = dftd3.DFTD3Dispersion(mol, xc=method, version=disp_version, atm=with_3body)
        res = d3_model.get_dispersion()
        e_d3 = res.get('energy')
        mf.scf_summary['dispersion'] = e_d3
        return e_d3

    # for dftd4
    elif disp_version[:2].upper() == 'D4':
        if dftd4 is None:
            raise RuntimeError('dftd4 not available. Install them with `pip install pyscf-dispersion`')
        logger.info(mf, "Calc dispersion correction with DFTD4.")
        logger.info(mf, f"Parameters: xc={method}, atm={with_3body}")
        d4_model = _make_d4_model(mol, method, with_3body)
        res = d4_model.get_dispersion()
        e_d4 = res.get('energy')
        mf.scf_summary['dispersion'] = e_d4
        return e_d4
    else:
        raise RuntimeError(f'dispersion correction: {disp_version} is not supported.')
