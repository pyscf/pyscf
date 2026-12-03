#!/usr/bin/env python
# Copyright 20142018 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 the "License";
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pyscf.gto import mole
from pyscf.data import nist

# nuclear magneton are taken from http://easyspin.org/documentation/isotopetable.html
# isotopemass, spin, nuclearg-factor
ISOTOPE_GYRO = (
    ((0  , 0.  ,         0.0),),
    ((1  , 1./2,  5.58569468),),  # H
    ((3  , 1./2, -4.25499544),),  # He
    ((7  , 3./2,    2.170951),),  # Li
    ((9  , 3./2,    -0.78495),),  # Be
    ((11 , 3./2,   1.7924326),),  # B
    ((13 , 1./2,   1.4048236),),  # C
    ((14 , 1.  ,  0.40376100),),  # N
    ((17 , 5./2,   -0.757516),),  # O
    ((19 , 1./2,    5.257736),),  # F
    ((21 , 3./2,   -0.441198),),  # Ne
    ((23 , 3./2,    1.478348),),  # Na
    ((25 , 5./2,    -0.34218),),  # Mg
    ((27 , 5./2,   1.4566028),),  # Al
    ((29 , 1./2,    -1.11058),),  # Si
    ((31 , 1./2,     2.26320),),  # P
    ((33 , 3./2,    0.429214),),  # S
    ((35 , 3./2,   0.5479162),),  # Cl
    ((40 , 0   ,         0.0),),  # Ar
    ((39 , 3./2,     0.26098),),  # K
    ((43 , 7./2,    -0.37637),),  # Ca
    ((45 , 7./2,     1.35899),),  # Sc
    ((47 , 5./2,    -0.31539),),  # Ti
    ((51 , 7./2,     1.47106),),  # V
    ((53 , 3./2,    -0.31636),),  # Cr
    ((55 , 5./2,      1.3813),),  # Mn
    ((57 , 1./2,      0.1809),),  # Fe
    ((59 , 7./2,       1.322),),  # Co
    ((61 , 3./2,    -0.50001),),  # Ni
    ((63 , 3./2,      1.4824),),  # Cu
    ((67 , 5./2,    0.350192),),  # Zn
    ((69 , 3./2,     1.34439),),  # Ga
    ((73 , 9./2,  -0.1954373),),  # Ge
    ((75 , 3./2,     0.95965),),  # As
    ((77 , 1./2,     1.07008),),  # Se
    ((79 , 3./2,    1.404267),),  # Br
    ((83 , 9./2,   -0.215704),),  # Kr
    ((85 , 5./2,    0.541192),),  # Rb
    ((87 , 9./2,    -0.24284),),  # Sr
    ((89 , 1./2,  -0.2748308),),  # Y
    ((91 , 5./2,   -0.521448),),  # Zr
    ((93 , 9./2,      1.3712),),  # Nb
    ((95 , 5./2,     -0.3657),),  # Mo
    ((99 , 9./2,      1.2632),),  # Tc
    ((101, 5./2,      -0.288),),  # Ru
    ((103, 1./2,     -0.1768),),  # Rh
    ((105, 5./2,      -0.257),),  # Pd
    ((107, 1./2,    -0.22714),),  # Ag
    ((111, 1./2,    -1.18977),),  # Cd
    ((115, 9./2,      1.2313),),  # In
    ((119, 1./2,    -2.09456),),  # Sn
    ((121, 5./2,      1.3454),),  # Sb
    ((125, 1./2,  -1.7770102),),  # Te
    ((127, 5./2,     1.12531),),  # I
    ((129, 1./2,    -1.55595),),  # Xe
    ((133, 7./2,   0.7377214),),  # Cs
    ((137, 3./2,     0.62491),),  # Ba
    ((139, 7./2,    0.795156),),  # La
    ((140, 0   ,         0.0),),  # Ce
    ((141, 5./2,      1.7102),),  # Pr
    ((143, 7./2,     -0.3043),),  # Nd
    ((147, 7./2,       0.737),),  # Pm
    ((147, 7./2,      -0.232),),  # Sm
    ((153, 5./2,      0.6134),),  # Eu
    ((157, 3./2,     -0.2265),),  # Gd
    ((159, 3./2,       1.343),),  # Tb
    ((161, 5./2,      -0.192),),  # Dy
    ((165, 7./2,       1.668),),  # Ho
    ((167, 7./2,     -0.1611),),  # Er
    ((169, 1./2,      -0.462),),  # Tm
    ((171, 1./2,     0.98734),),  # Yb
    ((175, 7./2,      0.6378),),  # Lu
    ((177, 7./2,      0.2267),),  # Hf
    ((181, 7./2,     0.67729),),  # Ta
    ((183, 1./2,   0.2355695),),  # W
    ((187, 5./2,      1.2879),),  # Re
    ((187, 1./2,   0.1293038),),  # Os
    ((193, 3./2,      0.1091),),  # Ir
    ((195, 1./2,      1.2190),),  # Pt
    ((197, 3./2,    0.097164),),  # Au
    ((199, 1./2,    1.011771),),  # Hg
    ((205, 1./2,   3.2764292),),  # Tl
    ((207, 1./2,     1.18512),),  # Pb
    ((209, 9./2,      0.9134),),  # Bi
    ((209, 1./2,         1.5),),  # Po
    ((210, 0.  ,         0.0),),  # At
    ((209, 0.  ,         0.0),),  # Rn
    ((223, 0.  ,         0.0),),  # Fr
    ((223, 0.  ,         0.0),),  # Ra
    ((227, 3./2,        0.73),),  # Ac
    ((229, 5./2,        0.18),),  # Th
    ((231, 3./2,         0.0),),  # Pa
    ((235, 7./2,      -0.109),),  # U
    ((237, 5./2,       1.256),),  # Np
    ((239, 1./2,       0.406),),  # Pu
    ((243, 5./2,         0.6),),  # Am
    ((247, 9./2,         0.0),),  # Cm
)


def g_factor_to_gyromagnetic_ratio(g):
    '''Larmor freq in Hz'''
    return nist.NUC_MAGNETON/nist.PLANCK * g

def get_nuc_g_factor(symb_or_charge, mass=None):
    if isinstance(symb_or_charge, str):
        Z = mole.charge(symb_or_charge)
    else:
        Z = symb_or_charge
# g factor of other isotopes can be found in file nuclear_g_factor.dat
    if mass is None:
        # The default isotopes
        nuc_spin, g_nuc = ISOTOPE_GYRO[Z][0][1:3]
    else:
        for isotop_mass, nuc_spin, g_nuc in ISOTOPE_GYRO[Z]:
            if isotop_mass == mass:
                break
        else:
            raise ValueError('mass=%s not found in isotopes of %s' %
                             (mass, symb_or_charge))
    #gyromag = g_factor_to_gyromagnetic_ratio(g_nuc)
    return g_nuc


# Nuclear electric quadrupole moments from N. J. Stone,
# "Table of nuclear electric quadrupole moments":
# https://doi.org/10.1016/j.adt.2015.12.002
# The source rows are included in quadrupole_moment.txt; match both the isotope
# and its level energy when reading the I (spin) and Q columns.
# Entries are (mass number, nuclear spin, Q in barn), with 1 barn = 1e-28 m^2.
# Store the signed central Q value. Parenthesized digits give the uncertainty
# in the last digits: Li-7 -0.0400(3) means Q=-0.0400 +/- 0.0003 barn, not the
# previously transcribed +0.04003. Likewise, Ne-21 +0.102(8) gives Q=0.102.
# Read I from the same source row: e.g. Lu-175 has I=7/2, not 2.
# Spin-1/2 assignments use the bundled EasySpin nuclear_g_factor.dat, column 6;
# these nuclei have Q=0 even though their spin is nonzero.
# Excited reference states retain their listed level energies below. The Rn,
# Ac, Th and Pa values use the estimates tabulated in the same Stone source.
# At and Cm retain (I, Q)=(0, 0) placeholders for unavailable entries.
ISOTOPE_QUAD_MOMENT = (
    (0  , 0.  , 0.       ),
    (2  , 1.  ,  0.00286 ),  # H
    (0. , 0.  , 0.       ),  # He
    (7  , 3./2, -0.0400  ),  # Li
    (9  , 3./2,  0.0529  ),  # Be
    (11 , 3./2,  0.04059 ),  # B
    (11 , 3./2,  0.0333  ),  # C
    (14 , 1.  ,  0.02044 ),  # N
    (17 , 5./2, -0.0256  ),  # O
    (19 , 1./2,  0.      ),  # F
    (21 , 3./2,  0.102   ),  # Ne
    (23 , 3./2,  0.104   ),  # Na
    (25 , 5./2,  0.199   ),  # Mg
    (27 , 5./2,  0.1466  ),  # Al
    (28 , 0.  , 0.       ),  # Si
    (31 , 1./2,  0.      ),  # P
    (33 , 3./2, -0.0678  ),  # S
    (35 , 3./2, -0.0817  ),  # Cl
    (37 , 3./2,  0.076   ),  # Ar
    (39 , 3./2,  0.0585  ),  # K
    (43 , 7./2, -0.0408  ),  # Ca
    (45 , 7./2, -0.220   ),  # Sc
    (47 , 5./2,  0.302   ),  # Ti
    (50 , 6.  ,  0.21    ),  # V
    (53 , 3./2, -0.15    ),  # Cr
    (55 , 5./2,  0.330   ),  # Mn
    (57 , 1./2,  0.      ),  # Fe
    (59 , 7./2,  0.42    ),  # Co
    (61 , 3./2,  0.162   ),  # Ni
    (63 , 3./2, -0.220   ),  # Cu
    (67 , 5./2,  0.150   ),  # Zn
    (69 , 3./2,  0.171   ),  # Ga
    (73 , 9./2, -0.196   ),  # Ge
    (75 , 3./2,  0.314   ),  # As
    (77 , 5./2,  0.76    ),  # Se (250 keV state)
    (79 , 3./2,  0.313   ),  # Br
    (83 , 9./2,  0.259   ),  # Kr
    (85 , 5./2,  0.276   ),  # Rb
    (87 , 9./2,  0.305   ),  # Sr
    (90 , 2.  , -0.125   ),  # Y
    (91 , 5./2, -0.176   ),  # Zr
    (93 , 9./2, -0.32    ),  # Nb
    (95 , 5./2, -0.022   ),  # Mo
    (99 , 9./2, -0.129   ),  # Tc
    (101, 5./2,  0.46    ),  # Ru
    (100, 2.  ,  0.153   ),  # Rh (74 keV state)
    (105, 5./2,  0.660   ),  # Pd
    (107, 1./2,  0.      ),  # Ag
    (111, 1./2,  0.      ),  # Cd
    (113, 9./2,  0.759   ),  # In
    (119, 1./2,  0.      ),  # Sn
    (121, 5./2, -0.543   ),  # Sb
    (125, 1./2,  0.      ),  # Te
    (127, 5./2, -0.696   ),  # I
    (131, 3./2, -0.114   ),  # Xe
    (133, 7./2, -0.00343 ),  # Cs
    (137, 3./2,  0.245   ),  # Ba
    (139, 7./2,  0.200   ),  # La
    (140, 0.  , 0.       ),  # Ce
    (141, 5./2, -0.077   ),  # Pr
    (143, 7./2, -0.61    ),  # Nd
    (147, 7./2,  0.74    ),  # Pm
    (147, 7./2, -0.26    ),  # Sm
    (153, 5./2,  2.41    ),  # Eu
    (157, 3./2,  1.35    ),  # Gd
    (159, 3./2,  1.432   ),  # Tb
    (163, 5./2,  2.65    ),  # Dy
    (165, 7./2,  3.58    ),  # Ho
    (167, 7./2,  3.57    ),  # Er
    (169, 1./2,  0.      ),  # Tm
    (173, 5./2,  2.80    ),  # Yb
    (175, 7./2,  3.49    ),  # Lu
    (177, 7./2,  3.37    ),  # Hf
    (181, 7./2,  3.17    ),  # Ta
    (183, 1./2,  0.      ),  # W
    (187, 5./2,  2.07    ),  # Re
    (188, 2.  , -1.46    ),  # Os (155 keV state)
    (191, 3./2,  0.816   ),  # Ir
    (195, 1./2,  0.      ),  # Pt
    (197, 3./2,  0.547   ),  # Au
    (201, 3./2,  0.387   ),  # Hg
    (205, 1./2,  0.      ),  # Tl
    (209, 9./2, -0.27    ),  # Pb
    (209, 9./2, -0.516   ),  # Bi
    (209, 1./2,  0.      ),  # Po
    (210, 0.  , 0.       ),  # At
    (209, 5./2,  0.31    ),  # Rn (estimated EFG)
    (223, 3./2,  1.17    ),  # Fr
    (223, 3./2,  1.21    ),  # Ra
    (227, 3./2,  1.7     ),  # Ac (estimated EFG)
    (229, 5./2,  4.3     ),  # Th (estimated EFG)
    (231, 3./2, -1.72    ),  # Pa (estimated EFG)
    (235, 7./2,  4.936   ),  # U
    (237, 5./2,  3.886   ),  # Np
    (239, 3./2, -2.319   ),  # Pu (8 keV state)
    (241, 5./2,  4.34    ),  # Am
    (247, 0.  , 0.       ),  # Cm
)
