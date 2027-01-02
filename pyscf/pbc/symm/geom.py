#!/usr/bin/env python
# Copyright 2020-2023 The PySCF Developers. All Rights Reserved.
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
# Authors: Xing Zhang <zhangxing.nju@gmail.com>
#

from functools import reduce
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from pyscf import __config__
from pyscf import lib
from pyscf.gto import mole

SYMPREC = getattr(__config__, 'pbc_symm_space_group_symprec', 1e-6)  # this has the unit of length


def search_point_group_ops(cell, tol=SYMPREC):
    a = cell.lattice_vectors()
    G = np.dot(a, a.T)
    pbc_axis = np.array([1, 1, 1], dtype=bool)
    if cell.dimension < 3:
        pbc_axis[cell.dimension:] = False

    a_norm = np.sqrt(np.diag(G))

    # issue 3113
    # a_angle = np.arccos(G / np.outer(a_norm, a_norm))
    ratio = G / np.outer(a_norm, a_norm)
    # diagonal terms may slightly exceed [-1, 1] due to rounding errors
    ratio = np.clip(ratio, -1., 1.)
    a_angle = np.arccos(ratio)
    tol2 = tol**2

    rotations = []
    for op in lib.cartesian_prod([[1, 0, -1],] * 9):
        W = np.asarray(op, dtype=np.int32).reshape(3, 3)
        G_tilde = reduce(np.dot, (W.T, G, W))

        # check change of metric
        a_tilde_norm = np.sqrt(np.diag(G_tilde))
        length_error = np.abs(a_norm - a_tilde_norm)
        if (length_error > tol).any():
            continue
        tmp = (a_norm + a_tilde_norm)

        # issue 3113
        # a_tilde_angle = np.arccos(G_tilde / np.outer(a_tilde_norm, a_tilde_norm))
        ratio = G_tilde / np.outer(a_tilde_norm, a_tilde_norm)
        ratio = np.clip(ratio, -1., 1.)
        a_tilde_angle = np.arccos(ratio)
        angle_error = np.sin(a_angle - a_tilde_angle) ** 2 * np.outer(tmp, tmp) / 4
        if (angle_error > tol2).any():
            continue

        # check if rotation inverts non-periodic axes
        if not (W[np.diag(~pbc_axis)] == 1).all():
            continue

        # check if rotation swaps periodic and non-periodic axes
        pbc_axis2 = np.logical_and.outer(pbc_axis, pbc_axis)
        if W[~(pbc_axis2 | np.eye(3, dtype=bool))].any():
            continue

        rotations.append(W)

    return np.asarray(rotations)


def search_space_group_ops(cell, rotations=None, tol=SYMPREC):
    '''
    Search for the allowed space group operations for a specific cell.

    Notes:
        The current implementation treats the cell with the spins on all
        atoms flipped as the same as the original cell. If this is not desired,
        then one can use different names for the two sets of atoms and set their
        magnetic moment to 0.
    '''
    if rotations is None:
        rotations = search_point_group_ops(cell, tol=tol)
    a = cell.lattice_vectors()
    coords = cell.get_scaled_atom_coords()
    atmgrp = mole.atom_types(cell._atom, magmom=cell.magmom)
    atmgrp_spin_inv = {}  # spin up and down inverted
    has_spin = False
    for atm in atmgrp:
        if atm[-2:] == '_u':
            has_spin = True
            atmgrp_spin_inv[atm] = atm[:-2] + '_d'
        elif atm[-2:] == '_d':
            has_spin = True
            atmgrp_spin_inv[atm] = atm[:-2] + '_u'
        else:
            atmgrp_spin_inv[atm] = atm

    # Bound each fractional displacement using the Cartesian component tolerance.
    scale = 1 / np.abs(np.linalg.inv(a)).sum(axis=0)
    search_tol = tol + np.finfo(float).eps * scale.max()
    # The nearest-neighbor query uses a strict upper bound.
    query_bound = np.nextafter(search_tol, np.inf)
    wrapped = np.mod(coords * scale, scale)
    # A negative value close to zero can round up to the box size.
    wrapped[wrapped == scale] = 0
    atom_coords = {atm: coords[idx] for atm, idx in atmgrp.items()}
    trees = {atm: cKDTree(wrapped[idx], boxsize=scale) for atm, idx in atmgrp.items()}
    decimals = -int(np.log10(tol))
    rounded_coords = {atm: np.mod(np.round(np.mod(x, 1), decimals), 1)
                      for atm, x in atom_coords.items()}

    def test_trans_rounded(rotated, t, spin_inverse=False):
        for atm, x in rotated.items():
            target_atm = atmgrp_spin_inv[atm] if spin_inverse else atm
            target = rounded_coords[target_atm]
            if len(x) != len(target):
                return False
            xt = np.mod(np.round(np.mod(x + t, 1), decimals), 1)
            x_xt = np.concatenate((target, xt))
            x_xt = x_xt[np.lexsort(x_xt.T)]
            diff = np.dot(x_xt[::2] - x_xt[1::2], a)
            if (np.abs(diff) > tol).any():
                return False
        return True

    def test_trans(rotated, t, spin_inverse=False):
        for atm, x in rotated.items():
            target_atm = atmgrp_spin_inv[atm] if spin_inverse else atm
            target = atom_coords[target_atm]
            natm = len(x)
            if natm != len(target):
                return False
            xt = x + t
            points = xt * scale
            tree = trees[target_atm]
            _, dst = tree.query(points, p=np.inf, distance_upper_bound=query_bound)
            if (dst == natm).any():
                return False
            diff = xt - target[dst]
            diff -= np.rint(diff)
            if ((np.abs(np.dot(diff, a)) <= tol).all() and
                    (np.bincount(dst, minlength=natm) == 1).all()):
                continue

            # The nearest candidates may collide or fail the Cartesian check.
            neighbors = tree.query_ball_point(points, search_tol, p=np.inf)
            counts = np.fromiter(map(len, neighbors), dtype=int)
            if (counts == 0).any():
                return False
            src = np.repeat(np.arange(natm), counts)
            dst = np.concatenate(neighbors).astype(int)
            diff = xt[src] - target[dst]
            diff -= np.rint(diff)
            valid = (np.abs(np.dot(diff, a)) <= tol).all(axis=1)
            if len(src) == natm:
                if not valid.all() or np.unique(dst).size != natm:
                    return False
            else:
                # Overlapping neighborhoods still require a one-to-one match.
                graph = csr_matrix((valid[valid], (src[valid], dst[valid])),
                                   shape=(natm, natm))
                if (maximum_bipartite_matching(graph) < 0).any():
                    return False
        return True

    grp_len_min = min(len(v) for v in atmgrp.values())
    atm, value = next((k, value) for k, value in atmgrp.items()
                      if len(value) == grp_len_min)
    anchor_atm = atm
    x = coords[value]
    x_spin_inv = None
    if atm[-2:] in ['_u', '_d']:
        x_spin_inv = coords[atmgrp[atmgrp_spin_inv[atm]]]

    from pyscf.pbc.symm.space_group import SPGElement
    translation_tol = tol / np.abs(a).sum(axis=0).max()
    ops = []
    for rot in rotations:
        rotated = {atm: np.dot(xyz, rot.T) for atm, xyz in atom_coords.items()}
        w = x - np.dot(x[0], rot.T)
        if x_spin_inv is not None:
            w_spin_inv = x_spin_inv - np.dot(x[0], rot.T)
            w = np.vstack((w, w_spin_inv))
        w %= 1
        rounded, inverse = np.unique(np.mod(w.round(decimals), 1), axis=0,
                                     return_inverse=True)

        # Preserve the existing recognition of approximate structures. For
        # unmatched candidates, use the original coordinates and translations.
        matched = np.zeros(len(rounded), dtype=bool)
        for i, trans in enumerate(rounded):
            if (test_trans_rounded(rotated, trans) or
                    (has_spin and test_trans_rounded(rotated, trans, True))):
                ops.append(SPGElement(rot, trans))
                matched[i] = True

        w = w[~matched[inverse]]
        w[w >= 1 - translation_tol / 2] -= 1
        if not has_spin and len(x) > 2:
            # Reject translations missing a neighbor for either of the first two
            # atoms before querying all atoms. The first atom generated the
            # translations, so also probe the second atom.
            points = (rotated[anchor_atm][:2] + w[:, None, :]) * scale
            _, dst = trees[anchor_atm].query(points, p=np.inf,
                                            distance_upper_bound=query_bound)
            w = w[(dst != len(x)).all(axis=1)]
        accepted = set()
        for trans in w:
            key = tuple(np.rint(trans / translation_tol))
            if key in accepted:
                continue
            if test_trans(rotated, trans) or (has_spin and test_trans(rotated, trans, True)):
                ops.append(SPGElement(rot, trans))
                accepted.add(key)
    return ops


def get_crystal_class(cell, ops=None, tol=SYMPREC):
    if ops is None:
        ops = search_space_group_ops(cell, tol=tol)
    rotations = [op.rot for op in ops]
    rotations = np.unique(np.asarray(rotations), axis=0)

    maps = {-6: 0,
            -4: 1,
            -3: 2,
            -2: 3,
            -1: 4,
             1: 5,
             2: 6,
             3: 7,
             4: 8,
             6: 9}
    table = [0,] * 10
    for rot in rotations:
        trace = np.trace(rot)
        det = np.linalg.det(rot)
        if trace == 3:
            assert (det == 1)
            table[maps[1]] += 1
        elif trace == -3:
            assert (det == -1)
            table[maps[-1]] += 1
        elif trace == 2:
            assert (det == 1)
            table[maps[6]] += 1
        elif trace == -2:
            assert (det == -1)
            table[maps[-6]] += 1
        elif trace == 0:
            if det == 1:
                table[maps[3]] += 1
            elif det == -1:
                table[maps[-3]] += 1
        elif trace == 1:
            if det == 1:
                table[maps[4]] += 1
            elif det == -1:
                table[maps[-2]] += 1
        elif trace == -1:
            if det == 1:
                table[maps[2]] += 1
            elif det == -1:
                table[maps[-4]] += 1
        else:
            raise ValueError("Input rotation matrix is wrong: %s" % rot)

    from pyscf.pbc.symm.tables import CrystalClass, LaueClass
    laue_class = None
    crystal_class = None
    for k, v in CrystalClass.items():
        count = 0
        for i in range(10):
            if table[i] == v[i]:
                count += 1
        if count == 10:
            crystal_class = k
            break
    for k, v in LaueClass.items():
        if crystal_class in v:
            laue_class = k
            break
    if crystal_class is None or laue_class is None:
        raise RuntimeError("Unable to determine crystal class.")
    return crystal_class, laue_class
