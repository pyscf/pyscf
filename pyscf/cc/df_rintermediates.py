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

'''
Intermediates of density-fitted restricted CCSD (dfrccsd.py).

Same intermediates as in rintermediates.py.  Those which involve the ovvv
integrals are evaluated with the three-index integrals

    Loo[L,i,j] = (L|ij),  Lov[L,i,a] = (L|ia),  Lvv[L,a,b] = (L|ab),
    (pq|rs) = sum_L (L|pq) (L|rs)

Wvvvv is not available.  Its contraction with the amplitudes is computed in
dfrccsd._add_vvvv.
'''

import numpy as np
from pyscf import lib
# These intermediates need only the oooo, ovoo and ovov integrals
from pyscf.cc.rintermediates import cc_Foo, cc_Fvv, cc_Fov, Loo, cc_Woooo  # noqa: F401

#einsum = np.einsum
einsum = lib.einsum

def Lvv(t1, t2, eris):
    nocc, nvir = t1.shape
    fov = eris.fock[:nocc,nocc:]
    Lac = cc_Fvv(t1, t2, eris) - np.einsum('kc,ka->ac',fov, t1)
    eris_Lov = eris.Lov
    Lov_t1 = np.einsum('Lkd,kd->L', eris_Lov, t1)
    for p0, p1, eris_Lvv in eris.loop_Lvv():
        # 2 (kd|ac) t1[k,d] - (kc|ad) t1[k,d]
        Lac += 2*np.einsum('Lac,L->ac', eris_Lvv, Lov_t1[p0:p1])
        Lvo_t1 = einsum('Lad,kd->Lak', eris_Lvv, t1)
        Lac -= einsum('Lkc,Lak->ac', eris_Lov[p0:p1], Lvo_t1)
    return Lac

def cc_Wvoov(t1, t2, eris):
    eris_Lov = eris.Lov
    # All terms but the last are of the form (L|ai) (L|kc):
    # (kc|ai)
    Lvo = eris_Lov.conj().transpose(0,2,1)
    # - (kc|li) t1[l,a] - (ld|kc) t1[i,d] t1[l,a]
    Loo_t1 = eris.Loo + einsum('Lld,id->Lli', eris_Lov, t1)
    Lvo = Lvo - einsum('Lli,la->Lai', Loo_t1, t1)
    # (ld|kc) t2[i,l,a,d] - 0.5 (ld|kc) t2[i,l,d,a]
    Lvo += einsum('Lld,ilad->Lai', eris_Lov, t2 - 0.5*t2.transpose(0,1,3,2))
    # (kc|ad) t1[i,d]
    for p0, p1, eris_Lvv in eris.loop_Lvv():
        Lvo[p0:p1] += einsum('Lad,id->Lai', eris_Lvv, t1)
    Wakic  = einsum('Lai,Lkc->akic', Lvo, eris_Lov)
    eris_ovov = np.asarray(eris.ovov)
    Wakic -= 0.5*einsum('lckd,ilad->akic', eris_ovov, t2)
    return Wakic

def cc_Wvovo(t1, t2, eris):
    # (ki|ac) + (kd|ac) t1[i,d]
    Loo_t1 = eris.Loo + einsum('Lkd,id->Lki', eris.Lov, t1)
    Wakci = 0
    for p0, p1, eris_Lvv in eris.loop_Lvv():
        Wakci += einsum('Lki,Lac->akci', Loo_t1[p0:p1], eris_Lvv)
    eris_ovoo = np.asarray(eris.ovoo)
    Wakci -= einsum('lcki,la->akci', eris_ovoo, t1)
    eris_ovov = np.asarray(eris.ovov)
    Wakci -= 0.5*einsum('lckd,ilda->akci', eris_ovov, t2)
    Wakci -= einsum('lckd,id,la->akci', eris_ovov, t1, t1)
    return Wakci
