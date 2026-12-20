#!/usr/bin/env python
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
from types import SimpleNamespace
from unittest import mock
import numpy
from pyscf import lib
from pyscf.lib import misc

class KnownValues(unittest.TestCase):
    def test_windows_support_dll_candidates_prefer_bundled_names(self):
        self.assertEqual(misc._dll_deps['libxc_itrf'], [('libxc', 'xc')])
        self.assertEqual(misc._dll_deps['libxcfun_itrf'], [('libxcfun', 'xcfun')])

        fallback = object()
        with mock.patch.object(misc, 'load_library', side_effect=[OSError, fallback]) as load:
            self.assertIs(misc._load_dependency(('libxc', 'xc')), fallback)
        self.assertEqual([call.args[0] for call in load.call_args_list], ['libxc', 'xc'])

    def test_call_in_background_skip(self):
        def bg_raise():
            def raise1():
                raise ValueError

            with lib.call_in_background(raise1) as f:
                f()

            raise IndexError

        self.assertRaises(lib.ThreadRuntimeError, bg_raise)

    def test_index_tril_to_pair(self):
        i_j = (numpy.random.random((2,30)) * 100).astype(int)
        i0 = numpy.max(i_j, axis=0)
        j0 = numpy.min(i_j, axis=0)
        ij = i0 * (i0+1) // 2 + j0
        i1, j1 = lib.index_tril_to_pair(ij)
        self.assertTrue(numpy.all(i0 == i1))
        self.assertTrue(numpy.all(j0 == j1))

    def test_class_as_method(self):
        class A:
            def f1(self):
                return 'a'
            f2 = lib.alias(f1)
        class B(A):
            def f1(self):
                return 'b'
        b = B()
        self.assertEqual(b.f2(), 'b')

    def test_isinteger(self):
        isinteger = lib.isinteger
        self.assertTrue(isinteger(0))
        self.assertTrue(isinteger(20))
        self.assertTrue(isinteger(-10))
        self.assertTrue(isinteger(numpy.int_(1.0)))
        self.assertFalse(isinteger(1.0))
        self.assertFalse(isinteger('1'))
        self.assertFalse(isinteger(True))

    def test_issequence(self):
        issequence = lib.issequence
        self.assertTrue(issequence([1, 2, 3]))
        self.assertTrue(issequence(numpy.array([1, 2, 3])))
        self.assertTrue(issequence(range(5)))
        self.assertTrue(issequence('abcde'))
        self.assertTrue(issequence(()))
        self.assertFalse(issequence(True))
        self.assertFalse(issequence(2.0))
        self.assertFalse(issequence(1))
        self.assertFalse(issequence({}))
        self.assertFalse(issequence(set()))

    def test_isintsequence(self):
        isintsequence = lib.isintsequence
        self.assertTrue(isintsequence([2, 4, 6]))
        self.assertTrue(isintsequence(numpy.array([2, 4, 6])))
        self.assertTrue(isintsequence([]))
        self.assertFalse(isintsequence([2.0, 4.0, 6.0]))
        self.assertFalse(isintsequence(numpy.array([2.0, 4.0, 6.0])))
        self.assertFalse(isintsequence((True, False)))
        self.assertFalse(isintsequence('123'))
        self.assertFalse(isintsequence(5))

    def test_prange_split(self):
        self.assertEqual(list(lib.prange_split(10, 3)), [(0, 4), (4, 7), (7, 10)])

    def test_pickle(self):
        import pickle
        from pyscf import gto
        mol = gto.M()
        mf = mol.GKS(xc='pbe')
        pickle.loads(pickle.dumps(mf))

    def test_exceptions_bound_by_package(self):
        # lib.exceptions must be bound by pyscf/lib/__init__.py itself. It used
        # to resolve only because pyscf.gto.mole imports it, so a freshly
        # executed pyscf.lib lacked the attribute and code doing
        # "raise lib.exceptions.WfnSymmetryError" raised AttributeError instead.
        # pytest --import-mode=importlib re-imports the package that way.
        import importlib
        spec = importlib.util.find_spec('pyscf.lib')
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        self.assertTrue(hasattr(fresh, 'exceptions'))

    def test_background_error_propagates_on_exit(self):
        def fail():
            raise ValueError('background computation failed')
        with self.assertRaisesRegex(lib.ThreadRuntimeError, 'background computation failed'):
            with lib.call_in_background(fail, sync=False) as evaluate:
                evaluate()

    def test_temporary_attributes_restore_after_error(self):
        obj = SimpleNamespace(value=3)
        with self.assertRaisesRegex(ValueError, 'abort'):
            with lib.temporary_env(obj, value=5, new_value=7):
                self.assertEqual((obj.value, obj.new_value), (5, 7))
                with lib.temporary_env(obj, value=11):
                    self.assertEqual(obj.value, 11)
                self.assertEqual(obj.value, 5)
                raise ValueError('abort')
        self.assertEqual(obj.value, 3)
        self.assertFalse(hasattr(obj, 'new_value'))

    def test_hdf5_options_restore_and_readonly(self):
        with lib.NamedTemporaryFile(suffix='.h5') as tmp:
            filename = tmp.name
            with lib.h5filewrite_options(libver='latest'):
                with lib.H5FileWrap(filename, 'w') as f:
                    f['values'] = numpy.arange(5)
            # A write-only driver option must not leak into a read-only open.
            with lib.h5filewrite_options(driver='core', backing_store=False):
                with lib.H5FileWrap(filename, 'r') as f:
                    self.assertNotEqual(f.driver, 'core')
                    numpy.testing.assert_array_equal(f['values'], numpy.arange(5))

    def test_check_blas_threading_warns_for_multithreaded_blas(self):
        import warnings

        def make_lib(**funcs):
            lib = SimpleNamespace()
            for name, value in funcs.items():
                func = lambda v=value: v
                setattr(lib, name, func)
            return lib

        # Single-threaded OpenMP, single-threaded OpenBLAS, or OpenMP
        # OpenBLAS should not warn.
        for funcs in (
            {'get_omp_threads': 1, 'openblas_get_parallel': 1,
             'openblas_get_num_threads': 4},
            {'get_omp_threads': 4, 'openblas_get_parallel': 1,
             'openblas_get_num_threads': 1},
            {'get_omp_threads': 4, 'openblas_get_parallel': 2,
             'openblas_get_num_threads': 4},
            {'get_omp_threads': 4, 'openblas_get_parallel': 0,
             'openblas_get_num_threads': 1},
            {'get_omp_threads': 4, 'mkl_get_max_threads': 1},
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                misc.check_blas_threading(make_lib(**funcs))
            self.assertEqual(len(caught), 0, funcs)

        # Multi-threaded pthreads OpenBLAS or MKL should warn. Libs without a
        # queryable BLAS should not raise.
        for funcs in (
            {'get_omp_threads': 4, 'openblas_get_parallel': 1,
             'openblas_get_num_threads': 4},
            {'get_omp_threads': 4, 'mkl_get_max_threads': 4},
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                misc.check_blas_threading(make_lib(**funcs))
            self.assertEqual(len(caught), 1, funcs)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            misc.check_blas_threading(make_lib(get_omp_threads=4))
            misc.check_blas_threading(make_lib())
        self.assertEqual(len(caught), 0)

    def test_check_mkl_threading_layer(self):
        import warnings

        def make_lib(**funcs):
            lib = SimpleNamespace()
            for name, value in funcs.items():
                func = lambda v=value: v
                setattr(lib, name, func)
            return lib

        def check(provider, runtime, **funcs):
            lib = make_lib(get_omp_threads=4,
                           mkl_serv_set_num_threads=lambda: None, **funcs)
            with mock.patch.object(misc, '_symbol_provider',
                                   return_value=provider) as sp, \
                 mock.patch.object(misc, '_omp_runtime', return_value=runtime), \
                 warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                misc.check_blas_threading(lib)
            return [str(w.message) for w in caught], sp

        # Sequential MKL layer reports one thread and does not warn, even though
        # mkl_get_max_threads (from the interface library) reflects OMP_NUM_THREADS.
        msgs, _ = check('/x/libmkl_sequential.so.2', 'gnu',
                        mkl_serv_get_max_threads=1, mkl_get_max_threads=4)
        self.assertEqual(msgs, [])

        # Threaded MKL with a compatible OpenMP runtime warns once.
        msgs, _ = check('/x/libmkl_gnu_thread.so.2', 'gnu',
                        mkl_serv_get_max_threads=4)
        self.assertEqual(len(msgs), 1)
        self.assertIn('multi-threaded MKL', msgs[0])

        msgs, _ = check('/x/libmkl_gnu_thread.so.2', 'llvm',
                        mkl_serv_get_max_threads=4)
        self.assertEqual(len(msgs), 1)
        self.assertIn('multi-threaded MKL', msgs[0])

        msgs, _ = check('/x/libmkl_intel_thread.so.2', 'llvm',
                        mkl_serv_get_max_threads=4)
        self.assertEqual(len(msgs), 1)
        self.assertIn('multi-threaded MKL', msgs[0])

        # Incompatible OpenMP runtime identifies the MKL layer in the warning.
        msgs, _ = check('/x/libmkl_intel_thread.so.2', 'gnu',
                        mkl_serv_get_max_threads=4)
        self.assertEqual(len(msgs), 1)
        self.assertIn('intel_thread', msgs[0])
        self.assertIn('incompatible OpenMP runtime', msgs[0])

        msgs, _ = check('/x/libmkl_gnu_thread.so.2', 'gnu',
                        mkl_serv_get_max_threads=1)
        self.assertEqual(msgs, [])

    def test_openblas_thread_timeout_default(self):
        # OPENBLAS_THREAD_TIMEOUT must be set before numpy loads its OpenBLAS
        # so that pip wheels do not oversubscribe the CPU (issue #3011).
        import os
        import subprocess
        import sys

        code = ('import pyscf, os; '
                'print(os.environ.get("OPENBLAS_THREAD_TIMEOUT"))')
        env = os.environ.copy()
        env.pop('OPENBLAS_THREAD_TIMEOUT', None)
        env['PYTHONPATH'] = os.pathsep.join(
            [os.path.dirname(os.path.dirname(lib.__file__))] +
            [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p])

        out = subprocess.check_output([sys.executable, '-c', code], env=env, text=True)
        self.assertEqual(out.strip(), '22')

        env['OPENBLAS_THREAD_TIMEOUT'] = '20'
        out = subprocess.check_output([sys.executable, '-c', code], env=env, text=True)
        self.assertEqual(out.strip(), '20')


if __name__ == "__main__":
    unittest.main()
