from .context import gpytoolbox as gpy
from .context import numpy as np
from .context import unittest

class TestRotationMatrixFromVectors(unittest.TestCase):
    def test_antiparallel_is_proper_rotation(self):
        for direction in ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                          [1., 2., 3.], [1e-12, 1., 0.]):
            for scale in (1., 2.):
                u = np.array(direction)
                R = gpy.rotation_matrix_from_vectors(u, -scale*u)
                self.assertTrue(np.allclose(R.dot(u), -u, atol=1e-12))
                self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-12))
                self.assertAlmostEqual(np.linalg.det(R), 1.)

    def test_obtuse_angle_3d(self):
        u = np.array([1., 0., 0.])
        v = np.array([-1., 1., 1.])
        v = v/np.linalg.norm(v)
        R = gpy.rotation_matrix_from_vectors(u, v)
        self.assertTrue(np.allclose(R.dot(u), v, atol=1e-12))
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-12))
        self.assertAlmostEqual(np.linalg.det(R), 1.)

    def test_randomly_generated_3d(self):
        np.random.seed(0)
        for i in range(10000):
            u = np.random.randn(3)
            # normalize
            v = np.random.randn(3)
            R = gpy.rotation_matrix_from_vectors(u, v)
            # check that they are aligned:
            are_aligned = np.cross(v, R.dot(u))
            self.assertTrue(np.allclose(are_aligned, np.zeros(3), atol=1e-12))
            # normalize
            v = v/np.linalg.norm(v)
            u = u/np.linalg.norm(u)
            R = gpy.rotation_matrix_from_vectors(u, v)
            self.assertTrue(np.allclose(R.dot(u), v, atol=1e-12))
            # test special case of reflection
            v = -u
            R = gpy.rotation_matrix_from_vectors(u, v)
            self.assertTrue(np.allclose(R.dot(u), v, atol=1e-12))


    def test_randomly_generated_2d(self):
        np.random.seed(0)
        for i in range(10000):
            u = np.random.randn(2)
            # normalize
            v = np.random.randn(2)
            R = gpy.rotation_matrix_from_vectors(u, v)
            # check that they are aligned in 2D
            Ru = R.dot(u)
            are_aligned = v[0]*Ru[1] - v[1]*Ru[0]
            self.assertTrue(np.allclose(are_aligned, np.zeros(1), atol=1e-12))
            # normalize
            v = v/np.linalg.norm(v)
            u = u/np.linalg.norm(u)
            R = gpy.rotation_matrix_from_vectors(u, v)
            self.assertTrue(np.allclose(R.dot(u), v, atol=1e-12))
            # test special case of reflection
            v = -u
            R = gpy.rotation_matrix_from_vectors(u, v)
            self.assertTrue(np.allclose(R.dot(u), v, atol=1e-12))

    def test_almost_parallel_and_almost_opposite(self):
        np.random.seed(0)
        for dim in (2, 3):
            for i in range(2000):
                u = np.random.randn(dim)
                u = u/np.linalg.norm(u)
                for sign in (1., -1.):
                    for eps in (1e-6, 1e-9, 1e-12, 1e-15):
                        v = sign*u + eps*np.random.randn(dim)
                        v = v/np.linalg.norm(v)
                        R = gpy.rotation_matrix_from_vectors(u, v)
                        self.assertTrue(np.allclose(R.dot(u), v, atol=1e-12))
                        self.assertTrue(np.allclose(R.T @ R, np.eye(dim), atol=1e-12))
                        self.assertAlmostEqual(np.linalg.det(R), 1.)

if __name__ == '__main__':
    unittest.main()
