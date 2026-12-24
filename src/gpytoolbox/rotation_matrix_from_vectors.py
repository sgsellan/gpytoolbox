import numpy as np

def rotation_matrix_from_vectors(vec1, vec2):
    """ Find the rotation matrix that aligns one vector to another.

    Parameters
    ----------
    vec1: (2,) or (3,) numpy array
    vec2: (2,) or (3,) numpy array

    Returns
    -------
    R: (2,2) or (3,3) numpy array such that R.dot(vec1) ~= vec2

    Notes
    -----
    Taken from https://stackoverflow.com/questions/45142959/calculate-rotation-matrix-to-align-two-vectors-in-3d-space
    
    The vectors do not need to be unit norm, but the output matrix will always be a pure rotation matrix; i.e., it will only align one vector in the direction of the other, without scaling it.

    Examples
    --------
    ```python
    v1 = np.random.randn(3)
    # normalize
    v1 = v1/np.linalg.norm(v1)
    v2 = np.random.randn(3)
    # normalize
    v2 = v2/np.linalg.norm(v2)
    R = rotation_matrix_from_vectors(v1,v2)
    v1_aligned = R.dot(v1)
    print(v1_aligned)
    print(v2)
    ```
    """

    # normalized
    a, b = (vec1 / np.linalg.norm(vec1)), (vec2 / np.linalg.norm(vec2))
    
    dim = len(a)
    assert dim == len(b)

    c = np.dot(a, b)
    if dim==2:
        # The sine and cosine of the angle are all that is needed. np.cross
        # does not accept two-dimensional vectors in newer NumPy versions, and
        # arccos returns NaN when rounding pushes the cosine past 1.
        s = a[0]*b[1] - a[1]*b[0]
        n = np.hypot(c, s)
        return np.array([[c, -s], [s, c]]) / n

    assert dim == 3
    if c >= 0:
        return _rotation_from_reflections(a, b)

    # For an obtuse angle, first rotate a onto -a by pi about the normal of
    # the plane of a and b, then rotate -a onto b. Rodrigues' formula with the
    # cross product as the axis loses accuracy when a and b are almost
    # opposite, because the cross product is then mostly rounding error.
    v = np.cross(a, b)
    if np.linalg.norm(v) > 1e-8:
        # make the axis orthogonal to a, so that a is mapped onto -a
        axis = v - np.dot(v, a)*a
    else:
        # The plane is not well defined, any axis perpendicular to a will do.
        # Negating the identity in three dimensions would produce a reflection.
        basis = np.eye(3)[np.argmin(np.abs(a))]
        axis = np.cross(a, basis)
    axis /= np.linalg.norm(axis)
    half_turn = 2 * np.outer(axis, axis) - np.eye(3)
    return _rotation_from_reflections(-a, b).dot(half_turn)


def _rotation_from_reflections(a, b):
    # Rotation that takes the unit vector a to the unit vector b, for an
    # angle of at most pi/2. It is the reflection across the plane orthogonal
    # to a, followed by the one across the plane orthogonal to a + b.
    m = a + b
    m = m / np.linalg.norm(m)
    return np.eye(3) - 2*np.outer(a, a) - 2*np.outer(m, m) + 4*np.dot(m, a)*np.outer(m, a)
