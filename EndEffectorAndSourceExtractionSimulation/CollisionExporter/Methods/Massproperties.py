import numpy as np

class MassProperties:
    """Represents computed mass properties for a component."""
    def __init__(self, mass, density, com_world, moments, principal_moments, 
                 principal_quat, principal_axes_matrix):
        self.mass = mass
        self.density = density
        self.com_world = com_world                      # (x, y, z) in meters
        self.moments = moments                          # (Ixx, Iyy, Izz, Ixy, Iyz, Ixz)
        self.principal_moments = principal_moments      # (I1, I2, I3)
        self.principal_quat = principal_quat            # (w, x, y, z)
        self.principal_axes_matrix = np.array(principal_axes_matrix)

    def com_relative_to(self, class_center, scale):
        """Return COM relative to a class center point, converted by scale."""
        if class_center is None:
            return self.com_world
        return (
            self.com_world[0] - (class_center.x / scale),
            self.com_world[1] - (class_center.y / scale),
            self.com_world[2] - (class_center.z / scale)
        )

    def com_in_principal_frame(self):
        """Return COM rotated into principal axes frame."""
        return self.principal_axes_matrix.T @ np.array(self.com_world)


    @staticmethod
    def default_from_bodies(bodies, compute_fn, density=1000.0):
        """Compute mass properties from a list of BRepBody objects."""
        from scipy.spatial.transform import Rotation
        mass, com_world, moments, principal_moments, principal_quat = compute_fn(bodies, density=density)
        qw, qx, qy, qz = principal_quat
        rotation = Rotation.from_quat([qx, qy, qz, qw])
        principal_axes_matrix = rotation.as_matrix()
        return MassProperties(mass, density, com_world, moments, 
                              principal_moments, principal_quat, principal_axes_matrix)