import numpy as np
import mujoco

class SimulationStabilityChecker:
    """
    Comprehensive stability checker for MuJoCo simulations with contact-rich scenarios.
    Designed for CMA-ES optimization of contact parameters.
    """
    
    def __init__(
        self,
        max_velocity: float = 200.0,
        max_acceleration: float = 5e4,
        max_penetration: float = 0.002,  # 2mm
        max_contact_force: float = 1e4,
        max_kinetic_energy: float = 50.0
    ):
        """
        Initialize stability checker with conservative thresholds.
        
        Args:
            max_velocity: Maximum allowed velocity norm (m/s or rad/s)
            max_acceleration: Maximum allowed acceleration norm
            max_penetration: Maximum allowed penetration depth (meters)
            max_contact_force: Maximum allowed contact force (N)
            max_kinetic_energy: Maximum allowed total kinetic energy (J)
        """
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.max_penetration = max_penetration
        self.max_contact_force = max_contact_force
        self.max_kinetic_energy = max_kinetic_energy
        
    def check_numerical_stability(self, data: mujoco.MjData) -> tuple[bool, str]:
        """Check for NaN/Inf in critical state variables."""
        if not np.isfinite(data.qpos).all():
            return False, "NaN/Inf in qpos"
        if not np.isfinite(data.qvel).all():
            return False, "NaN/Inf in qvel"
        if not np.isfinite(data.qacc).all():
            return False, "NaN/Inf in qacc"
        if not np.isfinite(data.qfrc_constraint).all():
            return False, "NaN/Inf in qfrc_constraint"
        return True, ""
    
    def check_velocity_limits(self, data: mujoco.MjData) -> tuple[bool, str]:
        """Check if velocities are within reasonable bounds."""
        vel_norm = np.linalg.norm(data.qvel)
        if vel_norm > self.max_velocity:
            return False, f"Velocity norm {vel_norm:.2f} exceeds {self.max_velocity}"
        return True, ""
    
    def check_acceleration_limits(self, data: mujoco.MjData) -> tuple[bool, str]:
        """Check for acceleration spikes indicating solver issues."""
        acc_norm = np.linalg.norm(data.qacc)
        if acc_norm > self.max_acceleration:
            return False, f"Acceleration norm {acc_norm:.2e} exceeds {self.max_acceleration:.2e}"
        return True, ""
    
    def check_contacts(self, data: mujoco.MjData) -> tuple[bool, str]:
        """
        Check contact stability - critical for cylindrical contacts,
        spring rings, and stacked mesh contacts.
        """
        for i in range(data.ncon):
            con = data.contact[i]
            
            # Check penetration depth (con.dist < 0 means penetration)
            if con.dist < -self.max_penetration:
                return False, f"Contact {i}: penetration {-con.dist*1000:.2f}mm exceeds {self.max_penetration*1000:.2f}mm"
            
            # Check contact force magnitude
            if con.efc_address >= 0:
                force = abs(data.efc_force[con.efc_address])
                if force > self.max_contact_force:
                    return False, f"Contact {i}: force {force:.2e}N exceeds {self.max_contact_force:.2e}N"
        
        return True, ""
    
    def compute_kinetic_energy(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """
        Compute total kinetic energy of the system.
        Uses body linear velocities from cvel[:, 3:].
        """
        # cvel[:, 3:] contains linear velocity of each body
        linear_velocities = data.cvel[:, 3:]
        kinetic_energy = 0.5 * np.sum(
            model.body_mass[:, None] * linear_velocities**2
        )
        return kinetic_energy
    
    def check_energy(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[bool, str]:
        """
        Check if kinetic energy is reasonable.
        Catches solver pumping energy, unstable damping ratios, and stiff solref issues.
        """
        ke = self.compute_kinetic_energy(model, data)
        if ke > self.max_kinetic_energy:
            return False, f"Kinetic energy {ke:.2f}J exceeds {self.max_kinetic_energy:.2f}J"
        return True, ""
    
    def is_stable(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[bool, str]:
        """
        Comprehensive stability check combining all criteria.
        
        Returns:
            (is_stable, failure_reason) tuple
        """
        # Check in order of computational cost (cheapest first)
        stable, reason = self.check_numerical_stability(data)
        if not stable:
            return False, f"Numerical: {reason}"
        
        stable, reason = self.check_velocity_limits(data)
        if not stable:
            return False, f"Velocity: {reason}"
        
        stable, reason = self.check_acceleration_limits(data)
        if not stable:
            return False, f"Acceleration: {reason}"
        
        stable, reason = self.check_contacts(data)
        if not stable:
            return False, f"Contact: {reason}"
        
        stable, reason = self.check_energy(model, data)
        if not stable:
            return False, f"Energy: {reason}"
        
        return True, ""