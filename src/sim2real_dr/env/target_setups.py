"""
Explicit target setups with increasing sim2real gap.
We use multipliers applied to BASE (source) parameters.

Note:
- frictionloss is 0 in this Hopper model -> we do NOT use it (multipliers would keep it 0).
- friction: we randomize ONLY sliding friction (geom_friction[:, 0]) for floor and foot.
- damping: we randomize ONLY joint dof damping for thigh/leg/foot joints.
"""

from __future__ import annotations

from typing import Dict, Any

# Indices:
# bodies: 0 world, 1 torso, 2 thigh, 3 leg, 4 foot
# geoms:  0 floor, 4 foot_geom
# dofs:   3 thigh_joint, 4 leg_joint, 5 foot_joint

TARGET_SETUPS: Dict[str, Dict[str, Any]] = {
    # Small gap
    "T1": {
        "mass_mult": {1: 0.95, 2: 0.95, 3: 1.05, 4: 1.05},
        "friction_slide_mult": {0: 0.95, 4: 0.95},
        "damping_mult": {3: 1.05, 4: 1.05, 5: 0.95},
    },
    # Medium gap
    "T2": {
        "mass_mult": {1: 0.90, 2: 0.90, 3: 1.10, 4: 1.10},
        "friction_slide_mult": {0: 0.90, 4: 0.90},
        "damping_mult": {3: 1.10, 4: 1.10, 5: 0.90},
    },
    # Large gap
    "T3": {
        "mass_mult": {1: 0.85, 2: 0.85, 3: 1.15, 4: 1.15},
        "friction_slide_mult": {0: 0.85, 4: 0.85},
        "damping_mult": {3: 1.15, 4: 1.15, 5: 0.85},
    },
    # Very large gap
    "T4": {
        "mass_mult": {1: 0.80, 2: 0.80, 3: 1.20, 4: 1.20},
        "friction_slide_mult": {0: 0.80, 4: 0.80},
        "damping_mult": {3: 1.20, 4: 1.20, 5: 0.80},
    },
    # Worst-case aggressive gap
    "T5": {
        "mass_mult": {1: 0.75, 2: 0.75, 3: 1.25, 4: 1.25},
        "friction_slide_mult": {0: 0.75, 4: 0.75},
        "damping_mult": {3: 1.25, 4: 1.25, 5: 0.75},
    },
}


TARGET_SETUPS_HUMANOID: Dict[str, Dict[str, Any]] = {
    # Small gap
    "T1": {
        "mass_mult": {
            # right leg
            4: 0.97,
            5: 0.97,
            6: 1.03,
            # left leg
            7: 0.97,
            8: 0.97,
            9: 1.03,
        },
        "friction_slide_mult": {
            0: 0.97,  # floor
            8: 0.97,  # right_foot geom
            11: 0.97,  # left_foot geom
        },
        "damping_mult": {
            # right hip dofs 9,10,11 and knee 12
            9: 1.03,
            10: 1.03,
            11: 1.03,
            12: 0.97,
            # left hip dofs 13,14,15 and knee 16
            13: 1.03,
            14: 1.03,
            15: 1.03,
            16: 0.97,
        },
    },
    # Medium gap
    "T2": {
        "mass_mult": {4: 0.94, 5: 0.94, 6: 1.06, 7: 0.94, 8: 0.94, 9: 1.06},
        "friction_slide_mult": {0: 0.94, 8: 0.94, 11: 0.94},
        "damping_mult": {9: 1.06, 10: 1.06, 11: 1.06, 12: 0.94, 13: 1.06, 14: 1.06, 15: 1.06, 16: 0.94},
    },
    # Large gap
    "T3": {
        "mass_mult": {4: 0.91, 5: 0.91, 6: 1.09, 7: 0.91, 8: 0.91, 9: 1.09},
        "friction_slide_mult": {0: 0.91, 8: 0.91, 11: 0.91},
        "damping_mult": {9: 1.09, 10: 1.09, 11: 1.09, 12: 0.91, 13: 1.09, 14: 1.09, 15: 1.09, 16: 0.91},
    },
    # Very large gap
    "T4": {
        "mass_mult": {4: 0.88, 5: 0.88, 6: 1.12, 7: 0.88, 8: 0.88, 9: 1.12},
        "friction_slide_mult": {0: 0.88, 8: 0.88, 11: 0.88},
        "damping_mult": {9: 1.12, 10: 1.12, 11: 1.12, 12: 0.88, 13: 1.12, 14: 1.12, 15: 1.12, 16: 0.88},
    },
    # Worst-case aggressive gap
    "T5": {
        "mass_mult": {4: 0.85, 5: 0.85, 6: 1.15, 7: 0.85, 8: 0.85, 9: 1.15},
        "friction_slide_mult": {0: 0.85, 8: 0.85, 11: 0.85},
        "damping_mult": {9: 1.15, 10: 1.15, 11: 1.15, 12: 0.85, 13: 1.15, 14: 1.15, 15: 1.15, 16: 0.85},
    },
}


def get_target_setups(task: str) -> Dict[str, Dict[str, Any]]:
    task = str(task).lower().strip()
    if task == "humanoid":
        return TARGET_SETUPS_HUMANOID
    return TARGET_SETUPS
