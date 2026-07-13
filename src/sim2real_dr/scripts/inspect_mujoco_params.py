import gymnasium as gym


def _print_named_objects(m, label: str, count_attr: str, accessor_name: str) -> None:
    if not hasattr(m, count_attr):
        return

    n = getattr(m, count_attr)
    if n is None:
        return

    accessor = getattr(m, accessor_name, None)
    if accessor is None:
        return

    print(f"\n=== {label} ===")
    for i in range(int(n)):
        try:
            obj = accessor(i)
            name = getattr(obj, "name", "")
            print(f"[{i:3d}] name='{name}'")
        except Exception as exc:
            print(f"[{i:3d}] <error: {exc}>")


def inspect_humanoid(env_id="Humanoid-v5"):
    env = gym.make(env_id)
    m = env.unwrapped.model

    print("\n==============================")
    print(" MuJoCo MODEL INSPECTION ")
    print("==============================")

    # BODIES (for mass)
    print("\n=== BODIES (model.body) ===")
    for i in range(m.nbody):
        body = m.body(i)
        print(f"[{i:3d}] name='{body.name}'  mass={m.body_mass[i]:.4f}")

    # GEOMS (for friction)
    print("\n=== GEOMS (model.geom) ===")
    for i in range(m.ngeom):
        geom = m.geom(i)
        # geom_friction: (slide, spin, roll)
        fric = m.geom_friction[i]
        print(
            f"[{i:3d}] name='{geom.name}'  "
            f"friction=(slide={fric[0]:.3f}, spin={fric[1]:.3f}, roll={fric[2]:.3f})"
        )

    # JOINTS
    print("\n=== JOINTS (model.joint) ===")
    joint_type_label = {
        0: "FREE",
        1: "BALL",
        2: "SLIDE",
        3: "HINGE",
    }
    for i in range(m.njnt):
        joint = m.joint(i)

        jtype = int(m.jnt_type[i])
        type_label = joint_type_label.get(jtype, f"UNK({jtype})")

        start = int(m.jnt_dofadr[i])
        if start < 0:
            dof_num = 0
            dof_range = "-"
            dof_list = []
        else:
            next_start = int(m.nv)
            if i + 1 < m.njnt:
                next_start = int(m.jnt_dofadr[i + 1])
                if next_start < 0:
                    next_start = int(m.nv)
            dof_num = max(0, next_start - start)
            dof_range = f"{start}..{start + dof_num - 1}" if dof_num > 0 else "-"
            dof_list = list(range(start, min(start + dof_num, int(m.nv))))

        print(
            f"[{i:3d}] name='{joint.name}'  "
            f"type={type_label:<8s}  "
            f"dof_adr={m.jnt_dofadr[i]}  "
            f"dof_num={dof_num}  "
            f"dof_range={dof_range}  "
            f"dofs={dof_list}"
        )

    # DOFs (for damping)
    print("\n=== DOFs (model.dof_damping) ===")
    for i in range(m.nv):
        print(f"[{i:3d}] damping={m.dof_damping[i]:.6f}")

    # Optional extras: just list names if present.
    _print_named_objects(m, "SITES (model.site)", "nsite", "site")
    _print_named_objects(m, "CAMERAS (model.cam)", "ncam", "cam")
    _print_named_objects(m, "LIGHTS (model.light)", "nlight", "light")
    _print_named_objects(m, "ACTUATORS (model.actuator)", "nu", "actuator")
    _print_named_objects(m, "SENSORS (model.sensor)", "nsensor", "sensor")
    _print_named_objects(m, "TENDONS (model.tendon)", "ntendon", "tendon")

    env.close()


if __name__ == "__main__":
    inspect_humanoid("Humanoid-v5")
