"""Per-episode domain randomization for the biped, with the Open Duck bugs fixed (research report, last section):
  * friction goes on the floor AND both feet, found by name (the Duck hit geom 0, a visual, so friction never changed);
  * torso mass and CoM jitter go on the real torso body, found by name (the Duck hit a massless wrapper body);
  * kp and forcerange move together (supply voltage scales both);
  * damping, frictionloss and armature only on the 10 servo joints, not the backlash hinges.
Joint zero offsets are NOT done here: shifting qpos0 does nothing for a position servo (another Duck bug). The env
adds a per-episode calibration offset to what the policy sees and subtracts it from what the servo is sent."""
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx

from . import constants as C


def make_randomizer(mj_model: mujoco.MjModel):
    floor = mj_model.geom("floor").id
    feet = jp.array([mj_model.geom(n).id for n in C.FEET_GEOMS])
    torso = mj_model.body(C.ROOT_BODY).id
    dofs = jp.array([mj_model.jnt_dofadr[mj_model.joint(n).id] for n in C.JOINTS])
    nu = mj_model.nu

    def domain_randomize(model: mjx.Model, rng: jax.Array):
        @jax.vmap
        def rand(rng):
            k = jax.random.split(rng, 9)
            fr = jax.random.uniform(k[0], minval=0.4, maxval=1.0)
            geom_friction = model.geom_friction.at[floor, 0].set(fr).at[feet, 0].set(fr)
            body_mass = model.body_mass * jax.random.uniform(k[1], (model.nbody,), minval=0.9, maxval=1.1)
            body_mass = body_mass.at[torso].add(jax.random.uniform(k[2], minval=-0.05, maxval=0.05))
            body_ipos = model.body_ipos.at[torso].add(jax.random.uniform(k[3], (3,), minval=-0.01, maxval=0.01))
            f = jax.random.uniform(k[4], (nu,), minval=0.9, maxval=1.1)
            kp = model.actuator_gainprm[:, 0] * f
            gainprm = model.actuator_gainprm.at[:, 0].set(kp)
            biasprm = model.actuator_biasprm.at[:, 1].set(-kp)
            forcerange = model.actuator_forcerange * f[:, None]
            damping = model.dof_damping.at[dofs].multiply(jax.random.uniform(k[5], (nu,), minval=0.8, maxval=1.2))
            frictionloss = model.dof_frictionloss.at[dofs].multiply(jax.random.uniform(k[6], (nu,), minval=0.8, maxval=1.2))
            armature = model.dof_armature.at[dofs].multiply(jax.random.uniform(k[7], (nu,), minval=0.8, maxval=1.2))
            return geom_friction, body_mass, body_ipos, gainprm, biasprm, forcerange, damping, frictionloss, armature

        out = rand(rng)
        keys = ["geom_friction", "body_mass", "body_ipos", "actuator_gainprm", "actuator_biasprm",
                "actuator_forcerange", "dof_damping", "dof_frictionloss", "dof_armature"]
        in_axes = jax.tree_util.tree_map(lambda x: None, model)
        in_axes = in_axes.tree_replace({k: 0 for k in keys})
        model = model.tree_replace(dict(zip(keys, out)))
        return model, in_axes

    return domain_randomize
