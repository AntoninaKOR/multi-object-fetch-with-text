"""Probes for the compiled model: sizes, names, physical parameters, options, visuals."""
import numpy as np

from mof_testlib import backend, scenarios
from mof_testlib.registry import register

CATEGORY = "model"

# nuser_geom / nuser_actuator are left out: MuJoCo 2.1.0 dropped the (unused) user="..."
# values of this model, later versions size them automatically and keep them.
SIZE_FIELDS = ("nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nsite", "ncam", "nlight",
               "nmesh", "neq", "nmocap", "nmat", "ntex", "nexclude")

OPT_FIELDS = ("timestep", "impratio", "tolerance", "gravity", "wind", "magnetic", "density",
              "viscosity", "integrator", "cone", "jacobian", "solver", "iterations", "noslip_iterations",
              "o_margin", "o_solref", "o_solimp")

MODEL_FIELDS = (
    # bodies
    "body_parentid", "body_rootid", "body_mocapid", "body_jntnum", "body_jntadr", "body_dofnum",
    "body_dofadr", "body_geomnum", "body_geomadr", "body_pos", "body_quat", "body_ipos", "body_iquat",
    "body_mass", "body_subtreemass", "body_inertia",
    # joints and dofs
    "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_bodyid", "jnt_limited", "jnt_range", "jnt_pos",
    "jnt_axis", "jnt_stiffness", "jnt_solref", "jnt_solimp", "jnt_margin",
    "dof_bodyid", "dof_jntid", "dof_parentid", "dof_damping", "dof_armature", "dof_frictionloss",
    "dof_invweight0", "qpos0", "qpos_spring",
    # geoms (pose fields of mesh geoms are left to the kinematics probes)
    "geom_type", "geom_bodyid", "geom_dataid", "geom_matid", "geom_group", "geom_contype",
    "geom_conaffinity", "geom_condim", "geom_priority", "geom_friction", "geom_solref",
    "geom_solimp", "geom_margin", "geom_gap", "geom_rgba",
    # sites, cameras, lights
    "site_type", "site_bodyid", "site_pos", "site_quat", "site_size", "site_rgba",
    "cam_mode", "cam_bodyid", "cam_pos", "cam_quat", "cam_fovy", "cam_ipd",
    "light_directional", "light_castshadow", "light_active", "light_pos", "light_dir",
    "light_ambient", "light_diffuse", "light_specular", "light_attenuation", "light_cutoff",
    "light_exponent",
    # materials and textures
    "mat_rgba", "mat_specular", "mat_shininess", "mat_reflectance", "mat_emission",
    "tex_type", "tex_height", "tex_width",
    # actuators
    "actuator_trntype", "actuator_dyntype", "actuator_gaintype", "actuator_biastype",
    "actuator_trnid", "actuator_gear", "actuator_ctrllimited", "actuator_ctrlrange",
    "actuator_forcelimited", "actuator_length0", "actuator_acc0",
    # equality constraints
    "eq_type", "eq_obj1id", "eq_obj2id", "eq_solref", "eq_solimp",
)

# MuJoCo 4 keeps more gain/bias parameters; the first three are the 2.1 ones.
PRM_FIELDS = ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm")
SKYBOX = 2  # mjTEXTURE_SKYBOX in both versions


def textures(sim):
    """The skybox texels (TextureModder rewrites them) and a coarse view of the others."""
    m, _ = backend.raw(sim)
    out = {}
    for tex_id in range(m.ntex):
        bitmap = backend.texture_bitmap(sim, tex_id)
        if int(m.tex_type[tex_id]) == SKYBOX:
            out["skybox"] = bitmap
        else:
            out[f"t{tex_id}_sample"] = bitmap[::25, ::25]
            out[f"t{tex_id}_mean"] = bitmap.reshape(-1, 3).mean(axis=0)
    return out


def dump_model(sim):
    m, _ = backend.raw(sim)
    out = {"size": {f: np.array(int(getattr(m, f))) for f in SIZE_FIELDS}}
    out["opt"] = {f: backend.opt_field(sim, f) for f in OPT_FIELDS}
    out["vis"] = backend.vis_fields(sim)
    out["names"] = {kind: np.array(backend.names(sim, kind)) for kind in backend.OBJECT_KINDS}
    fields = {f: backend.model_field(sim, f) for f in MODEL_FIELDS}
    for f in PRM_FIELDS:
        fields[f] = backend.model_field(sim, f)[:, :3]
    fields["body_invweight0"] = backend.model_field(sim, "body_invweight0")
    geom_is_mesh = np.array(m.geom_type) == backend.GEOM_MESH
    for f in ("geom_pos", "geom_quat", "geom_size"):
        fields[f + "_nonmesh"] = backend.model_field(sim, f)[~geom_is_mesh]
    fields["exclude_pairs"] = backend.exclude_pairs(sim)
    out["fields"] = fields
    out["mesh_geom_size"] = backend.model_field(sim, "geom_size")[geom_is_mesh]
    out["weld_relpose"] = backend.weld_relpose(sim)
    out["textures"] = textures(sim)
    return out


def env_model(environment, task, num_distractors, **kwargs):
    """The model as the env leaves it after construction (mocap geoms hidden, welds reset)."""
    env = scenarios.make_unwrapped(environment, task, num_distractors, **kwargs)
    out = dump_model(env.sim)
    out["extras"] = {
        "keys": np.array(sorted(env.sim.extras)),
        "values": np.array([env.sim.extras[k] for k in sorted(env.sim.extras)], dtype=float),
    }
    out["dt"] = np.array(env.dt)
    out["nsubsteps"] = np.array(env.sim.nsubsteps)
    out["fps"] = np.array(env.metadata["video.frames_per_second"])
    return out


MODELS = {
    "reach_n0": ("Reach", "Red", 0, {}),
    "reach_n2": ("Reach", "Red", 2, {}),
    "reach_n4": ("Reach", "Reddest", 4, {}),
    "reach_n2_simplified": ("Reach", "Red", 2, {"robot_configuration": "simplified"}),
    "push_n2": ("Push", "Red", 2, {}),
    "pick_n0": ("Pick", "Red", 0, {}),
    "pick_n4": ("Pick", "OddGroups", 4, {}),
    "pick_n2_simplified": ("Pick", "Red", 2, {"robot_configuration": "simplified"}),
    "reach_shape_n2": ("Reach", "MulticolorShape", 2, {}),
    "stack_onto1fixed_n1": ("Stack", "Onto1Fixed", 1, {}),
    "stack_onto2_n2": ("Stack", "Onto2", 2, {}),
}

for _name, (_env, _task, _n, _kw) in MODELS.items():
    register(f"model_{_name}", CATEGORY, lambda e=_env, t=_task, n=_n, kw=_kw: env_model(e, t, n, **kw))
