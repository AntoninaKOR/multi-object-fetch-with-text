"""MuJoCo (the `mujoco` package, 4.x) behind the part of the mujoco_py interface the envs use.

The envs were written for mujoco_py and MuJoCo 2.1. MjSim, sim.model and sim.data keep that interface (name lookups
such as sim.data.get_site_xpos(name), get_state/set_state, render), so env code, tests and callers that reach into
env.sim keep working. Differences from mujoco_py:

- sim.step() and sim.forward() raise MujocoException when MuJoCo issues a warning during them (mujoco_py raised from
  its warning callback; MuJoCo 4 only counts warnings in data.warning). Importing this module routes MuJoCo's
  warning text to Python logging (debug level) instead of MUJOCO_LOG.TXT.
- Every MjSim has its own OpenGL context for offscreen rendering (EGL on headless Linux), created on the first render.
- Sites always use site_pos / site_quat (see MjSim.__init__), and set_const keeps the equality data.
- load_model_from_path(path, compile_colliding=...) compiles chosen geoms as colliding and then restores their
  contype/conaffinity: MuJoCo 4 builds a mesh's convex hull only for colliding geoms and folds the geoms' collision
  flags into per-body flags at compile time, so a geom compiled with contype 0 never collides even if it is switched
  on later (as the env does when it changes a MulticolorShape object's shape).
"""
from collections import namedtuple
import logging
import os
import sys

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"  # Headless server: render with EGL, as mujoco_py did. Must precede `import mujoco`.

import numpy as np
import mujoco


class MujocoException(Exception):
    """MuJoCo issued a warning (for example bad qacc: the simulation became unstable)."""


_log = logging.getLogger(__name__)
# Without a handler MuJoCo appends every warning to MUJOCO_LOG.TXT in the working directory. Warnings are detected
# through data.warning (see MjSim.step); only log their text.
mujoco.set_mju_user_warning(lambda message: _log.debug("MuJoCo warning: %s", message))


MjSimState = namedtuple("MjSimState", "time qpos qvel act udd_state")

_KINDS = {  # mujoco_py name prefix -> (object type, model attribute with the count)
    "body": (mujoco.mjtObj.mjOBJ_BODY, "nbody"),
    "geom": (mujoco.mjtObj.mjOBJ_GEOM, "ngeom"),
    "site": (mujoco.mjtObj.mjOBJ_SITE, "nsite"),
    "joint": (mujoco.mjtObj.mjOBJ_JOINT, "njnt"),
    "camera": (mujoco.mjtObj.mjOBJ_CAMERA, "ncam"),
    "actuator": (mujoco.mjtObj.mjOBJ_ACTUATOR, "nu"),
    "mesh": (mujoco.mjtObj.mjOBJ_MESH, "nmesh"),
    "light": (mujoco.mjtObj.mjOBJ_LIGHT, "nlight"),
    "material": (mujoco.mjtObj.mjOBJ_MATERIAL, "nmat"),
    "texture": (mujoco.mjtObj.mjOBJ_TEXTURE, "ntex"),
    "sensor": (mujoco.mjtObj.mjOBJ_SENSOR, "nsensor"),
    "tendon": (mujoco.mjtObj.mjOBJ_TENDON, "ntendon"),
}
_WARNINGS = [w for w in mujoco.mjtWarning.__members__.values() if w.name != "mjNWARNING"]
# qpos / qvel sizes of a joint, by joint type (free, ball, slide, hinge).
_QPOS_SIZE = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}
_QVEL_SIZE = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3}


class Model:
    """mujoco.MjModel with mujoco_py's name lookups: <kind>_name2id, <kind>_id2name and <kind>_names."""

    def __init__(self, model: mujoco.MjModel):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_ids", {})

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __setattr__(self, name, value):
        setattr(self._model, name, value)

    def _id_map(self, kind):
        if kind not in self._ids:
            obj, count = _KINDS[kind]
            names = [mujoco.mj_id2name(self._model, obj, i) for i in range(getattr(self._model, count))]
            self._ids[kind] = (tuple(names), {n: i for i, n in enumerate(names) if n is not None})
        return self._ids[kind]

    def name2id(self, kind, name):
        try:
            return self._id_map(kind)[1][name]
        except KeyError:
            raise ValueError(f'No {kind} named "{name}"') from None

    def id2name(self, kind, i):
        return self._id_map(kind)[0][i]

    def names(self, kind):
        return self._id_map(kind)[0]


def _add_name_methods(kind):
    setattr(Model, f"{kind}_name2id", lambda self, name: self.name2id(kind, name))
    setattr(Model, f"{kind}_id2name", lambda self, i: self.id2name(kind, i))
    setattr(Model, f"{kind}_names", property(lambda self: self.names(kind)))


for _kind in _KINDS:
    _add_name_methods(_kind)


class Data:
    """mujoco.MjData with mujoco_py's getters and setters by name (positions are views, like mujoco_py's)."""

    def __init__(self, model: Model, data: mujoco.MjData):
        object.__setattr__(self, "_m", model)
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name):
        return getattr(self._data, name)

    def __setattr__(self, name, value):
        setattr(self._data, name, value)

    # Poses.
    def get_body_xpos(self, name):
        return self._data.xpos[self._m.body_name2id(name)]

    def get_body_xquat(self, name):
        return self._data.xquat[self._m.body_name2id(name)]

    def get_body_xmat(self, name):
        return self._data.xmat[self._m.body_name2id(name)].reshape(3, 3)

    def get_geom_xpos(self, name):
        return self._data.geom_xpos[self._m.geom_name2id(name)]

    def get_geom_xmat(self, name):
        return self._data.geom_xmat[self._m.geom_name2id(name)].reshape(3, 3)

    def get_site_xpos(self, name):
        return self._data.site_xpos[self._m.site_name2id(name)]

    def get_site_xmat(self, name):
        return self._data.site_xmat[self._m.site_name2id(name)].reshape(3, 3)

    # Velocities in the world frame, as mujoco_py computed them: the Jacobian times qvel.
    def _jac_vel(self, jac_fn, i):
        m = self._m._model
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        jac_fn(m, self._data, jacp, jacr, i)
        return jacp @ self._data.qvel, jacr @ self._data.qvel

    def get_site_xvelp(self, name):
        return self._jac_vel(mujoco.mj_jacSite, self._m.site_name2id(name))[0]

    def get_site_xvelr(self, name):
        return self._jac_vel(mujoco.mj_jacSite, self._m.site_name2id(name))[1]

    def get_body_xvelp(self, name):
        return self._jac_vel(mujoco.mj_jacBody, self._m.body_name2id(name))[0]

    def get_body_xvelr(self, name):
        return self._jac_vel(mujoco.mj_jacBody, self._m.body_name2id(name))[1]

    # Joints: a scalar for slide/hinge joints, a copy for free/ball joints.
    def _joint(self, name, sizes, adr_attr):
        m = self._m._model
        j = self._m.joint_name2id(name)
        return int(getattr(m, adr_attr)[j]), sizes.get(int(m.jnt_type[j]), 1)

    def get_joint_qpos(self, name):
        adr, n = self._joint(name, _QPOS_SIZE, "jnt_qposadr")
        return self._data.qpos[adr] if n == 1 else self._data.qpos[adr:adr + n].copy()

    def set_joint_qpos(self, name, value):
        adr, n = self._joint(name, _QPOS_SIZE, "jnt_qposadr")
        value = np.asarray(value)
        assert value.size == n, f"joint {name} has {n} qpos values, got {value.size}"
        self._data.qpos[adr:adr + n] = value.reshape(n)

    def get_joint_qvel(self, name):
        adr, n = self._joint(name, _QVEL_SIZE, "jnt_dofadr")
        return self._data.qvel[adr] if n == 1 else self._data.qvel[adr:adr + n].copy()

    def set_joint_qvel(self, name, value):
        adr, n = self._joint(name, _QVEL_SIZE, "jnt_dofadr")
        value = np.asarray(value)
        assert value.size == n, f"joint {name} has {n} qvel values, got {value.size}"
        self._data.qvel[adr:adr + n] = value.reshape(n)

    # Mocap bodies.
    def _mocap(self, name):
        mocap = self._m._model.body_mocapid[self._m.body_name2id(name)]
        if mocap < 0:
            raise ValueError(f'Body "{name}" is not a mocap body')
        return mocap

    def get_mocap_pos(self, name):
        return self._data.mocap_pos[self._mocap(name)].copy()

    def set_mocap_pos(self, name, value):
        self._data.mocap_pos[self._mocap(name)] = value

    def get_mocap_quat(self, name):
        return self._data.mocap_quat[self._mocap(name)].copy()

    def set_mocap_quat(self, name, value):
        self._data.mocap_quat[self._mocap(name)] = value


class _Offscreen:
    """An OpenGL context with MuJoCo's offscreen buffer, scene and camera, for one simulation."""

    def __init__(self, model: mujoco.MjModel, width: int, height: int):
        vis = model.vis.global_
        vis.offwidth, vis.offheight = max(vis.offwidth, width), max(vis.offheight, height)
        self.width, self.height = int(vis.offwidth), int(vis.offheight)
        self.gl = mujoco.GLContext(self.width, self.height)
        self.gl.make_current()
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scene = mujoco.MjvScene(model, maxgeom=10000)
        self.option = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()

    def render(self, model, data, width, height, camera_id, depth, segmentation):
        """Pixels bottom row first, as mujoco_py returned them."""
        self.gl.make_current()
        cam = self.camera
        if camera_id < 0:
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            mujoco.mjv_defaultFreeCamera(model, cam)
        else:
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = camera_id
        mujoco.mjv_updateScene(model, data, self.option, None, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        rect = mujoco.MjrRect(0, 0, width, height)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        if segmentation:
            flags = self.scene.flags.copy()
            self.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
            self.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
            try:
                mujoco.mjr_render(rect, self.scene, self.con)
                mujoco.mjr_readPixels(rgb, None, rect, self.con)
            finally:
                np.copyto(self.scene.flags, flags)
            # Colour -> segment id (0: background) -> (object type, object id), as mujoco_py: (-1, -1) for none.
            seg = rgb[..., 0].astype(np.int64) + (rgb[..., 1].astype(np.int64) << 8) + (rgb[..., 2].astype(np.int64) << 16)
            table = np.full((self.scene.ngeom + 1, 2), -1, dtype=np.int32)
            for g in self.scene.geoms[:self.scene.ngeom]:
                if g.segid != -1:
                    table[g.segid + 1] = (g.objtype, g.objid)
            return table[np.clip(seg, 0, self.scene.ngeom)]
        mujoco.mjr_render(rect, self.scene, self.con)
        if depth:
            z = np.empty((height, width), dtype=np.float32)
            mujoco.mjr_readPixels(rgb, z, rect, self.con)
            return rgb, z
        mujoco.mjr_readPixels(rgb, None, rect, self.con)
        return rgb

    def upload_texture(self, model, texid):
        self.gl.make_current()
        mujoco.mjr_uploadTexture(model, self.con, texid)

    def free(self):
        if self.gl is not None:
            self.gl.make_current()
            self.con.free()
            self.gl.free()
            self.gl = None


class MjSim:
    """mujoco_py.MjSim on MuJoCo 4: step() runs nsubsteps physics steps."""

    def __init__(self, model, nsubsteps: int = 1):
        raw = model._model if isinstance(model, Model) else model
        self.model = model if isinstance(model, Model) else Model(raw)
        self.data = Data(self.model, mujoco.MjData(raw))
        self.nsubsteps = nsubsteps
        self._offscreen = None
        # MuJoCo 4 skips site_pos / site_quat for sites compiled at their body's frame (or rotation); the envs move
        # and turn sites at runtime, as MuJoCo 2.1 allowed.
        raw.site_sameframe[:] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE

    def _warning_counts(self):
        return [self.data._data.warning[w].number for w in _WARNINGS]

    def _raise_new_warnings(self, before):
        new = [w.name for w, b, a in zip(_WARNINGS, before, self._warning_counts()) if a > b]
        if new:
            raise MujocoException("MuJoCo warning: " + ", ".join(new))

    def step(self):
        before = self._warning_counts()
        mujoco.mj_step(self.model._model, self.data._data, nstep=self.nsubsteps)
        self._raise_new_warnings(before)

    def forward(self):
        before = self._warning_counts()
        mujoco.mj_forward(self.model._model, self.data._data)
        self._raise_new_warnings(before)

    def reset(self):
        mujoco.mj_resetData(self.model._model, self.data._data)

    def set_const(self):
        """Recompute the model constants that depend on masses and inertias (mj_setConst; it sets qpos to qpos0).
        Equality data is kept: MuJoCo 4's mj_setConst also recomputes weld offsets from qpos0, which would undo
        reset_mocap_welds (MuJoCo 2.1's did not)."""
        eq_data = self.model._model.eq_data.copy()
        mujoco.mj_setConst(self.model._model, self.data._data)
        self.model._model.eq_data[:] = eq_data

    def get_state(self):
        d = self.data._data
        return MjSimState(d.time, d.qpos.copy(), d.qvel.copy(), d.act.copy() if d.act.size else None, {})

    def set_state(self, state):
        d = self.data._data
        d.time = state.time
        d.qpos[:] = state.qpos
        d.qvel[:] = state.qvel
        if state.act is not None and d.act.size:
            d.act[:] = state.act

    def render(self, width=None, height=None, *, camera_name=None, depth=False, mode="offscreen", device_id=-1,
               segmentation=False):
        """Offscreen image of camera camera_name (free camera if None), bottom row first like mujoco_py:
        (height, width, 3) uint8, (rgb, depth) with depth=True, or (height, width, 2) (object type, object id) with
        segmentation=True."""
        if mode != "offscreen":
            raise NotImplementedError("Only offscreen rendering is supported")
        m = self.model._model
        width = width or m.vis.global_.offwidth
        height = height or m.vis.global_.offheight
        if self._offscreen is None or width > self._offscreen.width or height > self._offscreen.height:
            if self._offscreen is not None:
                self._offscreen.free()
            self._offscreen = _Offscreen(m, width, height)
        camera_id = -1 if camera_name is None else self.model.camera_name2id(camera_name)
        return self._offscreen.render(m, self.data._data, width, height, camera_id, depth, segmentation)

    def randomize_texture_noise(self, texid, rng=np.random):
        """mujoco_py's TextureModder.rand_noise: one random colour, a random fraction of texels another."""
        m = self.model._model
        fraction = 0.1 + rng.uniform() * 0.8
        rgb1, rgb2 = (np.array(rng.uniform(size=3) * 255, dtype=np.uint8) for _ in range(2))
        h, w, c = m.tex_height[texid], m.tex_width[texid], m.tex_nchannel[texid]
        adr = m.tex_adr[texid]
        bitmap = m.tex_data[adr:adr + h * w * c].reshape(h, w, c)
        mask = rng.uniform(size=(h, w)) < fraction
        bitmap[..., :3] = rgb1
        bitmap[mask, :3] = rgb2
        if self._offscreen is not None:
            self._offscreen.upload_texture(m, texid)

    def close(self):
        if self._offscreen is not None:
            self._offscreen.free()
            self._offscreen = None


def load_model_from_xml(xml: str) -> Model:
    return Model(mujoco.MjModel.from_xml_string(xml))


def load_model_from_path(path, compile_colliding=None) -> Model:
    """Model from an XML file. compile_colliding(geom name) -> bool picks non-colliding geoms that the env may switch
    on later: they are compiled as colliding (see the module docstring), then switched off again."""
    if compile_colliding is None:
        return Model(mujoco.MjModel.from_xml_path(str(path)))
    spec = mujoco.MjSpec.from_file(str(path))
    restore = {}
    for g in spec.geoms:
        if g.name and compile_colliding(g.name) and not (g.contype and g.conaffinity):
            restore[g.name] = (g.contype, g.conaffinity)
            g.contype = g.conaffinity = 1
    model = Model(spec.compile())
    for name, (contype, conaffinity) in restore.items():
        g = model.geom_name2id(name)
        model.geom_contype[g], model.geom_conaffinity[g] = contype, conaffinity
    return model
