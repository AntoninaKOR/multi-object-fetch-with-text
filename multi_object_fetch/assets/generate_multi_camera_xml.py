import colorsys
import itertools
from fractions import Fraction


def get_colors(n):
    """n distinct colors as "r g b" strings (fetch-block-construction's colors.get_colors: hues 0, 1/2, 1/4, 3/4,
    1/8, ..., each at saturation 0.6 and values 0.8 and 0.5)."""
    def fractions():
        yield 0
        for k in itertools.count():
            for j in range(1, 2 ** k, 2):
                yield Fraction(j, 2 ** k)
    hsvs = ((h, Fraction(6, 10), v) for h in fractions() for v in (Fraction(8, 10), Fraction(5, 10)))
    return ["{} {} {}".format(*(round(float(c), 4) for c in colorsys.hsv_to_rgb(*hsv)))
            for hsv in itertools.islice(hsvs, n)]
BASIC_COLORS = ["0 1 0", "1 1 0", "0.2 0.8 0.8", "0.8 0.2 0.8", "1.0 0.0 0.0", "0 0 0"]

base = '''
<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <compiler angle="radian" coordinate="local" meshdir="../stls/fetch" texturedir="../textures"></compiler>
    <option timestep="0.002">
        <flag warmstart="enable"></flag>
    </option>

    <include file="shared.xml"></include>

    <asset>
        {assets}
    </asset>

    <worldbody>
        <!--geom name="floor0" pos="0.8 0.75 0" size="0.85 0.7 1" type="plane" condim="3" material="floor_mat"></geom-->
        <body name="floor0" pos="0.8 0.75 0">

        {target_sites}

        </body>

        <include file="{robot_file}.xml"></include>

        <!-- Additional cameras -->
        <body name="frontview_camera_body" pos="0 0 0">
				<camera euler="0. 1.0 1.571" fovy="60" name="frontview" pos="1.9 0.75 0.8"></camera>
		</body>
        <body name="topview_camera_body" pos="0 0 0">
				<camera euler="0. 0 0." fovy="60" name="topview" pos="1.3 0.75 1.25"></camera>
		</body>

        <body pos="1.3 0.75 0.2" name="table0">
            <geom size="0.25 0.35 0.2" type="box" mass="2000" material="table_mat" name="table0"></geom>
        </body>
        
        {object_bodies}
        
        <light directional="true" ambient="0.2 0.2 0.2" diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3" castshadow="false" pos="0 0 4" dir="0 0 -1" name="light0"></light>
    </worldbody>

    <actuator>
        <position ctrllimited="true" ctrlrange="0 0.2" joint="robot0:l_gripper_finger_joint" kp="30000" name="robot0:l_gripper_finger_joint" user="1"></position>
        <position ctrllimited="true" ctrlrange="0 0.2" joint="robot0:r_gripper_finger_joint" kp="30000" name="robot0:r_gripper_finger_joint" user="1"></position>
    </actuator>
</mujoco>
'''

# Mesh shapes face the frontview camera (same orientation as the camera, whose -z is the view direction).
SHAPE_EULER = "0. 1.0 1.571"
# Contacts of the mesh shapes' convex pieces: stiffer and harder than MuJoCo's default (solref 0.02 1, solimp 0.9
# 0.95 0.001), so a piece touching the table or a finger at a single point (mesh collisions give one contact) does
# not sink millimetres into it. Spheres and cubes keep the default, like the blocks: box-box collisions can add a
# contact at the table's corner, which stiff contacts turn into a kick.
STIFF_CONTACT = 'solref="0.004 1" solimp="0.99 0.999 0.001"'
# Contact buffers for the many convex pieces of MulticolorShape objects.
SHAPE_OBJECTS_SIZE = '<size njmax="3000" nconmax="1000"></size>'


def shape_object_assets(shape_objects, object_size):
    """Mesh assets for shape_object_body: the visual mesh and the convex pieces of each mesh shape."""
    assets = []
    for shape, (mesh, pieces) in shape_objects.items():
        assets.append(f'<mesh name="shape_{shape}" file="{mesh}" scale="{object_size} {object_size} {object_size}"></mesh>')
        assets += [f'<mesh name="piece_{shape}_{k}" file="{piece}" scale="{object_size} {object_size} {object_size}"></mesh>'
                   for k, piece in enumerate(pieces)]
    return assets


def shape_object_geoms(name, shape, object_size, pieces, extra=""):
    """Collision geoms of one MulticolorShape shape on body name: the primitive itself, or the mesh's convex
    pieces "<name>:<shape>:<k>" (hidden; the mesh geom "<name>:<shape>" draws the shape and never collides)."""
    if shape == "sphere":
        return f'<geom name="{name}:sphere" type="sphere" size="{object_size}" condim="3"{extra}></geom>'
    if shape == "cube":
        return (f'<geom name="{name}:cube" type="box" size="{object_size} {object_size} {object_size}" condim="3"'
                f'{extra}></geom>')
    return "".join(f'<geom name="{name}:{shape}:{k}" type="mesh" mesh="piece_{shape}_{k}" condim="3" {STIFF_CONTACT}'
                   f'{extra}></geom>' for k in range(len(pieces)))


def shape_object_body(i, shape_objects, object_size):
    """object{i} with every MulticolorShape shape: the cube collides and shows (like a block); the env switches
    shapes per episode via geom_contype/conaffinity, rgba and group, and sets the body's mass and inertia."""
    name = f"object{i}"
    hidden = ' contype="0" conaffinity="0" group="3" rgba="1 1 1 0"'
    geoms = [shape_object_geoms(name, "sphere", object_size, (), hidden),
             shape_object_geoms(name, "cube", object_size, (), ' rgba="1 1 1 1"')]
    for shape, (_, pieces) in shape_objects.items():
        geoms.append(f'<geom name="{name}:{shape}" type="mesh" mesh="shape_{shape}"{hidden}></geom>')
        geoms.append(shape_object_geoms(name, shape, object_size, pieces, hidden))
    # The 2 kg block's inertia; replaced per shape.
    inertia = 2 * (2 * object_size) ** 2 / 6
    return f'''<body name="{name}" pos="0.025 0.025 0.025">
        <joint name="{name}:joint" type="free" damping="0.01"></joint>
        <inertial pos="0 0 0" mass="2" diaginertia="{inertia} {inertia} {inertia}"></inertial>
        {"".join(geoms)}
        <site name="{name}" pos="0 0 0" size="0.02 0.02 0.02" rgba="1 0 0 0" type="sphere"></site>
    </body>'''


def generate_multi_camera_xml(num_blocks: int, robot: str, task='vbb', target_size=0.02, object_size=0.025, num_targets=0,
                              shape_meshes=None, fixed_blocks=(), shape_objects=None):
    """shape_meshes (reach only): {shape name: STL path}. Each target/distractor site gets a body "<site>:shapes" with
    one invisible, non-colliding mesh geom "<site>:<shape name>" per shape, scaled by target_size; move the body
    via model.body_pos and show a shape by setting its geom alpha.

    shape_objects (pick_place only): {mesh shape name: (STL path, [convex piece STL paths])}. The blocks become
    MulticolorShape objects that can take any shape, scaled by object_size (see shape_object_body).

    fixed_blocks: ids of blocks without a free joint (welded to the world; move them via model.body_pos).
    """
    if num_blocks <= (6 if not task == 'reach' else 5):
        colors = BASIC_COLORS[:max(num_blocks, num_targets)]
    else:
        colors = get_colors(max(num_blocks, num_targets))

    site_base = '<site name="target{id}" pos="0 0 0.5" size="{target_size} {target_size} {target_size}" rgba="{color} 0.3" type="sphere"></site>' \
        if not task == 'reach' else '<site name="distractor{id}" pos="0 0 0.5" size="{target_size} {target_size} {target_size}" rgba="{color} 1" type="sphere"></site>'
    block_base = '''<body name="object{id}" pos="0.025 0.025 0.025">
        <joint name="object{id}:joint" type="free" damping="0.01"></joint>
        <geom size="{object_size} {object_size} {object_size}" type="box" condim="3" name="object{id}" material="block{id}_mat" mass="2"></geom>
        <site name="object{id}" pos="0 0 0" size="0.02 0.02 0.02" rgba="1 0 0 1" type="sphere"></site>
    </body>'''
    asset_base = '<material name="block{id}_mat" specular="0" shininess="0.5" reflectance="0" rgba="{color} 1"></material>'

    robot_file = "simplified_robot" if robot == "simplified" else "robot"

    sites = []
    block_bodies = []
    assets = []

    if task == 'reach' and shape_meshes:
        for shape, path in shape_meshes.items():
            assets.append(f'<mesh name="shape_{shape}" file="{path}" scale="{target_size} {target_size} {target_size}"></mesh>')
        for site in ['target0'] + [f'distractor{i}' for i in range(num_blocks)]:
            geoms = "".join(f'<geom name="{site}:{shape}" type="mesh" mesh="shape_{shape}" contype="0" conaffinity="0" '
                            f'mass="0.001" rgba="1 1 1 0"></geom>' for shape in shape_meshes)
            block_bodies.append(f'<body name="{site}:shapes" pos="0 0 0.5" euler="{SHAPE_EULER}">{geoms}</body>')

    if task == 'reach':
        sites.append(f'<site name="target0" pos="0 0 0.5" size="{target_size} {target_size} {target_size}" rgba="1 0 0 1" type="sphere"></site>')
        if "1.0 0.0 0.0" in colors:
            colors.remove("1.0 0.0 0.0")
        if "1 0 0" in colors:
            colors.remove("1 0 0")

    if task == 'pick_place':
        sites.append(f'<site name="target0" pos="0 0 0.5" size="{target_size} {target_size} {target_size}" rgba="1 0 0 1" type="sphere"></site>')

    for i in range(num_blocks):
        if task == 'reach':
            sites.append(site_base.format(**dict(id=i, target_size=target_size, color=colors[i])))
        else:
            if task == 'vbb':
                sites.append(site_base.format(**dict(id=i, target_size=target_size, color=colors[i])))
            block = (shape_object_body(i, shape_objects, object_size) if shape_objects
                     else block_base.format(**dict(id=i, object_size=object_size)))
            if i in fixed_blocks:
                block = block.replace(f'<joint name="object{i}:joint" type="free" damping="0.01"></joint>', '')
            block_bodies.append(block)
            assets.append(asset_base.format(**dict(id=i, color=colors[i])))

    if task == 'pick_place' and shape_objects:
        assets += shape_object_assets(shape_objects, object_size)

    if task == 'render':
        for i in range(num_targets):
            sites.append(site_base.format(**dict(id=i, target_size=target_size, color=colors[i])))

    if task != 'reach':
        xml = base.format(**dict(assets="\n".join(assets), target_sites="\n".join(sites), robot_file=robot_file, object_bodies="\n".join(block_bodies)))
        return xml.replace('<mujoco>', f'<mujoco>\n    {SHAPE_OBJECTS_SIZE}', 1) if shape_objects else xml
    return base.format(**dict(assets="\n".join(assets), target_sites="\n".join(sites + block_bodies), robot_file=robot_file, object_bodies=""))
