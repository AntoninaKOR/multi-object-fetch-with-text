from gym.envs.registration import register

from multi_object_fetch.language.instructions import MULTICOLORSHAPE_ENVIRONMENTS


for environment in ['Reach', 'Push', 'Pick']:
    for task in ['Red', 'Reddest', 'Odd', 'OddGroups', 'Multicolor', 'MulticolorShape']:
        for num_distractors in range(0, 5):
            for reward_type in ['Sparse', 'Dense']:
                if task.startswith('Odd') and num_distractors < 2:  # Odd-one-out needs at least two others.
                    continue
                if task == 'OddGroups' and num_distractors < 4:  # Odd with groups needs at least 2 x 2 others.
                    continue
                if task == 'MulticolorShape' and environment not in MULTICOLORSHAPE_ENVIRONMENTS:
                    continue

                initial_qpos = {
                    'robot0:slide0': 0.405,
                    'robot0:slide1': 0.48,
                    'robot0:slide2': 0.0,
                }

                kwargs = {
                    'reward_type': reward_type,
                    'initial_qpos': initial_qpos,
                    'num_distractors': num_distractors,
                    'task': task,
                    'environment': environment,
                }

                if environment != 'Reach':
                    for i in range(num_distractors + 1):
                        initial_qpos[F"object{i}:joint"] = [1.25, 0.53, .4 + i*.06, 1., 0., 0., 0.]

                    if environment == 'Push':
                        kwargs['target_in_the_air'] = False
                        kwargs['block_gripper'] = True

                max_episode_steps = 50 if environment == 'Reach' else 100
                if task in ('Multicolor', 'MulticolorShape'):
                    max_episode_steps *= 2

                entry_point = 'multi_object_fetch.env:ReachEnv' if environment == 'Reach' else 'multi_object_fetch.env:ManipulateEnv'
                register(
                    id=f'{environment}{task}_{num_distractors}Distractors_{reward_type}-v1',
                    entry_point=entry_point,
                    kwargs=kwargs,
                    max_episode_steps=max_episode_steps,
                )
                if task != 'MulticolorShape':
                    continue
                # Difficulty levels: {environment}MulticolorShapeC{c}S{s}_... has exactly c distractors with the
                # target's color (other shape), s with its shape (other color), and the rest with neither.
                levels = [(None, None)] + [(c, s) for c in range(num_distractors + 1)
                                           for s in range(num_distractors + 1 - c)]
                for same_color, same_shape in levels:
                    level = '' if same_color is None else f'C{same_color}S{same_shape}'
                    level_kwargs = {**kwargs, 'same_color': same_color, 'same_shape': same_shape}
                    if level:
                        register(
                            id=f'{environment}{task}{level}_{num_distractors}Distractors_{reward_type}-v1',
                            entry_point=entry_point,
                            kwargs=level_kwargs,
                            max_episode_steps=max_episode_steps,
                        )
                    # Held-out (color, shape) pairs: _Train never shows them, _Val always instructs one.
                    for split in ['train', 'val']:
                        register(
                            id=f'{environment}{task}{level}_{num_distractors}Distractors_{reward_type}_{split.capitalize()}-v1',
                            entry_point=entry_point,
                            kwargs={**level_kwargs, 'split': split},
                            max_episode_steps=max_episode_steps,
                        )

# Stack: put object0 on a tower of N blocks object1, ..., objectN (OntoN; OntoNFixed: the tower is welded in
# place). Distractors are extra loose blocks.
# Staged: stepped dense reward, one floor per stage (see StackEnv.staged_reward).
# ManiSkill: ManiSkill StackCube-v1's normalized dense reward (see StackEnv.maniskill_reward).
for task in ['Onto1', 'Onto1Fixed', 'Onto2', 'Onto2Fixed']:
    tower_height = int(task[len('Onto')])
    for num_distractors in range(0, 5):
        for reward_type in ['Sparse', 'Dense', 'Staged', 'ManiSkill']:
            initial_qpos = {
                'robot0:slide0': 0.405,
                'robot0:slide1': 0.48,
                'robot0:slide2': 0.0,
            }
            for i in range(num_distractors + 1 + tower_height):
                if not (1 <= i <= tower_height and task.endswith('Fixed')):  # A welded block has no joint.
                    initial_qpos[F"object{i}:joint"] = [1.25, 0.53, .4 + i*.06, 1., 0., 0., 0.]

            register(
                id=f'Stack{task}_{num_distractors}Distractors_{reward_type}-v1',
                entry_point='multi_object_fetch.env:StackEnv',
                kwargs={
                    'reward_type': reward_type,
                    'initial_qpos': initial_qpos,
                    'num_distractors': num_distractors,
                    'task': task,
                    'environment': 'Stack',
                },
                max_episode_steps=100,
            )
