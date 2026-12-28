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
                # Difficulty levels: {environment}MulticolorShapeC{c}S{s}_... has exactly c distractors with the
                # target's color (other shape), s with its shape (other color), and the rest with neither.
                # Held-out (color, shape) pairs: _Train never shows them, _Val always instructs one.
                levels, splits = [('', {})], [('', {})]
                if task == 'MulticolorShape':
                    levels += [(f'C{c}S{s}', {'same_color': c, 'same_shape': s})
                               for c in range(num_distractors + 1) for s in range(num_distractors + 1 - c)]
                    splits += [('_Train', {'split': 'train'}), ('_Val', {'split': 'val'})]
                for level, level_kwargs in levels:
                    for split, split_kwargs in splits:
                        register(
                            id=f'{environment}{task}{level}_{num_distractors}Distractors_{reward_type}{split}-v1',
                            entry_point=entry_point,
                            kwargs={**kwargs, **level_kwargs, **split_kwargs},
                            max_episode_steps=max_episode_steps,
                        )
                # The 24-color palette (color terms with dark / light) with held-out colors: 24ColorTrain,
                # 24ColorVal (unseen combinations of seen words) and 24ColorHard (new color words). In the task name, so
                # that the id keeps three parts, e.g. ReachMulticolor24ColorTrain_2Distractors_Dense-v1,
                # PushMulticolorShape24ColorC2S1Val_4Distractors_Dense-v1.
                if task in ('Multicolor', 'MulticolorShape'):
                    for level, level_kwargs in levels:
                        for color_split in ['train', 'val', 'hard']:
                            register(
                                id=f'{environment}{task}24Color{level}{color_split.capitalize()}_{num_distractors}'
                                   f'Distractors_{reward_type}-v1',
                                entry_point=entry_point,
                                kwargs={**kwargs, **level_kwargs, 'color_vocab': '24color', 'color_split': color_split},
                                max_episode_steps=max_episode_steps,
                            )

# Stack: put object0 on a tower of N blocks object1, ..., objectN (OntoN; OntoNFixed: the tower is welded in
# place). Distractors are extra loose blocks.
# Staged: stepped dense reward, one floor per stage (see StackEnv.staged_reward).
# ManiSkill: ManiSkill StackCube-v1's normalized dense reward (see StackEnv.maniskill_reward).
# Shaped: dense reward that pays for every bit of lift, carry and centring (see shaped_stack_reward in env.py).
# LiftRamp: Shaped's stages with a steep ramp over the first 3 cm of lift (see lift_ramp_stack_reward in env.py).
for task in ['Onto1', 'Onto1Fixed', 'Onto2', 'Onto2Fixed']:
    tower_height = int(task[len('Onto')])
    for num_distractors in range(0, 5):
        for reward_type in ['Sparse', 'Dense', 'Staged', 'ManiSkill', 'Shaped', 'LiftRamp']:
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
