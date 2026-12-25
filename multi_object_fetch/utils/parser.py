import argparse


class MOFParser(argparse.ArgumentParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("--environment", type=str, choices=["Reach", "Push", "Pick", "Stack"], default="Reach")
        self.add_argument("--task", type=str, choices=['Red', 'Reddest', 'Odd', 'OddGroups', 'Multicolor', 'MulticolorShape', 'Onto1', 'Onto1Fixed', 'Onto2', 'Onto2Fixed'], default="Red",
                          help="The task to run.")
        self.add_argument("--num_distractors", type=int, default=2,
                          help="The number of distractors in the environment: 0 to 4, at least 2 for Odd "
                               "and 4 for OddGroups.")
        self.add_argument("--reward_type", type=str, default="Dense",
                          choices=["Sparse", "Dense", "Staged", "ManiSkill", "Shaped", "LiftRamp"],
                          help="Staged, ManiSkill, Shaped, LiftRamp (Stack only): dense rewards, see StackEnv.")
