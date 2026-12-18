import argparse


class MOFParser(argparse.ArgumentParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("--environment", type=str, choices=["Reach", "Push", "Pick"], default="Reach")
        self.add_argument("--task", type=str, choices=['Red', 'Reddest', 'Odd', 'OddGroups'], default="Red",
                          help="The task to run.")
        self.add_argument("--num_distractors", type=int, default=2,
                          help="The number of distractors in the environment: 0 to 4, at least 2 for Odd "
                               "and 4 for OddGroups.")
        self.add_argument("--reward_type", type=str, choices=["Sparse", "Dense"], default="Dense",)
