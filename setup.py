from setuptools import setup, find_packages


setup(
        name="multi-object-fetch",
        version="0.1",
        packages=find_packages(exclude=("tests", "tests.*")),
        install_requires=[
            "colormath",
            "gym<=0.17.3",
            "mujoco>=4.1,<4.2",
            "opencv-python",
            "Pillow",
            "pynput",
            "tabulate",
            "tqdm",
            "numpy==1.24.3"
        ],
        extras_require={"test": ["pytest", "pytest-timeout"]},
    )
