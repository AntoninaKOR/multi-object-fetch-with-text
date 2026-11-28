from setuptools import setup, find_packages


setup(
        name="multi-object-fetch",
        version="0.1",
        packages=find_packages(),
        python_requires=">=3.11",  # MuJoCo 4
        install_requires=[
            "colormath",
            "gym<=0.26.2",
            "mujoco>=4.0.1",
            "opencv-python",
            "pynput",
            "tabulate",
            "tqdm",
            "numpy>=1.24.3,<2"
        ],
    )
