from setuptools import find_packages, setup

install_requires = [
    "numpy",
    "pandas",
    "torch",
    "gymnasium>=1.0",
    "ale-py>=0.9",  # bundles the Atari ROMs; no AutoROM needed
    "opencv-python",
    "packaging",
    "typing_extensions>=4.5.0",
    "pfrl@git+https://github.com/prabhatnagarajan/pfrl@ewrl_experiments",
]

extras_require = {
    "plot": [
        "matplotlib",
        "scipy",
        "arch==8.0.0",
        "ale_utils@git+https://github.com/prabhatnagarajan/ale_utils@main",
        "plot_pfrl@git+https://github.com/prabhatnagarajan/plot_pfrl@main",
    ],
    "test": [
        "pytest",
    ],
}

setup(
    name="ddql",
    version="0.0.0",
    description="Double Head DQN Paper Repo",
    keywords="overestimation, DQN, Double DQN",
    author="Prabhat Nagarajan",
    author_email="nagarajan@ualberta.ca",
    packages=find_packages(),
    install_requires=install_requires,
    extras_require=extras_require,
)
