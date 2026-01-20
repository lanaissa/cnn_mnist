from setuptools import setup, find_packages

setup(
    name="cnn_mnist",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "keras",
        "scipy",
        "matplotlib"
    ],
    author="Lana Issa",
    description="A simple CNN implementation for MNIST.",
)