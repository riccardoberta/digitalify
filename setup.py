import runpy

from setuptools import find_packages, setup

VERSION = runpy.run_path("digitalify/_version.py")["get_version"]()

setup(
    name="digitalify",
    version=VERSION,
    description="Convert quantized QONNX models to bit-exact synthesisable VHDL",
    author="Riccardo Berta",
    author_email="riccardo.berta@unige.it",
    packages=find_packages(include=["digitalify", "digitalify.*"]),
    package_data={"digitalify": ["cost_models/*.json"]},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "onnx>=1.15",
        "qonnx>=1.0",
        "pyyaml>=6",
    ],
    extras_require={
        "dev": ["pytest>=8", "jupyter", "matplotlib"],
        "notebook": ["jupyter", "ipywidgets>=8"],
        "examples": ["torch", "brevitas", "onnxoptimizer"],
    },
)
