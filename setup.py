from setuptools import setup, find_packages

setup(
    name="paidsnownet",
    version="1.0.0",
    description="PAID-SnowNet: physics-aware iterative desnowing network",
    packages=find_packages(include=["paidsnownet", "paidsnownet.*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0", "torchvision>=0.15", "numpy>=1.23",
        "pyyaml>=6.0", "opencv-python-headless>=4.7", "pillow>=9.0",
    ],
)
