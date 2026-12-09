"""
Setup script for the AI Object Detection and Tracking system.

Installing this package (`pip install -e .`) puts the `src/` layout
on the Python path properly and exposes a console-script entry point
(`ai-detect`), so the project can be launched from anywhere without
manually managing sys.path.
"""

from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
long_description = (ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="ai-object-detection-tracking",
    version="1.0.0",
    description=(
        "Real-Time AI Object Detection and Multi-Object Tracking using "
        "YOLO11n and ByteTrack"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Aakash Thakur",
    license="MIT",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=[
        "ultralytics>=8.3.0",
        "opencv-python>=4.11.0",
        "numpy>=2.2.0",
        "torch>=2.8.0",
        "torchvision>=0.23.0",
        "PyYAML>=6.0",
        "psutil>=7.0.0",
        "matplotlib>=3.10.0",
        "scipy>=1.16.0",
        "lapx>=0.5.12",
    ],
    extras_require={
        "dev": ["pytest>=8.0.0", "pytest-cov>=5.0.0"],
    },
    entry_points={
        "console_scripts": [
            "ai-detect=main:main",
        ],
    },
    include_package_data=True,
)
