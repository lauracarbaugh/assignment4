from pathlib import Path

from setuptools import setup, find_packages


ROOT = Path(__file__).resolve().parent

setup(
    name="assignment4",
    version="1.0.0",
    description="Fuzzy name matching using four similarity algorithms",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(
        include=["matcher", "matcher.*"]
    ),
    install_requires=[
        "numpy",
        "scikit-learn",
        "matplotlib",
        "python-Levenshtein",
    ],
    extras_require={
        "dev": ["pytest"],
    },
    entry_points={
        "console_scripts": [
            "name-matcher=matcher.bin.main:main",
        ],
    },
)