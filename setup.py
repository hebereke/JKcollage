from pathlib import Path

from setuptools import find_packages, setup


here = Path(__file__).resolve().parent


setup(
    name="jkcollage",
    version="0.2.0",
    description="Create a collage image from multiple CD jacket images",
    long_description=(here / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Terunobu Kurosawa",
    license="MIT",
    packages=find_packages(include=["JKcollage", "JKcollage.*"]),
    entry_points={
        "console_scripts": [
            "jkcollage=JKcollage:main",
        ],
    },
    install_requires=[
        "Pillow",
        "PuLP",
        "ortools",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
    ],
)