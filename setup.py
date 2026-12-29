from setuptools import setup, find_packages

setup(
    name='JKcollage',
    version="0.0.1",
    description="Create collage image by multiple CD jacket images",
    long_description="",
    author='sampleman',
    license='MIT',
    install_requires=[
        'Pillow',
        'PuLP',
        'ortools',
    ],
    classifiers=[
        "Development Status :: 1 - Planning"
    ]
)