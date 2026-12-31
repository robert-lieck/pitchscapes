import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="scapeplot",
    version="0.1.0",
    author="Robert Lieck",
    author_email="robert.lieck@durham.ac.uk",
    description="scape plots (triangular plots of values for all time windows) with Matplotlib and Plotly",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/robert-lieck/pitchscapes",
    packages=["scapeplot"],
    install_requires=["numpy", "matplotlib"],
    extras_require={"plotly": ["plotly"]},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.8',
)
