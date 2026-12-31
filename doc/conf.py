# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
sys.path.insert(0, os.path.abspath('../'))


# -- Project information -----------------------------------------------------

project = 'PitchScapes'
copyright = '2020, Robert Lieck'
author = 'Robert Lieck'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'myst_parser',
    'sphinx.ext.autodoc',
    'sphinx.ext.doctest',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
    'sphinx_autodoc_typehints',
    'sphinx.ext.imgmath',
    'sphinx_gallery.gen_gallery',
    'sphinx.ext.intersphinx',
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"
# don't show the "View page source" link in the RTD theme
html_show_sourcelink = False
# use svg in imgmath extension
imgmath_image_format='svg'
# include the description of the parameters of __init__ in the class documentation
autoclass_content = 'both'
# only document what is listed in __all__, if a module defines it
autosummary_ignore_module_all = False
# the documentation of the other packages is only available once it has been deployed
linkcheck_ignore = [r'https://robert-lieck\.github\.io/pitchscapes/.*']
# intersphinx mappings
intersphinx_mapping = {}

# example gallery: include all Python files in the examples folder (not just files starting with "plot_" as the
# default) and order them by file name
sphinx_gallery_conf = {
    "remove_config_comments": True,
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": "",
    "within_subsection_order": "FileNameSortKey",
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []
