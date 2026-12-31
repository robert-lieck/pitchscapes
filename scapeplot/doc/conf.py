# Configuration file for the Sphinx documentation builder, see
# https://www.sphinx-doc.org/en/master/usage/configuration.html

project = 'ScapePlot'
copyright = '2026, Robert Lieck'
author = 'Robert Lieck'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
    'sphinx_autodoc_typehints',
    'sphinx_gallery.gen_gallery',
]
templates_path = ['_templates']
exclude_patterns = ['_build']

html_theme = "sphinx_rtd_theme"
html_show_sourcelink = False
html_static_path = ['_static']

# include the description of the parameters of __init__ in the class documentation
autoclass_content = 'both'
# only document what is listed in __all__, if a module defines it
autosummary_ignore_module_all = False
# the documentation of the other packages is only available once it has been deployed
linkcheck_ignore = [r'https://robert-lieck\.github\.io/pitchscapes/.*']

# example gallery: include all Python files in the examples folder, ordered by file name
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": "",
    "within_subsection_order": "FileNameSortKey",
    "remove_config_comments": True,
}
