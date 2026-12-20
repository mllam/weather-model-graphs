"""Sphinx configuration for the weather-model-graphs documentation."""

project = "weather-model-graphs"
copyright = "2024–2026, MLLAM Community"
author = "MLLAM Community"

# General Sphinx configuration
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    # These two notebooks were never part of the Jupyter Book table of contents
    # so they are not built (preserving previous behaviour). Add them to the
    # toctree in index.md to publish them.
    "mesh_cropping.ipynb",
    "filtering_graphs.ipynb",
]

extensions = [
    "myst_nb",
    "sphinxcontrib.mermaid",
    "sphinx_copybutton",
    "sphinxext.opengraph",
]

# MyST settings
myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
    "linkify",
    "substitution",
    "tasklist",
    "deflist",
    "fieldlist",
    "html_admonition",
    "html_image",
    "smartquotes",
    "attrs_inline",
]

# Notebook settings
# NOTE: the tutorials are still committed as `.ipynb` files rendered with
# myst-nb. They are re-executed on every build, as they were with Jupyter
# Book. This is a temporary bridge until they are converted to marimo `.py`
# files, at which point myst-nb is dropped.
nb_execution_mode = "force"
# creating some of the figures takes a long time, so don't time out
nb_execution_timeout = -1
nb_execution_raise_on_error = True

# HTML Theme
html_theme = "sphinx_book_theme"
html_title = "Graphs for data-driven weather models"

html_theme_options = {
    "repository_url": "https://github.com/mllam/weather-model-graphs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "repository_branch": "main",
    "path_to_docs": "docs",
    "show_navbar_depth": 2,
    "show_toc_level": 2,
    "extra_footer": (
        '<p>Built with <a href="https://www.sphinx-doc.org/">Sphinx</a> | '
        '<a href="https://github.com/mllam/weather-model-graphs">Source</a></p>'
    ),
}

# OpenGraph settings
html_baseurl = "https://mllam.github.io/weather-model-graphs/"
ogp_site_url = "https://mllam.github.io/weather-model-graphs/"

# Linkcheck settings
linkcheck_report_timeouts_as_broken = True
# GitHub renders README heading anchors client-side, so linkcheck cannot find
# them
linkcheck_anchors_ignore_for_url = [r"https://github\.com/.*"]
