# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "OneStop Eye Movements"
copyright = "2025, LaCC Lab"
author = "Yevgeni Berzak"
release = "1.0"


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "myst_parser",
    "sphinx_sitemap",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = "sphinx_book_theme"
html_permalinks_icon = "<span>#</span>"
html_theme = "sphinxawesome_theme"
html_theme_options = {
    # "logo_light": "path/to/light/logo", # if use different logo for light mode and dark mode
    # "logo_dark": "path/to/dark/logo"
    "awesome_external_links": True,
    "show_scrolltop": True,
    "show_prev_next": True,
    "extra_header_link_icons": {
        "repository on GitHub": {
            "link": "https://github.com/lacclab/OneStop-Eye-Movements",
            "icon": (
                '<svg height="26px" style="margin-top:-2px;display:inline" '
                'viewBox="0 0 45 44" '
                'fill="currentColor" xmlns="http://www.w3.org/2000/svg">'
                '<path fill-rule="evenodd" clip-rule="evenodd" '
                'd="M22.477.927C10.485.927.76 10.65.76 22.647c0 9.596 6.223 17.736 '
                "14.853 20.608 1.087.2 1.483-.47 1.483-1.047 "
                "0-.516-.019-1.881-.03-3.693-6.04 "
                "1.312-7.315-2.912-7.315-2.912-.988-2.51-2.412-3.178-2.412-3.178-1.972-1.346.149-1.32.149-1.32 "  # noqa
                "2.18.154 3.327 2.24 3.327 2.24 1.937 3.318 5.084 2.36 6.321 "
                "1.803.197-1.403.759-2.36 "
                "1.379-2.903-4.823-.548-9.894-2.412-9.894-10.734 "
                "0-2.37.847-4.31 2.236-5.828-.224-.55-.969-2.759.214-5.748 0 0 "
                "1.822-.584 5.972 2.226 "
                "1.732-.482 3.59-.722 5.437-.732 1.845.01 3.703.25 5.437.732 "
                "4.147-2.81 5.967-2.226 "
                "5.967-2.226 1.185 2.99.44 5.198.217 5.748 1.392 1.517 2.232 3.457 "
                "2.232 5.828 0 "
                "8.344-5.078 10.18-9.916 10.717.779.67 1.474 1.996 1.474 4.021 0 "
                "2.904-.027 5.247-.027 "
                "5.96 0 .58.392 1.256 1.493 1.044C37.981 40.375 44.2 32.24 44.2 "
                '22.647c0-11.996-9.726-21.72-21.722-21.72" '
                'fill="currentColor"/></svg>'
            ),
        },
        "LaCC Lab": {
            "link": "https://lacclab.github.io/",
            "icon": (
                '<span class="lacc-header-link">'
                '<img src="_static/lacc_logo.jpeg" alt="LaCC Lab logo" class="lacc-logo-light">'
                '<img src="_static/lacc_logo_dark.png" alt="LaCC Lab logo" class="lacc-logo-dark">'
                "<span>LaCC Lab</span>"
                "</span>"
            ),
        },
    },
    # "main_nav_links": {"Docs": "/index", "About": "/index", "Changelog": "/index"},
}
# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["readme_images"]
html_extra_path = ["readme_images"]
html_logo = "readme_images/lacc_logo.jpeg"


myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
    "amsmath",
    "html_image",
]

# Change static paths to be relative to source directory

# -- SEO ---------------------------------------------------------------------
# Short title so search results are not cut off, plus a canonical base URL
# (used for <link rel="canonical"> and the sitemap).
html_title = "OneStop: 360-Participant English Eye-Tracking Dataset"
html_baseurl = "https://lacclab.github.io/OneStop-Eye-Movements/"
sitemap_url_scheme = "{link}"
sitemap_excludes = ["search.html", "genindex.html"]
