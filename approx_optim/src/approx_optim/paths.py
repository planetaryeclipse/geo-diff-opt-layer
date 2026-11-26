import rootutils

# unable to access current file location in notebook so need this file
_PROJ_ROOT = rootutils.setup_root(search_from=__file__, indicator=".project-root")
FIGURES = _PROJ_ROOT / "approx_optim/figures"
