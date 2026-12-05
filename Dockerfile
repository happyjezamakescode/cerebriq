# The base image already holds JupyterLab, NumPy, SciPy, scikit-image, Matplotlib
# and ipywidgets. The tag is a date so that every build gives the same environment.
FROM quay.io/jupyter/scipy-notebook:2026-12-03

WORKDIR /home/jovyan/work

COPY --chown=${NB_UID}:${NB_GID} pyproject.toml README.md ./
COPY --chown=${NB_UID}:${NB_GID} src ./src

# Editable, so that the code mounted over this folder at run time is the code that runs.
RUN pip install --no-cache-dir --editable ".[dev,demo]"
