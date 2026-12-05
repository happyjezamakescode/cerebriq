# NIfTI Analysis Docker Workflow
# Approach: pull base Jupyter image, customize it interactively, then save (commit) as your own image.
# Works on Windows via Docker Desktop (WSL2 backend).

# ------------------------------------------------------------------
# STEP 1 - Pull the base Jupyter image (includes Python, Jupyter, numpy, matplotlib, pandas, etc.)
# ------------------------------------------------------------------
docker pull jupyter/scipy-notebook:latest

# ------------------------------------------------------------------
# STEP 2 - Run a container from it, mounting your local project folder
# (On Windows PowerShell, replace ${PWD} with the full path if needed, e.g. C:\Users\jgarcia\nifti_project)
# ------------------------------------------------------------------
docker run -it --name nifti_dev -p 8888:8888 -v ${PWD}:/home/jovyan/work jupyter/scipy-notebook:latest bash

# ------------------------------------------------------------------
# STEP 3 - Inside the running container, install the extra packages you need once
# ------------------------------------------------------------------
pip install nibabel nilearn

# (Optional) verify
python -c "import nibabel; print(nibabel.__version__)"

# Exit the container's shell (keep it in mind: container is still 'stopped' now, not deleted)
exit

# ------------------------------------------------------------------
# STEP 4 - Commit the modified container as a new reusable image
# (Run this from your HOST terminal, NOT inside the container)
# ------------------------------------------------------------------
docker commit nifti_dev nifti-analysis:latest

# ------------------------------------------------------------------
# STEP 5 - (Optional) Save the image to a .tar file for backup/sharing without a registry
# ------------------------------------------------------------------
docker save -o nifti-analysis.tar nifti-analysis:latest

# To load it later on another machine:
# docker load -i nifti-analysis.tar

# ------------------------------------------------------------------
# STEP 6 - From now on, just run YOUR saved image (skip steps 1-4 forever)
# ------------------------------------------------------------------
docker run -it -p 8888:8888 -v ${PWD}:/home/jovyan/work nifti-analysis:latest

# This will print a URL with a token, e.g.:
# http://127.0.0.1:8888/lab?token=xxxx
# Open that in your browser on Windows to use JupyterLab.

# ------------------------------------------------------------------
# Cleanup: remove the old intermediate container once committed (optional)
# ------------------------------------------------------------------
docker rm nifti_dev
