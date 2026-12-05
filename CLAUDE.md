# CortexLocal slice tracking

This folder holds the slice-tracking module for CortexLocal. The user draws the cortical contours on a few key slices of a mouse brain MRI, and the module proposes the contours on the slices in between and marks the ones a person should check.

Read `BRIEF.md` before writing any code. It holds the design, the data formats, the build order and the open questions.

## Where things are

- `BRIEF.md`: the design brief for version 1. It is enough to build from.
- `examples/`: one illustrative contour file for the toy scan. It is not an anatomical annotation.
- `../docs/`: the literature review and the one-page spec for the lab. Background only.
- Prototype: https://github.com/jezabel-garcia/cerebriq. It holds the toy scan, a NIfTI loader and a notebook viewer. Its tracking code in `src/nifti_tracking.py` is the approach this module replaces.
- CortexLocal itself is not in this folder. Its code and its contour file format have not been seen. Ask before writing any import or export for it.

## Rules

- Version 1 uses NumPy, SciPy, scikit-image, nibabel and Matplotlib only. No trained model, no GPU and no network service.
- The demo notebook may also use `ipywidgets` and JupyterLab. The package itself never imports them.
- Contours stay contours. The module never converts them to filled masks.
- Thickness and intensity are computed by CortexLocal. Do not reimplement or change those measures here.
- Do not add licence files, copyright headers, author lists or citation files, and do not raise questions about them. CIC biomaGUNE handles these.
- Do not add scan data to git, and do not send it to any service, without asking first.
- Values still being agreed with the lab are named as working defaults in `BRIEF.md`. Keep each of them in one place in the code so that it can change.

## Style

- Python 3.10 or later. Type hints on every signature, dataclasses for plain data, `pathlib` for paths.
- Format and lint with `ruff`. Test with `pytest`, and write each test alongside the code it covers.
- Plain code over clever code: short single-purpose functions, guard clauses, explicit errors whose messages say what to do, and a pure core with input and output at the edges.
- Comments explain why, never what. No dead code and no leftover debug output.
- Comments, docstrings, README text and commit messages are in British English and use no em dash, en dash or double hyphen as a sentence break. Identifiers keep standard programming spelling, such as `normalize` and `color`.
- Docstrings open with a one-line summary, then `Args`, `Returns` and `Raises` where they apply.

## Working rhythm

- Work in the increments listed in `BRIEF.md`, one at a time.
- For each increment: state the plan in a few lines, wait for approval, write the code with its tests, run them, then stop and report what was built, how it was checked and what is still open.
- Ask when a decision belongs to the user or to the lab. Do not guess anatomy.
