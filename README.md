# CortexLocal slice tracking

The user draws the cortical contours on a few key slices of a mouse brain MRI. This module proposes the contours on the slices in between and marks the ones a person should check.

`BRIEF.md` holds the design and the build order. `METHOD.md` describes the method and its sources, for use in a report. `GUIDE.md` is the guide for the lab: how to install and start the page without Docker, and how to use it together with CortexLocal. `CLAUDE.md` holds the working rules.

## State

Increments 0 to 4 of `BRIEF.md` are built: a NIfTI loader, the contour data classes with their JSON file, the curve through control points, resampling by arc length, the distance measures, a synthetic phantom with known boundaries, the propagation that proposes the contours of every slice from one or two drawn slices and marks the ones to check, the correction that takes an edited slice in and proposes only its neighbours again, and the leave-out experiment. The demo notebook browses scans and shows the proposals and the effect of a correction.

The propagation is measured on the phantom only. On real scans it is unproven until the lab's annotated slices are available.

## Look at scans in the demo

Docker is the only requirement. From this folder, point `SCANS_DIR` at the folder that holds your scans and start the demo:

```bash
SCANS_DIR=/path/to/your/scans docker compose up --build
```

Open the `http://127.0.0.1:8888/lab?token=...` address that the command prints, then open `notebooks/demo_viewer.ipynb` and run all cells. Pick a scan, move the slider, and the slice appears with the dorsal side up.

The second part of the notebook proposes contours: pick a source, say which slices count as drawn, and move the slider to see the proposal on every other slice.

Without `SCANS_DIR` the demo shows the toy scan in `data/` only.

The scans are mounted read-only and never copied into the repository. Clear the notebook outputs before committing, because an output is a picture of a scan.

## Draw and try it on the trial page

The trial page lets a person draw the contours of one or two slices, ask for proposals on the others, correct them and download the result. The folders it uses are named in a `.env` file beside `compose.yaml`, which is never committed. Copy `.env.example` to `.env` to begin with. Then start the page and open http://127.0.0.1:8000:

```bash
docker compose up page
```

A slice has four separate contours, each an open line from the midline outwards. The page steps through them and says so when a contour cannot be used, for instance when it is traced around the cortex as a loop.

Everything drawn is saved to the drawings folder after each change, as one contour file for each scan, and is read back at the next start.

A proposal that needs no change can be marked as verified, and the page counts how many slices are drawn or verified. Where the cortex of one half is lost, a button lays its inner and outer line on top of each other.

The page also shows a vertical line for the midline and a horizontal line for the lower margin. Drag their squares to place them. They show on every slice, and a slice can have its own. A round handle turns them for a brain that lies tilted.

The animal and the day of a scan are read from its file name, such as `236_Day7`, and shown above the picture.

To work on slices drawn in CortexLocal, open the `project.json` of the scan on the page. Its slices become drawn slices. The download puts every drawn and proposed slice back into that project, with its other content unchanged.

### Share the page with the lab

Add a password of your own to the `.env` file, 12 characters or more:

```
PAGE_PASSWORD=your-own-long-password
```

Then start the page with a temporary public address:

```bash
./share.sh
```

It prints a `https://....trycloudflare.com` link. A visitor must type the password before anything is shown. Send the link and the password separately.

- The link works while this computer is on and the page is running. It changes at every start.
- The scans pass through Cloudflare on their way to the visitor. Share only what the lab agrees to share.
- Stop sharing with `docker compose --profile share down`.

## Develop

```bash
docker compose run --rm demo ruff check .
```

```bash
docker compose run --rm demo ruff format --check .
```

```bash
docker compose run --rm demo pytest
```

## Run the experiment

The leave-out experiment prints its tables for the phantom. It takes several minutes.

```bash
docker compose run --rm demo python -m cortexlocal_tracking.experiment
```

## Layout

| Path | What it holds |
| --- | --- |
| `src/cortexlocal_tracking/` | The module |
| `src/cortexlocal_demo/` | The trial page |
| `tests/` | One test file for each module file |
| `notebooks/demo_viewer.ipynb` | The demo for the lab |
| `examples/` | One illustrative contour file. It is not an anatomical annotation. |
| `data/` | The toy scan |
| `archive/` | The earlier prototype, kept for reference and no longer used |
