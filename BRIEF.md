# Design brief: slice tracking for CortexLocal, version 1

The module takes cortical contours drawn on a few key slices of a mouse brain MRI and proposes the contours on every slice in between, with a mark on the slices a person should check.

## In short

- **What it does.** Key slices in, contours for the whole stack out, and each slice labelled as drawn, proposed or to check.
- **How.** The person draws one or two slices. The module carries each contour from slice to slice with the image, blends the results when two slices are drawn, and fits them to the nearby edges. Interpolation between key slices is kept as the baseline that this has to beat.
- **With what.** NumPy, SciPy and scikit-image on a CPU. No trained model.
- **What it leaves alone.** The thickness and signal measures, lesion detection, AI models and tracking across time points.
- **Where it stands.** Increment 0 is built. The decisions taken since the first version of this brief are listed in the next section.

## Decisions so far

Taken with the user on 5 December 2026. They override the older text wherever the two disagree.

- **Goal.** The person draws one or two slices of a scan, not one in three. A tool that needs four or more drawn slices is not useful. The measure of usefulness is the number of slices drawn plus the number corrected, against drawing every slice.
- **Method.** Image-based carrying (section H) is the core of version 1 and no longer an optional extra. Interpolation (section C) is the baseline.
- **Repository.** The work lives in the prototype repository, on the branch `slice-tracking-v1`. Prototype code that is not reused sits in `archive/`.
- **Environment.** Docker, on a pinned `jupyter/scipy-notebook` image.
- **Demo.** A notebook viewer for the neuroscientist comes with every increment, before anything is added to CortexLocal. It may use `ipywidgets`. The package never imports it.
- **Lab scans.** Four scans of two mice at two time points were supplied as NIfTI-1 files without an extension: 256 x 256 x 24 voxels of 0.078 x 0.078 x 0.5 mm. They hold no contours. Slice 0 is caudal and slice 23 is rostral. They stay outside git.
- **Annotated data.** The lab has annotated slices for about 15 mice, to be used later. Their format has not been seen. One sample file would also settle how CortexLocal stores contours.
- **Trial page.** Decided on 5 December 2026: the neuroscientist gets a web page to draw one or two slices on a scan, ask for proposals, correct them and download the contours. This overrides the line on a graphical interface under "Out of scope". It lives in the separate package `cortexlocal_demo`, is shared through a temporary Cloudflare link behind a password, and may show the lab scans. It is a trial for feedback and first real contours, and it does not replace CortexLocal.
- **Animal's left.** Not needed. The module must work for an impact on either hemisphere and for no impact, so it treats both sides alike, keeps the names `image_left` and `image_right`, and never assumes where a lesion is. Marking lesion slices stays optional.
- **Number of drawn slices.** As few as give a good result. The user can draw more slices and propose again whenever more precision is needed.
- **Answers from the lab, December 2026.**
  - Contours start at a vertical line on the midline and end at a horizontal line. The user chooses the height of the horizontal line, and the rhinal fissure is a good landmark for it but not a fixed one. The lines are the same on every slice and CortexLocal does not save them. They guide the eye only.
  - Every third slice drawn would already be welcome.
  - Every slice is inspected in any case, so the marks set the order of attention and not what to skip.
  - Where cortex is lost completely, the two contours overlap and lie on the corpus callosum.
  - Unchecked slices count in the results, with a note such as the share of slices verified by the user.
  - The lab will draw five to ten scans in full as the test set.
- **Later iteration, to suggest to the lab.** Let the module take any number of named contours, open or closed, so that it can serve other brain structures, and keep the four open cortical contours as one preset. CortexLocal stores a slice as two lines for each hemisphere. The lab has not yet said whether other outlines would be useful. Version 1 keeps the four open contours.
- **Trial feedback.** The first tester reported a black picture on every slice but the first one. It was not reproduced in Chromium or Safari. The tester also traced the outer and inner boundary of both hemispheres as one closed loop in a single contour, so the page did not make the four open contours clear. The page now steps through the four contours with a sketch, refuses a contour that loops, crosses itself or runs into the other hemisphere, and shows a notice while a picture is loading. The limits of those rules are working defaults in `cortexlocal_demo/guidance.py`.
- **Second round of answers and the CortexLocal project file, December 2026.**
  - The lab corrected a proposal on every slice, by two or three points each, and found that faster than drawing from scratch. The outer contour was the one most often wrong. The black picture came from a session that had been logged out.
  - The refusal on the lesion slice was most likely a fault of the page: a new point always joined the end of the line, so a point added in the middle made the line run back. A new point now goes beside the point last drawn or clicked, on the side nearer to the click. The refused drawing itself was not seen.
  - The page shows a vertical line for the midline and a horizontal line for the lower margin. One pair holds for the whole scan, and a slice can have its own pair, because a tilted brain moves the midline. Nothing is computed from the lines yet. They are held in `cortexlocal_demo/lines.py` and saved beside the drawings.
  - Where the cortex is partly lost, the contours go where the border of the cortex is seen. No special rule is needed.
  - The lab sent one project file of format `CortexLocal-1`. For each slice it holds the letters `L` and `R`, and for each an `outer` and an `inner` list of `(x, y)` points. `cortexlocal_tracking/cortexlocal_project.py` reads it and writes contours back into it, leaving its other fields as they are. Laid over the scan it was drawn on, the contours sit on the cortex.
  - Superseded by the answers from the developer, further down. Three things about that file were read from the one example. Each is held in one place in `cortexlocal_project.py`: the points are stored in clicked order and drawn ordered along `x`, `L` is the low-`x` half of the picture, and slice numbers count from 0.
  - A proposed contour that turns back along `x` near its lateral end would be drawn differently by CortexLocal if it orders points along `x`. This is not handled yet.
  - Still to do from this round: use the lines to end the proposals, and a lighter way to choose among the four contours.
- **Lost cortex and verified slices.** Where the cortex of one half is lost, its outer and inner contour are drawn on top of each other, as the lab does. Such a slice saves and propagates without a change to the module, and the proposals beside it are marked for a check. The page has a button that lays one line on the other. A fourth status, `verified`, marks a proposal that a person looked at and accepted unchanged. It is weaker than `drawn`: a verified slice is proposed again, and loses the mark, when a slice beside it is corrected or the scan is proposed again. The page counts the slices of the range that are drawn or verified, for the note on the results.
- **After the meeting with the lab.** A brain can lie tilted in the picture, so the two guide lines carry an angle and turn together about their crossing, by at most 45 degrees to either side. The angle holds for the scan and a slice can have its own. The page reads the animal and the day of a scan from its file name, as in `236_Day7`, shows them above the picture and lists the scans of one animal together and in time. The files carry no calendar date. A name of another kind is shown as it is. What `236_day1-2` means is not known. Carrying contours from one day of an animal to another is not built.
- **Answers from the developer of CortexLocal, December 2026.** The two tools stay separate for now and exchange the project file. CortexLocal is not in a git repository yet. The developer sent its source, and these points replace the earlier guesses about the file. Slice numbers in the file count from 1. Points are voxels of the displayed view, counted from 0. `L` and `R` are sides of the displayed picture. A project marked `curve_order: path_v1` lists its points along the path, also where `x` turns back, and a project without the marker is ordered along `x` once on loading. The module reads both, writes the path order with the marker, gives the written project a new name so that the original is kept, and drops the manual profile corrections of every side of a slice whose contours changed. A view flipped along `x` or `y` is converted. A view along another axis or with swapped axes is refused, because the module works on slices along axis 2. A project written by the module was measured by CortexLocal's own code without an error. All of this is in `cortexlocal_tracking/cortexlocal_project.py`. The licence and ownership of shared code are for CIC biomaGUNE to settle.
- **Handing the page to the lab.** The lab runs the page on its own Windows computers, without Docker: `Install.cmd` makes a virtual environment and `Start.cmd` runs `python -m cortexlocal_demo`, which serves this computer only, without a password, and reads scans from a `scans` folder. `GUIDE.md` is the guide for the lab. The page shows slice numbers counted from 1, as CortexLocal does, while the code and the module's own contour file keep indices from 0. When a project is opened on a scan file whose bytes differ from the one it was saved on, the page says so and reads it anyway. The two `.cmd` files have not been run on Windows. Drawing is done on the page, not in CortexLocal: for a scan drawn on the page only, the download is a new CortexLocal project tied to the scan file by its SHA-256, with the settings CortexLocal gives a new image. They are named in `cortexlocal_project.py`. CortexLocal's own check and measuring code accepted such a project.
- **First run at the lab, December 2026.** The two Windows scripts worked on the lab's computer. Two problems were reported. On a large screen the controls were tiny beside the picture, because their size was fixed: the text and the side panel now grow with the window and the picture is fitted to its height as well. A scan placed in the scans folder was not offered, for a reason that was not seen: the page now looks in the folder again each time the scans are listed, has a button for it, and names the folder while it finds no scan there.

## Background

CortexLocal is a browser-based Python tool from the Magnetic Resonance Imaging Lab of CIC biomaGUNE. It quantifies the cortex of mice after controlled cortical impact (CCI), a model of traumatic brain injury.

On each slice of a multi-slice NIfTI volume the user draws an outer and an inner cortical contour for each hemisphere. CortexLocal holds each contour as a piecewise cubic Hermite (PCHIP) curve, measures the apparent thickness along profiles normal to the boundaries, averages the MRI signal over the central 20 to 80% of each profile, and shows flattened maps of thickness and signal.

Today the contours are drawn on every slice, or copied from another slice and adjusted. This module removes most of that drawing.

### Why contours and not masks

The measures need two ordered, open boundaries per hemisphere. Profiles run from one boundary to the other, and the flattened map depends on the position along the boundary. A filled mask loses the end points and the correspondence between points on neighbouring slices, so the module works on contours from start to finish.

## What exists already

| Item | Where | State |
| --- | --- | --- |
| CortexLocal | Not in this folder | Interface, drawing, thickness and signal measures exist. Its code and its contour file format have not been seen. |
| Prototype | https://github.com/jezabel-garcia/cerebriq | A notebook prototype that segments each slice by intensity and matches blobs between slices. This module replaces that approach. |
| Toy scan | In the prototype, under `data/raw/BIDS/sub-M295/ses-01/anat/` | One mouse, three resolutions, Bruker T2 TurboRARE. |
| Documents | `../docs/` | Literature review and one-page spec for the lab. Background only. |

### The prototype in one table

| File | What it does | Use here |
| --- | --- | --- |
| `src/nifti_analyzer.py` | Loads NIfTI files with nibabel and plots slices | Reuse the loading pattern |
| `src/nifti_viewer.py` | Slice viewer built on ipywidgets | Reference for a notebook demo |
| `src/nifti_segmentation.py` | Thresholds, region growing and watershed per slice | Not used |
| `src/nifti_tracking.py` | `SliceStructureTracker`: segments each slice again and matches components | Replaced. Its saved run followed the structure over 2 of 36 slices. |
| `notebooks/01` to `05` | Exploration, viewer and tests | The notebooks point at `sub-M294`, whereas the repository ships `sub-M295` |
| `environment/scripts/` | Docker workflow on `jupyter/scipy-notebook` with nibabel and nilearn added | One candidate environment |

The `.gitignore` of the prototype excludes `data/`, although the toy scan is committed.

### The toy scan

| Scan | Array shape | Voxel size in mm |
| --- | --- | --- |
| `acq-T2high` | 240 × 192 × 36 | 0.1 × 0.1 × 0.6 |
| `acq-T2mid` | 160 × 128 × 24 | 0.15 × 0.15 × 0.6 |
| `acq-T2low` | 80 × 64 × 24 | 0.3 × 0.3 × 0.6 |

The slices are the third array axis. On the high-resolution scan a slice is six times thicker than a pixel is wide, so neighbouring slices differ markedly. By eye, the cerebrum occupies roughly slices 12 to 23 of that scan.

## Points still being agreed with the lab

The one-page spec in `../docs/` puts six points to the neuroscientist. Until the answers arrive, build against the working defaults below and keep each one adjustable.

| Point | Working default | What may change |
| --- | --- | --- |
| Contours | Four per slice: outer and inner boundary for each hemisphere. Each runs from a medial start to a lateral end. | The landmarks that fix the two ends. The midline and the rhinal fissure are proposed. |
| Key slices | One or two slices are drawn for a scan | The number. It must be a parameter, never a constant in the code. |
| Checking | Each proposed slice is either fine or to check. The user corrects by moving control points, and a corrected slice becomes a key slice. | Whether unchecked slices count in the results |
| Lesion | The user marks the slices that contain the lesion. There the module keeps the interpolated shape, makes no image-based adjustment and always asks for a check. | Where the contours go when cortex is lost. With one or two drawn slices, whether the image may still be used there is a question for the lab. |
| Accuracy | A proposal is good enough when it is as close to the user's contour as a second person's drawing of the same slice would be | The number. The lab's annotated slices for about 15 mice can supply it, by two people if possible. |
| Results | The maps stay as they are. Values from unchecked slices carry a mark. | Nothing in this module beyond reporting a status for every slice |

## Data model

### Coordinates

A volume loads as an array `vol[i, j, k]`, and slice `k` is `vol[:, :, k]`. A contour point is `(x, y)` in voxel units, as floats, with `x` along array axis 0 and `y` along array axis 1. Run every image operation on `vol[:, :, k]` itself, where row and column are `x` and `y`. Transpose only for display.

The prototype plots `vol[:, :, k].T` with `origin="lower"`. On the toy scan `origin="upper"` puts the dorsal side at the top, which is how the mock-up shows it. Coordinates are array indices and do not depend on the display.

Distances are reported in millimetres, using the in-plane voxel size from the NIfTI header.

### Objects

| Object | Content |
| --- | --- |
| Contour | Ordered control points, shape `(n, 2)` with `n` of at least 2, from the medial start to the lateral end |
| Slice record | Four contours keyed by side and boundary, a status, and the reasons for a check |
| Contour set | Slice records by slice index, the lesion slices, and the shape and voxel size of the volume |

- **Side** is `image_left` or `image_right` for now. Which image side is the animal's left has not been confirmed.
- **Boundary** is `outer` or `inner`.
- **Status** is `drawn`, `proposed` or `to_check`.

### File format

Use a small JSON file until the format of CortexLocal is known. `examples/illustrative_contours_M295_T2high_slice18.json` shows it. The control points in that file were placed by eye for the mock-up. They are not an anatomical annotation, and they serve only to give the code something to run on.

## Method

### A. From control points to a curve

Build the curve with `scipy.interpolate.PchipInterpolator` through the control points, with the cumulative chord length as the parameter. Reject repeated control points with a clear error, because the parameter must increase strictly. The parameter used by CortexLocal itself is not known and has to be confirmed.

### B. Resample by arc length

Evaluate the curve densely, accumulate its length in millimetres, and take `N` points at equal fractions of the total length (default `N = 101`). Point `n` on one slice then corresponds to point `n` on any other slice, which is what interpolation, the flattened map and the distance measures all rely on. This holds only when both ends of every contour sit on the same landmarks.

### C. Interpolate between key slices

This is the baseline. With one or two drawn slices it is not enough by itself, and section H does the main work.

For one contour, the key slices are the slices where it is `drawn`. For a slice `k` between two neighbouring key slices `k0` and `k1`, each resampled point is the weighted mean of its counterparts:

```
t = (k - k0) / (k1 - k0)
P_k = (1 - t) * P_k0 + t * P_k1
```

The four contours of a slice interpolate independently. Slices beyond the first or last key slice receive a copy of the nearest key contour and are marked for a check. Version 1 does not extrapolate.

### D. Return control points

The user edits control points, not 101 samples. Place `K` control points at equal fractions of the length, where `K` starts as the larger control-point count of the two key contours. Rebuild the curve through them and measure its largest distance from the resampled points. While that distance exceeds the tolerance (default half a voxel), add two control points and try again, up to a cap.

### E. Decide which slices to check

A proposed slice is marked `to_check` when any rule below fires. Store the reason codes with the slice so that the interface can show why.

| Reason code | Rule | Default |
| --- | --- | --- |
| `outside_key_range` | The slice lies beyond the first or last key slice | Always |
| `lesion` | The user marked the slice as lesion | Always |
| `crossing` | Inner and outer contour cross, or come closer than a floor | One voxel |
| `large_gap` | The nearest key slice is too far away | More than 4 slices. It was 2 when one slice in three was drawn. |
| `poor_local_fit` | The key slices nearby are poorly predicted from their own neighbours | See below |
| `carry_disagreement` | The contours carried from the drawn slice on either side lie too far apart | Mean distance above 0.2 mm |

**The local fit.** For every key slice with a key slice on both sides, predict its contours from those two neighbours and measure the mean distance to what was drawn. That distance is the interpolation error at about twice the local spacing. The error of linear interpolation grows roughly with the square of the spacing, so a quarter of that distance estimates the error of the proposals next to that key slice. Mark those proposals when the estimate exceeds the tolerance (default 0.1 mm, which is one voxel on the high-resolution scan and about a tenth of the cortical thickness).

This rule is a design proposal, not a published result. Every threshold here is a placeholder until the distance between two raters is known. Keep the rules in one small module so that they can be replaced.

### F. Corrections

When the user edits a proposed slice it becomes `drawn`. Propagate again over the two intervals on either side of it and nowhere else. A drawn slice is never changed by the module.

### G. Lesion slices

On slices marked as lesion the module trusts the shape and not the image. It applies interpolation only, and the status is always `to_check`.

### H. Carry the contour with the image

This is the core of the method when one or two slices are drawn. It is still unproven: slices are 0.5 to 0.6 mm apart against pixels of 0.08 to 0.1 mm, so neighbouring slices differ markedly and the carried contour will drift. Its worth is shown by the experiment, against the baseline of section C. Whether it may run on lesion slices is a question for the lab, and until the answer arrives it does not.

- **Carry.** `skimage.registration.optical_flow_tvl1` or `optical_flow_ilk` gives a 2D displacement field between two neighbouring slices. Move the resampled points with it, one slice at a time, outwards from each drawn slice.
- **Blend.** Between two drawn slices, carry from both and blend the two results by distance, so that the proposal agrees with each drawing at its own slice.
- **Edge fit.** `skimage.segmentation.active_contour` with `boundary_condition="fixed"` moves an open contour towards image edges and keeps both ends in place. Use small steps and few iterations so that the result stays close to the carried shape.
- **Drift.** The distance carried from the nearest drawn slice, and the disagreement between the forward and the backward result, are reasons for a check. They are the rules `large_gap` and `carry_disagreement` of section E.
- **State after increment 3.** Carry and blend are built. On the phantom they bring the mean error from 0.3 to 0.4 mm down to about 0.01 mm, which left the edge fit nothing to improve, so it is not built. On the toy scan, carried from the one illustrative slice, the outer boundary stays plausible across the cerebrum and the inner boundary drifts after a few slices. The edge fit is the first thing to try once annotated slices can measure it.
- **State after increment 4.** A correction proposes again between the two neighbouring drawn slices only. On the phantom, carry needs no correction outside lesion slices and one correction when a lesion stretch is present, against three or four for interpolation. A correction rebuilds the motion fields and so takes a few seconds on a full scan.

## Build order

Work through the increments in order. Each ends with a report and a pause.

| Increment | Build | Done when |
| --- | --- | --- |
| 0. Set-up | Package skeleton, `pyproject.toml` with `ruff` and `pytest`, a NIfTI loader that returns the array and the voxel size, a helper that plots a slice with contours on top | The toy scan loads, and slice 18 of the high-resolution scan is plotted with the dorsal side up and the illustrative contours on it |
| 1. Contours | Data classes, JSON reading and writing, the PCHIP curve, resampling by arc length, the distance measures | Resampled points are equally spaced in millimetres, a file survives a round trip, and the distance between a curve and its shifted copy equals the shift |
| 2. Phantom | A synthetic volume with a curved band whose two boundaries are known on every slice, with noise, an optional thin spot, and contrast that the carry step can follow from slice to slice | The generator has tests and a plot |
| 3. Propagation | Interpolation between key slices as the baseline, then carry, blend and edge fit from one or two drawn slices, control points for editing, statuses and reasons | Interpolation is exact for a translation and for a uniform scaling that are linear along the stack, the carried contour beats the baseline on the phantom with one and with two drawn slices, and each rule in section E has a test that triggers it |
| 4. Correction loop and experiment | Re-propagation after an edit, and the leave-out experiment as a script | An edit changes only the two intervals beside it, and the script reports, on the phantom, the error against distance from the nearest drawn slice for 1, 2 and 3 drawn slices, and the number of corrections needed to bring every slice within the tolerance |
| 5. Review | Nothing new | The user has seen the results. Image-based refinement and the link to CortexLocal are planned only after this point. |

A suggested layout, to adapt if the work continues inside the prototype repository:

```
src/cortexlocal_tracking/
    contours.py     data classes, curve, resampling
    io.py           NIfTI loading, JSON contour files
    metrics.py      distances between contours
    phantom.py      synthetic volume and its true contours
    propagate.py    interpolation, control points, corrections
    checks.py       rules that decide which slices to check
tests/
examples/
```

## Measures and tests

### Distances between two contours

Report every distance in millimetres, for the inner and the outer boundary separately.

- **Symmetric mean distance.** For each resampled point of one contour, the distance to the nearest point of the other polyline, averaged over both directions.
- **95th percentile distance.** The same distances, summarised by their 95th percentile.
- **Distance at equal position.** The distance between points at the same fraction of the length. It matters because the flattened map depends on the position along the boundary.

### The leave-out experiment

Take a stack in which every slice is drawn. Keep one, two or three slices as drawn, propagate, and measure the distances on the slices left out. Report the error against the distance from the nearest drawn slice, for slices with and without lesion, and for the baseline and the carried contour side by side. Then simulate the correction loop: replace the worst slice by its true contour, propagate again, and count the corrections needed. This experiment says how many slices a person has to draw, and it is the test that every method has to pass.

Until the lab's annotated slices arrive, run it on the phantom. No pass or fail threshold applies yet: report the numbers.

### The phantom

The phantom needs boundaries that are known exactly on every slice and that change smoothly along the stack. A curved band between two open curves is enough. Give it the shape and voxel size of the high-resolution toy scan, add noise, and allow a stretch of slices where the band thins, as a stand-in for the lesion.

## Out of scope for version 1

- Finding the lesion automatically
- Any trained model, including the ones surveyed in the literature review
- Following the same animal across time points
- Changes to the thickness or signal measures
- A graphical interface. CortexLocal has its own, and a notebook demo is enough here.

## Open questions for the user

These were asked before increment 0. The answers are in the section on decisions so far. Still open: the three unconfirmed points about the CortexLocal project file, listed under the second round of answers, and the format of the annotated slices.

1. Where is the CortexLocal code, and how does it store contours: file format, coordinate convention and curve parameter?
2. Should the work continue inside the prototype repository, or start as a new package in this folder?
3. Which environment should the code run in: the Docker image of the prototype, or a local virtual environment?
4. Which side of the image is the animal's left?
5. Do stacks drawn in full exist yet for the leave-out experiment, and in which format?
6. Have answers arrived from the lab on any of the six points?
