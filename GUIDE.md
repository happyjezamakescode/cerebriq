# Slice tracking for CortexLocal: guide for the lab

You draw the cortical borders on one or a few slices on the page of this tool. It proposes the borders on the other slices, you check and correct them, and CortexLocal then measures thickness and intensity as usual.

The two programs stay separate. This tool hands CortexLocal one file: a CortexLocal project that holds the borders.

| Step | Where | What you do |
| --- | --- | --- |
| 1 | Slice tracking | Open the scan and draw one or a few slices |
| 2 | Slice tracking | Propose the other slices, check and correct them |
| 3 | Slice tracking | Download the result as a CortexLocal project |
| 4 | CortexLocal | Open the scan, then the project, review and export the measurements |

Everything runs on your computer. No scan or drawing leaves it.

## Install, once

You need Windows with Python 3.10 or later, as for CortexLocal.

1. Extract the ZIP into a folder you can write to.
2. Double-click `Install.cmd`. It creates a `.venv` folder beside it and downloads the Python packages, which takes a few minutes.

On macOS or Linux, run this in the extracted folder instead:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --editable ".[page]"
```

## Start

1. Copy the NIfTI files you want to work on into the `scans` folder beside `Start.cmd`. The folder is created at the first start if it is missing.
2. Double-click `Start.cmd`. A console window opens and the page appears in your browser at `http://127.0.0.1:8010`.
3. Keep the console window open while you work. Close it, or press Ctrl+C in it, to stop.
4. A scan copied into the folder later appears after **Look for new scans**, at the top of the page. No restart is needed.

On macOS or Linux, start with `.venv/bin/python -m cortexlocal_demo`.

Three points about the scans:

- **Use the same file here and in CortexLocal.** CortexLocal ties a project to the exact scan file, so it must later open the very file that lies in the `scans` folder.
- **Keep the ending `.nii` or `.nii.gz`.** CortexLocal cannot open a scan file without it.
- **Name the file after the animal and the day**, such as `237_Day1.nii.gz`. The page then shows "Animal 237, day 1" and lists the days of one animal together.

To read scans from another folder, start from a console with `Start.cmd --scans D:\my\scans`.

## Step 1: draw one or a few slices

1. Pick the scan in the list at the top of the page and go to a slice where the cortex is clear. The arrow keys move through the slices, which are numbered from 1 as in CortexLocal.
2. Place the two guide lines first. The next section explains them.
3. Draw the four borders of the slice, one after the other. Each is an open line that starts at the midline and runs outwards:

| Button | Key | Border |
| --- | --- | --- |
| Left, outer | 1 | Surface of the brain, left half of the picture |
| Right, outer | 2 | Surface of the brain, right half of the picture |
| Left, inner | 3 | Deep side of the cortex, left half |
| Right, inner | 4 | Deep side of the cortex, right half |

4. For each border, click first at the midline and then along the border outwards, to the lower margin. A handful of points is enough: the line through them is smooth. Choose **Done, next contour** to move on.
5. Choose **Save this slice**.

Left and right are the sides of the picture, as in CortexLocal.

One drawn slice is enough to start. Two slices, one near each end of the stretch you care about, give a better result, because the tool then works towards each of them from the other.

If the page shows a red message while you draw, the border is not one it can use, for example a line traced around the whole cortex or one that runs into the other half. Redraw that border.

## Using the two lines to fit the picture

The page shows two dashed lines at right angles. One is for the midline and the other for the lower margin, the height where your contours end. They help you start and end every contour at the same place on every slice.

- **Move them:** drag the square where the lines cross. Put the crossing on the midline, at the height where the contours should end.
- **Turn them:** if the brain lies tilted, drag the round handle up the midline until the line follows the midline. **Straighten the lines** sets them upright again.
- **Every slice:** the lines show at the same place on every slice of the scan.
- **One slice only:** if the midline shifts on a slice, tick **Move them on this slice only** before dragging. That slice then has its own lines, shown dotted. **Use the lines of the scan here again** undoes this.
- **Hide them** with the **Show the two lines** box.

The lines are a visual aid on this page only. They are saved with your work here, but they are not written into the CortexLocal project and nothing is computed from them.

## Step 2: propose and check

1. Under "Propose the other slices", set the first and the last slice to fill, and choose **Propose contours**. This takes a few seconds.
2. Go through the slices with the arrow keys. Each slice is one of four kinds:

| Kind | Line | Meaning |
| --- | --- | --- |
| Drawn | Thick | Drawn by you. The tool never changes it. |
| Proposed | Thin | Proposed, and no rule asks for a check. |
| To check | Dashed | Proposed, and a rule asks you to look. The reason is listed under "This slice". |
| Verified | Medium | Proposed, and you marked it as looking right. |

### Correcting a proposal

- **Drag a point** to move it.
- **Right-click a point** to remove it.
- **Click on the picture** to add a point. It joins the ringed point, which is the last one you drew or clicked. Click a point first to add one beside it.
- Choose **Save this correction**. The slice becomes a drawn slice, and only the proposals between it and the next drawn slice on each side are computed again.

If a proposal needs no change, choose **Looks right: mark as verified**. The page counts how many slices are drawn or verified, which you can quote with your results.

When the proposals drift, draw or correct one more slice where they look worst and propose again. That helps more than correcting every slice a little.

### Lesion slices

- Tick **This slice contains the lesion** on slices where the picture cannot be trusted, before proposing. The tool then uses the shape of the neighbouring slices there and always marks these slices to check.
- Where the cortex of one side is lost, draw one border and choose **Cortex lost here: lay the other line on this one**. The two borders then lie on top of each other.

## Step 3: save and download the result

Your work is saved in the `drawings` folder after every change, and is there again at the next start. Nothing needs to be saved by hand apart from each slice you draw or correct.

To hand the borders to CortexLocal, choose **Download as CortexLocal project** under "Result". You get a file named after the scan with `_slice_tracking` added, for example `237_Day1_slice_tracking.json`.

- It holds every drawn and proposed slice, including proposals that you did not check.
- It is tied to the scan file in the `scans` folder. CortexLocal will open it only together with that file.
- It starts with the settings CortexLocal gives a new image: thickness measured from the inner border on both sides, no margin at the ends, and no percentage normalisation. Change them in CortexLocal before exporting if you need others.

## Step 4: measure in CortexLocal

1. Start CortexLocal.
2. Choose **Open NIfTI** and open the same scan file that lies in the `scans` folder. This must come first, because CortexLocal checks that the project belongs to the open image.
3. Choose **Open project** and pick the downloaded `..._slice_tracking.json`.
4. Go through the slices. The blue measurement segments show on every slice. Correct any border that needs it, with the usual tools.
5. Set the thickness reference, the margin and the normalisation as you want them.
6. Choose **Export maps and mask**. CortexLocal saves the project under its name, in its own folder in `proyectos`, and writes the thickness and intensity maps and the CSV files there.

The measurements come from CortexLocal alone. The slice tracking only supplies borders.

## Continuing a project that was begun in CortexLocal

If some slices are already drawn in CortexLocal, you can start from them. Under "Result", choose **Open a CortexLocal project** and pick its `project.json`. Its slices become drawn slices on the page, and this replaces what was on the scan before. The download then keeps the settings, the reference lines and, on slices whose borders did not change, the manual measurement segments of that project. The original `project.json` is not touched.

This works for projects drawn with slice axis 2 and without "Swap x/y". "Flip x" and "Flip y" are fine.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| "Run Install.cmd once first" | Double-click `Install.cmd` and wait for it to finish. |
| The page does not open | Open `http://127.0.0.1:8010` yourself. If the port is taken, start with `Start.cmd --port 8011`. |
| The scan is not in the list | The page names the folder it reads, at the top, while it finds no scan there. Copy the `.nii` or `.nii.gz` file into exactly that folder and choose **Look for new scans**. Hover over that button to see the folder at any time. |
| The controls are too small or too large | The page scales with the window. Use Ctrl and + or Ctrl and - in the browser to adjust, and the + and - beside the slice bar for the picture alone. |
| "Only views along axis 2 without swapped axes are understood" | The project was drawn along another slice axis or with swapped axes. Tell us, and we add that view. |
| "lies outside a scan of ..." | The project belongs to another scan. Pick the matching scan in the list. |
| A note that the scan file is not the exact file of the project | The contours were read anyway. Check that they sit on the cortex, and open the result in CortexLocal with the original scan file. |
| "Nothing is drawn on this scan yet" | Draw and save at least one slice before the download. |
| "... is not a scan file" | The phantom is for practice only. A CortexLocal project can be made for scans from the `scans` folder. |
| A red message about a contour while drawing | The page expects each border as an open line from the midline outwards. Redraw that border. |
| CortexLocal says the NIfTI does not match | Open the original scan file in CortexLocal before the project file. |
| CortexLocal reports stale manual segments | Reset the manual segments of that slice and side in CortexLocal. |

## What to keep in mind

- **A proposal is a draft.** The tool moves your borders with the picture from slice to slice. It does not know anatomy. Look at every slice before you measure.
- **Not yet measured on real scans.** How close the proposals come to hand-drawn borders is still being tested. The limits that decide "to check" are provisional.
- **Tilted brains.** The drawing rules assume that each border runs from the midline to the left or to the right of the picture. On a strongly tilted brain the page may refuse a correct border. Tell us if that happens.
- **Two kinds of download.** "Download contour file" gives this tool's own file, in which slices count from 0. Use "Download as CortexLocal project" for CortexLocal.

`METHOD.md` describes how the proposals are made and where the method comes from.
