# Method: two-sided contour carry

This note describes the method of the slice-tracking module in a form that can be reused in a report. The method is called two-sided contour carry. The design reasoning is in `BRIEF.md`, and the survey of related work is the literature review in the lab's documents.

## In one paragraph

A person draws the inner and outer boundary of the cortex of each hemisphere on one or a few key slices, as four open contours. Each contour is resampled to a fixed number of points at equal fractions of its length, so that a point has a counterpart on every slice. The motion of the image between neighbouring slices is estimated by optical flow, and the points are carried with it, one slice at a time, outwards from every key slice. Between two key slices the contour is carried from both and the two results are blended by distance. Rules then mark the proposals that a person should check, and each correction becomes a new key slice.

## Where it comes from

The method is a combination, made for this project, of published building blocks. It is not taken as a whole from one paper.

| Part | Source |
| --- | --- |
| Curve through the control points | Monotone piecewise cubic interpolation (PCHIP), Fritsch and Carlson 1980, as implemented in SciPy |
| Motion between neighbouring slices | TV-L1 optical flow, Zach, Pock and Bischof 2007, as implemented in scikit-image |
| Carrying an annotation from slice to slice with a displacement field | The family of slice propagation methods, such as Sli2Vol (Yeung et al. 2021) and Vol2Flow (Bitarafan et al. 2022), which do this for masks with learned correspondences |
| Blending the results from two annotated slices | A design rule drawn from the finding that error grows with distance from the annotated slice (Nihalaani et al. 2024) |
| Interpolation of shapes between key slices, the baseline | The idea behind tools such as ITK morphological contour interpolation (Zukić et al. 2016), applied here to matched contour points |

What is specific to this project:

- **Contours, not masks.** The published propagation methods return filled regions. This method carries paired open contours and keeps the correspondence between their points from slice to slice.
- **No training and no GPU.** The motion comes from classical optical flow, so the method runs on a laptop and needs no annotated data to start.
- **Two-sided carry with a disagreement measure.** The distance between the contours carried from the two sides is used as a sign of drift.
- **A correction loop.** An accepted or corrected slice becomes a key slice, and only the stretch between its neighbouring key slices is computed again.

## Steps

1. **Curve.** A PCHIP curve is built through the control points of each contour, with the cumulative chord length as its parameter.
2. **Matched points.** The curve is sampled at 101 points at equal fractions of its length in millimetres. Point `n` on one slice corresponds to point `n` on every other slice.
3. **Image preparation.** The slices are cropped to a box around the drawn contours with a margin of 30 voxels, scaled to a common intensity range between the 1st and 99.5th percentile, and smoothed with a Gaussian of one voxel.
4. **Motion.** For each pair of neighbouring slices, TV-L1 optical flow gives a displacement for every pixel (attachment 15, tightness 0.3).
5. **Carry.** Each point is moved by the displacement at its position. After each step the points are spread again at equal fractions of the length, because the flow says nothing reliable about motion along the contour.
6. **Blend.** For a slice `k` between key slices `k0` and `k1`, the two carried contours are combined point by point with the weight `t = (k - k0) / (k1 - k0)`. Beyond the first or last key slice the contour is carried from one side only.
7. **Lesion slices.** On slices marked as lesion the image is not used. The carry stops before them, and their contours are interpolated between the key slices from the shapes alone.
8. **Control points.** The 101 points are reduced to a few control points that reproduce the curve within a tolerance, so that a person can correct a proposal by moving a few points.
9. **Checks.** A proposal is marked for a check when it lies outside the key range, is a lesion slice, has inner and outer contours closer than one voxel, lies more than four slices from a key slice, has a poor local fit, or shows a carry disagreement above 0.2 mm.
10. **Correction.** A corrected slice becomes a key slice. The proposals between its two neighbouring key slices are computed again and no others.

## State of the evidence

- **Phantom.** On a synthetic phantom with known boundaries, the carry brings the mean error down from 0.3 to 0.4 mm for shape interpolation to about 0.01 mm.
- **Real scans.** The accuracy is not yet measured. The lab's first trial found that every proposal needed two or three points corrected, mostly on the outer contour, and that this was faster than drawing from scratch.
- **Working defaults.** Every threshold and setting above is a working default. None has been tuned on annotated scans.
- **Not built.** A fit of the carried contour to the local image edge is designed and not built.

## References

The entries below should be checked against the publications before they are used in a report.

- Fritsch FN, Carlson RE. Monotone piecewise cubic interpolation. SIAM Journal on Numerical Analysis 17 (1980).
- Zach C, Pock T, Bischof H. A duality based approach for realtime TV-L1 optical flow. Pattern Recognition, DAGM Symposium (2007).
- Virtanen P et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods 17 (2020).
- van der Walt S et al. scikit-image: image processing in Python. PeerJ 2 (2014).
- Zukić D et al. ND morphological contour interpolation. The Insight Journal (2016).
- Yeung PH, Namburete AIL, Xie W. Sli2Vol: annotate a 3D volume from a single slice with self-supervised learning. MICCAI (2021).
- Bitarafan A et al. Vol2Flow: segment 3D volumes using a sequence of registration flows. MICCAI (2022).
- Nihalaani R et al. Estimation and analysis of slice propagation uncertainty in 3D anatomy segmentation. arXiv:2403.12290 (2024).
