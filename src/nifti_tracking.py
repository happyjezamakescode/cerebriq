"""
nifti_tracking.py

Slice-to-slice structure tracking for 2D anatomical NIfTI slices.
Given a segmented target component on one slice, this module searches
neighboring slices for the most likely continuation of that structure
using centroid distance, bounding-box overlap, mask overlap, and area
and intensity similarity as a combined matching score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import binary_dilation
from skimage.color import label2rgb
from skimage.morphology import disk


class SliceStructureTracker:
    def __init__(
        self,
        volume,
        axis=2,
        segmenter_class=None,
        segmenter_kwargs=None,
        weight_centroid=0.30,
        weight_bbox_overlap=0.15,
        weight_mask_overlap=0.25,
        weight_area=0.10,
        weight_intensity=0.05,
        weight_shape=0.15,
        max_centroid_distance=25.0,
        min_match_score=0.45,
        neighborhood_dilation=12,
        max_area_growth=1.6,
    ):
        if segmenter_class is None:
            raise ValueError("segmenter_class must be provided, e.g. ThresholdSegmenter")

        self.volume = np.asarray(volume)
        self.axis = axis
        self.segmenter_class = segmenter_class
        self.segmenter_kwargs = segmenter_kwargs or {}

        self.weight_centroid = weight_centroid
        self.weight_bbox_overlap = weight_bbox_overlap
        self.weight_mask_overlap = weight_mask_overlap
        self.weight_area = weight_area
        self.weight_intensity = weight_intensity
        self.weight_shape = weight_shape
        self.max_centroid_distance = max_centroid_distance
        self.min_match_score = min_match_score
        self.neighborhood_dilation = neighborhood_dilation
        self.max_area_growth = max_area_growth

        self.history = {}
        self.start_slice = None

    def _get_slice(self, slice_index):
        return np.take(self.volume, slice_index, axis=self.axis).T

    def _segment_slice(self, slice_index):
        slice2d = self._get_slice(slice_index)
        segmenter = self.segmenter_class(slice2d)
        components = segmenter.segment(**self.segmenter_kwargs)
        return segmenter, components

    def _component_mask(self, segmenter, label_id):
        return segmenter.select_component(label_id)

    def initialize(self, slice_index, component_id, segmenter=None, components=None):
        if segmenter is None or components is None:
            segmenter, components = self._segment_slice(slice_index)

        row = components.loc[components["label"] == component_id]
        if row.empty:
            raise ValueError(f"component_id {component_id} not found on slice {slice_index}")
        row = row.iloc[0]

        mask = self._component_mask(segmenter, component_id)

        record = {
            "slice_index": slice_index,
            "label": component_id,
            "area": float(row["area"]),
            "centroid": (float(row["centroid-0"]), float(row["centroid-1"])),
            "bbox": (
                int(row["bbox-0"]), int(row["bbox-1"]),
                int(row["bbox-2"]), int(row["bbox-3"]),
            ),
            "mean_intensity": float(row["mean_intensity"]),
            "eccentricity": float(row.get("eccentricity", 0.0)),
            "solidity": float(row.get("solidity", 1.0)),
            "mask": mask,
            "score": 1.0,
            "matched": True,
        }

        self.start_slice = slice_index
        self.history = {slice_index: record}
        return record

    def score_candidate(self, prev_component, candidate_component):
        prev_centroid = np.array(prev_component["centroid"])
        cand_centroid = np.array(candidate_component["centroid"])
        centroid_distance = float(np.linalg.norm(prev_centroid - cand_centroid))
        centroid_score = max(0.0, 1.0 - centroid_distance / self.max_centroid_distance)

        prev_bbox = prev_component["bbox"]
        cand_bbox = candidate_component["bbox"]
        bbox_overlap = self._bbox_iou(prev_bbox, cand_bbox)

        mask_overlap = self._mask_iou(prev_component["mask"], candidate_component["mask"])

        prev_area = prev_component["area"]
        cand_area = candidate_component["area"]

        # Hard penalty: candidate ballooned far beyond plausible slice-to-slice growth.
        # This is what catches leaks into neighboring bright structures (e.g. petrous bone).
        area_ratio = cand_area / max(prev_area, 1.0)
        if area_ratio > self.max_area_growth:
            area_score = 0.0
        else:
            area_score = 1.0 - abs(prev_area - cand_area) / max(prev_area, cand_area, 1.0)
            area_score = max(0.0, area_score)

        prev_intensity = prev_component["mean_intensity"]
        cand_intensity = candidate_component["mean_intensity"]
        intensity_score = 1.0 - abs(prev_intensity - cand_intensity)
        intensity_score = max(0.0, intensity_score)

        # Shape continuity: a leak into an adjacent structure usually looks more
        # elongated/less solid ("appendage" shape) than a clean continuation.
        prev_ecc = prev_component.get("eccentricity", 0.0)
        cand_ecc = candidate_component.get("eccentricity", 0.0)
        prev_sol = prev_component.get("solidity", 1.0)
        cand_sol = candidate_component.get("solidity", 1.0)
        eccentricity_score = max(0.0, 1.0 - abs(prev_ecc - cand_ecc))
        solidity_score = max(0.0, 1.0 - abs(prev_sol - cand_sol))
        shape_score = 0.5 * eccentricity_score + 0.5 * solidity_score

        total_score = (
            self.weight_centroid * centroid_score
            + self.weight_bbox_overlap * bbox_overlap
            + self.weight_mask_overlap * mask_overlap
            + self.weight_area * area_score
            + self.weight_intensity * intensity_score
            + self.weight_shape * shape_score
        )

        details = {
            "centroid_distance": centroid_distance,
            "centroid_score": centroid_score,
            "bbox_overlap": bbox_overlap,
            "mask_overlap": mask_overlap,
            "area_score": area_score,
            "area_ratio": area_ratio,
            "intensity_score": intensity_score,
            "shape_score": shape_score,
            "total_score": total_score,
        }
        return total_score, details

    @staticmethod
    def _bbox_iou(bbox_a, bbox_b):
        r0a, c0a, r1a, c1a = bbox_a
        r0b, c0b, r1b, c1b = bbox_b

        inter_r0 = max(r0a, r0b)
        inter_c0 = max(c0a, c0b)
        inter_r1 = min(r1a, r1b)
        inter_c1 = min(c1a, c1b)

        if inter_r1 <= inter_r0 or inter_c1 <= inter_c0:
            return 0.0

        inter_area = (inter_r1 - inter_r0) * (inter_c1 - inter_c0)
        area_a = (r1a - r0a) * (c1a - c0a)
        area_b = (r1b - r0b) * (c1b - c0b)
        union = area_a + area_b - inter_area
        return float(inter_area / union) if union > 0 else 0.0

    @staticmethod
    def _mask_iou(mask_a, mask_b):
        if mask_a.shape != mask_b.shape:
            return 0.0
        intersection = np.logical_and(mask_a, mask_b).sum()
        union = np.logical_or(mask_a, mask_b).sum()
        return float(intersection / union) if union > 0 else 0.0

    def _find_best_candidate(self, prev_component, slice_index):
        segmenter, components = self._segment_slice(slice_index)
        if components.empty:
            return None, None, segmenter

        # Restrict candidates to components that actually intersect a dilated
        # version of the previous mask. This is the key fix for tracking leaking
        # into distant bright structures (e.g. petrous bone, skull marrow) that
        # happen to score well on centroid/area alone.
        prev_mask = prev_component.get("mask")
        neighborhood = None
        if prev_mask is not None and self.neighborhood_dilation > 0:
            neighborhood = binary_dilation(prev_mask, structure=disk(self.neighborhood_dilation))

        best_score = -1.0
        best_record = None
        best_details = None

        for _, row in components.iterrows():
            label_id = int(row["label"])
            mask = self._component_mask(segmenter, label_id)

            if neighborhood is not None and not np.logical_and(mask, neighborhood).any():
                continue

            candidate = {
                "slice_index": slice_index,
                "label": label_id,
                "area": float(row["area"]),
                "centroid": (float(row["centroid-0"]), float(row["centroid-1"])),
                "bbox": (
                    int(row["bbox-0"]), int(row["bbox-1"]),
                    int(row["bbox-2"]), int(row["bbox-3"]),
                ),
                "mean_intensity": float(row["mean_intensity"]),
                "eccentricity": float(row.get("eccentricity", 0.0)),
                "solidity": float(row.get("solidity", 1.0)),
                "mask": mask,
            }
            score, details = self.score_candidate(prev_component, candidate)
            if score > best_score:
                best_score = score
                best_record = candidate
                best_details = details

        return best_record, best_details, segmenter

    def _track_direction(self, step):
        if self.start_slice is None:
            raise RuntimeError("Call initialize() before tracking")

        current_slice = self.start_slice
        prev_component = self.history[current_slice]

        while True:
            next_slice = current_slice + step
            if next_slice < 0 or next_slice >= self.volume.shape[self.axis]:
                break

            candidate, details, _segmenter = self._find_best_candidate(prev_component, next_slice)
            if candidate is None:
                break

            score = details["total_score"]
            matched = score >= self.min_match_score

            record = dict(candidate)
            record["score"] = score
            record["matched"] = matched
            record.update({f"match_{k}": v for k, v in details.items()})

            self.history[next_slice] = record

            if not matched:
                break

            prev_component = record
            current_slice = next_slice

    def track_forward(self):
        self._track_direction(step=1)
        return self.to_dataframe()

    def track_backward(self):
        self._track_direction(step=-1)
        return self.to_dataframe()

    def track_range(self, start=None, stop=None):
        if start is not None and start != self.start_slice:
            raise ValueError("track_range currently expects start to match the initialized slice")
        self.track_backward()
        self.track_forward()
        return self.to_dataframe()

    def to_dataframe(self):
        if not self.history:
            return pd.DataFrame()

        rows = []
        for slice_index in sorted(self.history.keys()):
            record = self.history[slice_index]
            row = {k: v for k, v in record.items() if k != "mask"}
            rows.append(row)

        df = pd.DataFrame(rows).sort_values("slice_index").reset_index(drop=True)
        return df

    def get_mask(self, slice_index):
        record = self.history.get(slice_index)
        if record is None:
            return None
        return record["mask"]

    def plot_track_overlay(self, slice_indices=None, ncols=6, figsize_per_panel=3.0):
        if not self.history:
            raise RuntimeError("No tracking history yet, call initialize() and track methods first")

        if slice_indices is None:
            slice_indices = sorted(self.history.keys())

        n = len(slice_indices)
        ncols = min(ncols, n) if n > 0 else 1
        nrows = int(np.ceil(n / ncols)) if n > 0 else 1

        fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_per_panel * ncols, figsize_per_panel * nrows))
        axes = np.atleast_1d(axes).ravel()

        for ax, slice_index in zip(axes, slice_indices):
            record = self.history[slice_index]
            slice2d = self._get_slice(slice_index)
            mask = record["mask"]

            ax.imshow(slice2d, cmap="gray", origin="lower")
            ax.imshow(mask, cmap="autumn", alpha=0.4, origin="lower")

            status = "seed" if slice_index == self.start_slice else ("ok" if record["matched"] else "lost")
            ax.set_title(f"slice {slice_index} | {status} | score={record['score']:.2f}", fontsize=9)
            ax.axis("off")

        for ax in axes[len(slice_indices):]:
            ax.axis("off")

        plt.tight_layout()
        plt.show()

    def plot_score_curve(self, figsize=(8, 4)):
        df = self.to_dataframe()
        if df.empty:
            raise RuntimeError("No tracking history yet")

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(df["slice_index"], df["score"], marker="o")
        ax.axhline(self.min_match_score, color="red", linestyle="--", linewidth=1, label="min_match_score")
        ax.axvline(self.start_slice, color="gray", linestyle=":", linewidth=1, label="seed slice")
        ax.set_xlabel("Slice index")
        ax.set_ylabel("Match score")
        ax.set_title("Tracking confidence across slices")
        ax.legend()
        plt.tight_layout()
        plt.show()
