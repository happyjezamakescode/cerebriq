"""
nifti_segmentation.py

2D anatomical slice segmentation tools for NIfTI-based workflows.
Supports threshold-based segmentation, region growing, edge/gradient maps,
and watershed-based boundary-aware segmentation or component splitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import ndimage as ndi
from skimage.color import label2rgb
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu, sobel, gaussian
from skimage.measure import label, regionprops_table
from skimage.morphology import (
    binary_closing,
    binary_opening,
    remove_small_objects,
    remove_small_holes,
    disk,
)
from skimage.segmentation import watershed, mark_boundaries


class AnatomicalSegmenter:
    def __init__(self, image2d):
        image2d = np.asarray(image2d)
        if image2d.ndim != 2:
            raise ValueError(f"AnatomicalSegmenter expects a 2D image, got shape={image2d.shape}")

        self.original = image2d.astype(np.float32)
        self.normalized = None
        self.binary_mask = None
        self.cleaned_mask = None
        self.labels = None
        self.components = None

    def normalize(self, clip_percent=2.0):
        img = self.original.copy()
        if clip_percent > 0:
            lo = np.percentile(img, clip_percent)
            hi = np.percentile(img, 100 - clip_percent)
        else:
            lo, hi = img.min(), img.max()

        if hi <= lo:
            norm = np.zeros_like(img, dtype=np.float32)
        else:
            img = np.clip(img, lo, hi)
            norm = (img - lo) / (hi - lo)

        self.normalized = norm.astype(np.float32)
        return self.normalized

    def threshold(self, method="percentile", value=85, mode="bright"):
        img = self._require_normalized()

        if method == "percentile":
            thr = np.percentile(img, value)
        elif method == "absolute":
            thr = float(value)
        elif method == "otsu":
            thr = threshold_otsu(img)
        else:
            raise ValueError("method must be one of: percentile, absolute, otsu")

        if mode == "bright":
            mask = img >= thr
        elif mode == "dark":
            mask = img <= thr
        else:
            raise ValueError("mode must be 'bright' or 'dark'")

        self.binary_mask = mask.astype(bool)
        return self.binary_mask

    def clean_mask(
        self,
        mask=None,
        min_size=50,
        min_hole_size=50,
        opening_radius=1,
        closing_radius=2,
    ):
        if mask is None:
            mask = self._require_binary_mask().copy()
        else:
            mask = np.asarray(mask).astype(bool).copy()

        if opening_radius and opening_radius > 0:
            mask = binary_opening(mask, footprint=disk(opening_radius))
        if closing_radius and closing_radius > 0:
            mask = binary_closing(mask, footprint=disk(closing_radius))
        if min_size and min_size > 0:
            mask = remove_small_objects(mask, min_size=min_size)
        if min_hole_size and min_hole_size > 0:
            mask = remove_small_holes(mask, area_threshold=min_hole_size)

        self.cleaned_mask = mask.astype(bool)
        return self.cleaned_mask

    def label_components(self, mask=None, connectivity=2):
        if mask is None:
            mask = self._require_cleaned_mask()
        self.labels = label(mask, connectivity=connectivity)
        return self.labels

    def component_table(self, labels=None, intensity_image=None):
        labels = self.labels if labels is None else labels
        if labels is None:
            raise RuntimeError("Call label_components() first or pass labels explicitly")
        intensity = self._require_normalized() if intensity_image is None else intensity_image

        props = regionprops_table(
            labels,
            intensity_image=intensity,
            properties=(
                "label",
                "area",
                "centroid",
                "bbox",
                "mean_intensity",
                "eccentricity",
                "solidity",
            ),
        )
        df = pd.DataFrame(props)
        if not df.empty:
            df = df.sort_values("area", ascending=False).reset_index(drop=True)
        self.components = df
        return df

    def select_component(self, label_id):
        labels = self._require_labels()
        return labels == label_id

    def largest_component_mask(self):
        df = self.component_table()
        if df.empty:
            return np.zeros_like(self._require_labels(), dtype=bool)
        label_id = int(df.iloc[0]["label"])
        return self.select_component(label_id)

    def gradient_map(self, sigma=1.0):
        img = self._require_normalized()
        smoothed = gaussian(img, sigma=sigma, preserve_range=True)
        return sobel(smoothed)

    def region_grow(self, seed_point, tolerance=0.08, smoothing_sigma=1.0):
        img = self._require_normalized()
        smoothed = gaussian(img, sigma=smoothing_sigma, preserve_range=True) if smoothing_sigma > 0 else img

        row, col = map(int, seed_point)
        if not (0 <= row < smoothed.shape[0] and 0 <= col < smoothed.shape[1]):
            raise ValueError("seed_point is outside the image bounds")

        seed_value = smoothed[row, col]
        mask = np.abs(smoothed - seed_value) <= float(tolerance)
        labeled = ndi.label(mask)[0]
        selected_label = labeled[row, col]
        grown = labeled == selected_label

        self.binary_mask = grown.astype(bool)
        return self.binary_mask

    def watershed_from_gradient(
        self,
        markers=None,
        marker_mask=None,
        sigma=1.0,
        min_distance=10,
        compactness=0.0,
        watershed_line=True,
        marker_source="intensity",
        threshold_abs=None,
        foreground_percentile=None,
    ):
        img = self._require_normalized()
        gradient = self.gradient_map(sigma=sigma)

        if marker_mask is None:
            if foreground_percentile is not None:
                fg_thr = np.percentile(img, foreground_percentile)
                marker_mask = img >= fg_thr
            else:
                marker_mask = np.ones_like(img, dtype=bool)
        else:
            marker_mask = np.asarray(marker_mask).astype(bool)

        if markers is None:
            smoothed_img = gaussian(img, sigma=sigma, preserve_range=True)

            if marker_source == "intensity":
                if threshold_abs is None:
                    threshold_abs = float(np.percentile(smoothed_img, 50))
                coords = peak_local_max(
                    smoothed_img,
                    labels=marker_mask.astype(np.uint8),
                    min_distance=max(1, int(min_distance)),
                    threshold_abs=threshold_abs,
                    exclude_border=False,
                )
            elif marker_source == "distance":
                distance = ndi.distance_transform_edt(marker_mask)
                coords = peak_local_max(
                    distance,
                    labels=marker_mask.astype(np.uint8),
                    min_distance=max(1, int(min_distance)),
                    exclude_border=False,
                )
            else:
                raise ValueError("marker_source must be 'intensity' or 'distance'")

            markers = np.zeros_like(img, dtype=np.int32)
            for idx, (r, c) in enumerate(coords, start=1):
                markers[r, c] = idx
            markers = ndi.label(markers > 0)[0]

        labels_ws = watershed(
            gradient,
            markers=markers,
            mask=marker_mask,
            compactness=compactness,
            watershed_line=watershed_line,
        )
        return labels_ws, gradient, markers

    def split_component_watershed(
        self,
        label_id,
        use_gradient=True,
        sigma=1.0,
        min_distance=8,
        compactness=0.0,
        watershed_line=True,
    ):
        component_mask = self.select_component(label_id)
        if not component_mask.any():
            raise ValueError(f"Component label {label_id} is empty or not present")

        if use_gradient:
            surface = self.gradient_map(sigma=sigma)
        else:
            distance = ndi.distance_transform_edt(component_mask)
            surface = -gaussian(distance, sigma=sigma, preserve_range=True)

        distance = ndi.distance_transform_edt(component_mask)
        coords = peak_local_max(
            distance,
            labels=component_mask.astype(np.uint8),
            min_distance=max(1, int(min_distance)),
            exclude_border=False,
        )
        markers = np.zeros_like(component_mask, dtype=np.int32)
        for idx, (r, c) in enumerate(coords, start=1):
            markers[r, c] = idx
        markers = ndi.label(markers > 0)[0]

        split_labels = watershed(
            surface,
            markers=markers,
            mask=component_mask,
            compactness=compactness,
            watershed_line=watershed_line,
        )
        return split_labels, markers, surface, component_mask

    def plot_summary(self, figsize=(16, 4), alpha=0.35):
        img = self._require_normalized()
        binary = self._require_binary_mask()
        cleaned = self._require_cleaned_mask()
        labels = self._require_labels()

        fig, axes = plt.subplots(1, 4, figsize=figsize)

        axes[0].imshow(img, cmap="gray", origin="lower")
        axes[0].set_title("Normalized")
        axes[0].axis("off")

        axes[1].imshow(binary, cmap="gray", origin="lower")
        axes[1].set_title("Binary mask")
        axes[1].axis("off")

        axes[2].imshow(cleaned, cmap="gray", origin="lower")
        axes[2].set_title("Cleaned mask")
        axes[2].axis("off")

        overlay = label2rgb(labels, image=img, bg_label=0, alpha=alpha)
        axes[3].imshow(overlay, origin="lower")
        axes[3].set_title("Connected components")
        axes[3].axis("off")

        plt.tight_layout()
        plt.show()

    def plot_component_overlay(self, label_id, figsize=(6, 6), alpha=0.35):
        img = self._require_normalized()
        component = self.select_component(label_id)

        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(img, cmap="gray", origin="lower")
        ax.imshow(component, cmap="autumn", origin="lower", alpha=alpha)
        ax.set_title(f"Component {label_id}")
        ax.axis("off")
        plt.tight_layout()
        plt.show()

    def run_pipeline(
        self,
        clip_percent=2.0,
        threshold_method="percentile",
        threshold_value=85,
        threshold_mode="bright",
        min_size=50,
        min_hole_size=50,
        opening_radius=1,
        closing_radius=2,
        connectivity=2,
    ):
        self.normalize(clip_percent=clip_percent)
        self.threshold(method=threshold_method, value=threshold_value, mode=threshold_mode)
        self.clean_mask(
            min_size=min_size,
            min_hole_size=min_hole_size,
            opening_radius=opening_radius,
            closing_radius=closing_radius,
        )
        self.label_components(connectivity=connectivity)
        return self.component_table()

    def _require_normalized(self):
        if self.normalized is None:
            raise RuntimeError("Call normalize() first")
        return self.normalized

    def _require_binary_mask(self):
        if self.binary_mask is None:
            raise RuntimeError("Call threshold() or region_grow() first")
        return self.binary_mask

    def _require_cleaned_mask(self):
        if self.cleaned_mask is None:
            raise RuntimeError("Call clean_mask() first")
        return self.cleaned_mask

    def _require_labels(self):
        if self.labels is None:
            raise RuntimeError("Call label_components() first")
        return self.labels


class ThresholdSegmenter(AnatomicalSegmenter):
    def segment(
        self,
        clip_percent=2.0,
        threshold_method="percentile",
        threshold_value=85,
        threshold_mode="bright",
        min_size=50,
        min_hole_size=50,
        opening_radius=1,
        closing_radius=2,
        connectivity=2,
    ):
        return self.run_pipeline(
            clip_percent=clip_percent,
            threshold_method=threshold_method,
            threshold_value=threshold_value,
            threshold_mode=threshold_mode,
            min_size=min_size,
            min_hole_size=min_hole_size,
            opening_radius=opening_radius,
            closing_radius=closing_radius,
            connectivity=connectivity,
        )


class RegionGrowingSegmenter(AnatomicalSegmenter):
    def segment(
        self,
        clip_percent=2.0,
        seed_point=None,
        tolerance=0.08,
        smoothing_sigma=1.0,
        min_size=50,
        min_hole_size=50,
        opening_radius=1,
        closing_radius=2,
        connectivity=2,
    ):
        if seed_point is None:
            raise ValueError("seed_point must be provided for region growing")
        self.normalize(clip_percent=clip_percent)
        self.region_grow(seed_point=seed_point, tolerance=tolerance, smoothing_sigma=smoothing_sigma)
        self.clean_mask(
            min_size=min_size,
            min_hole_size=min_hole_size,
            opening_radius=opening_radius,
            closing_radius=closing_radius,
        )
        self.label_components(connectivity=connectivity)
        return self.component_table()


class WatershedSegmenter(AnatomicalSegmenter):
    def __init__(self, image2d):
        super().__init__(image2d)
        self.watershed_labels = None
        self.watershed_markers = None
        self.gradient = None

    def segment(
        self,
        clip_percent=2.0,
        sigma=1.0,
        min_distance=10,
        marker_mask=None,
        compactness=0.0,
        watershed_line=True,
        marker_source="intensity",
        threshold_abs=None,
        foreground_percentile=None,
    ):
        self.normalize(clip_percent=clip_percent)
        labels_ws, gradient, markers = self.watershed_from_gradient(
            marker_mask=marker_mask,
            sigma=sigma,
            min_distance=min_distance,
            compactness=compactness,
            watershed_line=watershed_line,
            marker_source=marker_source,
            threshold_abs=threshold_abs,
            foreground_percentile=foreground_percentile,
        )
        self.watershed_labels = labels_ws
        self.watershed_markers = markers
        self.gradient = gradient
        self.labels = labels_ws
        self.cleaned_mask = labels_ws > 0
        self.binary_mask = self.cleaned_mask.copy()
        return self.component_table(labels=labels_ws)

    def plot_watershed_summary(self, figsize=(20, 4), alpha=0.35):
        if self.watershed_labels is None or self.gradient is None or self.watershed_markers is None:
            raise RuntimeError("Call segment() first")
        img = self._require_normalized()
        n_regions = len(np.unique(self.watershed_labels)) - (1 if 0 in self.watershed_labels else 0)

        fig, axes = plt.subplots(1, 5, figsize=figsize)
        axes[0].imshow(img, cmap="gray", origin="lower")
        axes[0].set_title("Normalized")
        axes[0].axis("off")
        axes[1].imshow(self.gradient, cmap="magma", origin="lower")
        axes[1].set_title("Gradient")
        axes[1].axis("off")
        marker_pts = np.argwhere(self.watershed_markers > 0)
        axes[2].imshow(img, cmap="gray", origin="lower")
        if marker_pts.size > 0:
            axes[2].scatter(marker_pts[:, 1], marker_pts[:, 0], c="red", s=8)
        axes[2].set_title(f"Markers (n={marker_pts.shape[0]})")
        axes[2].axis("off")
        overlay = label2rgb(self.watershed_labels, image=img, bg_label=0, alpha=alpha)
        axes[3].imshow(overlay, origin="lower")
        axes[3].set_title(f"Watershed labels (n={n_regions})")
        axes[3].axis("off")
        boundaries = mark_boundaries(img, self.watershed_labels, color=(1, 0, 0))
        axes[4].imshow(boundaries, origin="lower")
        axes[4].set_title("Boundaries")
        axes[4].axis("off")
        plt.tight_layout()
        plt.show()
