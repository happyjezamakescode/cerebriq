"""
nifti_analyzer.py

Class-based module for loading, inspecting, and plotting NIfTI (.nii/.nii.gz)
medical/neuroimaging files using nibabel and matplotlib.
"""

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class NiftiImage:
    """
    Wraps a single NIfTI file: loading, metadata inspection, and slice access.
    """

    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self.img = None
        self.data = None
        self._load()

    def _load(self):
        if not self.filepath.exists():
            raise FileNotFoundError(f"File not found: {self.filepath}")
        self.img = nib.load(str(self.filepath))
        self.data = self.img.get_fdata()

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def voxel_size(self):
        return self.img.header.get_zooms()

    @property
    def dtype(self):
        return self.data.dtype

    def summary(self):
        info = {
            "file": str(self.filepath),
            "shape": self.shape,
            "ndim": self.ndim,
            "dtype": str(self.dtype),
            "voxel_size": self.voxel_size,
        }
        return info

    def print_summary(self):
        info = self.summary()
        print(f"File: {info['file']}")
        print(f"Shape: {info['shape']}")
        print(f"Dimensions: {info['ndim']}D")
        print(f"Data type: {info['dtype']}")
        print(f"Voxel size (mm): {info['voxel_size']}")

    def get_volume(self, volume_index=0):
        if self.ndim == 4:
            return self.data[..., volume_index]
        return self.data

    def get_slice(self, index, axis=2, volume_index=0):
        volume = self.get_volume(volume_index)
        return np.take(volume, index, axis=axis)


class NiftiPlotter:
    """
    Handles visualization of NiftiImage objects: single slices, slice grids,
    and orthogonal views.
    """

    def __init__(self, nifti_image, cmap="gray"):
        self.nifti_image = nifti_image
        self.cmap = cmap

    def _get_display_range(self, image2d, clip_percent=2):
        vmin = np.percentile(image2d, clip_percent)
        vmax = np.percentile(image2d, 100 - clip_percent)
        return vmin, vmax

    def plot_slice(self, index, axis=2, volume_index=0, out_file=None, clip_percent=2):
        sl = self.nifti_image.get_slice(index, axis=axis, volume_index=volume_index)
        image2d = sl.T
        vmin, vmax = self._get_display_range(image2d, clip_percent=clip_percent)

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(image2d, cmap=self.cmap, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(f"Slice {index} (axis={axis}, clip={clip_percent}%)")
        ax.axis("off")
        plt.tight_layout()
        if out_file:
            plt.savefig(out_file, dpi=150)
        plt.show()

    def plot_slice_grid(self, axis=2, n_slices=16, volume_index=0,
                         n_cols=4, out_file="slices_grid.png", clip_percent=2):
        volume = self.nifti_image.get_volume(volume_index)
        n_total = volume.shape[axis]
        indices = np.linspace(0, n_total - 1, n_slices, dtype=int)

        n_rows = int(np.ceil(n_slices / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
        axes = np.array(axes).flatten()

        for ax, idx in zip(axes, indices):
            sl = np.take(volume, idx, axis=axis)
            image2d = sl.T
            vmin, vmax = self._get_display_range(image2d, clip_percent=clip_percent)
            ax.imshow(image2d, cmap=self.cmap, origin="lower", vmin=vmin, vmax=vmax)
            ax.set_title(f"slice {idx}", fontsize=8)
            ax.axis("off")

        for ax in axes[len(indices):]:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(out_file, dpi=150)
        plt.show()
        print(f"Saved grid to {out_file}")

    def plot_orthogonal(self, volume_index=0, out_file="orthogonal_view.png", clip_percent=2):
        volume = self.nifti_image.get_volume(volume_index)
        mid = [s // 2 for s in volume.shape]

        sag = volume[mid[0], :, :].T
        cor = volume[:, mid[1], :].T
        axi = volume[:, :, mid[2]].T

        vmin_sag, vmax_sag = self._get_display_range(sag, clip_percent=clip_percent)
        vmin_cor, vmax_cor = self._get_display_range(cor, clip_percent=clip_percent)
        vmin_axi, vmax_axi = self._get_display_range(axi, clip_percent=clip_percent)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        titles = ["Sagittal", "Coronal", "Axial"]

        axes[0].imshow(sag, cmap=self.cmap, origin="lower", vmin=vmin_sag, vmax=vmax_sag)
        axes[1].imshow(cor, cmap=self.cmap, origin="lower", vmin=vmin_cor, vmax=vmax_cor)
        axes[2].imshow(axi, cmap=self.cmap, origin="lower", vmin=vmin_axi, vmax=vmax_axi)

        for ax, title in zip(axes, titles):
            ax.set_title(f"{title} (clip={clip_percent}%)")
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(out_file, dpi=150)
        plt.show()
        print(f"Saved orthogonal view to {out_file}")


class NiftiAnalyzer:
    """
    High-level entry point that ties loading and plotting together.
    Designed to be extended with further analysis methods (stats, masking, etc).
    """

    def __init__(self, filepath, cmap="gray"):
        self.nifti_image = NiftiImage(filepath)
        self.plotter = NiftiPlotter(self.nifti_image, cmap=cmap)

    def inspect(self):
        self.nifti_image.print_summary()

    def visualize_grid(self, axis=2, n_slices=16, volume_index=0,
                       out_file="slices_grid.png", clip_percent=2):
        self.plotter.plot_slice_grid(
            axis=axis,
            n_slices=n_slices,
            volume_index=volume_index,
            out_file=out_file,
            clip_percent=clip_percent,
        )

    def visualize_orthogonal(self, volume_index=0, out_file="orthogonal_view.png", clip_percent=2):
        self.plotter.plot_orthogonal(
            volume_index=volume_index,
            out_file=out_file,
            clip_percent=clip_percent,
        )

    def visualize_slice(self, index, axis=2, volume_index=0, out_file=None, clip_percent=2):
        self.plotter.plot_slice(
            index=index,
            axis=axis,
            volume_index=volume_index,
            out_file=out_file,
            clip_percent=clip_percent,
        )


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "brain.nii.gz"

    analyzer = NiftiAnalyzer(path)
    analyzer.inspect()
    analyzer.visualize_grid(axis=2, n_slices=16, clip_percent=2)
    analyzer.visualize_orthogonal(clip_percent=2)
