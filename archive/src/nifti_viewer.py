"""
nifti_viewer.py

Interactive Jupyter widget viewer for BIDS/NIfTI data.
Designed to stay separate from the core NiftiAnalyzer classes.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
import ipywidgets as widgets
from IPython.display import display, clear_output


class NiftiInteractiveViewer:
    def __init__(self, nifti_files, default_cmap="cividis"):
        self.nifti_files = [Path(f) for f in nifti_files]
        if not self.nifti_files:
            raise ValueError("No NIfTI files were provided to NiftiInteractiveViewer")

        self.default_cmap = default_cmap
        self.output = widgets.Output()
        self._build_widgets()
        self._connect_events()
        self._update_limits()

    def _build_widgets(self):
        self.run_dropdown = widgets.Dropdown(
            options=[(f.name, str(f)) for f in self.nifti_files],
            description="Run:",
            layout=widgets.Layout(width="95%")
        )

        self.axis_dropdown = widgets.Dropdown(
            options=[("Sagittal (0)", 0), ("Coronal (1)", 1), ("Axial (2)", 2)],
            value=2,
            description="Axis:"
        )

        self.slice_slider = widgets.IntSlider(
            value=0,
            min=0,
            max=100,
            step=1,
            description="Slice:",
            continuous_update=False
        )

        self.volume_slider = widgets.IntSlider(
            value=0,
            min=0,
            max=0,
            step=1,
            description="Volume:",
            continuous_update=False
        )

        self.clip_slider = widgets.FloatSlider(
            value=2.0,
            min=0.0,
            max=10.0,
            step=0.5,
            description="Clip %:",
            continuous_update=False
        )

        self.cmap_dropdown = widgets.Dropdown(
            options=["gray", "bone", "cividis", "viridis", "magma", "inferno", "plasma"],
            value=self.default_cmap,
            description="Colormap:"
        )

    def _connect_events(self):
        self.run_dropdown.observe(self._update_limits, names="value")
        self.axis_dropdown.observe(self._update_limits, names="value")

        for w in [
            self.run_dropdown,
            self.axis_dropdown,
            self.slice_slider,
            self.volume_slider,
            self.clip_slider,
            self.cmap_dropdown,
        ]:
            w.observe(self._show_image, names="value")

    def _load_data(self):
        img = nib.load(self.run_dropdown.value)
        data = img.get_fdata()
        return img, data

    def _current_volume(self):
        _, data = self._load_data()
        if data.ndim == 4:
            self.volume_slider.max = data.shape[3] - 1
            return data[..., self.volume_slider.value]
        self.volume_slider.max = 0
        self.volume_slider.value = 0
        return data

    def _update_limits(self, change=None):
        volume = self._current_volume()
        axis = self.axis_dropdown.value
        self.slice_slider.max = volume.shape[axis] - 1
        if self.slice_slider.value > self.slice_slider.max:
            self.slice_slider.value = self.slice_slider.max
        self._show_image()

    def _display_range(self, image2d):
        clip = self.clip_slider.value
        if clip > 0:
            vmin = np.percentile(image2d, clip)
            vmax = np.percentile(image2d, 100 - clip)
        else:
            vmin, vmax = image2d.min(), image2d.max()
        return vmin, vmax

    def _show_image(self, change=None):
        with self.output:
            clear_output(wait=True)

            volume = self._current_volume()
            axis = self.axis_dropdown.value
            idx = self.slice_slider.value
            image2d = np.take(volume, idx, axis=axis).T
            vmin, vmax = self._display_range(image2d)

            fig, ax = plt.subplots(figsize=(6, 6))
            im = ax.imshow(
                image2d,
                cmap=self.cmap_dropdown.value,
                origin="lower",
                vmin=vmin,
                vmax=vmax,
            )
            title = (
                f"{Path(self.run_dropdown.value).name}\n"
                f"axis={axis}, slice={idx}, volume={self.volume_slider.value}, clip={self.clip_slider.value}%"
            )
            ax.set_title(title)
            ax.axis("off")
            plt.colorbar(im, ax=ax, shrink=0.8)
            plt.show()

    def display(self):
        controls = widgets.VBox([
            self.run_dropdown,
            widgets.HBox([self.axis_dropdown, self.slice_slider]),
            widgets.HBox([self.volume_slider, self.clip_slider]),
            self.cmap_dropdown,
            self.output,
        ])
        display(controls)
        self._show_image()
