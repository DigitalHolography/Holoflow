# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stream named packet maps into an atomically published HDF5 archive."""
from contextlib import contextmanager, nullcontext
from math import prod
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from ..config.oct import OCTPipeline
from .products import ProductStreams


class ProductWriter:
    def __init__(self, archive, config, packet_count, *, view_shapes=None):
        self.archive = archive
        self.streams = ProductStreams(config)
        self.cao = getattr(config.pipeline, "cao", None)
        packet_count = self.streams.corrected_count(packet_count)
        self.count = packet_count if self.streams.original else 0
        self.written = 0
        self.average = self.streams.average
        self.flatfield = self.streams.flatfield
        self.view_shapes = view_shapes
        self.scan = config.pipeline.depth_scan if isinstance(config.pipeline, OCTPipeline) else None
        self.average_count = self.average.output_count(packet_count) if self.streams.averaged else 0
        self.averages_written = 0
        if archive is None:
            return
        size = config.pipeline.partitioning.window_size
        rate = config.acquisition.sampling_frequency_hz
        archive.attrs.update(config_json=config.model_dump_json(), first_frame=config.input.first_frame,
                             output_frame_stride=size, sampling_hz=rate, output_fps=rate / size)
        if self.cao:
            archive.attrs.update(cao_window_packets=self.streams.window,
                                 cao_delay_packets=(self.streams.window - 1) // 2,
                                 zernike_modes=self.cao.zernike_modes)
            if view_shapes is not None:
                self.create_datasets(view_shapes["cao_phase"])
        elif view_shapes is not None:
            for name in self.streams.original:
                archive.create_dataset(name, (self.count, *view_shapes[name]), dtype="float32")

    def write_oct_cao_metadata(self, cut, pairs):
        if self.scan:
            table = self.archive.create_dataset("cao_depth_windows", data=cut.intervals())
            table.attrs["columns"] = "start (inclusive), stop (exclusive), native FFT bins"
        self.archive.attrs.update(cao_z_start=cut.start, cao_z_stop=cut.stop,
                                  cao_phase_domain="centered spatial-frequency pupil",
                                  cao_correction_gain=self.cao.correction_gain)
        pair_products = {"cao_shifts", "cao_correlation_peaks", "cao_pair_residuals", "cao_pair_retained"}
        if pair_products.intersection(self.streams.diagnostics):
            # Avoid the HDF5 attribute size limit on larger grids.
            table = self.archive.create_dataset("cao_pair_indices", data=pairs)
            table.attrs["order"] = "row-major, moving/reference"

    def append(self, batch, *, averaged=False):
        start = self.averages_written if averaged else self.written
        count = self.average_count if averaged else self.count
        end = start + len(batch)
        names = self.streams.averaged if averaged else self.streams.original
        if end > count:
            raise RuntimeError("Product stream does not match the configured output shape")
        if self.view_shapes is not None and not averaged:
            # Unpack heterogeneous products in their device row order.
            width = sum(prod(self.view_shapes[name]) for name in names)
            windows = self.scan.count if self.scan else 1
            if batch.shape[1:] != (windows, width):
                raise RuntimeError("Packed stream does not match the configured view shapes")
            offset = 0
            for name in names:
                shape = self.view_shapes[name]
                stop = offset + prod(shape)
                if self.archive is not None:
                    dataset = self.archive[name]
                    dataset[start:end] = batch[:, :, offset:stop].reshape(len(batch), *dataset.shape[1:])
                offset = stop
        elif batch.shape[1] != len(names):
            raise RuntimeError("Product stream does not match the configured output shape")
        elif self.archive is not None:
            if self.view_shapes is None and self.written == self.averages_written == 0:
                self.create_datasets(batch.shape[-2:])
            for index, name in enumerate(names):
                self.archive[name][start:end] = batch[:, index]
        if averaged:
            self.averages_written = end
        else:
            self.written = end

    def create_datasets(self, shape):
        for names, count, averaged in ((self.streams.original, self.count, False),
                                       (self.streams.averaged, self.average_count, True)):
            for name in names:
                dims = self.view_shapes[name] if self.view_shapes and not averaged else shape
                prefix = (count, self.scan.count) if self.scan else (count,)
                series = self.archive.create_dataset(name, (*prefix, *dims), dtype="float32")
                if name in ("cao_shifts", "cao_pair_residuals"):
                    series.attrs["units"] = "tile pixels"
                if name == "cao_shifts":
                    series.attrs["components"] = "x,y"
                if name in ("cao_coefficients", "cao_coefficients_unfiltered", "cao_coefficients_measured", "cao_phase"):
                    series.attrs["units"] = "rad"
                if name == "cao_shack_hartmann":
                    series.attrs.update(grid_yx=dims[:2], tile_yx=dims[2:])
                if name.endswith("_ff"):
                    source = name.removesuffix("_ff") + ("_avg" if averaged else "")
                    series.attrs.update(source=source, sigma_px=self.flatfield.sigma_px,
                                        flatfield_method=self.flatfield.method)
                if averaged:
                    series.attrs.update(window_size=self.average.window_size,
                                        discard_first=self.average.discard_first)
                if count and (self.cao or averaged):
                    attrs = self.archive.attrs
                    skip = self.streams.window // 2 + (self.average.discard_first if averaged else 0)
                    series.attrs["first_frame"] = attrs["first_frame"] + skip * attrs["output_frame_stride"]


def _contrast(config):
    if isinstance(config.pipeline, OCTPipeline):
        contrast = config.pipeline.postprocessing.contrast
        if contrast and set(contrast.products).intersection(config.outputs.products):
            return contrast
    return None


def _clip_view(dataset, percentiles):
    import numpy as np

    # Partition one view in place, then restore pixel order in the same buffer.
    values = dataset[...]
    if not np.isfinite(values).all():
        raise ValueError(f"Cannot adjust contrast for {dataset.name} with nonfinite magnitudes")
    limits = np.percentile(values, percentiles, overwrite_input=True).astype(np.float32)
    dataset.read_direct(values)
    np.clip(values, *limits, out=values)
    dataset[...] = values
    dataset.attrs.update(display_limits=limits, percentiles=percentiles)


def output_path(config):
    if not config.input.path:
        raise ValueError("run requires input.path")
    # Python callers can change the playback mode after validation.
    config.resolve_hdf5()
    if not config.outputs.export_hdf5:
        return None
    source = Path(config.input.path)
    suffix = "_display.h5" if _contrast(config) else ".h5"
    if isinstance(config.pipeline, OCTPipeline) and config.pipeline.cao:
        suffix = ("_oct_cao_depth" if config.pipeline.depth_scan else "_oct_cao") + suffix
    return Path(config.outputs.directory or source.parent) / (source.stem + suffix)


@contextmanager
def _open_archive(destination, overwrite):
    import h5py

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        with h5py.File(temporary, "w") as archive:
            yield archive
        # Publish only a complete archive, preserving concurrent output files.
        if overwrite:
            temporary.replace(destination)
        elif os.name == "nt":
            temporary.rename(destination)
        else:
            destination.hardlink_to(temporary)


@contextmanager
def product_archive(destination, config, packet_count, *, overwrite=False, view_shapes=None):
    with (_open_archive(destination, overwrite) if destination is not None else nullcontext()) as archive:
        writer = ProductWriter(archive, config, packet_count, view_shapes=view_shapes)
        yield writer
        if writer.written != writer.count:
            raise RuntimeError(f"Expected {writer.count} packets, received {writer.written}")
        if writer.averages_written != writer.average_count:
            raise RuntimeError(f"Expected {writer.average_count} averaged images, received {writer.averages_written}")
        if archive is not None and (contrast := _contrast(config)):
            for name in contrast.products:
                if name in archive:
                    _clip_view(archive[name], contrast.range)
