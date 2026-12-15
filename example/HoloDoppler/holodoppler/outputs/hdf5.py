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
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from .products import ProductStreams


class ProductWriter:
    def __init__(self, archive, config, packet_count):
        self.archive = archive
        self.streams = ProductStreams(config)
        self.count = packet_count if self.streams.original else 0
        self.written = 0
        self.average = config.pipeline.postprocessing.sliding_average
        self.flatfield = config.pipeline.postprocessing.flatfield
        self.average_count = self.average.output_count(packet_count) if self.average else 0
        self.averages_written = 0
        if archive is None:
            return
        size = config.pipeline.partitioning.window_size
        rate = config.acquisition.sampling_frequency_hz
        archive.attrs.update(config_json=config.model_dump_json(), first_frame=config.input.first_frame,
                             output_frame_stride=size, sampling_hz=rate, output_fps=rate / size)

    def append(self, batch, *, averaged=False):
        start = self.averages_written if averaged else self.written
        count = self.average_count if averaged else self.count
        end = start + len(batch)
        names = self.streams.averaged if averaged else self.streams.original
        if end > count or batch.shape[1] != len(names):
            raise RuntimeError("Product stream does not match the configured output shape")
        if self.archive is not None:
            if self.written == self.averages_written == 0:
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
                series = self.archive.create_dataset(name, (count, *shape), dtype="float32")
                if name.endswith("_ff"):
                    source = name.removesuffix("_ff") + ("_avg" if averaged else "")
                    series.attrs.update(source=source, sigma_px=self.flatfield.sigma_px,
                                        flatfield_method=self.flatfield.method)
                if averaged:
                    series.attrs.update(window_size=self.average.window_size,
                                        discard_first=self.average.discard_first)
                    if count:
                        attrs = self.archive.attrs
                        series.attrs["first_frame"] = (attrs["first_frame"] +
                            self.average.discard_first * attrs["output_frame_stride"])


def output_path(config):
    if not config.input.path:
        raise ValueError("run requires input.path")
    # Python callers can change the playback mode after validation.
    config.resolve_hdf5()
    if not config.outputs.export_hdf5:
        return None
    source = Path(config.input.path)
    return Path(config.outputs.directory or source.parent) / (source.stem + ".h5")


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
def product_archive(destination, config, packet_count, *, overwrite=False):
    with (_open_archive(destination, overwrite) if destination is not None else nullcontext()) as archive:
        writer = ProductWriter(archive, config, packet_count)
        yield writer
        if writer.written != writer.count:
            raise RuntimeError(f"Expected {writer.count} packets, received {writer.written}")
        if writer.averages_written != writer.average_count:
            raise RuntimeError(f"Expected {writer.average_count} averaged images, received {writer.averages_written}")
