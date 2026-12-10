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
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py


class ProductWriter:
    def __init__(self, archive, config, packet_count):
        self.archive = archive
        self.names = config.outputs.products
        self.count = packet_count
        self.written = 0
        size = config.pipeline.partitioning.window_size
        rate = config.acquisition.sampling_frequency_hz
        archive.attrs.update(config_json=config.model_dump_json(), first_frame=config.input.first_frame,
                             output_frame_stride=size, sampling_hz=rate, output_fps=rate / size)

    def append(self, batch):
        end = self.written + len(batch)
        if end > self.count or batch.shape[1] != len(self.names):
            raise RuntimeError("Product stream does not match the configured output shape")
        for index, name in enumerate(self.names):
            if self.written == 0:
                self.archive.create_dataset(name, (self.count, *batch.shape[-2:]), dtype="float32")
            self.archive[name][self.written:end] = batch[:, index]
        self.written = end


def output_path(config):
    if not config.input.path:
        raise ValueError("run requires input.path")
    source = Path(config.input.path)
    return Path(config.outputs.directory or source.parent) / (source.stem + ".h5")


@contextmanager
def product_archive(destination, config, packet_count, *, overwrite=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        with h5py.File(temporary, "w") as archive:
            writer = ProductWriter(archive, config, packet_count)
            yield writer
            if writer.written != packet_count:
                raise RuntimeError(f"Expected {packet_count} packets, received {writer.written}")
        # Publish only a complete archive, preserving concurrent output files.
        if overwrite:
            temporary.replace(destination)
        elif os.name == "nt":
            temporary.rename(destination)
        else:
            destination.hardlink_to(temporary)
