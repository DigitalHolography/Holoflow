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

"""Check the temporal computations directly on a packet before spatial centering."""
import struct

import numpy as np


def test_temporal_maps(tmp_path, hf):
    from holodoppler.computations.temporal_analysis.fft import moments
    from holodoppler.computations.temporal_analysis.pca import magnitude_sum

    raw = np.random.default_rng(23).integers(0, 100, size=(5, 3, 7), dtype=np.uint16)
    source = tmp_path / "packet.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 7, 3, 5,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    bins = [1, 3, 4]
    rate = 37000

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=5, loop=False).to("device")
        with hf.numpy.target():
            field = frames.astype(hf.numpy.complex64)
            maps = moments(field, sampling_frequency_hz=rate, bins=bins, orders=[1, 0])
            assert list(maps) == ["moment1", "moment0"]
            image = magnitude_sum(field, (1, 3))
            # The multi-input projection section needs an asynchronous output boundary
            # before the collector acquires its host buffer, as in the recording graph.
            maps["pca_sum"] = hf.batch_queue(image, 2 * image.shape[0], image.shape[0], image.shape[0])
            return {name: hf.sinks.numpy(image) for name, image in maps.items()}

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        actual = execution.result()
    power = abs(np.fft.fft(raw, axis=0, norm="ortho")[bins]) ** 2
    frequencies = np.fft.fftfreq(5, 1 / rate)[bins, None, None]
    pixels = raw.astype(np.complex128).reshape(5, -1).T
    _, vectors = np.linalg.eigh(pixels.conj().T @ pixels)
    expected = {"moment0": power.sum(0), "moment1": (frequencies * power).sum(0),
                "pca_sum": abs(pixels @ vectors[:, 1:3]).sum(1).reshape(3, 7)}
    for name, reference in expected.items():
        np.testing.assert_allclose(actual[name], reference, rtol=2e-4, atol=1e-5 * abs(reference).max())
