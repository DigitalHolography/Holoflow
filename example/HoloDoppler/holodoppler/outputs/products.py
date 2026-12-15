# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Resolve the selected datasets and their underlying reconstruction planes."""


class ProductStreams:
    """Select products for the full archive or a particular recording interval.

    `sources` lists the distinct images to reconstruct. `original` and `averaged`
    give the output plane names in the order expected by the archive.
    """

    def __init__(self, config, *, end=None):
        names = config.outputs.products
        self.sources = list(dict.fromkeys(name.removesuffix("_ff") for name in names))
        average = config.pipeline.postprocessing.sliding_average
        if average is None:
            self.original = names
            self.averaged = []
            return

        # With averaging enabled, apply flat-field correction only to the mean.
        self.original = [name for name in names if not name.endswith("_ff")]
        self.averaged = [name if name.endswith("_ff") else name + "_avg" for name in names]
        # A looping source can fill the window over multiple passes.
        if end is not None and not config.steady_state:
            packets = (end - config.input.first_frame) // config.pipeline.partitioning.window_size
            if not average.output_count(packets):
                self.averaged = []
