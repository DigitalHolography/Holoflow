# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Resolve the selected datasets and their underlying reconstruction planes."""


class ProductStreams:
    def __init__(self, config):
        names = config.outputs.products
        self.sources = list(dict.fromkeys(name.removesuffix("_ff") for name in names))
        if config.pipeline.postprocessing.sliding_average is None:
            self.original = names
            self.averaged = []
        else:
            self.original = [name for name in names if not name.endswith("_ff")]
            self.averaged = [name if name.endswith("_ff") else name + "_avg" for name in names]
