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

from pathlib import Path

import yaml

from .models import RunConfig

class UniqueLoader(yaml.SafeLoader):
    pass

def mapping(loader,node):
    loader.flatten_mapping(node)
    result={}
    for key,value in node.value:
        k=loader.construct_object(key,deep=True)
        if not isinstance(k,str):
            raise ValueError('configuration mapping keys must be strings')
        if k in result:
            raise ValueError(f'duplicate YAML key: {k}')
        result[k]=loader.construct_object(value,deep=True)
    return result

UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,mapping)

def load(path: Path) -> RunConfig:
    return RunConfig.model_validate(yaml.load(path.read_text(encoding='utf-8'),Loader=UniqueLoader))
