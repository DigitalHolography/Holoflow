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

"""Generate schema and self-contained, documented YAML profiles from models."""
import json
from pathlib import Path
from pydantic import BaseModel
import yaml
from .models import RunConfig
from .profiles import profiles

def schema() -> dict:
    data = RunConfig.model_json_schema(mode='validation')
    data['$schema']='https://json-schema.org/draft/2020-12/schema'
    data['if'] = {'required': ['steady_state'], 'properties': {'steady_state': {'const': True}}}
    data['else'] = {'properties': {'outputs': {'properties': {'uint8_ranges': {'const': {}}}}}}
    # Tagged unions require the tag to be present in input even if a member
    # model has a convenient Python default. Reflect this in editor validation.
    def walk(node):
        if isinstance(node,dict):
            tag=node.get('discriminator',{})
            for ref in tag.get('mapping',{}).values():
                if ref.startswith('#/$defs/'):
                    target=data['$defs'][ref.split('/')[-1]]
                    required=target.setdefault('required',[])
                    if tag['propertyName'] not in required:
                        required.append(tag['propertyName'])
            for value in list(node.values()): walk(value)
        elif isinstance(node,list):
            for value in node: walk(value)
    walk(data)
    return data

def comment_fields(s: dict) -> list[str]:
    lines=[]
    if s.get('description'): lines.append(s['description'])
    if 'enum' in s: lines.append('Allowed: '+', '.join(map(str,s['enum'])))
    if 'const' in s: lines.append('Fixed: '+str(s['const']))
    if 'discriminator' in s:
        d=s['discriminator']; lines.append(f"Allowed {d['propertyName']}: "+', '.join(d['mapping']))
    if 'default' in s: lines.append('Default: '+json.dumps(s['default']))
    constraints={k:s[k] for k in ('minimum','maximum','exclusiveMinimum','exclusiveMaximum','minItems','maxItems') if k in s}
    if constraints: lines.append('Constraints: '+', '.join(f'{k}={v}' for k,v in constraints.items()))
    return lines

class ProfileDumper(yaml.SafeDumper):
    pass

def represent_list(dumper, value):
    # Compact pairs and lists of scalars, retain block form for nested arrays.
    flow = all(not isinstance(x, (list, dict)) for x in value)
    return dumper.represent_sequence('tag:yaml.org,2002:seq', value, flow_style=flow)

ProfileDumper.add_representer(list, represent_list)

def render_model(model: BaseModel, indent=0) -> list[str]:
    result=[]; prefix=' '*indent
    props=type(model).model_json_schema().get('properties',{})
    for key in type(model).model_fields:
        value=getattr(model,key); s=props.get(key,{})
        # Older CAO profiles inherit the original correlation and correction settings.
        if key in {"correlation_roi", "transync", "correction_gain"} and key not in model.model_fields_set:
            continue
        if key in {"cao", "cuts", "depth_scan"} and value is None:
            continue
        if key == "cuts":
            # Cuts are required unless a depth scan supplies the sampling instead.
            s.pop("default", None)
        for comment in comment_fields(s):
            result.extend(prefix+'# '+line for line in comment.splitlines())
        if isinstance(value,BaseModel):
            result.append(prefix+key+':'); result.extend(render_model(value,indent+2))
        elif isinstance(value,dict) and value and all(isinstance(v,BaseModel) for v in value.values()):
            result.append(prefix+key+':')
            for name, child in value.items():
                result.append(prefix+'  '+json.dumps(name)+':')
                result.extend(render_model(child,indent+4))
        else:
            serial=model.model_dump(mode='json')[key]
            result.extend(prefix+line for line in yaml.dump({key:serial},Dumper=ProfileDumper,sort_keys=False,allow_unicode=True,default_flow_style=False).rstrip().splitlines())
    return result

def documented_yaml(model: RunConfig) -> str:
    return '# yaml-language-server: $schema=../../schemas/run.schema.json\n# Generated reference profile; copy before editing.\n'+'\n'.join(render_model(model))+'\n'

def generate(root: Path, check=False):
    artifacts={root/'schemas/run.schema.json':json.dumps(schema(),indent=2,ensure_ascii=False)+'\n'}
    for name,model in profiles().items():
        artifacts[root/'configs/profiles'/f'{name}.yaml']=documented_yaml(model)
    for path,content in artifacts.items():
        if check:
            if not path.exists() or path.read_text(encoding='utf-8') != content:
                raise ValueError(f'generated file stale or absent: {path}')
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(content,encoding='utf-8')
    return len(artifacts)
