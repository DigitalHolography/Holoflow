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
import pytest
import yaml
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from holodoppler.cli import main
from holodoppler.config.profiles import profiles
from holodoppler.config.generate import schema, generate
from holodoppler.config.loading import load
from holodoppler.config.models import RunConfig
from holodoppler.outputs.hdf5 import output_path

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('name',profiles())
def test_profile(name):
    p=profiles()[name]
    actual=load(ROOT/'configs/profiles'/f'{name}.yaml')
    assert actual==p
    Draft202012Validator(schema()).validate(actual.model_dump(mode='json'))

def test_generated_files():
    Draft202012Validator.check_schema(schema())
    assert generate(ROOT,check=True)==3

def data(name='fast_fft'):
    return profiles()[name].model_dump(mode='json')

def test_fast_derived():
    d=profiles()['fast_fft'].derived()
    assert d['selected_bins']==list(range(4,31))+list(range(33,60))
    assert d['bin_spacing_hz']==578.125
    assert d['output_stride_raw_frames']==64
    assert d['output_frequency_hz']==578.125

def test_cooperative_fusion():
    cfg=data()
    del cfg['cooperative_fusion']
    assert RunConfig.model_validate(cfg).cooperative_fusion is False
    cfg['cooperative_fusion']=True
    assert RunConfig.model_validate(cfg).cooperative_fusion is True

def test_playback_defaults():
    cfg = data()
    del cfg['steady_state'], cfg['nsight']
    model = RunConfig.model_validate(cfg)
    assert not model.steady_state
    assert model.nsight.model_dump() == dict(enabled=False, task_attribution=True,
                                            warmup_seconds=2.0, capture_seconds=5.0)
    cfg.update(steady_state=True, nsight=dict(enabled=True, warmup_seconds=0, capture_seconds=0.25))
    cfg['outputs']['export_hdf5'] = False
    assert RunConfig.model_validate(cfg).nsight.enabled
    assert RunConfig.model_validate(cfg).nsight.task_attribution
    Draft202012Validator(schema()).validate(cfg)


def test_uint8_download_ranges():
    cfg = data('fast_pca')
    assert cfg['outputs']['uint8_ranges'] == {}
    cfg['outputs'].update(products=['pca_sum', 'pca_sum_ff'], export_hdf5=False)
    cfg['pipeline']['postprocessing']['sliding_average'] = dict(window_size=4)
    ranges = {'pca_sum': [0, 20000], 'pca_sum_ff': [0.7, 1.4]}
    for mode in ('auto', ranges):
        cfg['outputs']['uint8_ranges'] = mode
        cfg['steady_state'] = False
        with pytest.raises(ValidationError, match='steady_state'):
            RunConfig.model_validate(cfg)
        assert not Draft202012Validator(schema()).is_valid(cfg)
        cfg['steady_state'] = True
        RunConfig.model_validate(cfg)
        Draft202012Validator(schema()).validate(cfg)
    ranges['pca_sum_avg'] = [4000, 14000]
    RunConfig.model_validate(cfg)
    Draft202012Validator(schema()).validate(cfg)
    for bad in ('automatic', {'pca_sum': [0, 1]}, dict(ranges, unknown=[0, 1]),
                dict(ranges, pca_sum=[1, 1]), dict(ranges, pca_sum_ff=[1, 0])):
        cfg['outputs']['uint8_ranges'] = bad
        with pytest.raises(ValidationError, match='uint8_ranges'):
            RunConfig.model_validate(cfg)


@pytest.mark.parametrize("steady", [True, False])
@pytest.mark.parametrize("export", [True, False, None])
def test_hdf5_playback_modes(steady, export, capsys):
    cfg = data()
    cfg['steady_state'] = steady
    if export is None:
        del cfg['outputs']['export_hdf5']
    else:
        cfg['outputs']['export_hdf5'] = export
    Draft202012Validator(schema()).validate(cfg)
    model = RunConfig.model_validate(cfg)
    requested = export is not False
    assert model.outputs.export_hdf5 is (requested and not steady)
    warning = "Warning: steady_state is enabled. HDF5 output has been disabled.\n"
    assert capsys.readouterr().err == (warning if requested and steady else "")


def test_steady_state_output_path(tmp_path, capsys):
    cfg = profiles()['fast_fft']
    shared = cfg.outputs
    cfg.steady_state = True
    with pytest.raises(ValueError, match="requires input.path"):
        output_path(cfg)
    cfg.input.path = str(tmp_path / "input.holo")
    assert output_path(cfg) is None
    assert cfg.outputs.export_hdf5 is False
    assert shared.export_hdf5 is True
    assert output_path(cfg) is None
    assert capsys.readouterr().err.count("Warning:") == 1


def test_resolve_steady_state(tmp_path, capsys, monkeypatch):
    settings = tmp_path / "loop.yaml"
    settings.write_text(yaml.safe_dump(dict(data(), steady_state=True)))
    assert main(["resolve", str(settings)]) == 0
    result = capsys.readouterr()
    assert yaml.safe_load(result.out)["outputs"]["export_hdf5"] is False
    assert result.err.count("Warning:") == 1
    monkeypatch.setenv("_HOLODOPPLER_NSYS_CHILD", "1")
    assert load(settings).outputs.export_hdf5 is False
    assert not capsys.readouterr().err

def test_pca_has_no_spectral_grid():
    assert 'selected_bins' not in profiles()['fast_pca'].derived()

@pytest.mark.parametrize('path,value',[
    (('prepare_cuda',), 'true'),
    (('cooperative_fusion',), 'true'),
    (('steady_state',), 'false'),
    (('outputs','export_hdf5'), 'false'),
    (('nsight','enabled'), 1),
    (('nsight','task_attribution'), 'false'),
    (('nsight','warmup_seconds'), -1),
    (('nsight','warmup_seconds'), '1'),
    (('nsight','capture_seconds'), 0),
    (('nsight','capture_seconds'), float('inf')),
    (('pipeline','postprocessing','flatfield','sigma_px'),0),
    (('pipeline','postprocessing','flatfield','sigma_px'),float('inf')),
    (('pipeline','postprocessing','flatfield','method'),'invalid'),
    (('pipeline','partitioning','window_size'),32),
    (('pipeline','partitioning','sample_stride'),2),
    (('pipeline','propagation','distance_m'),0),
    (('pipeline','propagation','normalization'),'invalid'),
    (('pipeline','propagation','output_kernel'),True),
    (('pipeline','propagation','padding_yx'),[0,1]),
    (('pipeline','temporal_analysis','frequency_selection','ranges'),[[4,65]]),
    (('pipeline','temporal_analysis','frequency_selection','ranges'),[[8,4]]),
    (('pipeline','temporal_analysis','svd'),{'method':'fixed_count','count':64}),
    (('pipeline','temporal_analysis','svd'),{'method':'fixed_count','count':True}),
    (('pipeline','temporal_analysis','svd'),{'method':'fixed_count','count':'3'}),
    (('pipeline','temporal_analysis','components'),[0,16]),
    (('pipeline','unknown'),1),
    (('outputs','products'),['pca_sum']),
    (('acquisition','sampling_frequency_hz'),0),
    (('acquisition','sampling_frequency_hz'),float('inf')),
    (('input','end_frame'),0),
])
def test_reject_invalid_fast(path,value):
    d=data(); target=d
    for k in path[:-1]: target=target[k]
    target[path[-1]]=value
    with pytest.raises(ValidationError): RunConfig.model_validate(d)

def test_pca_transform_order():
    d = data('fast_pca')
    a = d['pipeline']['temporal_analysis']
    assert a.pop('transform_order') == 'temporal_first'
    assert RunConfig.model_validate(d).pipeline.temporal_analysis.transform_order == 'spatial_first'
    a['transform_order'] = 'other'
    with pytest.raises(ValidationError):
        RunConfig.model_validate(d)
    assert not Draft202012Validator(schema()).is_valid(d)


def test_fast_pca_exclusive():
    d=data('fast_pca'); d['pipeline']['temporal_analysis']['svd']={'method':'fixed_count','count':3}
    with pytest.raises(ValidationError): RunConfig.model_validate(d)

def test_fast_pca_bounds():
    d=data('fast_pca'); d['pipeline']['temporal_analysis']['components']=[0,65]
    with pytest.raises(ValidationError): RunConfig.model_validate(d)

def test_yaml_duplicate_keys(tmp_path):
    f=tmp_path/'bad.yaml'; f.write_text('pipeline: 1\npipeline: 2\n')
    with pytest.raises(ValueError,match='duplicate YAML key'): load(f)

def test_union_requires_discriminator_in_both_validators():
    d=data(); del d['pipeline']['temporal_analysis']['method']
    assert not Draft202012Validator(schema()).is_valid(d)
    with pytest.raises(ValidationError): RunConfig.model_validate(d)


@pytest.mark.parametrize('name', ['fast_fft', 'fast_pca'])
def test_public_interface(name):
    config = data(name)
    pipeline = config['pipeline']
    assert set(pipeline) == {'partitioning', 'propagation', 'temporal_analysis', 'postprocessing'}
    assert 'execution' not in config
    assert 'shape_yx' not in config['acquisition']
    assert profiles()[name].derived()['output_stride_raw_frames'] == 64
    expected = 'backward' if name == 'fast_pca' else 'ortho'
    assert pipeline['propagation'].pop('normalization') == expected
    assert RunConfig.model_validate(config).pipeline.propagation.normalization == 'ortho'
    assert pipeline['propagation'].pop('apply_output_phase_offset') is False
    assert RunConfig.model_validate(config).pipeline.propagation.apply_output_phase_offset is False
    for value in (True, False):
        pipeline['propagation']['apply_output_phase_offset'] = value
        assert RunConfig.model_validate(config).pipeline.propagation.apply_output_phase_offset is value
        Draft202012Validator(schema()).validate(config)


@pytest.mark.parametrize('path,value', [
    ('execution', {}), ('acquisition.shape_yx', [320, 512]), ('input.format', 'cine'),
    ('pipeline.method', 'fast'), ('pipeline.propagation.output_kernel', False),
    ('pipeline.propagation.centered', False), ('pipeline.propagation.coordinate_origin', 'legacy_round_half'),
    ('pipeline.temporal_analysis.window', 'rectangular'), ('pipeline.temporal_analysis.svd', {'method': 'none'}),
    ('pipeline.temporal_analysis.frequency_weight', 'signed_hz'), ('pipeline.temporal_analysis.reduction', 'sum'),
    *((f'pipeline.{key}', {}) for key in ('aberration_correction', 'accumulation', 'flatfield', 'registration', 'execution')),
    ('pipeline.fftshift', True),
])
def test_removed_settings(path, value):
    config = data()
    target = config
    *parents, key = path.split('.')
    for parent in parents:
        target = target[parent]
    target[key] = value
    assert not Draft202012Validator(schema()).is_valid(config)
    with pytest.raises(ValidationError):
        RunConfig.model_validate(config)


@pytest.mark.parametrize('name,product', [('fast_fft', 'moment1_ff'), ('fast_pca', 'moment0_ff')])
def test_removed_products(name, product):
    config = data(name)
    config['outputs']['products'].append(product)
    with pytest.raises(ValidationError):
        RunConfig.model_validate(config)
    config['outputs']['products'].pop()
    config['figures']['preview'] = {'source': product}
    with pytest.raises(ValidationError):
        RunConfig.model_validate(config)


def test_supported_profiles_and_formats():
    assert {path.stem for path in (ROOT / 'configs/profiles').glob('*.yaml')} == {'fast_fft', 'fast_pca'}
    for fmt in ('auto', 'holo'):
        config = data()
        config['input']['format'] = fmt
        RunConfig.model_validate(config)
        Draft202012Validator(schema()).validate(config)
