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

import json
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

@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    root = tmp_path_factory.mktemp('generated')
    assert generate(root) == 9
    return root

@pytest.mark.parametrize('name',profiles())
def test_profile(name, generated):
    p=profiles()[name]
    actual=load(generated/'configs/profiles'/f'{name}.yaml')
    assert actual==p
    Draft202012Validator(schema()).validate(actual.model_dump(mode='json'))

def test_generated_files(generated):
    stored = json.loads((generated / 'schemas/run.schema.json').read_text(encoding='utf-8'))
    assert stored == schema()
    Draft202012Validator.check_schema(stored)
    assert generate(generated, check=True) == 9

def test_generate_check_rejects_missing_and_stale_files(tmp_path):
    with pytest.raises(ValueError, match='run.schema.json'):
        generate(tmp_path, check=True)
    generate(tmp_path)
    (tmp_path / 'configs/profiles/fast_fft.yaml').write_text('# stale\n', encoding='utf-8')
    with pytest.raises(ValueError, match='fast_fft.yaml'):
        generate(tmp_path, check=True)

@pytest.mark.parametrize('name', ['fast_fft', 'fast_pca', 'fast_pca_cao', 'oct'])
def test_recording_config(name):
    path = ROOT / 'configs/recordings' / f'{name}.yaml'
    config = load(path)
    assert config.input.path and config.outputs.directory
    Draft202012Validator(schema()).validate(yaml.safe_load(path.read_text(encoding='utf-8')))

def data(name='fast_fft'):
    return profiles()[name].model_dump(mode='json')

def test_fast_derived():
    cfg = profiles()['fast_fft']
    d = cfg.derived()
    assert d['selected_bins'] == list(range(7, 14)) + list(range(19, 26))
    assert d['selected_frequencies_hz'] == [k * 1156.25 for k in (*range(7, 14), *range(-13, -6))]
    assert d['bin_spacing_hz'] == d['output_frequency_hz'] == 1156.25
    assert d['output_stride_raw_frames'] == 32
    assert cfg.input.path is None and cfg.input.load_kind == 'cpu_cached'
    assert cfg.pipeline.temporal_analysis.transform_order == 'temporal_first'
    assert cfg.pipeline.temporal_analysis.normalization == 'backward'
    assert cfg.pipeline.postprocessing.sliding_average.window_size == 64
    assert cfg.pipeline.postprocessing.flatfield.method == 'fft_periodic'
    assert cfg.outputs.products == ['moment0', 'moment1', 'moment2', 'moment0_ff']


@pytest.mark.parametrize("explicit", [True, False])
def test_legacy_native_bins(explicit):
    cfg = data()
    cfg['pipeline']['partitioning']['window_size'] = 64
    analysis = cfg['pipeline']['temporal_analysis']
    del analysis['transform_order']
    del analysis['normalization']
    selection = {'ranges': [[4, 31], [33, 60]]}
    if explicit:
        selection['method'] = 'native_bins'
    analysis['frequency_selection'] = selection
    Draft202012Validator(schema()).validate(cfg)
    model = RunConfig.model_validate(cfg)
    assert model.pipeline.temporal_analysis.transform_order == 'spatial_first'
    assert model.pipeline.temporal_analysis.normalization == 'ortho'
    assert model.pipeline.temporal_analysis.frequency_selection.method == 'native_bins'
    d = model.derived()
    assert d['selected_bins']==list(range(4,31))+list(range(33,60))
    assert d['bin_spacing_hz']==578.125
    assert d['output_stride_raw_frames']==64
    assert d['output_frequency_hz']==578.125
    cfg['pipeline']['partitioning']['window_size'] = 32
    with pytest.raises(ValidationError, match="exceeds transform length"):
        RunConfig.model_validate(cfg)


@pytest.mark.parametrize("size,rate,bands,bins,hz", [
    (8, 8000, [[1000, 2000], [2000, 3000]], [1, 2, 3, 5, 6, 7], [1000, 2000, 3000, -3000, -2000, -1000]),
    (8, 8000, [[0, 0], [4000, 4000]], [0, 4], [0, -4000]),
    (7, 7000, [[3000, 3500]], [3, 4], [3000, -3000]),
    (7, 7000, [[999.5, 1000]], [1, 6], [1000, -1000]),
    (6, 1000.2, [[0, 500.1]], [0, 1, 2, 3, 4, 5], [0, 166.7, 333.4, -500.1, -333.4, -166.7]),
    (6, 1000.2, [[500.1, 500.1]], [3], [-500.1]),
    (6, 1000.2, [[166.7, 166.7], [333.4, 333.4]], [1, 2, 4, 5], [166.7, 333.4, -333.4, -166.7]),
])
def test_inspect_absolute_hz(tmp_path, capsys, size, rate, bands, bins, hz):
    cfg = data()
    cfg['acquisition']['sampling_frequency_hz'] = rate
    cfg['pipeline']['partitioning']['window_size'] = size
    cfg['pipeline']['temporal_analysis']['frequency_selection']['ranges'] = bands
    path = tmp_path / 'bands.yaml'
    path.write_text(yaml.safe_dump(cfg))
    assert main(['inspect', str(path)]) == 0
    derived = json.loads(capsys.readouterr().out)
    assert derived['bin_spacing_hz'] == (166.7 if rate == 1000.2 else 1000)
    assert derived['selected_bins'] == bins
    assert derived['selected_frequencies_hz'] == hz


@pytest.mark.parametrize("bands", [
    [], [[-1, 0]], [[0, 18501]], [[1, 2]], [[2000, 1000]], [[0, float('inf')]],
    [[float('nan'), 0]], [[False, 1]], [['0', 2000]],
])
def test_reject_invalid_absolute_hz(bands):
    cfg = data()
    cfg['pipeline']['temporal_analysis']['frequency_selection']['ranges'] = bands
    with pytest.raises(ValidationError):
        RunConfig.model_validate(cfg)

def test_cooperative_fusion():
    cfg=data()
    del cfg['cooperative_fusion']
    assert RunConfig.model_validate(cfg).cooperative_fusion is True
    for value in (False, True):
        cfg['cooperative_fusion']=value
        assert RunConfig.model_validate(cfg).cooperative_fusion is value

def test_independent_algebra():
    cfg = data()
    cfg.pop("algebraic_simplification", None)
    assert RunConfig.model_validate(cfg).algebraic_simplification is None
    for value in (True, False):
        cfg.update(algebraic_simplification=value, cooperative_fusion=not value)
        assert RunConfig.model_validate(cfg).algebraic_simplification is value
    with pytest.raises(ValidationError):
        RunConfig.model_validate(dict(cfg, algebraic_simplification="true"))

def test_playback_defaults():
    cfg = data()
    del cfg['steady_state'], cfg['nsight']
    model = RunConfig.model_validate(cfg)
    assert not model.steady_state
    assert model.nsight.model_dump() == dict(enabled=False, cuda_graph_trace="node", cuda_trace="auto",
                                            task_attribution=True, warmup_seconds=2.0, capture_seconds=5.0)
    cfg.update(steady_state=True, nsight=dict(enabled=True, warmup_seconds=0, capture_seconds=0.25))
    cfg['outputs']['export_hdf5'] = False
    assert RunConfig.model_validate(cfg).nsight.enabled
    assert RunConfig.model_validate(cfg).nsight.task_attribution
    Draft202012Validator(schema()).validate(cfg)


@pytest.mark.parametrize("field,value", [("cuda_graph_trace", "kernel"), ("cuda_trace", "hardware")])
def test_invalid_nsight_mode(field, value):
    cfg = data()
    cfg["nsight"][field] = value
    with pytest.raises(ValidationError, match=field):
        RunConfig.model_validate(cfg)
    assert not Draft202012Validator(schema()).is_valid(cfg)


@pytest.mark.parametrize("attribution", [True, False, None])
def test_resolve_whole_graph_trace(tmp_path, capsys, monkeypatch, attribution):
    monkeypatch.delenv("_HOLODOPPLER_NSYS_CHILD", raising=False)
    cfg = data()
    cfg["nsight"] = dict(enabled=True, cuda_graph_trace="graph", cuda_trace="software")
    if attribution is not None:
        cfg["nsight"]["task_attribution"] = attribution
    Draft202012Validator(schema()).validate(cfg)
    settings = tmp_path / "graph.yaml"
    settings.write_text(yaml.safe_dump(cfg))
    assert main(["resolve", str(settings)]) == 0
    result = capsys.readouterr()
    assert yaml.safe_load(result.out)["nsight"]["task_attribution"] is False
    warning = "Warning: nsight.cuda_graph_trace is graph. Task attribution has been disabled.\n"
    assert result.err == (warning if attribution is not False else "")
    monkeypatch.setenv("_HOLODOPPLER_NSYS_CHILD", "1")
    assert not load(settings).nsight.task_attribution
    assert not capsys.readouterr().err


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
    (('pipeline','partitioning','window_size'),1),
    (('pipeline','partitioning','sample_stride'),2),
    (('pipeline','propagation','distance_m'),0),
    (('pipeline','propagation','normalization'),'invalid'),
    (('pipeline','propagation','output_kernel'),True),
    (('pipeline','propagation','padding_yx'),[0,1]),
    (('pipeline','temporal_analysis','frequency_selection','ranges'),[[4,65]]),
    (('pipeline','temporal_analysis','frequency_selection','ranges'),[[8,4]]),
    (('pipeline','temporal_analysis','frequency_selection'),dict(method='native_bins', ranges=[[4,65]])),
    (('pipeline','temporal_analysis','frequency_selection'),dict(method='native_bins', ranges=[[8,4]])),
    (('pipeline','temporal_analysis','frequency_selection'),dict(method='signed_hz', ranges=[[0,1]])),
    (('pipeline','temporal_analysis','transform_order'),'unknown'),
    (('pipeline','temporal_analysis','normalization'),'forward'),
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
    assert set(pipeline) == {'partitioning', 'filter2d', 'propagation', 'temporal_analysis', 'postprocessing', 'cao'}
    assert pipeline['cao'] is None
    assert pipeline['filter2d'] is None
    assert 'execution' not in config
    assert 'shape_yx' not in config['acquisition']
    assert profiles()[name].derived()['output_stride_raw_frames'] == (64 if name == 'fast_pca' else 32)
    assert pipeline['propagation'].pop('normalization') == 'backward'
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


def test_supported_profiles_and_formats(generated):
    assert {path.stem for path in (generated / 'configs/profiles').glob('*.yaml')} == {
        'fast_fft', 'fast_pca', 'fast_fft_cao', 'fast_pca_cao', 'oct', 'oct_cao', 'oct_cao_depth', 'oct_cao_depth_8'}
    for fmt in ('auto', 'holo'):
        config = data()
        config['input']['format'] = fmt
        RunConfig.model_validate(config)
        Draft202012Validator(schema()).validate(config)
