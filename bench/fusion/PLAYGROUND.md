# Compiler playground

Use [playground.py](playground.py) to compare the same ordered outputs
under independent algebra and fusion controls. The runner compiles through
the production C++ registry, validates changed inputs, then optionally
measures resident CUDA Graph replay. Use the existing [study](README.md)
for experiments with implementation-specific handwritten alternatives.

## Run a pilot

Run these commands at the repository root in PowerShell. Use a configured
Release tree with benchmarks and tests enabled. For a fresh iteration
tree on an RTX 3090, the CMake setting `-DPROJECT_CUDA_ARCHS=86-real`
targets only the installed architecture. Check the GPU before choosing an
architecture. Changing this setting on an existing tree recompiles its
CUDA objects.

```powershell
.\.codex-msvc.cmd cmake --build --preset build-Release --target _fusion_gpu
.\.codex-msvc.cmd ctest --preset test-Release -R Fusion
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B -u bench/fusion/playground.py --suite small --selection ablation --seconds 120 --out build/study/small
```

The runner checks for other study processes and local CI activity. It
prints the completed count, elapsed time and projected remaining seconds.
The budget applies at case boundaries. Exit code 2 with a progress record
means the budget or case limit was reached. Repeat the command with the
same output directory to resume. Bad arguments can also return 2, with
usage information. Exit code 0 means the selected set is complete.

Inspect the first failing case before running a corrected build into a
fresh directory. Keep both the immutable `manifest.json` and the
`cases.sqlite` journal. The manifest includes binary and source hashes,
GPU identity, compiler options, measurement mode and inventory digest.
The journal contains one compressed JSON record per case. Read records
through `playground.rows`. A partial set cannot certify its missing cases.

## Select graphs

| Suite | Coverage | Limit |
|---|---|---|
| `small` | All 12,021 live DAGs with one through four Abs, Square or Add operations on one float32 vector | One or two distinct ordered exports of operations. The vector has 16 elements. |
| `mixed` | 32 variants per family using maps, masks, reductions, spectra and matrix products | Each construction has five binary choices. |
| `generated` | 32 different topologies per family with 10–18 live operations | One through four terminals, using a bounded pointwise vocabulary. |
| `sensor` | 32 development cases per spatial size for shared FFT results | Four temporal lengths, two input types, two normalizations and two callback settings. |
| `product-fft` | 11 development cases per spatial size for U8 matrix products feeding weighted FFT2 | Both matrix ranks, shifted and transposed coefficients, partial row groups, complex and magnitude outputs, and fallback controls. |

The `product-fft` suite defaults to `odd`, `camera` and `large`. All use 32 input
rows. The odd image tests the separate operations. Additional controls export
the product, materialize a copy, disable individual callbacks or preserve the
original matrix rounding. The four-window case retains columns 15 through
31 from a transposed coefficient matrix. To time both sensor sizes use
`--suite product-fft --size camera --size large --mode rotating`.

The compiler estimates logical traffic for both separate and combined
matrix products. It counts each operand once, the output once, and one
write and one read of the complex intermediate between FFT axes. In the
combined schedule, blocks revisit the U8 data for each group of modes.
The estimate excludes those repeated loads and cache effects. Use replay
timings to compare group sizes.

The [counting argument](../../doc/agents/fusion-and-decomposition.md#counting-small-graphs)
explains the exact scope. The structural tests compare two generators and
check an independent partition oracle on all 4,730 ordered topologies.
They consider both connected regions and siblings that read a common
external value. They do not measure every legal partition.

The larger suites default to the development split at two small sizes.
Use `--family` to restrict a run and `--size` to choose a shape. Repeat
the size option to include several. The primary timed shape is `tile`.

| Size | Depth | Height | Width |
|---|---:|---:|---:|
| `odd` | 7 | 5 | 11 |
| `even` | 8 | 8 | 16 |
| `tile` | 16 | 128 | 192 |
| `camera` | 32 | 320 | 512 |
| `large` | 32 | 800 | 1024 |

```powershell
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B -u bench/fusion/playground.py --suite mixed --selection ablation --out build/study/mixed
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B -u bench/fusion/playground.py --suite generated --selection ablation --out build/study/generated
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B -u bench/fusion/playground.py --suite mixed --family projection --size tile --selection ablation --mode rotating --out build/study/projection
```

Use `--split held-out` after freezing the selection policy. A family
includes every size and seed. Never report a family used for tuning as
an independent evaluation. Keep unsupported cases and missing measurements
visible in the totals.

## Read a comparison

`--selection ablation` records five policies for each case.

| Record | Algebra | Fusion |
|---|---|---|
| `primitive` | Off | Off |
| `algebra` | On | Off |
| `fusion` | Off | On |
| `heuristic` | Choose one equivalent form first | On |
| `both` | Compare up to three distinct forms using their fused costs | On |

The heuristic is the existing algebra planner. Joint selection also
considers the source and a canonical form when they differ. Equal costs
retain the heuristic. Only the winner reaches buffer allocation and task
creation. A compiler trial is a prediction. A measured win requires
correct matching replays of the competing implementations.

Check all exported shapes, types and values against NumPy and the
primitive result before interpreting timing. The rotating measurement
uses several resident buffers and validates two different inputs after
rebinding. `same` and `evicted` are separate cache experiments. Each timed
policy has seven interleaved round means in microseconds, with its replay
counts. Compare matched rounds as well as medians. A backend label and the
captured kernel count describe different aspects of the work.

Compilation includes graph construction and the selected kernel's runtime
compilation. The capture and initial launch have a separate measurement.
The policy order can warm caches for later candidates. Use fresh processes
and controlled `HOLOFLOW_NVRTC_CACHE_DIR` locations for cold start claims.
Application throughput and latency need a separate run with queues,
transfers and identical recording windows.

## Operation pairs

The registry check takes the Cartesian product of the public NumPy
factories. Each ordered pair has a defined input and attribute domain.
A positive example demonstrates one legal connection. A rejection
applies only to the tested domain. This check does not enumerate every
axis, dtype, layout or input position that could be connected.
Source operations need the Python package and scheduler. Keep both
native binaries from the same build.

```powershell
.\.codex-msvc.cmd cmake --build --preset build-Release --target _fusion_gpu holoflow_python_package
$env:PYTHONPATH = (Resolve-Path 'build/msvc-multi/python/Release').Path
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/pair_probe.py --out build/study/resident
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/pair_probe.py --scope sources --out build/study/sources
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/pair_rejections.py --out build/study/rejections
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/pair_summary.py --resident build/study/resident --sources build/study/sources --rejections build/study/rejections --out build/study/pairs.json
```

## Independent schedules

Keep the hand-written schedules in [explicit_schedules.py](explicit_schedules.py)
outside the optimizer. The comparator checks the odd and even versions
before timing a larger graph. Its primitive, joint and explicit paths
run in the same process. Use a fresh directory for each run. A pilot
uses only development cases.

```powershell
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/compare_schedules.py --pilot --suite mixed --size tile --out build/study/pilot
```

Freeze the binary, source and protocol before selecting the held-out
split. For each of `mixed` and `generated`, run the ablation with
`--split held-out --mode rotating --size tile`, a matching original
compiler run with `--selection heuristic`, and the comparator with
`--split held-out --size tile --frozen-binary SHA256`. Supply the
archived binary directory and its manifest for the original compiler.
Use enough time or resume to complete the selected populations. Compare
medians across processes. Only rounds measured together can be paired.

## Offline report

Pass repeated `--run NAME=DIRECTORY` arguments for separate runs.
Associate a previous compiler and explicit schedules with a primary
run by using the same name for `--baseline` and `--independent`.
Use `--history` for earlier development evidence with a different
measurement script. Use `--applications` for separately validated
application and kernel records.

```powershell
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/playground_report.py --run small=build/study/small --pairs build/study/pairs.json --out build/study/report
```

Open `build/study/report/index.html` in a browser. Keep the directory
together so the viewer can load individual records on demand. A change
of algebraic form, a change in fusion groups and a measured win are
separate events. Filter by each when diagnosing a decision.

### Certify a held-out family

Pin both native snapshots. Keep each binary, its manifest and its
compile commands in an immutable directory. Pass the original compiler
snapshot to the runner with `--binary-dir` and `--baseline-manifest`.
The original compiler runs the current measurement harness. An older
timing journal with a different measurement protocol belongs under
`--history`.

The following example assumes a complete set of mixed journals, with
`-qa` for the two small validation shapes, `-tile` for the rotating
measurement and `-repeat` for a fresh process. Repeat the arguments
under a second label for generated graphs. Use the binary digests
recorded when the comparison was frozen.

```powershell
$study = "build/study"
$new = Get-Content "$study/candidate/manifest.json" -Raw | ConvertFrom-Json
$old = Get-Content "$study/original/manifest.json" -Raw | ConvertFrom-Json
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/playground_report.py `
  --frozen-binary $new.binary --frozen-manifest "$study/candidate/manifest.json" `
  --baseline-binary $old.binary --baseline-manifest "$study/original/manifest.json" `
  --run "mixed-qa=$study/new-qa" --baseline "mixed-qa=$study/old-qa" `
  --run "mixed=$study/new-tile" --baseline "mixed=$study/old-tile" `
  --independent "mixed=$study/explicit-tile" `
  --repeat "mixed=$study/new-repeat" --baseline-repeat "mixed=$study/old-repeat" `
  --independent-repeat "mixed=$study/explicit-repeat" --out "$study/held-out-report"
```

Attach corresponding repetitions in the same order. Keep the initial
screen and the repetition separate. Compare against both the absolute
fastest median and the joint replay in the independent process. Large
differences between the two joint runs limit the conclusion. A complete
repeat must include the same case in all three processes. An omitted or
failed case cannot certify coverage. Filter on tail history for losses
above 15%, including ones seen only on a later trial.
