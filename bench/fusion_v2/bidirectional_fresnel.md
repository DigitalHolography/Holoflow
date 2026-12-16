# Bidirectional Fresnel propagation

## Decision

Use the **R2C sensor load callback** for both output sets on this RTX 3090.
For HoloDoppler's three maps, the strongest candidate for integration
is a paired cuFFTDx row transform followed by a column transform that
accumulates all moments in registers. For the four bidirectional maps,
prefer cuFFT with chirp load and power store callbacks followed by one
joint reduction. It has the best observed median and needs no specialized
cuFFTDx schedule. These recommendations concern this fixed geometry and
band. The study leaves the production graph unchanged.

| Resident 32-frame packet | Three maps | Four maps |
|---|---:|---:|
| Full temporal C2C with direct bin selection (B0) | 205.02 µs | 202.30 µs |
| Best R2C cuFFT (B4) | 180.49 µs | **175.27 µs** |
| Best R2C cuFFTDx (D3 paired parallel g1) | **163.01 µs** | 181.30 µs |
| Fastest path, packets/s | 6,135 | 5,706 |
| Equivalent input frames/s | 196,305 | 182,579 |
| Time saved vs B0 | 20.49% | 13.36% |
| Speedup vs B0 | 1.258× | 1.154× |

Both winning paths beat B0 in all seven rotating rounds. For three
maps D3 beat B4 by 9.69% in packet time and 12.65% in spatial time,
winning all seven rounds in each comparison. For four maps B4 beat
D3 by 3.33% in all seven packet rounds, below the 5% threshold.
The best spatial-only four-map median was B0 at 141.24 µs. Most of
the four-map gain over B0 comes from the temporal stage.

Pairing the intermediates cut packet time by 14.38% for three maps
and 14.05% for four, holding parallel rows and fused serial columns
fixed. With paired parallel rows, fusing the column reduction saved
28.97% and 19.53% respectively over writing the fields. Each comparison
won seven rounds. Serial versus parallel row execution differed by
less than 3% in this schedule, leaving that choice unresolved.

The dual chirp and single batch together saved 12.24% and 7.29%
over the two independent batches. B2 was slower than B3 for both
sets, despite the shared multiplications. B5 avoided the power stack
but took 9.59% and 35.57% longer than B4. The clear, atomic adds and
output conversion are included. These timings do not isolate the cost
of each instruction or establish a hardware bottleneck.

## Workload

The [fast FFT profile](../../example/HoloDoppler/configs/profiles/fast_fft.yaml)
uses 32 real frames of 320 rows by 512 columns sampled at 37 kHz.
The inclusive 8–16 kHz band admits bins 7–13, or 8,093.75–15,031.25 Hz.
Pair each bin `k` with `32-k` in the full transform. Neither DC nor Nyquist
participates. Both forward transforms are unscaled. The spatial FFT uses
no padding or shift. The resident complex64 lens is

$$
Q(y,x)=\exp\left(\frac{i\pi(20\,\mu\mathrm{m})^2}{(852\,\mathrm{nm})(0.49\,\mathrm{m})}
\left[(y-160)^2+(x-256)^2\right]\right).
$$

For positive frequency $f_k=37000k/32$ Hz, propagate $U_k$ and its
conjugate through the **same** lens. Conjugating the propagated field
would also conjugate the lens and reverse the spatial transform.
The output chirp has unit modulus and drops out of both powers.

$$
p_k=|\mathcal F_{xy}(Q U_k)|^2,\qquad
n_k=|\mathcal F_{xy}(Q\overline{U_k})|^2.
$$

With $S_k=p_k+n_k$ and $D_k=p_k-n_k$, the two benchmarks return the following float32 images in native spatial order.

| Output set | Images |
|---|---|
| Bidirectional | $\sum S_k$, $\sum D_k$, $\sum f_k S_k$, $\sum f_k D_k$ |
| HoloDoppler | $\sum S_k$, $\sum f_k D_k$, $\sum f_k^2 S_k$ |

## What can be saved

Each complex64 plane occupies 1.25 MiB. R2C reduces the temporal output
from 40 MiB to 21.25 MiB. Seven planes (8.75 MiB) feed both directions.
All candidates still perform 14 spatial transforms. A paired chirp kernel
can load each complex input and lens value once per frequency and pixel.
For $U=a+ib$ and $Q=c+id$ the four products give
$(ac-bd,ad+bc)$ and $(ac+bd,ad-bc)$. Actual instruction counts depend on
multiply-add contraction.

| Intermediate | Size per packet | Logical write and subsequent read |
|---|---:|---:|
| Either chirped inputs, row FFT results or final complex fields, 14 planes each | 17.5 MiB | 35 MiB each |
| Power stack, 14 planes | 8.75 MiB | 17.5 MiB |
| Three or four output maps | 1.875 or 2.5 MiB | Final write only |

The paired and separate row layouts carry the same payload. Fusing
the column transforms with the moment calculation can eliminate the
final field and power stacks. These counts exclude cuFFT workspace,
internal FFT passes, cache effects and transaction granularity.
They describe logical traffic. No DRAM counter is inferred from them.

## Implementations

| Label | Spatial work after the temporal FFT |
|---|---|
| Compiler | HoloDoppler-style graph with full C2C temporal input and explicit bin selection. |
| B0 | Full C2C control. Select both signs directly in a cuFFT lens load callback and store float32 power. |
| B1 | Read the R2C result twice, apply the chirp separately and execute two seven-plane cuFFT batches. |
| B2 | Share the four real products in one chirp kernel, then execute one 14-plane cuFFT batch. |
| B3 | Apply the lens and conjugate the negative branch as needed in the 14-plane cuFFT load callback. |
| B4 | Add a power store callback to B3. This is the R2C counterpart of B0. |
| B5 | Accumulate moments directly from the cuFFT store callback with double atomics. Include the clear and float32 conversion. |

B1–B3 read the complex fields in a joint reduction. B0 and B4 use the
same reduction on power. These custom reductions round weighted products
in float32 and accumulate in float64. B4 still reserves a complex cuFFT
destination. B5 also needs double accumulators of 3.75 or 5 MiB. The
[callback plans](bidirectional_plans.hh) use LTO callbacks throughout.

The compiler graph uses `cufft-sensor-load` and
`cufft2-load-store-callbacks` for both output sets. The three-map
version selects `cuda-weighted-sums`. The four-map version uses
three multiplies and four separate sums. The harness concatenates
the maps to expose a single output. B0 avoids both the compiler's
explicit input selection and the final packing pass, making it a
stronger full-spectrum control. Comparing B0 to B4 isolates the change
to R2C and negative-bin reconstruction with the same reduction.

The [cuFFTDx kernels](bidirectional.cu) cover a 2 × 2 × 3 grid.
One block handles both 512-point row transforms, either sequentially
in registers or concurrently with a shared-memory handoff. Each block
loads the sensor coefficient and lens once per sample. It stores transposed
rows as separate complex planes or as a pair of complex values per pixel.
The 320-point column transform reads one branch at a time in both layouts.
The three column schedules are

1. Write complex fields and reduce in a separate kernel.
2. Loop over all 14 transforms for a column, accumulating moments in registers.
3. Execute four transforms per block at a time, combining four partial sums
   in shared memory. The last group contributes only two valid planes.

The fused schedules use two application kernels after the temporal FFT.
The unfused schedule uses three. cuFFTDx handles internal FFT twiddles
and synchronization. The row pair shares indexing and chirp arithmetic.
No reduction in twiddle operations is assumed.

The initial 40-sample column descriptor consumed 255 registers per thread
and used 1,328 bytes of stack for three maps or 2,160 bytes for four.
The measured configuration uses eight samples per thread for rows and ten
for columns. On SM 86, `cuobjdump --dump-resource-usage` reported 40–56
registers for rows, 59–60 for columns without moment fusion and 134–158
for fused columns. The latter still have a higher register cost. The
compiled row and column kernels had zero stack and no local load/store
instructions in the disassembly.

## Measurement contract

Rank CUDA graph replay from the resident 5 MiB uint8 packet through all
requested moment maps. Separately time the part starting with a resident
temporal spectrum. Exclude host transfers, file access, compilation,
plan creation, capture, shifting, averaging, flat-field correction and
display conversion. The resulting rates describe GPU work alone.

Warm all validated paths for at least two seconds per comparison, in
complete cycles of 64 replays per path and buffer mode. Use seven
interleaved round means per path, each covering at least 20 ms
of GPU work. Rank rotating buffers and report same-buffer measurements
separately. Require at least 5% lower median time and six of seven matched
wins against the strongest applicable control to recommend a change.

The first 72 packets of `260108_test.holo` contain 36 distinct packets,
each repeated twice consecutively. Packets 0 and 2 exercise different
inputs. Validation replays all 72 packets. Timing alternates packets 0
and 2 in two input/output slots or reuses packet 0 for the same-buffer
case. Lens and scratch allocations stay resident. The spatial timing
starts with a full 32-plane or one-sided 17-plane complex64 spectrum,
as appropriate. SHA-256 of the 360 MiB payload starting at byte 64 is
`97aba6fa094a49aefb790cae35ace3b857159404bd078a363e8a5c5d47b12357`.

The independent reference propagates real frames in complex128 before
the full time transform and uses both signs directly. Require finite
images with per-pixel error at most
`2e-4 * abs(reference) + 1e-5 * max(abs(reference))`, with the maximum
taken within each map. A small signed residual can disappear under this
criterion if another pixel has very high power, so check cancellation
separately.

The cancellation test sets the lens to unity. A bin-7 impulse makes
both powers $2^{30}$. Two much smaller bin-13 samples separated by
128 pixels, one real and one imaginary, leave a repeating signed power
difference of $0,1,0,-1$. Require the signed first moment to equal that
pattern times 15,031.25 exactly. Check the signed zeroth moment as well
when requested. Traveling waves exercise both band edges alongside
out-of-band tones. The driver also checks seeded random data, zero
input, and both ring slots before and after a full rotation.

## Timing details

The confirmation run `20261215T175221Z` used an RTX 3090, driver 621.47,
CUDA 13.5, cuFFT 12.5.0 and cuFFTDx 1.8.0. The Release build used
`6e02c093` with the local benchmark changes. The archive identifies the
14 source files and the native module by SHA-256.

The initial run `20261215T174932Z` used the same binary and input but
had large early outliers. The first rotating R2C round measured 1,613 µs
and its median was 37.20 µs. The fastest three-map packet median was
163.53 µs with paired cuFFTDx and the fastest four-map median was
175.55 µs with B4. The tables below use only the confirmation run with
explicit warm-up. No individual rounds were discarded.

### Temporal FFT

All times are GPU µs per packet. Parentheses give the minimum and maximum
of the seven rotating round means. Kernel counts exclude copies and clears.

| Temporal transform | Rotating | Same buffer | Kernels |
|---|---:|---:|---:|
| Explicit uint8 to float32, then R2C | 89.23 (88.89–91.82) | 88.97 | 2 |
| C2C with sensor load callback | 65.93 (63.07–66.64) | 63.91 | 1 |
| R2C with sensor load callback | 37.12 (37.02–37.24) | 37.04 | 1 |

R2C with a load callback saved 43.70% over the C2C sensor callback and
won all seven rounds. The explicit conversion path lost to both. The
packet comparisons use the load callback for every R2C path.

All selected temporal planes passed the per-plane tolerance. On synthetic
traveling waves, bin 15 exceeded it on all three paths and bins 29 and 31
also exceeded it on C2C. For example, bin 15 had absolute error about
0.000080 against a 0.0000575 limit on the bin-7 fixture. The archive
records these unused bins separately. The study establishes accuracy for
the selected band only.

### Reading the tables

Packet timings include temporal processing. Spectrum timings start after
the temporal transform. D1 stores separate row planes and D2 pairs them.
Both materialize final fields. D3 fuses the column transform and moment
sum. Serial and parallel describe the two row FFTs. The suffixes g1 and
g4 specify one or four concurrent column transforms. The archive's
`wins`, `speedup` and `saved` fields use B0 as the comparator.


### HoloDoppler maps

| Path | Packet, rotating | Spectrum, rotating | Packet, same | Spectrum, same | Kernels, packet |
|---|---:|---:|---:|---:|---:|
| Compiler | 217.52 (216.62–224.91) | 156.85 (154.49–157.64) | 216.72 | 155.05 | 5 |
| B0 | 205.02 (203.30–206.04) | 145.53 (141.63–150.89) | 205.38 | 143.85 | 4 |
| B1 | 263.10 (251.37–270.10) | 214.92 (213.18–223.46) | 254.52 | 214.76 | 8 |
| B2 | 230.91 (229.51–239.02) | 192.34 (191.58–199.30) | 231.35 | 196.93 | 5 |
| B3 | 192.57 (191.87–202.62) | 155.26 (154.91–161.78) | 197.44 | 156.16 | 4 |
| B4 | 180.49 (176.91–189.00) | 143.38 (139.97–148.67) | 181.62 | 141.32 | 4 |
| B5 | 197.81 (190.02–203.36) | 151.20 (150.60–153.22) | 191.63 | 151.46 | 4 |
| D1 serial | 255.76 (250.78–260.50) | 213.62 (212.33–219.50) | 252.45 | 213.53 | 4 |
| D2 serial | 227.97 (226.29–231.27) | 191.44 (187.68–200.70) | 227.75 | 191.57 | 4 |
| D1 parallel | 251.35 (247.25–260.19) | 212.99 (209.91–219.22) | 251.66 | 215.18 | 4 |
| D2 parallel | 229.50 (226.02–237.52) | 194.87 (188.18–199.30) | 234.14 | 191.67 | 4 |
| D3 separate serial g1 | 195.22 (191.57–199.00) | 155.04 (151.91–160.03) | 192.74 | 154.12 | 3 |
| D3 paired serial g1 | 164.38 (162.50–174.04) | 128.27 (127.69–135.35) | 163.64 | 128.56 | 3 |
| D3 separate parallel g1 | 190.39 (189.96–191.49) | 153.25 (151.65–156.85) | 193.13 | 153.56 | 3 |
| D3 paired parallel g1 | 163.01 (161.36–169.34) | 125.24 (124.37–129.14) | 162.92 | 125.10 | 3 |
| D3 separate serial g4 | 201.96 (201.01–213.86) | 164.02 (162.82–169.25) | 201.95 | 164.33 | 3 |
| D3 paired serial g4 | 175.03 (174.07–181.99) | 138.00 (137.08–143.44) | 175.97 | 142.40 | 3 |
| D3 separate parallel g4 | 199.92 (197.98–206.76) | 164.39 (161.15–176.28) | 204.63 | 164.54 | 3 |
| D3 paired parallel g4 | 176.02 (173.89–179.69) | 138.38 (136.52–144.59) | 175.78 | 140.23 | 3 |

### Bidirectional maps

| Path | Packet, rotating | Spectrum, rotating | Packet, same | Spectrum, same | Kernels, packet |
|---|---:|---:|---:|---:|---:|
| Compiler | 412.31 (402.47–420.17) | 339.55 (335.41–360.14) | 403.77 | 347.87 | 11 |
| B0 | 202.30 (201.05–203.51) | 141.24 (139.04–146.00) | 202.51 | 142.01 | 4 |
| B1 | 251.00 (249.03–261.91) | 213.23 (210.73–214.18) | 251.79 | 213.74 | 8 |
| B2 | 232.69 (226.48–237.11) | 190.62 (188.53–198.88) | 228.09 | 193.47 | 5 |
| B3 | 189.89 (189.19–202.03) | 153.14 (151.60–158.28) | 189.96 | 152.70 | 4 |
| B4 | 175.27 (174.64–183.78) | 143.32 (137.45–144.62) | 178.16 | 138.19 | 4 |
| B5 | 237.61 (233.46–243.26) | 194.93 (194.60–203.07) | 233.17 | 198.15 | 4 |
| D1 serial | 249.63 (248.13–255.41) | 213.89 (207.25–220.92) | 249.27 | 215.00 | 4 |
| D2 serial | 226.28 (225.15–233.15) | 187.11 (186.11–190.87) | 229.67 | 188.29 | 4 |
| D1 parallel | 248.41 (245.77–259.15) | 208.27 (207.87–209.81) | 249.83 | 210.24 | 4 |
| D2 parallel | 225.31 (221.95–226.17) | 186.35 (183.36–190.69) | 225.85 | 187.62 | 4 |
| D3 separate serial g1 | 215.07 (211.09–232.62) | 175.48 (171.86–179.34) | 214.17 | 179.27 | 3 |
| D3 paired serial g1 | 186.51 (183.89–191.90) | 148.76 (144.77–150.47) | 187.10 | 147.08 | 3 |
| D3 separate parallel g1 | 210.94 (210.19–219.40) | 172.57 (170.55–179.70) | 216.09 | 171.93 | 3 |
| D3 paired parallel g1 | 181.30 (180.59–188.59) | 145.01 (143.77–147.63) | 181.67 | 144.34 | 3 |
| D3 separate serial g4 | 224.15 (221.12–230.54) | 182.99 (181.67–184.13) | 221.55 | 183.02 | 3 |
| D3 paired serial g4 | 195.30 (193.63–203.88) | 158.83 (156.73–161.85) | 196.30 | 158.73 | 3 |
| D3 separate parallel g4 | 220.00 (218.24–232.04) | 190.69 (180.65–197.30) | 224.22 | 186.13 | 3 |
| D3 paired parallel g4 | 198.20 (192.44–206.03) | 161.04 (155.97–163.95) | 198.98 | 160.87 | 3 |

### Validation and cost

Both full runs passed 6,004 comparisons each (79 configurations and
scopes × 76 inputs), plus 38 exact cancellation checks per run.
The worst final-map error was 0.079 times its allowed error.
The confirmation run recorded 1,106 finite positive round means across
both buffer modes, with 21.07–24.27 ms per measured round. The per-group
warm-ups took 2.03–2.48 seconds. The five comparisons took 142.0 seconds
including oracle creation, setup, validation and timing, versus 142.1
seconds for the first run. No CI overlap was detected.

The cuFFT plans in B0–B5 reported zero additional workspace. The
cuFFTDx row blocks requested 4 or 8 KiB of shared memory for serial or
parallel execution, respectively. Column blocks used 2.5 KiB with one
transform or 10 KiB with four. The reported counts cover top-level
kernel nodes in a separate capture of the same operations.

## RTX 5090 compiler comparison

The automatic compiler path used `cufft-hermitian-load` and `cuda-weighted-sums`.
It saved **39.30%** of the previous compiler's rotating packet time and
**16.27%** versus B4, the fastest selected benchmark control. It won all
seven matched rounds against every alternative. For this band, expanding
on the spatial FFT load was faster than forming both products on R2C store.

| Three-map packet | Rotating median µs | Round range µs | Same-buffer median µs |
|---|---:|---:|---:|
| Compiler with Hermitian lowering disabled | 63.69 | 63.62–64.47 | 58.26 |
| B0 | 52.93 | 50.78–55.22 | 50.39 |
| B4 | 46.17 | 45.19–46.40 | 44.61 |
| D3 paired parallel g1 | 57.37 | 57.29–61.28 | 55.85 |
| Automatic compiler | **38.66** | 37.85–40.25 | **35.74** |
| Forced paired R2C store | 62.79 | 61.70–64.42 | 57.17 |

Archive `v2/hermitian/20261216T130544Z/fresnel` used the compiler patch on
`52ef0a1a`, CUDA 13.5, cuFFT 12.5 and driver 621.47. The archived
`resident.py` called `bidirectional.measure` with these six packet candidates.
All passed 72 recorded packets and four synthetic cases. The rotating ring
used 28 slots alternating two inputs. The 89-second study timed GPU-resident
32 × 320 × 512 uint8 packets through three packed maps. It excluded transfers,
file I/O, display, the four-map workload and the rest of the schedule grid.
The synthetic temporal diagnostics again exceeded tolerance at unused bin
15 on both paths and bins 29 and 31 on C2C. All selected bins passed.

Unprofiled HoloDoppler playback in the same archive looped 72 CPU-cached
packets with downloads of all three float32 maps to the host. SVD, sliding
averages, contrast and HDF5 were disabled. Each build ran separately with
one second of warmup and three consecutive two-second measurements.
Median throughput rose from **7,608.5 to 7,713.3 packets/s** (+1.38%).
This small difference between separate runs is inconclusive.

## Reproduce

Use the [study driver](bidirectional.py) from a configured MSVC developer
shell with benchmarks, testing and Python enabled. Set
`FRESNEL_BENCH_CUDA_ARCH` to match the GPU (86 here). The only recording
input is a v66, 8-bit, 512 × 320 HOLO file. The driver fixes the numerical
parameters listed above independently of any local playback options.

```powershell
cmake -P bench/fusion_v2/build_native.cmake
$recording = Join-Path $HOME 'Documents/holofiles_data/260108_test.holo'
.venv/Scripts/python.exe -u bench/fusion_v2/bidirectional.py $recording
```

Add `--check` for the first three packets and synthetic fixtures without
the timing rounds. The full command validates every candidate before
timing and chooses the faster validated R2C implementation for the packet
measurements. The study saves its manifest, individual samples, repetition
counts, backend evidence and errors under
`%LOCALAPPDATA%/Holoflow/studies/v2/bidirectional/<run-id>`.

Pass `--compare-hermitian` to also compare the compiler's automatic load
callback (`auto`) with a paired R2C store callback (`paired`) in the three-map
packet study. Both must report the expected Hermitian backend and retain
the weighted reduction. The original `compiler` control keeps Hermitian
lowering disabled. Earlier measurements above omit the two new candidates.
