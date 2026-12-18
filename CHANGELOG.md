# Changelog

All notable changes to Holoflow are documented in this file.

The `v0.1.0-dev.6` through `v0.1.0-dev.8` releases were produced from the former
`refactor` branch. The current `main` release line diverged after
`v0.1.0-dev.5`; `v0.2.0-dev.1` establishes the new common release baseline.

## v0.3.0-dev.0 (2026-12-18)

### Feat

- **ui**: remove patient, eye, session and next acquisition from the top bar
- **main_window**: install default parameters
- **camera_config**: browse button for camera config
- **presets**: added presets in the repo

### Fix

- **config**: camera config saved
- doppler now use camera mode
- **registration**: use plain cross-correlation with averaged frozen reference and score gating, as in Holovibes
- **configuration**: no need to update old config files
- **settings**: start index and end index fixed + camera mode is loaded.

## v0.2.0-dev.11 (2026-12-17)

### Feat

- **merge**: main into this branch
- **ui**: invalidate change of parameters instead of launching wrong pipeline
- **queue_estimator**: add queue estimator
- **preferences**: add minimum spin for focus slider
- **image_rendering**: focus slider and spin now use event to bypass pipeline update. (slider range can be edited in preferences > image rendering)
- **oct**: run OCT in the main pipeline with live 3D cut navigation
- open OCT slice views and lock slice navigation behind Space
- add offline OCT viewer mode and live 3D cuts

### Fix

- **fresnel_diffraction**: I opted in back cuda graph for fresnel diffraction. The event is treated in prepare_cuda_graph_launch  which is a hook called before launching the graph each frames
- **main_window**: refresh and validate export paths before pipeline updates
- **queue_estimator**: estimation is now better
- **manager**: removed warning when changing focus in LSCI
- **oct**: removed the useless bar display on each view
- **oct**: address review comments on session errors, memory limit and cut ranges
- **graph_builder**: effective source batch (used in fps calculation) is now correctly set in camera mode

### Perf

- **oct**: fuse input conversion into FFT and abs/fftshift into 3D cuts, add wheel slice resize, validate Fresnel cut ranges
- **oct**: fuse input conversion into FFT, abs/fftshift into 3D cuts, wheel to resize slices
- run OCT playback as one continuous graph

## v0.2.0-dev.10 (2026-12-15)

### Feat

- **ui**: warning added, needs testing
- **camera**: pausing camera pauses acquisition (with new pause callback)
- **merge**: merge main into this branch. not main, but a branch that will be on main and that was merged with main
- add registration ellipse configuration for image export motion compensation
- **export**: finalized average image export with motion compensation
- **export**: add export of averaged image and started working on motion compensation
- **export**: added PNG and JPG format in UI dropdown
- **merge**: main into this branch
- **ui**: theme personalizable + displacement of UI + pop up + default values

### Fix

- **tests**: timeout from 10 sec to 20 sec
- **ffmpeg.cc**: make h264 limits clear with comments and better name
- reduce writer batch_size for better queue UI update + fix vp9 encoding with multithreading to make it usable
- codec not working for big images
- **camera**: removed the cancel in execute since the scheduler already call it. This call was making pause cancel before pausing sometimes.
- reuse unchanged average image tasks
- reject undersized export registration images
- complete averaged image export
- wip (switching repo)
- convert processed frames before recording
- **registration**: remove invalid registration correlation display
- prevent drift in long image averages
- **motion-compensation**: changed reference to avoid drifting on long image averaging
- **export**: handle idle paths and long-run motion shifts
- remove undefined path from recording success log
- correct FFmpeg archive root path
- pin FFmpeg to retained Windows release
- **ui**: default to Mono8 + clean of methods and attributs in main_window.cc
- **ui**: power mode stuck in hover mode

### Refactor

- consolidate registration device buffers, bc guilhem said so
- **ui**: first window removed, reload button added and dropdown for loading settings file
- **ui**: images added
- **ui**: whole refactor of the UI based on the branch refactor-ui-application

## v0.2.0-dev.9 (2026-12-10)

### Fix

- **graph_builder**: effective source batch (used in fps calculation) is now correctly set in camera mode

## v0.2.0-dev.8 (2026-12-08)

### Feat

- remove auto queue size + improve UI

### Fix

- accumulation's validation is now cleared correctly
- test now pass

## v0.2.0-dev.7 (2026-12-03)

### Fix

- **import_widget**: file crash on startup + clang-format + license

## v0.2.0-dev.6 (2026-12-02)

### Feat

- **ui**: main into feat/collapse + clang
- **ui**: licenses added and clang
- **ui**: preferences pannel changed for left label, right interactible policy + no background for collapsible items
- **UI**: save layout preferences and inclusion of a policy layout in the preferences
- **main_window**: the world collapses ! (all left panels are collapsible) + the processing window is now resizable with mouse
- hide useless param and removed batch size from monitor
- fix some UI stuff
- changed queue plan parameters + moved it to a separate file
- better queue size targeting based on available VRAM and frame size
- deduce batched queue size automatically (toggle)

### Fix

- resolve Holovibes build and AVI rate test failures
- merge request
- input batching size is now well deduced from frame sizes
- UI + moved input batching to pipeline_queues widget
- system monitor batch size visual cropping of the value
- fps calculation was wrong when in auto planning
- filename typo + better UI
- reworked the batching strategy
- **export_widget**: file line edit is now larger to make its content readable
- cudafftXtExec don't apply normalisation, the problem came from the scaling to string conversion
- **flatfield**: removed scaling after inverse fft since cuda function already normalize the result
- handle recording writer failures and validate export frame rates
- deploy FFmpeg DLLs for Holovibes tests
- link pipeline settings in holovibes tests
- avoid duplicate GPU input queue in PCA pipeline
- honor time stride for CPU and GPU processing
- handle fractional MPEG-4 export frame rates
- validate AVI frame rates and consolidate MJPEG setup + fix error message
- configure MJPEG format and quality
- **export**: changed video export frame rate to input_sampling_frequency_hz/time_stride

### Refactor

- **ui**: collapsible class in new files

## v0.2.0-dev.5 (2026-12-01)

### Feat

- **records**: filename created is now personalizable
- record queue count is now enabled only when the camera is used and format is holo and record type is Raw
- **UI**: clean of preferences UI
- queue update when record is stopped
- flushing is done on a different thread to prevent pipeline blocking
- execute and flush_to_disk are now factorized
- npyfile & holofile sinks now handle disk errors correctly
- grabbers restart count limitation when buffer data are not validated
- pixel_pitch is now loaded correctly from holofile & camera + added spin to edit it (holofile pitch are in micrometters
- doc
- added pixel_size deduction from camera/holofile
- **holonp**: expand NumPy node coverage and centralize tensor utilities
- **holonp**: add analytical NumPy operations
- **holonp**: add reductions and element-wise math operations
- **holonp**: fresnel addded
- **holonp**: asarray with complex added
- **holonp**: square fixed and tests added
- numpy square node implem (TODO: add tests)
- **holonp**: exp added
- fix grabber dsynchro (TODO fix start pipeline after stop filling frames without poping)
- fix configure UBs
- holocam compiles and is integrated in holotask and holovibes
- replaced old camera nodes with a unified one (TODO implem update methods + update graphbuilder + add pixel_pitch getter on camera interface)
- added recording on Camera pimpl (TODO fix compiler errors + remove old camera nodes in holotask to make a unique CameraTask)
- acquisition loop + recording primitives (TODO implem all record related method in camera_pimpl)
- Grabber abstraction (TODO configuration implems + acquisition_loop and recordSessions)
- begin camera refacto (TODO bank/grabber discover, grabber abstraction, camera_pimpl with acquisition thread and multi buffer record)
- implem S991 camera (TODO test it + factorize S711 & S991 code)
- **local-pca**: less log for more perf
- **local-pca**: restored in the main-way how the fftshift is done
- **UI**: xy-processed can be flipped
- **UI**: new preferences that load the correct nb of frame to record for the whole video
- **local-pca**: time stride now works
- **local-pca**: try better batching on tile gathering, covariance, reconstruction, and accumulation
- **local-pca**: no limit on batching
- **local-pca**: limitation of local-pca-heev changed
- **local-pca**: one error management stealing computation power
- **local-pca**: parallelisation of kernels
- **pca-local**: pixel size changed
- **local-pca**: pixel_size fixed
- **local-pca**: dependencies corrected
- **local-pca**: cuSolverDX
- **local-pca**: fftshift added post pca
- **local-pca**: added pca like holofile + some clean of old pcas
- **local pca**: adjustment, local PCA is like global PCA but local. Trying to implement local pca lsci now
- **local-pca**: added local-pca + UI organisation
- **pca**: clean UI
- **PCA_lsci**: added lsci pca
- **contrast**: merge main in here
- add pipeline start progress bar (estimation is based on frame_record count)
- node cancellation is now done properly by calling cancel virtual method on each node after a cancel has been requested (when a record is cancelled it deletes the incomplete file correctly)
- the number of recording queue is now configurable in the export widget
- fix recording status color & added elapsed time in the recording monitor
- multi record queue works until all the queue are used after what you cannot start new records
- implem multi buffer record (TODO connect events using the ids)
- moved record queues from system monitor to its own widget
- changed the circular CameraBufferQueue to a queue based on freelist to prevent reader B to slow reader A
- system monitor now show the writing speed of the record (TODO move the record related widgets to a separated widget)
- begin refacto (CameraBufferQueue & Grabber | TODO Recorder and Camera)
- add stop record + camera buffer queue clear on execution cancellation (not tested)
- changed color and text format of record queue progress bar
- record queue now show already acquired frames and frames written to disk
- record queue metrics is now connected to the recording_update event (the ametekS711 uses it the holofile node does not for the moment)
- don't fail record if there is enough buffers in the buffer queue
- camera now allocates enough buffer for the record
- implem record on s711 buffers (not tested yet)
- added MTGrabber with multithread callback
- fix camera buffer queue
- added the ui (not connected to backend yet) + holofile writer flushing method + simple recorder implem (TODO connect UI and recorder + make pipeline use the BufferQueue)
- added CameraBuffer queue to handle 2 readers (pipeline & record) (not yet used) + fix typo in S711 config file
- **test**: even more tests
- **tests**: add edge-case coverage for HolonP and Holoflow core
- **test**: cmakelist corrected
- **test**: add compiler and scheduler tests
- split core tests in different files
- change holoflow testsuit architecture (TODO split core tests in differentf files + add more tests on compiler/scheduler)
- **pipeline**: new pref to keep configuration
- **contrast**: flatfield
- **contrast**: pct added in the pipeline
- **contrast**: try to fix the bug with white corners
- **tasks**: wait for all sections to initialize constant tasks
- **tasks**: merge result with main
- **tasks**: empty.cu becomes const
- **tasks**: add constness and running once the const tasks
- **holoflow**: deduce constant tasks
- **resize**: implemented GPU bilinear resize algorithm
- **export**: image exported in square format to correct size for videos
- **sinks**: implemented ffmpeg sink and UI logic
- **npysink**: add npy sync and tests
- **sinks**: start working on npy format writer
- **contrast**: double to float32
- **contrast**: UI displaced in better places, dynamic UI, stride working for contrast and no limitation
- **contrast**: inverse contrast + strides added
- **contrast**: time window buttons merged
- **spatial_contrast**: 1D and 2D added based on time window
- **spatial_contrast**: new pipeline bidimensional spatial constrast added
- **graph**: graph_build_failure.dot added
- **graph**: made it a preference to dump graph on crash
- **graph**: windows handler added to manage crash. Graph runtime_failure.dot added
- **graph**: dump graph when it crashes. More work to do
- **graphs**: add tests for graph crashing
- **graph**: when app crashes, graph shows at which step in red
- add native Perfetto lifecycle tracing
- improve CUDA graph variant planning
- enable CUDA graphs for aberration correction
- **runtime**: prune section CUDA graphs and expand diagnostics
- **runtime**: add section-level CUDA graphs
- **ui**: add DOT file picker in graph panel + remove view/visualization/pipeline_graph button
- **ui**: graphs can now be seen with a normal/stairs/block/snake format + reload graph visualizer button
- **ui**: rounding (relying on preferences) the floating point values from json (found in the graphs)
- **ui**: new graphvyz visualizer window
- **ui**: clean removal of old function to dump the compiled graph
- **ui**: dump compiled graph linked to the preferences
- **ui**: compiled graph dump preferences are being saved. No real value yet
- added compiled graph preferences ui
- Graph spec dump settings are now working
- **ui**: begin file>preferences dialog box implementation

### Fix

- **graph_builder**: displacement of a long if content into auxiliary function
- **manager**: stop pipeline after failed update
- stop pipeline when input source update fails
- **local_pca_processor**: now local-pca uses aready implemented functions from curaii
- **main_window**: misleading name session_id_ reused. Now changed for better name : session_date_
- record widget is also updated when restoring persistent state
- testsuit
- begin record queue update fix
- merged RecordingSink and Sink<W>
- pipeline stop stops the record correctly
- source file non existence does not crash the entire program at startup anymore
- **contrast-pipeline**: preserve small spatial contrast variance with float accumulation
- record failed event not showing
- Grabber::start name was wrong
- graph builder freq weights uses input sampling freq from settings
- grabber restart on acquisition start and when buffer is not validated
- remove useless queues on system monitor
- camera without record + record failure when no space available
- batch queue slots count computation
- changed batch sizes to reduce memory usage on s991 (hardcoded for now) + changed frequency to 1e3 (hardcoded for now too)
- time stride is now used in the first batched queue to skip frames
- compile without EGrabber
- compiler prev output was not passed anymore to the compiler + camera buffer queue double clear
- camera_settings.md name
- **registration**: stabilize phase correlation and expose full debug matrix
- **registration**: stabilize registration preview and pipeline updates, still WIP
- address NumPy nodes review feedback
- moved buffer_queue open/close operation out of the acquisition thread to prevent the camera task to read frame before buffer queue is opened
- camera start but frame ids differs
- compile errors
- fix parameters
- S991 implem (geometry cause desynchro of the grabbers)
- **record**: can record now
- **contrast-pipeline**: fix for merge, useless check, better start recording and weird if has been made clearer
- holofile sink update event
- sinks tests
- lambda capture this in handle_events of S711 and RecordingSink which is invalid after some updates + fix update_record_path
- npy file writer & holofile writer nodes have the same behabior
- clean recording_sink + holofile writer mode now write without freezing & support RecordingSink interface
- event timers not starting (TODO fix failing test + export settings change not updating pipeline + ffmpeg sink not updating queues on UI + update pipeline must use the progress bar
- test suit architecture
- **camera**: it now compiles
- fix holofile node crashing due to raw record optimization + add minimal record monitor connection
- release compile errors due to unused variable | acquisition_update_event interval is now 200ms
- recording buffers are now allocated by the camera and given to the recording session (the buffers are reallocated only when the recording size increases)
- the case where there is no free record queue when hitting the record button is now handled correctly
- ui visual bug on the record queues + zombie record thread (multi buffer record works | TODO fix the unavailable queue event that makes new record impossible)
- compile errors
- clean camera related code
- fixed the record never ending (record of 163 840 frames works without any frame dropped and no fps drop)
- fix some issues (TODO fix record never ending)
- compiler errors + changed the circular::pop signature
- Progress bar is now supposed to be rounded
- camera buffer queue is now unsubscribe B when the acquisition has acquired enough frames
- moved the recorder & recording session in separate files
- progress bar is now working as expected (except the square corners) + fix update deadlocks
- removed mutex from camera buffer queue for a spinlock to reduce thread reschuling
- removed enable_camera_buffer_record from preferences. The buffer record optimisation is now enabled if available
- camera upate is reuse old camera more often (when buffers don't need reallocation)
- buffer announcement is now lot faster
- removed camera buffer test
- restruct camera code + removed some useless callbacks for direct calls
- removed single thread callback for a acquisition loop to detect/handle dropped frame (TODO fix frame dropping while recording)
- frame height in recording geometry (TODO drop frames when there is no more space + log error if recording)
- buffer camera record works (TODO remove the preferences option)
- changing std::atomic<bool>* to std::atomic<bool>& changed the behavior in Camera excution when read_a(*ctx.cancelled) (the camera buffer record option is not working)
- removed useless atomic_flag on Recorder + Recorder now writes exactly the requested frame count
- release build: unused generation.
- removed all diagnostics that where made for callback on demand | the grabbers synchronisation seams to stay around 2us even after records
- switched from MultiThreadCallback to SingleThreadCallback + rename MTGrabber -> Grabber
- assertion failure error on the readers in push
- collecting overwritte
- compile error (TODO fix assertion crash state == SlotState::Dropped)
- **s711**: make camera queue cancellation and dropped frames safe
- **holotask**: MT grabber
- removed useless UI addition in import_widget + camera now allocates more buffers than needed to prevent frame drop instead of shrinking the allocated buffers
- Camera now use the CameraBufferQueue (it fixes the grabber desynchronisation but the frame rate dropped)
- added back the return cancelled
- pending_a and b are now atomic (bug: all the frame are lost, the pending are never released)
- added log on acquisition thread start and stop + renamed the function name in log in acquisition loop body
- added an separate acquisition thread on the S711 to prevent buffer to be filled (TODO discard frames only when buffer is filled with frames > threshold)
- instrument S711 bank timing and frame loss
- validate and log S711 buffer pairs
- **recording**: restart video when recording
- **holovibes**: use configured load batch size for PCA
- **holoflow**: restore scheduler NVTX iteration and phase ranges
- remove code to change implementation
- defer video resize and pin FFmpeg archive
- use stable FFmpeg download URL
- **resize**: only resize processed recordings with Fresnel
- **export**: remove incompatible codecs in dropdown, ui helper for frame count divisible by batch size
- allow more time for production coverage instrumentation
- **holoflow**: queue compilation failure graph dumps asynchronously
- **graph**: fixed recommendations mentionned in MR/PR
- delay tensor display clearing during updates
- preserve CUDA graph reuse across pipeline pauses and updates
- update flatfield settings without rebuild
- **autofocus**: correct byte strides for singleton Zernike reshape
- remove the date from the dump file names
- **debug**: rename slice.cu to slice.cc bc no CUDA is used in slice.cu
- **tests**: graphs tests are now passing
- buffer processed recordings
- **holovibes**: fix fft toolbox desynchronisation
- **holovibes**: ui link the sampling frequencies and reduce decimals
- queue zernike coefficients for display
- the settings of the compiled graph's edges are now aligned to the left in the dot output
- moved all the to_dot in the same file (graph_display)

### Refactor

- **pref_UI**: moved all preferences window logic from main_window to a new file
- **registration**: remove unused output descriptor state and cleaned up code
- **local-pca**: replace legacy local PCA with Holovibes local PCA
- move scheduler implementation behind pimpl
- improve section CUDA graph readability
- use PIMPL for holofile readers and writers

### Perf

- retain sliding aberration CUDA graphs across distance updates
- defer compiled graph dumps and Holovibes console logging
- retain CUDA graph caches and defer console logging
- defer diagnostic writes and reuse CUDA graph inspection
- write CUDA graph diagnostics asynchronously
- reset signal history asynchronously on pipeline updates
- reuse section CUDA graphs and compatible queue buffers

## v0.2.0-dev.4 (2026-09-02)

### Feat

- throttle Zernike defocus estimates
- add sliding averages for VSH correction
- add sliding averages for VSH correction

### Fix

- clarify PCA input validation
- adjust pipeline buffering and metrics polling
- skip deterministic VSH warm-up frames
- skip deterministic VSH warm-up frames
- harden holoflow ownership scheduling
- fetchcontent now uses the assigned dir

### Refactor

- clean up PCA implementation
- consolidate PCA solver implementation
- hide graph builder implementation
- split aberration correction stages
- simplify pipeline graph construction

### Perf

- optimize Zernike curve rendering
- reduce GPU input queue size
- cache normalize CUDA graphs
- cache Fresnel CUDA graphs
- cache percentile clip CUDA graphs
- accelerate PCA with CUDA graphs
- avoid redundant async producer stream sync
- accelerate flatfield with CUDA graphs
- accelerate conversions with CUDA graphs
- lazily update fresnel output pointers
- optimize percentile clipping with CUDA graphs
- run Zernike slope fitting on GPU
- merge sliding average kernels
- capture Shack-Hartmann execution in CUDA graphs
- parallelize Shack-Hartmann peak recovery
- overlap Shack-Hartmann and final propagation
- skip disabled Shack-Hartmann display processing

## v0.2.0-dev.3 (2026-07-28)

### Feat

- show available application updates

### Perf

- render Zernike curves off the UI thread

## v0.2.0-dev.2 (2026-07-27)

### Fix

- support larger PCA depths
- package PCA runtime compilation assets

## v0.2.0-dev.1 (2026-07-27)

### Feat

- add padded angular spectrum propagation
- show Zernike history statistics
- manage visualization toggles from view menu
- add graph-laplacian Shack-Hartmann autofocus
- extend Zernike metrics displays
- add configurable Zernike history and pipeline pause
- add stride support in concatenate
- add nvtx task execution ranges
- add fft frequency range bin tool
- log defocus z propagation estimate
- add flatfield toggle and fft acceleration
- wire Shack-Hartmann iteration count
- use physical flatfield cutoff period
- add flatfield correction task
- refine clinical workspace controls
- redesign clinical UI shell
- enable angular spectrum propagation
- support real filter2d input
- wire 2d filter UI
- add optional holofile input fps limiting
- **holotask**: temp commit for camera handling
- **holovibes**: add validation tooltips
- **holovibes**: add pipeline settings validator
- add Arange and Argmax tests with Python oracle integration
- add batch processing support for PCA and process time analysis with a batch to reduce latency
- add CudaStreamSynchronize holotask and use it before device-to-host memcpy in Shack-Hartmann
- short time fresnel support for real input
- add Short-Time Fresnel Diffraction (STFD) task
- add M0/M1/M2 spectral moment view modes
- rename SHORT_TIME_FOURIER to RFFT and add FFT time transform option
- add Holoflow Agent Guide with detailed setup, build, test workflows, and coding standards
- add Holoflow Agent Guide with project setup, build, and testing workflows
- add grid region support in Zernike settings and update related processing in GraphBuilder_v2
- enhance Zernike execution with improved slope calculations and phase ramp adjustments
- add validation for subaperture grid size and autofocus subapertures in Zernike and GraphBuilder_v2
- extend Zernike support to include modes 7 to 10 and update related UI components
- enhance Fresnel diffraction and output processing with phase shift options
- update grabber preprocessor directives to use EGRABBER
- **view_widget**: update set_pct_radius to accept double values for improved precision
- **holofile**: add keep_cursor option to HolofileSettings and update JSON serialization
- add copyright headers to multiple source files
- **holovibes**: enable debug graph dumps and improve error handling in CUDA operations
- **manager**: enhance pipeline management with improved logging and event polling
- **holoflow**: added more profiling to compiler and implemented tasks update
- **auto_focus**: implement Zernike coefficient display and management in AutoFocusWidget
- **graph_builder**: add conditional handling for Zernike orders in phase calculation
- **auto_focus**: enhance AutoFocusWidget to support Zernike coefficient selection and update settings structure
- **auto_focus**: refactor AutoFocusWidget to support fixed configurations and visualization toggles
- **graph_builder**: update Zernike coefficients to support Noll indexes 2 to 6 in graph builder
- **zernike**: update Zernike coefficients to support Noll indexes 2, 3, and 4 in graph builder
- Implement CorrectPhase functionality and integrate into pipeline
- **holovibes**: displaying phase correctly
- **zernike_phase**: add ZernikePhase task implementation and integrate into graph builder
- **zernike**: add Zernike phase display widget and integrate into pipeline manager
- **zernike**: add Zernike task implementation and integrate into graph builder
- **ascontiguousarray, copy**: add AsContiguousArray and Copy classes with JSON serialization and factory methods
- **normalize**: add Normalize class and related functionality for normalization operations
- **fft2, transpose**: refactor FFT2 and Transpose classes for improved offset handling and memory management
- **graph_builder_v2**: remove dead code computation
- **mul**: enhance Mul class to support runtime type promotion and mixed-type operations
- **mean_abs**: implement MeanAbs class and related functionality for absolute mean computation
- **fresnel_diffraction**: add is_real parameter to FresnelDiffraction class and update related methods for real input support
- **holofile**: add input acquisition and output release methods; update constructor to include output tensor description
- **graph_builder_v2**: add pct_clip processing step to enhance image clipping functionality
- **graph_builder**: enhance data reshaping and processing methods in GraphBuilder_v2
- **holotask**: added real valued pca support
- **holonp**: add Argmax task and factory implementation
- **holovibes**: scaling should work now
- **holovibes**: started to add scaling to sh
- **holovibes**: added sh xcorr
- still working on sh. How am i gonna handle loops?
- implement add, div, and zeros operations with corresponding factories and settings
- made progress towards shack hartmann, need to rework topological sorting such that inplace node with side effects (assignment for example) run first. Need to check integer lattice partition
- **holoflow**: add strides to TDesc and JSON serialization functions
- **holonp**: added empty task
- **holovibes**: made progress on shack hartmann
- **holovibes**: made progress on shack hartmann view
- added mul and fresnel qin tasks
- **holonp**: added bunch more numpy nodes
- **holonp**: added abs and mean tasks to holonp
- **holonp**: added fft related tasks
- **holonp**: added slice copy task
- **holovibes**: added base of shack hartmann branch and transpose node
- **holovibes**: added dummy quiver widget
- **holoflow**: compiler should work with dag
- **holovibes**: added meshgrid node and started to modify compiler
- **holonp**: added arange task

### Fix

- write pipeline logs to user data directory
- **docs**: use portable snippet paths
- derive Zernike history sample timing
- support CUDA 13 MSVC builds
- added gauge in zernike measurement model
- preserve tensor stream after redocking
- display cumulative shack hartmann correction
- reuse fresnel tasks on distance updates
- reuse holofile sink on graph updates
- stabilize clinical display layout
- log scheduler task crashes before aborting
- validate export paths in UI
- handle invalid recording paths gracefully
- fixed invalid load batch size deduction
- corrected invalid output desc in concatenate
- update in_place field in CudaStreamSynchronizeFactory::infer to ensure input is transmitted
- replace fseek with _fseeki64 for correct seeking in Reader::seek function
- **holoflow**: fixed compiler duplicating nodes executions plans
- fixed whatever the bug was

### Refactor

- move PCA eigendecomposition to cuSolverDx
- now using docking for display area
- switched to negative condition for zernike
- split styling in seperate .qss file
- **holonp**: align API with numpy naming and move non-numpy ops to holotask
- **holonp**: hide shared fft helper internals
- **holovibes**: clean display sink task implementations
- **holotask**: clean short-time fresnel diffraction task
- **holonp**: clean correlation and window tasks
- **holonp**: clean fft task implementations
- **holonp**: clean mean reduction tasks
- **holonp**: clean arithmetic and reduction tasks
- **holonp**: split asarray family tasks
- **holonp**: clean shape and view transformation tasks
- **holonp**: clean binary broadcast and assign tasks
- **holonp**: clean basic generator and unary tasks
- **holotask**: clean async batch and sliding average tasks
- **holotask**: clean fresnel qin and qout sources
- **holotask**: clean legacy sync task implementations
- add pixel format mapping to configure grabber for improved clarity
- enhance grabber configuration with offsets and streamline parameter calculations
- AmetekS711EuresysCoaxlinkQSFP should own the output buffer
- optimize memory copy with multithreading and improve UI metrics polling interval
- reworked recording so its fast and non blocking. Still dirty
- cleaned camera sources
- cleaned holofile source
- cleaned fresnel diffraction and angular spectrum tasks, and move task declaration out of header
- improved fresnel diffraction code
- promote GraphBuilder_v2 to GraphBuilder, split into task and tracer layers
- clean up code formatting and improve readability in reshape and zernike modules
- remove logging of apply_lens_callback source code in apply_lens_lto function
- remove unused variable assignment in FresnelDiffractionFactory and update default parameter in GraphBuilder_v2
- **holovibes**: made graph builder v2 cleaner
- **zernike**: enhance comments for clarity and improve subaperture center calculations
- **zernike**: improve shift recovery and coefficient calculation, enhance code clarity
- **graph_builder_v2**: optimize batch processing and replace slide_avg with mean function
- **holotask**: reworked fresnel diffraction for multi axis
- **holovibes**: Who's the vector now?
- **assign**: update input/output variable assignments for clarity and consistency
- **holoflow**: re-enable subap processing in GraphBuilder_v2
- **holoflow**: made progress on storage refactor
- **holoflow**: enhance task graphviz
- **holoflow**: updated compiler
- **holoflow**: temp commit
- **holoflow**: replace raw pointers with unique_ptr for Storage management
- **holoflow**: forced the use of a method for accessing TDesc data
- **holoflow**: updated TDesc initialization and stride handling in infer functions
- **holoflow**: added constructor to TDesc

### Perf

- fuse Fresnel magnitude output
- profile Zernike plot rendering
- hoist pct clip roi setup
- fuse fft callbacks
- compute zernike phase on gpu
- removed useless reshape
- improved fresnel diffraction and its short time variant moving struct field to compile time constants during runtime compilation
- **holoflow**: reduced compilation times
- **holonp**: improved min and max perf, and updated nvtx usage in scheduer

## v0.1.0-dev.5 (2026-01-08)

### Fix

- typo
- add lib cpack

## v0.1.0-dev.4 (2026-01-08)

### Fix

- installer

## v0.1.0-dev.3 (2026-01-08)

### Feat

- add desktop shortcut

### Fix

- **CMake**: add rt lib of intel
- **holovibes**: added record back
- **holovibes**: added memcpy after stft to fix spatial consistency

## v0.1.0-dev.2 (2026-01-07)

### Feat

- **holovibes**: add buttons for spectrum view
- **holovibes**: processed spectrum in opengl view
- **holovibes**: started to add spectrum branches
- **holotask**: implemented extract_ranges and very primitive test for it
- hook for clang-format and fix the addlicence

### Fix

- **holovibes**: create export controls function, and change widget window name according to the image mode
- **holovibes**: close all window in cascade
- **README**: add specification for the QT Graphs package
- holovibes version

### Refactor

- **holovibes**: refactored graph builder to deduce graph from computations

## v0.1.0-dev.1 (2025-12-09)

### Feat

- project's version by a file and add 2 workflow
- **ci**: add ci
- **holovibes**: added ui params for auto-focus
- **holovibes**: disabled x and y spins if 3D cut is not enabled
- **holovibes**: prevent windows from being manually closed
- **holovibes**: reworked the view widget
- **holoflow**: nodespec now has debug option for prettier print
- **holovibes**: added display reticle
- **holovibes**: made export group toggleable
- **holovibes**: added raw_view on top of raw image
- **holovibes**: added camera config file qbox and fixed raw view
- **holovibes**: added support for the s711 phantom camera and raw view and processed record
- **holovibes**: :sparkles: import settings finalized
- **holovibes**: :rocket: Finally corrected registration not having a CAPITAL letter at the start.
- **installer**: add installer for the application
- **holovibes**: implemented footer support
- **rotate**: rotate node and add the rotation of the window yz for the 3D cuts
- **crop**: add the node crop
- **holoflow**: add logger binding to tasks and implement task logger creation
- **holovibes**: propagate pipeline error messages to GUI with signals
- integrate Ametek S710 Euresys Coaxlink Octo source with configuration handling
- add FindEgrabber module and include EGrabber in project
- **holovibes**: implemented registration
- **holovibes**: implemented filter2D
- **holovibes**: implemented update for convolution
- **holovibes**: implement raw recording functionality with start/stop controls and event handling
- **event**: integrate event handling in Holofile and Scheduler for event-driven notifications
- **holoflow_event**: add event handling system with router and bounded queue. Not integrated yet
- **holofile**: add Holofile sink task for recording
- **examples**: enable example builds and add SqrtTask implementation
- **holovibes**: fft convolution now uses callbacks
- convolution now uses fft and implemented divide
- **holofile**: implement Writer class for writing Holofile frames
- **holofile**: add JSON schema for Holofile settings
- **holovibes**: implement fixed aspect ratio handling for tensor display widget
- **holovibes**: added convolution
- **holovibes**: add metrics tracking and UI updates for input throughput
- **holovibes**: added metrics panel
- **holoflow**: added compile time profiling to compiler
- **holovibes**: implemented reshape
- **holovibes**: added debounce queue
- **holovibes**: Implemented sliding average
- **holovibes**: added GUI
- **holovibes**: added base of pipeline manager
- **holovibes**: improved example
- **holovibes**: updated example graph
- **holovibes**: added fresnel diffraction task
- **holovibes**: added fft shift task
- **holovibes**: added average task
- **holovibes**: added angular spectrum propagation task
- **holovibes**: added conversion task
- **holovibes**: added stft task
- **holovibes**: added pct clip task
- **holovibes**: added memcpy task
- **curaii**: added cusolver, cufft and nvrtc wrappers
- **curaii**: added cublas wrappers
- **holovibes**: added BatchQueue task
- **holovibes**: added display task and widget + fixed shceduler
- **holovibes**: added holofile source
- **holofile**: initial commit for holofile
- **holoflow**: made progress on compiler. Should be testable now.
- **holoflow**: made progress on compiler
- **holoflow**: started to work on compiler
- **holoflow**: first implementation of scheduler, not tested
- **holoflow**: started o work on scheduler
- **holoflow**: started to work on holoflow runtime
- **holoflow**: added factories for tasks
- **holoflow**: added base of task api
- **holoflow**: added declaration and definition of tensor and related types
- **curaii**: initial commit for curaii. Added minimal cuda wrappers
- **holoflow**: added core dtypes and added license headers
- initial commit

### Fix

- add win64 to the name of the installer
- ci command typo
- build failed because of the merge (Hein Cyril)
- change the shell to pwsh
- change the shell to bash for the release
- versionning for the release
- installer and add documentation about packaging
- **ci**: change the directory of the test exe
- **holovibes**: fixed start record button being active when not supposed to
- **holovibes**: fixed record skipping frames
- **holovibes**: disabled start record button if export is not active
- **holovibes**: fixed updated camera config file not being replaced by start/stop
- **holovibes**: temporary fix for raw_record event using wrong name
- **holovibes**: re-enabled recording being optional
- **holovibes**: fixed wrong includes
- **holovibes**: 3d cuts
- **manager**: withdraw useless node for the raw view
- **installer**: add the necessary lib when packaging
- **holovibes**: raw view no longer deformed if fresnel diffraction is active
- **holovibes**: fixed function decleration not present in header
- **holovibes**: removed hard coded footer data
- **compiler**: prevent duplicate logger initialization error
- **batchqueue**: change int to size_t to avoid overflow
- **ui**: change file dialog from open to save for export functionality
- **compiler**: improve output index validation in check_typing method
- **holoflow**: fixed compiler updating a node instead of creating a new one if name is the same
- **holovibes**: fixed headers includes
- **holovibes**: correct NVRTC argument flags for compilation
- **holovibes**: update metrics display to show 'N/A' for uninitialized values
- **holovibes**: fixed sliding average wrong size checking and restricted it to one-elements usage
- **holovibes**: fixed invalid debounce queue output size
- **holoflow**: fixed scheduler running sync nodes after async stopped
- **holoflow**: fixed todot using record instead of box
- **holovibes**: fixed small bugs with manager.cc
- **holovibes**: fixed nvrtc in fresnel diffraction
- fixed Qt6_DIR var lookup
- **curaii**: fixed invalid macro name and invalid namspace
- **holoflow**: moved runtime srcs out of core

### Refactor

- **holotask**: moved tasks to new library holotask
- **holovibes**: name of the camera s711 and the documentation
- architecture of the json schema and md schema
- **holovibes**: changed raw_record to record
- **holovibes**: segmented main_window.cc into widgets
- **holovibes**: split manager by creating a graph builder
- **holovibes**: removed boundary and renormalize from gui
- removed redundant function
- **holovibes**: refactored tasks namespaces
- **holovibes**: splitted tasks in source sinks syncs and asyncs
- **graph_spec**: improve label escaping and node edge formatting
- **holovibes**: add setup methods for menu bar, layout, display widgets, and pipeline manager
- **holovibes**: adjust widget sizing
- **holovibes**: switched to using QOpenGl for display
