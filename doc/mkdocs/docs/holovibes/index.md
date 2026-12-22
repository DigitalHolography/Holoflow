# Holovibes

Holovibes is the reference desktop application built on Holoflow. It combines high-throughput image acquisition, GPU-accelerated holographic reconstruction and analysis, and interactive visualization in a Qt interface.

Its processing pipeline is assembled from registered Holoflow tasks:

- **Sources** acquire or load frames, including [camera acquisition](tasks/sources/ametek_s710_euresys_coaxlink_octo.md) and [Holofile playback](tasks/sources/holofile.md).
- **Synchronous tasks** transform tensors inline, such as [Fresnel diffraction](tasks/syncs/fresnel_diffraction.md), [PCA](tasks/syncs/pca.md), and [FFT shift](tasks/syncs/fft_shift.md).
- **Asynchronous tasks** connect independently scheduled pipeline sections through facilities such as the [batch queue](tasks/asyncs/batch_queue.md) and [sliding average](tasks/asyncs/sliding_average.md).
- **Sinks** present or persist results through the [tensor display](tasks/sinks/display_tensor.md) and [Holofile writer](tasks/sinks/holofile.md).

Use the navigation to browse the complete task catalog and the settings accepted by each task.

## System monitor

Holovibes samples the same Holoflow throughput and latency probes as HoloDoppler. The system monitor updates about once a second.

| Reading | What it measures |
| --- | --- |
| Input FPS | Frames emitted by the source per second. All frames in a batch share one arrival time. |
| Output FPS | Images read from the main XY preview queue per second, before the display limits its refresh rate. Auxiliary views and recording do not add to this count. |
| Oldest latency | Mean time in milliseconds from the arrival of the first frame contributing to each image until the preview reads it from the queue. |
| Newest latency | The same mean measured from the arrival of the last contributing frame. |

The difference between the two latencies shows how long it took to receive the contributing frames. In raw view both values are equal. A longer sliding average increases the span. When autofocus uses selected Zernike modes, the span also includes the frames used to estimate the correction.

The preview queue holds processed images on the GPU and raw images in host memory. HoloDoppler measures after download to host memory. Neither measurement includes painting the image on screen.

Latency shows `N/A` when the interval has no matching output, including while a window fills. After a pause, the monitor waits for a complete window of new inputs so the pause does not inflate the reported latency.

Holovibes retains timestamps for the input window plus 8,192 extra source batches for queued work, up to 8,388,608 batches in total. If the oldest timestamp has expired, the monitor excludes that output from the latency means.
