# Registration Sync Task
The **Registration** sync task computes a translational alignment between each frame and a reference and shifts the frame onto it. It follows the registration of the original Holovibes:

1. mean-center the input inside an ellipse derived from `radius`, with a cosine taper towards its edge,
2. compute forward FFTs (R2C) of the input and of the reference,
3. form the plain cross-power spectrum (input × conjugate of reference); it is *not* normalized to unit magnitude, so the large image structures dominate over speckle,
4. inverse FFT to obtain the cross-correlation surface,
5. find the peak, refine it with a 3-point parabolic fit, and compute a normalized score (1 for identical frames, about 0 for unrelated frames),
6. accept the shift only if the score is at least `min_score` and the displacement is within `max_shift_fraction` of the smaller image dimension. A rejected frame keeps the last accepted shift,
7. apply the shift rounded to whole pixels (an exact pixel copy, with wrap-around).

The reference is the first usable (non-blank, finite) frame. The next `reference_frames - 1` accepted, registered frames are averaged into it, and it is then frozen. It is rebuilt when the source stream restarts or loops.

The second output exposes the raw cross-correlation surface for debugging.

The **ExportRegistration** task used for motion-compensated average-image recordings uses the same steps and reference averaging, restarted at each recording. It also estimates a small rotation, keeps subpixel precision, and flags rejected frames as invalid so they are left out of the recording.

Typical uses include translational registration of single-frame images, subpixel alignment prior to averaging, and motion correction pipelines.

!!! warning
    The `radius` setting must be within `[0, 1]`. Values at the extremes may produce degenerate masks (e.g. `radius == 0` selects nothing, `radius == 1` selects the full frame). Choose a radius appropriate to the region of interest for robust cross-correlation.

## Inputs
This task consumes a single input tensor.

The input requirements (as enforced by `RegistrationFactory::infer` and the implementation) are:

- The tensor **must** have at least 2 dimensions (height and width).
- The dtype **must** be `float32` (F32).
- The tensor **must** reside in device (GPU) memory.
- The task expects a single frame (batch size 1) for proper operation; non-unit batches are not processed by the algorithm.

## Outputs
This task produces two output tensors with the same shape and dtype as the input: the registered frame and the raw cross-correlation surface.

The memory location of the output tensor is device memory.

## Inplace
This task does not support inplace operation.

## Ownership
This task does not own any inputs or outputs.

---
## Settings
--8<-- "docs/schemas/syncs/registration_settings.md"
