// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "pipeline/field_help.hh"

#include <array>

#include "bug.hh"

namespace holovibes::pipeline {

namespace {

constexpr auto kLoadPathConstraints                    = std::to_array<const char *>({
    "Select an existing holofile when import source is file-based.",
    "Supported holofile frame depths are 8 and 16 bits.",
});
constexpr auto kCameraConfigConstraints                = std::to_array<const char *>({
    "Select a readable JSON camera configuration file.",
});
constexpr auto kInputSamplingFrequencyConstraints      = std::to_array<const char *>({
    "Must be strictly positive.",
    "Represents physical acquisition timing, not processing or playback throughput.",
});
constexpr auto kLoadBeginConstraints                   = std::to_array<const char *>({
    "Must be strictly smaller than End Index.",
});
constexpr auto kLoadEndConstraints                     = std::to_array<const char *>({
    "Must be strictly greater than Start Index.",
    "Must not exceed the number of frames in the holofile.",
});
constexpr auto kLoadBatchConstraints                   = std::to_array<const char *>({
    "Must be strictly positive.",
    "For a holofile, must not exceed the selected frame range.",
    "Used as the recording batch size for raw recording.",
});
constexpr auto kFilter2DConstraints                    = std::to_array<const char *>({
    "Angular Spectrum folds this filter into its propagation transfer function.",
    "Other propagation methods use a separate frequency-domain filtering stage.",
    "Uses the inner and outer radii as pixel distances in the spatial-frequency plane.",
});
constexpr auto kFilter2DInnerConstraints               = std::to_array<const char *>({
    "Must be non-negative.",
    "Must not exceed the outer radius when Filter 2D is enabled.",
});
constexpr auto kFilter2DOuterConstraints               = std::to_array<const char *>({
    "Must be non-negative.",
    "Must be greater than or equal to the inner radius when Filter 2D is enabled.",
});
constexpr auto kSpacialMethodConstraints               = std::to_array<const char *>({
    "Processed reconstruction supports Fresnel Diffraction and Angular Spectrum; LSCI (2D) "
    "calculates spatial contrast per frame.",
    "Angular Spectrum is disabled when Auto Focus is enabled.",
});
constexpr auto kAspPaddingConstraints                  = std::to_array<const char *>({
    "Available only for Angular Spectrum propagation.",
    "Width and height must be at least the source dimensions.",
    "The number of pixels added on each axis must be even.",
});
constexpr auto kTimeMethodConstraints                  = std::to_array<const char *>({
    "Processed reconstruction requires a time transform; LSCI (3D) calculates spatial-temporal "
    "contrast.",
});
constexpr auto kTimeWindowConstraints                  = std::to_array<const char *>({
    "Must be at least 2 frames.",
    "Local PCA needs a full window in each holofile replay cycle.",
});
constexpr auto kTimeStrideConstraints                  = std::to_array<const char *>({
    "Must be strictly positive.",
    "For FFT, RFFT, and Global PCA, must be a multiple of Time Window.",
});
constexpr auto kLocalPcaKernelConstraints              = std::to_array<const char *>({
    "Must be positive and within the Local PCA task's size limits.",
});
constexpr auto kLocalPcaStepConstraints                = std::to_array<const char *>({
    "Must be positive and no larger than the corresponding kernel dimension.",
});
constexpr auto kLocalPcaRankConstraints                = std::to_array<const char *>({
    "Must be finite and non-negative.",
});
constexpr auto kTimeZBeginConstraints                  = std::to_array<const char *>({
    "Defines the start of the selected temporal-frequency range.",
    "FFT mirrors this band automatically. Choose the starting bin in the first half.",
});
constexpr auto kTimeZEndConstraints                    = std::to_array<const char *>({
    "Defines the end of the selected temporal-frequency range.",
    "Width must be positive. Z + Width cannot exceed half the time window for FFT, or half "
    "the window plus one for RFFT.",
});
constexpr auto kView3DCutsConstraints                  = std::to_array<const char *>({
    "Enabled by opening the XZ or YZ Processed view.",
    "Requires a time transform (FFT, RFFT or Global PCA).",
    "XZ averages the Y range and YZ averages the X range of the processed volume.",
    "Depth is the whole time transform output; click a view to move the cuts.",
    "Contrast is clipped to percentiles: PCT bounds when enabled, 0.5-99.5% otherwise.",
    "For OCT: FFT time transform, Angular Spectrum, and Time Stride equal to the Time Window.",
});
constexpr auto kAccumulationConstraints                = std::to_array<const char *>({
    "Must be strictly positive.",
    "Controls both reconstruction and Shack-Hartmann sliding windows.",
    "Values above one require a single auto-focus iteration.",
});
constexpr auto kFlatfieldCutoffConstraints             = std::to_array<const char *>({
    "Must be strictly positive.",
    "Physical period of the 50% amplitude transition convention, not a hard cutoff.",
    "Converted to anisotropic Gaussian sigmas using the current image pitch.",
});
constexpr auto kSpatialContrastWindowConstraints       = std::to_array<const char *>({
    "Must be odd and between 3 and 255 pixels for LSCI.",
});
constexpr auto kSpatialContrastDimensionsConstraints   = std::to_array<const char *>({
    "Choose LSCI (2D) in Space Transform or LSCI (3D) in Time Transform.",
});
constexpr auto kSpatialContrastMethodConstraints       = std::to_array<const char *>({
    "Kernel evaluates the sliding window directly; FFT performs linear convolution with a box "
    "kernel.",
});
constexpr auto kConvolutionConstraints                 = std::to_array<const char *>({
    "Not currently supported by the pipeline.",
});
constexpr auto kRegistrationConstraints                = std::to_array<const char *>({
    "Aligns processed frames to a reference and provides the correlation display.",
});
constexpr auto kRecordingPathConstraints               = std::to_array<const char *>({
    "Required when recording is enabled.",
    "The parent directory must exist and be writable.",
});
constexpr auto kRecordingCountConstraints              = std::to_array<const char *>({
    "Must be strictly positive.",
    "Must be divisible by the effective pipeline batch size.",
});
constexpr auto kRecordingVideoConstraints              = std::to_array<const char *>({
    "Video format, codec, frame rate, source depth, and output dimensions must be compatible.",
});
constexpr auto kRecordingMotionCompensationConstraints = std::to_array<const char *>({
    "Available only for PNG and JPG image exports.",
    "Aligns translation and small rotations before averaging.",
    "Needs at least one image dimension greater than 11 pixels.",
});
constexpr auto kAutofocusNbSubapsConstraints           = std::to_array<const char *>({
    "Must be strictly positive.",
    "Must be odd.",
    "Must fit within the source dimensions.",
});
constexpr auto kAutofocusNbIterConstraints             = std::to_array<const char *>({
    "Must be strictly positive.",
    "Each pass applies one Shack-Hartmann phase correction.",
});

const FieldHelp kFieldHelp[] = {
    {SettingsField::LoadPath, "Input File",
     "Holofile used as the acquisition source when camera mode is disabled.", kLoadPathConstraints},
    {SettingsField::CameraConfigPath, "Camera Config",
     "JSON configuration file used to initialize the selected camera source.",
     kCameraConfigConstraints},
    {SettingsField::InputSamplingFrequency, "Input Sampling Frequency",
     "Physical camera frame sampling frequency used to derive Zernike history timing.",
     kInputSamplingFrequencyConstraints},
    {SettingsField::LoadBegin, "Start Index",
     "First input frame included in the imported holofile range.", kLoadBeginConstraints},
    {SettingsField::LoadEnd, "End Index", "Frame index just after the imported holofile range.",
     kLoadEndConstraints},
    {SettingsField::LoadBatch, "Batch Size",
     "Number of frames acquired or loaded together by the source stage.", kLoadBatchConstraints},
    {SettingsField::Filter2D, "Filter 2D",
     "Enables radial frequency-domain filtering of the propagated complex field.",
     kFilter2DConstraints},
    {SettingsField::Filter2DInnerRadius, "Filter 2D Inner Radius",
     "Inner cutoff radius in pixels. Frequencies inside this radius are attenuated.",
     kFilter2DInnerConstraints},
    {SettingsField::Filter2DOuterRadius, "Filter 2D Outer Radius",
     "Outer cutoff radius in pixels. Frequencies outside this radius are attenuated.",
     kFilter2DOuterConstraints},
    {SettingsField::SpacialMethod, "Space Transform",
     "Spatial propagation method applied after temporal analysis, or LSCI (2D) for local spatial "
     "contrast in each frame.",
     kSpacialMethodConstraints},
    {SettingsField::AspPadding, "ASP Padding",
     "Centered zero-padding resolution used for Angular Spectrum propagation.",
     kAspPaddingConstraints},
    {SettingsField::TimeMethod, "Time Transform",
     "Temporal transform used to convert frame windows into the analysis domain, or LSCI (3D) "
     "for local contrast across space and time.",
     kTimeMethodConstraints},
    {SettingsField::TimeWindow, "Time Window",
     "Number of frames in each temporal-analysis window or temporal LSCI window.",
     kTimeWindowConstraints},
    {SettingsField::TimeStride, "Time Stride",
     "For temporal LSCI (3D), frames to advance between windows. 2D LSCI processes each input "
     "frame. The regular processing pipeline uses it to advance between batches.",
     kTimeStrideConstraints},
    {SettingsField::LocalPcaKernelWidth, "Local PCA Kernel Width",
     "Width of the Local PCA spatial kernel.", kLocalPcaKernelConstraints},
    {SettingsField::LocalPcaKernelHeight, "Local PCA Kernel Height",
     "Height of the Local PCA spatial kernel.", kLocalPcaKernelConstraints},
    {SettingsField::LocalPcaStepWidth, "Local PCA Step Width",
     "Horizontal advance between Local PCA tiles.", kLocalPcaStepConstraints},
    {SettingsField::LocalPcaStepHeight, "Local PCA Step Height",
     "Vertical advance between Local PCA tiles.", kLocalPcaStepConstraints},
    {SettingsField::LocalPcaRankFactor, "Local PCA Rank Factor",
     "Fraction of PCA components retained by the local decomposition.", kLocalPcaRankConstraints},
    {SettingsField::TimeZBegin, "Z Start",
     "Start of the selected temporal-frequency range displayed or processed.",
     kTimeZBeginConstraints},
    {SettingsField::TimeZEnd, "Z Width",
     "Extent of the selected temporal-frequency range displayed or processed.",
     kTimeZEndConstraints},
    {SettingsField::View3DCuts, "3D Cuts",
     "Enables XZ and YZ cut views derived from the processed volume.", kView3DCutsConstraints},
    {SettingsField::PpAccumulation, "Accumulation",
     "Number of temporal samples in the reconstruction and Shack-Hartmann sliding averages.",
     kAccumulationConstraints},
    {SettingsField::PpFlatfieldCutoffPeriod, "Flatfield Cutoff",
     "Physical cutoff period used to derive the Gaussian background subtraction scale.",
     kFlatfieldCutoffConstraints},
    {SettingsField::PpSpatialContrastWindowSize, "Spatial LSCI Window",
     "Odd square sliding-window side length in pixels for local standard deviation divided by "
     "mean.",
     kSpatialContrastWindowConstraints},
    {SettingsField::PpSpatialContrastDimensions, "Spatial LSCI Dimensions",
     "2D calculates contrast within each frame; 3D combines a sliding temporal window with "
     "a spatial neighborhood. Choose LSCI (2D) in Space Transform or LSCI (3D) in Time Transform; "
     "only one LSCI mode can be active.",
     kSpatialContrastDimensionsConstraints},
    {SettingsField::PpSpatialContrastMethod, "Spatial LSCI Method",
     "Calculation method used for the local sliding-window statistics.",
     kSpatialContrastMethodConstraints},
    {SettingsField::PpConvolution, "Convolution",
     "Applies a convolution kernel during post-processing.", kConvolutionConstraints},
    {SettingsField::PpRegistration, "Registration",
     "Aligns successive output frames during post-processing.", kRegistrationConstraints},
    {SettingsField::RecordingPath, "Recording Path",
     "Output path used when recording raw or processed data.", kRecordingPathConstraints},
    {SettingsField::RecordingCount, "Recording Count",
     "Number of frames to record before the writer stops automatically.",
     kRecordingCountConstraints},
    {SettingsField::RecordingFormat, "Recording Format",
     "Output container or image format used for recording.", kRecordingVideoConstraints},
    {SettingsField::RecordingCodec, "Recording Codec",
     "Video encoder used for the selected recording format.", kRecordingVideoConstraints},
    {SettingsField::RecordingMotionCompensation, "Motion Compensation",
     "Aligns captured image frames before producing the average export.",
     kRecordingMotionCompensationConstraints},
    {SettingsField::AutofocusNbSubaps, "Auto-focus Sub-apertures",
     "Number of Shack-Hartmann sub-apertures per image dimension.", kAutofocusNbSubapsConstraints},
    {SettingsField::AutofocusNbIter, "Auto-focus Iterations",
     "Number of Shack-Hartmann correction passes.", kAutofocusNbIterConstraints},
};

} // namespace

const FieldHelp &get_field_help(SettingsField field) {
  for (const auto &help : kFieldHelp) {
    if (help.field == field) {
      return help;
    }
  }

  HOLOVIBES_BUG("Missing field help for settings field {}", static_cast<int>(field));
  HOLOVIBES_UNREACHABLE();
}

} // namespace holovibes::pipeline
