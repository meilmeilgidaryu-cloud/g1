# Calibration data policy

This directory intentionally contains schemas and empty templates, not measured data.

## Parameter provenance

Every numeric parameter used by the renderer must be classified as one of:

- `literature`: transcribed from a cited publication, with instrument/specimen and units.
- `derived`: calculated from documented physical equations and source inputs.
- `estimated`: an explicit engineering estimate, with method, uncertainty/range, and a non-measured label.
- `measured`: direct measurement on the target instrument. This category is currently excluded from this project stage.

Do not relabel literature, derived, or estimated values as measured. Do not silently substitute zeroes or plausible-looking constants for missing data.

## Current scope

The current mensura source is the published Estonia-Minion 163 cm grand scale table in `Source/PianoScale.cpp`. Wave speed, characteristic impedance, and round-trip delay are derived from its speaking length, linear density, nominal tension, and sample rate. These derived quantities are not damping or reflection measurements.

The 96 soundboard modes and 768 string-lane termination parameters do not yet have a complete target-instrument dataset. The CSV files here define the required columns. Blank fields mean unavailable; they must not be interpreted as zero.

## Soundboard mode schema

`soundboard/modes_96.csv` requires one row per mode (IDs 0–95):

- `frequency_hz`: natural frequency.
- `damping_rate_per_s`: coefficient in x'' + damping_rate*x' + omega^2*x = force/modal_mass.
- `modal_mass_kg`: modal mass under the documented mode-shape normalization.
- `mode_shape_source`: source/reference for the normalized shape.
- `provenance`, `reference`, `uncertainty`: traceability.

The mode-shape projection matrix is stored separately in a future binary asset; its row/column order must be mode-major [96][768], matching `GpuPianoState.h`.

## String termination schema

`strings/string_termination.csv` requires one row per physical string lane (0–767):

- `midi_note`, `course_index`: note and unison course.
- `round_trip_delay_samples`, `characteristic_impedance_ns_per_m`: derived from mensura inputs.
- `hammer_reflection`, `bridge_reflection`: signed displacement-wave reflection coefficients.
- `intrinsic_decay_per_round_trip`: string-only propagation loss, separated from bridge radiation loss.
- `provenance`, `reference`, `uncertainty`: traceability.

For a termination load impedance ZL and string characteristic impedance Z0, the displacement-wave reflection coefficient is R=(ZL-Z0)/(ZL+Z0). A frequency-independent scalar is only an approximation; frequency-dependent complex reflection data should supersede it when available.

## Renderer gate

The GPU upload functions already reject null pointers and invalid numeric ranges. A production calibration pack must additionally pass schema completeness and provenance validation before it is loaded. Until a complete pack exists, do not invent mode frequencies, damping, mode shapes, reflection coefficients, or hammer material coefficients. Keep the model explicitly uncalibrated rather than presenting placeholder values as physical data.
