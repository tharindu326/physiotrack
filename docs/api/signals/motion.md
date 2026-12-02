# Motion & Features

Turn keypoint results into motion signals: extract per-frame keypoint sequences, add
body/head/pelvic centroids, resample, and compute joint angles and range-of-motion
(ROM). See the [Signals guide](../../guides/signals.md).

## Keypoint sequences & centroids

::: pysen2sem.signals.extract_keypoint_sequence_2d

::: pysen2sem.signals.extract_keypoint_sequence_3d

::: pysen2sem.signals.extract_keypoints_sequence

::: pysen2sem.signals.add_head_centroid

::: pysen2sem.signals.add_body_centroid

::: pysen2sem.signals.add_pelvic_centroid

::: pysen2sem.signals.resample_dataframe_by_interpolation

## Features, joint angles & ROM

::: pysen2sem.signals.get_relative_coordinates

::: pysen2sem.signals.compute_all_motion_features

::: pysen2sem.signals.compute_all_joint_angles

::: pysen2sem.signals.joint_angles

::: pysen2sem.signals.compute_rom_angles

::: pysen2sem.signals.get_keypoint_features

::: pysen2sem.signals.select_feature_data

## Respiration from motion

Respiration from shoulder/torso motion is documented alongside the other respiration
estimators: see [`respiration_from_motion`][pysen2sem.signals.respiration_from_motion]
in the [rPPG / Heart Rate](rppg.md#respiration) reference.
