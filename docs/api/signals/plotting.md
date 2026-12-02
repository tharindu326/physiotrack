# Plotting

Live and offline visualizers for signals derived from tracking — heart rate, rPPG
waveforms, joint angles, and keypoint motion. See the [Signals guide](../../guides/signals.md).

## RPPGPlotter

::: pysen2sem.signals.RPPGPlotter

## HeartRatePlotter

::: pysen2sem.signals.HeartRatePlotter

## HRVPlotter

::: pysen2sem.signals.HRVPlotter

## RespirationPlotter

::: pysen2sem.signals.RespirationPlotter

## JointAnglePlotter

::: pysen2sem.signals.JointAnglePlotter

## KeypointMotionPlotter

::: pysen2sem.signals.KeypointMotionPlotter

## RealTimePlotter

::: pysen2sem.signals.RealTimePlotter

## EstimatorPanel (base)

Shared base for the estimator-backed vitals panels (rPPG / HR / HRV / respiration) —
wraps a [`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator] and composites a
BGRA panel onto a frame.

::: pysen2sem.signals.plotting._estimator_panel.EstimatorPanel
