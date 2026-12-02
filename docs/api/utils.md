# Utilities

Shared helpers: the weight cache, file logging, display sizing, the floor-plane
homography behind the bird's-eye [`RadarView`][pysen2sem.core.RadarView], and
post-processing for dense segmentation maps.

## Weight cache

Weights are cached outside the installed package — see
[Where weights are cached](../model-zoo.md#where-weights-are-cached) for the resolution
order and how to share one cache between environments.

::: pysen2sem.migrate_weight_cache

::: pysen2sem._paths.weights_dir

::: pysen2sem._paths.cache_root

## Logging

::: pysen2sem.set_log_level

::: pysen2sem.utils.log_to_file

## Display

::: pysen2sem.utils.get_screen_size

::: pysen2sem.utils.resize_frame_for_display

## Spatial transforms

::: pysen2sem.utils.compute_homography

::: pysen2sem.utils.transform_point

::: pysen2sem.utils.get_foot_position

## Segmentation-map post-processing

::: pysen2sem.utils.process_segmentation_map

::: pysen2sem.utils.filter_by_box

::: pysen2sem.utils.filter_contours_by_area

::: pysen2sem.utils.filter_by_connectivity

::: pysen2sem.utils.remove_isolated_contours

::: pysen2sem.utils.exclude_contours

::: pysen2sem.utils.combine_contours

::: pysen2sem.utils.draw_class_contours
