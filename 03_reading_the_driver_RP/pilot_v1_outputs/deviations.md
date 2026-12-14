# Deviations from pilot.md (N1)

- Event = crossing_point for every pedestrian, as the official loader (pie_data._get_crossing) truncates; pilot.md N1.2 mentions track end for non-crossers. Tracks whose crossing_point is not an annotated frame are dropped.
- Windows whose start would precede the first annotated frame are dropped (WACV'21 code slices with negative indices there); min_track_size = 16 as in configs_default.yaml.
- Ego-lane signal = any visible regular traffic light in red/yellow within 0.5 s before onset; lead vehicle = car/truck/bus box centred in the central 30% of the image with height >= 10% of the image. PIE annotates neither the ego lane nor a near zone.
- OBD-video lag not measured (needs full video, not available on Kaggle); no shift applied. Attach obd_video_lag.json to apply one.
- No attribution labels: ped_hi is unavailable; primary analyses fall back to ped_any (provisional).
