# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Correctness changes affecting research outputs

- Fit color centroids on the configured sample, then measure cluster shares over **all**
  pixels in bounded chunks. Previous sampled shares could misstate image proportions.
- Use luminance for grayscale border detection; apply EXIF orientation consistently to
  in-memory PIL images and files. These corrections can change the analyzed image.
- Prevent fallback class IDs from overriding an explicitly different semantic label.
- Honor the configured YOLO confidence threshold, including values below 0.01.
- Sample videos against elapsed-time targets without accumulating rounded-stride drift;
  preserve precise timestamps in frame names and reject unknown frame rates.
- Stabilize Euclidean distance for vectors with large common offsets. Reject invalid
  numeric values instead of silently replacing them with apparently valid measurements.

### Reliability and reproducibility

- Validate configuration, depth maps, palettes, image arrays, embedding tables and metadata.
- Preserve literal image IDs, dotted filenames and custom normalization caps across CSV/JSON.
- Stream image generators and release diagnostics as each row is collected when
  `keep_scenes=False`; nearest-neighbor queries no longer allocate a full pairwise matrix.
- Record actual backend classes, custom-model usage, requested/resolved Hugging Face
  revisions, library versions and a source fingerprint. Add model revision settings.
- Preserve existing example-photo credits when downloading another subset.
- Add regression tests and an executable offline example with analytically known answers.
- Add `python -m simcitynet`, declare torchvision in the model extra, include documentation
  and examples in source distributions, and require CI before publishing tagged releases.
- Explicit slow regression runs now fail if the reviewed pretrained-model baseline is
  missing; generating a baseline also saves its provenance.

## [0.1.0] - 2026-11-19

### Added

- First public release, implementing the 33-dimensional SimCityNet embedding of
  Caliskan et al. (2025): vegetation (depth-weighted Green View Index), colour palette
  (5 K-means colours and shares), pedestrian count, 8 vehicle counts and road / sidewalk /
  building shares.
- `SimCityNet.embed()` for images, folders and globs; `embed_video()` for frame sampling.
- Batch and fixed normalisation; cosine similarity, Euclidean distance and colour
  Earth Mover's distance.
- Plots: scene card, colour palette, radar, similarity heatmap with thumbnails,
  similarity map, nearest neighbours.
- Command-line tool: `simcitynet embed | similarity | card | features | doctor`.
- Provenance record (versions, settings, device) saved with every embedding file.
