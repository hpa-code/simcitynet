"""Reproducible color-only workflow; no network, pretrained weights or image files needed.

Run from the checkout: python examples/offline_workflow.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from simcitynet import Embeddings, SimCityNet


def main() -> None:
    # Two synthetic images with analytically known black/white proportions.
    images = []
    for white_rows in (7, 3):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        image[:white_rows] = 255
        images.append(image)
    net = SimCityNet(blocks=["color"], crop_borders=False, device="cpu")
    result = net.embed(images, names=["001", "002"], keep_scenes=False)
    np.testing.assert_allclose(result.colors("001").shares[:2], [0.7, 0.3])
    expected_emd = 0.4 * np.sqrt(3) * 255
    np.testing.assert_allclose(result.distance("color_emd").iloc[0, 1], expected_emd)
    with TemporaryDirectory() as directory:
        csv = result.save(Path(directory) / "study.v1.csv")
        restored = Embeddings.load(csv)
        pd.testing.assert_frame_equal(restored.raw, result.raw)
    print(result.similarity(blocks=["color"]))
    print(result.distance("color_emd"))
    print("Verified known color shares, transport cost, and lossless CSV/JSON round trip.")


if __name__ == "__main__":
    main()
