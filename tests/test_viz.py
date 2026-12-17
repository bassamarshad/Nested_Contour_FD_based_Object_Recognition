"""Tests for pure-OpenCV pixel/contour micro-anomaly overlay rendering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from hfor.anomaly import inspect_image
from hfor.datasets import (
    AssemblyType,
    RenderConfig,
    generate_sample,
    make_default_anomaly_spec,
)
from hfor.extraction import extract_hierarchy_graph
from hfor.models import NominalReferenceBank, fit_reference_bank_from_graphs
from hfor.schema import AnomalyType, HierarchyGraph
from hfor.viz import OverlayConfig, render_anomaly_overlay, save_overlay_image


@pytest.fixture(scope="module")
def single_class_bank() -> NominalReferenceBank:
    """Reference bank for octagonal_sign used across overlay rendering checks."""
    graphs: list[HierarchyGraph] = []
    tpl: HierarchyGraph | None = None
    for idx in range(4):
        sample = generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            seed=10 + idx,
            split="nominal_val",
            render_config=RenderConfig.nominal_jitter(),
        )
        if tpl is None:
            tpl = sample.record.expected_graph
        graphs.append(
            extract_hierarchy_graph(
                sample.image,
                source_image_id=sample.record.sample_id,
                object_class="octagonal_sign",
            )
        )
    assert tpl is not None
    return fit_reference_bank_from_graphs(
        {"octagonal_sign": graphs},
        templates_by_class={"octagonal_sign": tpl},
    )


def test_render_anomaly_overlay_nominal_and_anomalous(
    single_class_bank: NominalReferenceBank,
    tmp_path: Path,
) -> None:
    """Verify overlay shape, BGR coloring, drift/missing visuals, config toggles, and PNG save."""
    nom_sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=55,
        split="nominal_val",
        render_config=RenderConfig.nominal_jitter(),
    )
    nom_report = inspect_image(nom_sample.image, single_class_bank)
    nom_overlay = render_anomaly_overlay(nom_sample.image, nom_report)

    assert nom_overlay.shape == (512, 512, 3)
    assert nom_overlay.dtype == np.uint8
    # Nominal overlay draws green/cyan contours and top PASS banner -> non-gray pixels exist.
    assert not np.array_equal(nom_overlay[:, :, 0], nom_overlay[:, :, 1])

    for atype in (
        AnomalyType.MISSING_CHILD,
        AnomalyType.EXTRA_CHILD,
        AnomalyType.SPATIAL_DRIFT,
        AnomalyType.SHAPE_DEFECT,
    ):
        spec = make_default_anomaly_spec(AssemblyType.OCTAGONAL_SIGN, atype)
        anom_sample = generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            seed=75,
            split="anomaly_test",
            anomaly_spec=spec,
            render_config=RenderConfig.clean(),
        )
        rep = inspect_image(anom_sample.image, single_class_bank)
        overlay = render_anomaly_overlay(anom_sample.image, rep)
        assert overlay.shape == (512, 512, 3)
        assert overlay.dtype == np.uint8

        bgr_plain = cv2.cvtColor(anom_sample.image, cv2.COLOR_GRAY2BGR)
        assert np.count_nonzero(np.any(overlay != bgr_plain, axis=2)) > 500

        out_png = tmp_path / f"overlay_{atype.value}.png"
        save_overlay_image(overlay, out_png)
        assert out_png.is_file()
        loaded = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
        assert loaded is not None
        assert loaded.shape == (512, 512, 3)

    # Verify config toggles work cleanly on BGR input images too.
    bgr_input: NDArray[np.uint8] = np.asarray(
        cv2.cvtColor(nom_sample.image, cv2.COLOR_GRAY2BGR), dtype=np.uint8
    )
    minimal = render_anomaly_overlay(
        bgr_input,
        nom_report,
        config=OverlayConfig(
            show_nominal_contours=False,
            show_bboxes=False,
            show_drift_arrows=False,
            show_labels=False,
            show_banner=False,
            alpha=0.0,
        ),
    )
    assert np.array_equal(minimal, bgr_input)
