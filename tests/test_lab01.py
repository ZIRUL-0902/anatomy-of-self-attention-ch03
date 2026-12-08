"""Run the notebook's own code and check its numerical and plotting behavior."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import nbformat
import numpy as np

from scripts.generate_ch03_figures import DESTINATION, generate_figure

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/lab01-mathematical-foundations.ipynb"
PNG = b"\x89PNG\r\n\x1a\n"


def png_dimensions(data):
    if data[:8] != PNG or data[12:16] != b"IHDR":
        raise ValueError("Expected a PNG with an IHDR chunk.")
    return struct.unpack(">II", data[16:24])


def setUpModule():
    global lab, plots
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    lab, plots = {}, []

    def collect_plot(output):
        data = getattr(output, "data", None)
        if isinstance(data, bytes) and data.startswith(PNG):
            plots.append(png_dimensions(data))

    # Execute original cells in order while discarding frontend display output.
    with patch("IPython.display.display", side_effect=collect_plot):
        for cell in notebook.cells:
            if cell.cell_type == "code":
                exec(compile(cell.source, f"{NOTEBOOK.name}:{cell.id}", "exec"), lab)


class NumericalTests(unittest.TestCase):
    def test_dot_product(self):
        result = lab["dot_product_manual"]([1, 2, 3], [4, 5, 6])
        self.assertEqual(np.ndim(result), 0)
        self.assertAlmostEqual(result, 32)

    def test_dot_product_rejects_incompatible_vectors(self):
        for a, b in (([1, 2], [1]), ([[1, 2]], [1, 2]), ([1, 2], [[1, 2]])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                lab["dot_product_manual"](a, b)

    def test_vector_norms(self):
        np.testing.assert_allclose(lab["norm_values"], [7, 5, 4])
        np.testing.assert_allclose(lab["norm_values"], lab["numpy_norms"])

    def test_cosine_similarity(self):
        cosine = lab["cosine_similarity"]
        for a, b, expected in (
            ([3, 4], [6, 8], 1), ([3, 4], [4, -3], 0), ([3, 4], [-3, -4], -1),
            ([1e308, 1e308], [1e-308, 1e-308], 1),
        ):
            with self.subTest(a=a, b=b):
                self.assertAlmostEqual(cosine(a, b), expected)

    def test_cosine_rejects_undefined_or_invalid_input(self):
        for a, b in (([0, 0], [1, 1]), ([1], [0]), ([1], [1, 2]), ([[1]], [1]),
                     ([np.inf], [1]), ([], [])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                lab["cosine_similarity"](a, b)

    def test_manual_matrix_multiplication(self):
        a, b = lab["A_mm"], lab["B_mm"]
        result = lab["matmul_manual"](a, b)
        self.assertEqual((a.shape, b.shape, result.shape), ((2, 3), (3, 2), (2, 2)))
        np.testing.assert_allclose(result, [[58, 64], [139, 154]])
        np.testing.assert_allclose(result, np.matmul(a, b))

    def test_matrix_multiplication_rejects_invalid_shapes(self):
        for a, b in ((np.ones((2, 3)), np.ones((2, 3))), ([1, 2], [[1], [2]])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                lab["matmul_manual"](a, b)

    def test_matrix_operations(self):
        np.testing.assert_array_equal(lab["elementwise"], [[5, 12], [21, 32]])
        np.testing.assert_array_equal(lab["matrixwise"], [[19, 22], [43, 50]])
        np.testing.assert_array_equal(lab["AB"], [[2, 6], [0, 3]])
        np.testing.assert_array_equal(lab["BA"], [[2, 4], [0, 3]])
        self.assertFalse(np.array_equal(lab["AB"], lab["BA"]))

    def test_transpose_shapes_and_values(self):
        np.testing.assert_array_equal(lab["A_mm"].T, [[1, 4], [2, 5], [3, 6]])
        self.assertEqual(lab["A_mm"].T.shape, (3, 2))
        self.assertEqual(lab["a_dot"].T.shape, (3,))
        self.assertEqual(lab["a_dot"][:, None].shape, (3, 1))
        self.assertEqual(lab["a_dot"][None, :].shape, (1, 3))
        self.assertEqual(lab["axes_reversed"].shape, (4, 3, 2))
        self.assertEqual(lab["last_axes_swapped"].shape, (2, 4, 3))
        self.assertEqual(lab["axes_reversed"][3, 2, 1], lab["last_axes_swapped"][1, 3, 2])

    def test_softmax_reference_and_ordering(self):
        softmax = lab["softmax"]
        expected = [0.66524096, 0.24472847, 0.09003057]
        result = softmax([2, 1, 0])
        self.assertEqual(result.shape, (3,))
        np.testing.assert_allclose(result, expected, rtol=0, atol=5e-9)
        self.assertTrue(np.all(np.diff(result) < 0))
        np.testing.assert_allclose(softmax([1, 1, 1]), [1 / 3] * 3)
        self.assertTrue(np.all(softmax([-3, -2, -1]) > 0))

    def test_softmax_translation_and_extreme_scores(self):
        softmax = lab["softmax"]
        np.testing.assert_allclose(softmax([2, 1, 0]), softmax([1002, 1001, 1000]))
        np.testing.assert_allclose(softmax([-2, -1, 0]), softmax([0, 1, 2]))
        for scores, expected in (
            ([1000, 1001, 1002], [0.09003057, 0.24472847, 0.66524096]),
            ([-1000, 0], [0, 1]), ([-1.7e308, 1.7e308], [0, 1]),
        ):
            with self.subTest(scores=scores):
                result = softmax(scores)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_allclose(result, expected, rtol=0, atol=5e-9)
        self.assertTrue(np.isnan(lab["naive_large"]).all())
        self.assertTrue(any("overflow" in msg for msg in lab["warning_messages"]))

    def test_softmax_axis_and_global_comparison(self):
        softmax = lab["softmax"]
        scores = [[2, 1, 0], [0, 2, 1], [1, 0, 2]]
        expected = [[0.66524096, 0.24472847, 0.09003057],
                    [0.09003057, 0.66524096, 0.24472847],
                    [0.24472847, 0.09003057, 0.66524096]]
        np.testing.assert_allclose(lab["rowwise_weights"], expected, rtol=0, atol=5e-9)
        self.assertEqual(lab["rowwise_weights"].shape, (3, 3))
        np.testing.assert_allclose(lab["rowwise_weights"].sum(axis=1), 1)
        np.testing.assert_allclose(lab["global_weights"].sum(axis=1), 1 / 3)
        rectangular = np.array(scores)[:2]
        columns = softmax(rectangular, axis=0)
        self.assertEqual(columns.shape, rectangular.shape)
        np.testing.assert_allclose(columns.sum(axis=0), [1, 1, 1], atol=1e-12)

    def test_softmax_rejects_invalid_inputs(self):
        for name in ("softmax", "softmax_naive"):
            for scores, axis in (([], 0), (np.empty((2, 0)), -1), (2, -1), ([np.nan], 0),
                                 ([np.inf], 0), ([-np.inf], 0), ([1j], 0), (["1"], 0),
                                 ([1], 1), ([1], -2), ([1], (0,)), ([1], True), ([1], 0.0)):
                with self.subTest(function=name, axis=axis), self.assertRaises(ValueError):
                    lab[name](scores, axis)

    def test_weighted_aggregation(self):
        np.testing.assert_allclose(lab["contributions"], [[0.4, 0], [0, 2], [0.6, 0.6]])
        np.testing.assert_allclose(lab["z_one"], [1, 2.6])
        self.assertEqual(lab["z_one"].shape, (2,))
        np.testing.assert_allclose(lab["Z_values"], [[1, 2.6], [1.8, 1], [1.6, 2.2]])
        self.assertEqual(lab["Z_values"].shape, (3, 2))
        np.testing.assert_allclose(lab["A_weights"].sum(axis=-1), 1, atol=1e-12)

    def test_shape_tracking(self):
        expected = {"X": (4, 8), "W": (8, 3), "Y": (4, 3), "S": (4, 4),
                    "A": (4, 4), "Z": (4, 3)}
        self.assertEqual({name: lab[name].shape for name in expected}, expected)
        np.testing.assert_allclose(lab["S"], lab["S"].T, atol=1e-12)
        np.testing.assert_allclose(lab["A"].sum(axis=1), 1, atol=1e-12)
        self.assertFalse(np.allclose(lab["A"], lab["A"].T))
        self.assertTrue(np.isfinite(lab["Z"]).all())
        self.assertEqual(lab["X_batch"].shape, (2, 4, 8))
        self.assertEqual(lab["Y_batch"].shape, (2, 4, 3))

    def test_broadcasting(self):
        self.assertEqual(lab["broadcast_sum"].shape, (2, 3))
        np.testing.assert_array_equal(lab["broadcast_sum"], [[11, 22, 33], [14, 25, 36]])


class VisualizationTests(unittest.TestCase):
    def test_figure_file_and_regeneration(self):
        self.assertEqual(DESTINATION.name, "ch03-02-matrix-linear-transformation.png")
        self.assertEqual(png_dimensions(DESTINATION.read_bytes()), (4800, 2700))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / DESTINATION.name
            np.testing.assert_allclose(generate_figure(output), [2, 1], rtol=0, atol=0)
            self.assertEqual(png_dimensions(output.read_bytes()), (4800, 2700))

    def test_static_plots(self):
        self.assertGreaterEqual(len(plots), 6)
        self.assertTrue(all(width > 300 and height > 200 for width, height in plots))

    def test_geometry_presets_and_widget_update(self):
        controls = lab["geometry_controls"]
        self.assertEqual([item.value for item in controls.values()], [2, 0, 2, 90])
        preview = lab["geometry_preview"]
        initial = preview.value
        for name, *settings, expected in lab["geometry_cases"]:
            with self.subTest(preset=name):
                lab["geometry_preset"].value = name
                lab["apply_geometry_button"].click()
                self.assertEqual([item.value for item in controls.values()], settings)
                np.testing.assert_allclose(lab["geometry_values"](*settings)[2:], expected, atol=1e-10)
                png_dimensions(preview.value)
        self.assertNotEqual(initial, preview.value)

    def test_matrix_widget_explores_every_cell(self):
        row, column = lab["matmul_controls"].values()
        self.assertEqual((row.value, column.value), (1, 1))
        images = set()
        for i in range(1, 3):
            for j in range(1, 3):
                row.value, column.value = i, j
                a, b = lab["A_mm"][i - 1], lab["B_mm"][:, j - 1]
                self.assertAlmostEqual(sum(a * b), lab["C_mm"][i - 1, j - 1])
                image = lab["matmul_preview"].value
                png_dimensions(image)
                images.add(image)
        self.assertEqual(len(images), 4)

    def test_softmax_presets_and_widget_update(self):
        controls = lab["score_controls"]
        self.assertEqual([item.value for item in controls.values()], [2, 1, 0])
        preview = lab["score_preview"]
        initial = preview.value
        self.assertTrue(all((slider.min, slider.max, slider.step) == (-10, 10, 0.1)
                            for slider in controls.values()))
        for name, scores in lab["softmax_presets"].items():
            with self.subTest(preset=name):
                lab["score_presets"].value = name
                lab["apply_preset_button"].click()
                self.assertEqual(tuple(item.value for item in controls.values()), scores)
                exponential = np.exp(scores)
                np.testing.assert_allclose(lab["softmax"](scores), exponential / exponential.sum())
                png_dimensions(preview.value)
        self.assertNotEqual(initial, preview.value)

    def test_convex_widget_updates_at_zero_and_endpoint(self):
        controls = lab["convex_controls"]
        self.assertEqual([item.value for item in controls.values()], [2, 5, 3])
        preview = lab["convex_preview"]
        initial = preview.value
        for control in controls.values():
            control.value = 0
        self.assertIsNone(lab["normalized_coefficients"]([0, 0, 0]))
        png_dimensions(preview.value)
        self.assertNotEqual(initial, preview.value)
        controls["c1"].value = 1
        np.testing.assert_allclose(lab["normalized_coefficients"]([1, 0, 0]) @ lab["V_values"], [2, 0])
        self.assertNotEqual(initial, preview.value)
        np.testing.assert_allclose(lab["normalized_coefficients"]([1e308] * 3), [1 / 3] * 3)


if __name__ == "__main__":
    unittest.main()
