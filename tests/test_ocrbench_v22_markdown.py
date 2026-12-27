import unittest

from OCRBench_v2_2.eval_scripts import TEDS_metric as metric


class MarkdownRowBoundaryTests(unittest.TestCase):
    def test_leading_pipes_start_new_rows_without_trailing_pipes(self):
        bordered = "| Item | Size |\n| --- | --- |\n| A | 12 |\n| B | 34 |"
        leading = "| Item | Size\n| --- | ---\n| A | 12\n| B | 34"
        expected = metric.convert_markdown_table_to_html(bordered)
        self.assertEqual(expected.count("<tr>"), 3)
        self.assertEqual(metric.convert_markdown_table_to_html(leading), expected)
        self.assertEqual(metric.doc_parsing_evaluation(leading, bordered), 1.0)

        wrong = metric.convert_markdown_table_to_html(leading.replace("34", "39"))
        self.assertLess(metric.TEDS().evaluate(wrong, expected), 1.0)

    def test_multiline_cell_followed_by_another_row(self):
        header = "| Item | Color |\n| --- | --- |\n"
        expected = header + "| A | dark blue |\n| B | green |"
        wrapped = header + "| A | dark\nblue |\n| B | green |"
        self.assertEqual(
            metric.convert_markdown_table_to_html(wrapped),
            metric.convert_markdown_table_to_html(expected),
        )


if __name__ == "__main__":
    unittest.main()
