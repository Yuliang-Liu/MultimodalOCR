import unittest

from lxml import html

from TEDS_metric import TEDS, convert_markdown_table_to_html


def cells(markdown):
    table = html.fromstring(convert_markdown_table_to_html(markdown))
    return [[cell.text_content() for cell in row.xpath("./td")] for row in table.xpath("//tr")]


class MarkdownTableTests(unittest.TestCase):
    def test_optional_outer_pipes_keep_both_edge_columns(self):
        bordered = "| x | y |\n| --- | --- |\n| 0 | 20 |\n| 1 | 10 |\n| 2 | 0 |"
        bare = "x | y\n--- | ---\n0 | 20\n1 | 10\n2 | 0"
        mixed = "| x | y\n--- | ---:\n0 | 20 |\n| 1 | 10 |\n2 | 0"
        expected = [["x", "y"], ["0", "20"], ["1", "10"], ["2", "0"]]
        for table in (bordered, bare, mixed):
            with self.subTest(table=table):
                self.assertEqual(cells(table), expected)

        teds = TEDS()
        gt = convert_markdown_table_to_html(bordered)
        self.assertEqual(teds.evaluate(convert_markdown_table_to_html(bare), gt), 1)
        self.assertLess(teds.evaluate(convert_markdown_table_to_html(bare.replace("20", "29")), gt), 1)

    def test_only_remove_the_fence_from_a_fenced_table(self):
        table = "rank | mark\n--- | ---\n2 | markdown"
        expected = [["rank", "mark"], ["2", "markdown"]]
        self.assertEqual(cells(table), expected)
        self.assertEqual(cells("```markdown\n" + table + "\n```"), expected)

    def test_blank_lines_bound_the_table(self):
        table = "x | y\n--- | ---\n0 | 20\n1 | 10\n2 | 0"
        expected = convert_markdown_table_to_html(table)
        for prediction in (
            "```markdown\n \t\n" + table + "\n\n```",
            table + "\n \t\nThe table has three data rows.",
        ):
            with self.subTest(prediction=prediction):
                self.assertEqual(convert_markdown_table_to_html(prediction), expected)

    def test_escaped_pipe_in_an_edge_cell_and_empty_interior_cell(self):
        table = "field | blank | label\n--- | --- | ---\nA\\|B | | final\\|"
        self.assertEqual(cells(table)[1], ["A|B", " ", "final|"])

    def test_single_cell_data_row_with_optional_outer_pipes(self):
        header = "name | amount\n--- | ---\n"
        for row in ("A\\|B", "| A\\|B", "A\\|B |", "| A\\|B |", "| A\\|B | |"):
            with self.subTest(row=row):
                self.assertEqual(cells(header + row)[1], ["A|B", " "])


if __name__ == "__main__":
    unittest.main()
