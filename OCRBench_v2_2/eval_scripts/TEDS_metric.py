# Copyright 2020 IBM
# Author: peter.zhong@au1.ibm.com
#
# This is free software; you can redistribute it and/or modify
# it under the terms of the Apache 2.0 License.
#
# This software is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# Apache 2.0 License for more details.

import re
import ast
import html as html_lib
import json
from itertools import product
from lxml import etree, html
from collections import deque
from tqdm import tqdm
import string
from typing import Any, Callable, Optional, Sequence
import numpy as np

try:
    from apted import APTED, Config
    from apted.helpers import Tree
except ImportError:
    APTED = None

    class Config:
        pass

    class Tree:
        def __init__(self, name, *children):
            self.name = name
            self.children = list(children)

try:
    from parallel import parallel_process
except ImportError:
    parallel_process = None

try:
    from zss import simple_distance, Node
except ImportError:
    simple_distance = None
    Node = None

try:
    from lynxteds.fast_teds import (
        distance_s as _lynx_distance_s,
        distance_w as _lynx_distance_w,
        text_costs as _lynx_text_costs,
        KERNEL as _LYNX_KERNEL,
    )
except ImportError:
    _lynx_distance_s = None
    _lynx_distance_w = None
    _lynx_text_costs = None
    _LYNX_KERNEL = None

try:
    from rapidfuzz.distance import Levenshtein as _rapidfuzz_lev
except ImportError:
    _rapidfuzz_lev = None

try:
    import Levenshtein
except ImportError:
    Levenshtein = None

try:
    import editdistance
except ImportError:
    editdistance = None

try:
    import jellyfish as _jellyfish
except ImportError:
    _jellyfish = None


def _seq_edit_distance(seq1, seq2) -> int:
    """Exact Levenshtein distance on strings or token sequences."""
    if _rapidfuzz_lev is not None:
        return int(_rapidfuzz_lev.distance(seq1, seq2))
    if Levenshtein is not None:
        return Levenshtein.distance(seq1, seq2)
    if editdistance is not None:
        return editdistance.eval(seq1, seq2)
    if isinstance(seq1, str) and isinstance(seq2, str):
        if _jellyfish is not None:
            return _jellyfish.levenshtein_distance(seq1, seq2)
    elif (
        _jellyfish is not None
        and all(isinstance(x, str) and len(x) == 1 for x in seq1)
        and all(isinstance(x, str) and len(x) == 1 for x in seq2)
    ):
        return _jellyfish.levenshtein_distance("".join(seq1), "".join(seq2))
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        seq1, seq2 = seq2, seq1
        n, m = m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        a = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def _lynx_tree_edit_distance(tree_pred, tree_true, structure_only: bool) -> float:
    """Exact ordered tree edit distance on preprocessed TableTrees via lynxteds Cython kernel.

    Fully decoupled from HTML parsing/normalization: consumes v3's already-normalized TableTree
    nodes (tag, colspan, rowspan, normalized cell token list) and computes exact Zhang-Shasha TED
    with rapidfuzz normalized Levenshtein cell rename costs.
    """
    label_map = {}

    def _get_label(node) -> int:
        key = (node.tag, node.colspan, node.rowspan) if node.tag == "td" else (node.tag, None, None)
        v = label_map.get(key)
        if v is None:
            v = label_map[key] = len(label_map)
        return v

    def _encode(root):
        lab, left, txt, seen, texts = [], [], [], {}, []
        stack = [(root, iter(root.children), [-1])]
        while stack:
            node, it, first = stack[-1]
            child = next(it, None)
            if child is not None:
                stack.append((child, iter(child.children), [-1]))
                continue
            stack.pop()
            i = len(lab)
            lab.append(_get_label(node))
            if not structure_only:
                if node.tag == "td":
                    t = tuple(node.content) if node.content else ()
                    k = seen.get(t)
                    if k is None:
                        k = seen[t] = len(texts)
                        texts.append(t)
                    txt.append(k)
                else:
                    txt.append(-1)
            left.append(i if first[0] < 0 else first[0])
            if stack and stack[-1][2][0] < 0:
                stack[-1][2][0] = left[i]
        last = {}
        for i, lf in enumerate(left):
            last[lf] = i
        kr = sorted(last.values())
        a = np.asarray(lab, np.int64)
        l_arr = np.asarray(left, np.int64)
        k_arr = np.asarray(kr, np.int64)
        if structure_only:
            return a, l_arr, k_arr
        return a, l_arr, k_arr, np.asarray(txt, np.int64), texts

    if structure_only:
        a, la, ka = _encode(tree_pred)
        b, lb, kb = _encode(tree_true)
        if len(a) == len(b) and np.array_equal(a, b) and np.array_equal(la, lb):
            return 0.0
        return float(_lynx_distance_s(a, la, ka, b, lb, kb))

    a, la, ka, xa, ta = _encode(tree_pred)
    b, lb, kb, xb, tb = _encode(tree_true)
    cost = (
        _lynx_text_costs(ta, tb)
        if ta and tb
        else np.zeros((max(len(ta), 1), max(len(tb), 1)), dtype=np.float64)
    )
    return float(_lynx_distance_w(a, la, ka, xa, b, lb, kb, xb, cost))


def _zhang_shasha_distance(tree1, tree2, config) -> float:
    """Exact ordered tree edit distance (Zhang-Shasha), identical to APTED."""
    def index_tree(root):
        nodes = []
        leftmost = []

        def postorder(node):
            first_leaf = None
            for child in node.children:
                child_first = postorder(child)
                if first_leaf is None:
                    first_leaf = child_first
            idx = len(nodes)
            nodes.append(node)
            if first_leaf is None:
                first_leaf = idx
            leftmost.append(first_leaf)
            return first_leaf

        postorder(root)
        # Keyroots: highest node in postorder for each leftmost leaf
        kr_map = {}
        for idx, l_idx in enumerate(leftmost):
            kr_map[l_idx] = idx
        keyroots = sorted(kr_map.values())
        return nodes, leftmost, keyroots

    nodes1, l1, kr1 = index_tree(tree1)
    nodes2, l2, kr2 = index_tree(tree2)
    n1, n2 = len(nodes1), len(nodes2)
    treedist = [[0.0] * n2 for _ in range(n1)]

    for i in kr1:
        for j in kr2:
            li, lj = l1[i], l2[j]
            m = i - li + 1
            n = j - lj + 1
            fd = [[0.0] * (n + 1) for _ in range(m + 1)]
            for x in range(1, m + 1):
                fd[x][0] = fd[x - 1][0] + 1.0
            for y in range(1, n + 1):
                fd[0][y] = fd[0][y - 1] + 1.0
            for x in range(1, m + 1):
                ni = li + x - 1
                lni = l1[ni]
                for y in range(1, n + 1):
                    nj = lj + y - 1
                    lnj = l2[nj]
                    del_cost = fd[x - 1][y] + 1.0
                    ins_cost = fd[x][y - 1] + 1.0
                    if lni == li and lnj == lj:
                        ren_cost = fd[x - 1][y - 1] + config.rename(nodes1[ni], nodes2[nj])
                        val = min(del_cost, ins_cost, ren_cost)
                        fd[x][y] = val
                        treedist[ni][nj] = val
                    else:
                        p = lni - li
                        q = lnj - lj
                        sub_cost = fd[p][q] + treedist[ni][nj]
                        fd[x][y] = min(del_cost, ins_cost, sub_cost)
    return treedist[n1 - 1][n2 - 1]


def _parse_span(value, default: int = 1) -> int:
    if value is None:
        return default
    s = str(value).strip().strip('"\'')
    m = re.match(r"^\d+", s)
    if not m:
        return default
    v = int(m.group(0))
    return v if v >= 1 else default


def _count_tree_nodes(node) -> int:
    return 1 + sum(_count_tree_nodes(c) for c in node.children)


_STRIP_NON_GRID_ELEMENTS = ("style", "script", "colgroup", "col", "caption")
_UNWRAP_SECTION_TAGS = ("thead", "tbody", "tfoot")
_STRIP_INLINE_STYLE_TAGS = ("b", "strong", "i", "em", "span", "font", "u", "p")


def _normalize_html_table_element(table_el) -> None:
    """In-place symmetric normalization of an lxml <table> element."""
    etree.strip_elements(table_el, *_STRIP_NON_GRID_ELEMENTS, with_tail=False)
    etree.strip_tags(table_el, *_UNWRAP_SECTION_TAGS)

    for th in table_el.xpath(".//th"):
        th.tag = "td"

    # Replace <br> with a space while preserving tail text
    for br in list(table_el.xpath(".//br")):
        parent = br.getparent()
        if parent is None:
            continue
        prev = br.getprevious()
        tail_text = " " + (br.tail or "")
        if prev is not None:
            prev.tail = (prev.tail or "") + tail_text
        else:
            parent.text = (parent.text or "") + tail_text
        parent.remove(br)

    # Strip pure inline formatting tags inside <td> while keeping their text
    for td in table_el.xpath(".//td"):
        etree.strip_tags(td, *_STRIP_INLINE_STYLE_TAGS)


def _strip_code_fences(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.strip()
    fence_re = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.DOTALL)
    matches = fence_re.findall(s)
    if matches:
        # Join blocks that contain table-like content; otherwise use all blocks
        table_blocks = [m for m in matches if "<table" in m.lower() or "<tr" in m.lower() or "|" in m]
        if table_blocks:
            return "\n".join(table_blocks)
        return "\n".join(matches)
    return s


def extract_html_tables_str(raw_html: str) -> str:
    """Extract all top-level <table>...</table> blocks from HTML/prose text."""
    if not isinstance(raw_html, str) or not raw_html.strip():
        return ""
    cleaned = _strip_code_fences(raw_html)
    lower = cleaned.lower()

    if "<table" in lower:
        tag_re = re.compile(r"<\s*(/?)\s*table\b[^>]*>", re.IGNORECASE)
        tables = []
        depth = 0
        start_idx = None
        for m in tag_re.finditer(cleaned):
            is_close = bool(m.group(1))
            if not is_close:
                if depth == 0:
                    start_idx = m.start()
                depth += 1
            else:
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start_idx is not None:
                        tables.append(cleaned[start_idx:m.end()])
                        start_idx = None
        if depth > 0 and start_idx is not None:
            tables.append(cleaned[start_idx:] + "</table>")
        if not tables:
            return ""
        body = "".join(tables)
        return f"<html><body>{body}</body></html>"

    if "<tr" in lower:
        first_tr = lower.find("<tr")
        last_tr_end = lower.rfind("</tr>")
        fragment = cleaned[first_tr:last_tr_end + 5] if last_tr_end != -1 else cleaned[first_tr:]
        return f"<html><body><table>{fragment}</table></body></html>"

    return ""


class TableTree(Tree):
    def __init__(self, tag, colspan=None, rowspan=None, content=None, *children):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.content = content
        self.children = list(children)

    def bracket(self):
        """Show tree using brackets notation"""
        if self.tag == 'td':
            result = '"tag": %s, "colspan": %d, "rowspan": %d, "text": %s' % \
                     (self.tag, self.colspan, self.rowspan, self.content)
        else:
            result = '"tag": %s' % self.tag
        for child in self.children:
            result += child.bracket()
        return "{{{}}}".format(result)


class CustomConfig(Config):
    @staticmethod
    def maximum(*sequences):
        """Get maximum possible value
        """
        return max(map(len, sequences))

    def normalized_distance(self, *sequences):
        """Get distance from 0 to 1
        """
        max_len = self.maximum(*sequences)
        if max_len == 0:
            return 0.0
        return float(_seq_edit_distance(*sequences)) / max_len

    def rename(self, node1, node2):
        """Compares attributes of trees"""
        if (node1.tag != node2.tag) or (node1.colspan != node2.colspan) or (node1.rowspan != node2.rowspan):
            return 1.
        if node1.tag == 'td':
            if node1.content or node2.content:
                return self.normalized_distance(node1.content, node2.content)
        return 0.


class TEDS(object):
    ''' Tree Edit Distance basead Similarity
    '''
    def __init__(self, structure_only=False, n_jobs=1, ignore_nodes=None):
        assert isinstance(n_jobs, int) and (n_jobs >= 1), 'n_jobs must be an integer greather than 1'
        self.structure_only = structure_only
        self.n_jobs = n_jobs
        self.ignore_nodes = ignore_nodes
        self.__tokens__ = []

    def tokenize(self, node):
        ''' Tokenizes table cells with whitespace normalization.
        '''
        self.__tokens__.append('<%s>' % node.tag)
        if node.text is not None:
            text = re.sub(r'\s+', ' ', node.text)
            self.__tokens__ += list(text)
        for n in node.getchildren():
            self.tokenize(n)
        if node.tag != 'unk':
            self.__tokens__.append('</%s>' % node.tag)
        if node.tag != 'td' and node.tail is not None:
            tail = re.sub(r'\s+', ' ', node.tail)
            self.__tokens__ += list(tail)

    def _normalize_cell_tokens(self, tokens):
        """Collapse consecutive whitespace tokens and strip leading/trailing spaces."""
        out = []
        prev_space = False
        for tok in tokens:
            if tok == ' ' or (len(tok) == 1 and tok.isspace()):
                if not prev_space:
                    out.append(' ')
                    prev_space = True
            else:
                out.append(tok)
                prev_space = False
        while out and out[0] == ' ':
            out.pop(0)
        while out and out[-1] == ' ':
            out.pop()
        return out

    def load_html_tree(self, node, parent=None):
        ''' Converts HTML tree to the format required by apted
        '''
        if node.tag == 'td':
            if self.structure_only:
                cell = []
            else:
                self.__tokens__ = []
                self.tokenize(node)
                cell = self._normalize_cell_tokens(self.__tokens__[1:-1])
            new_node = TableTree(node.tag,
                                 _parse_span(node.attrib.get('colspan', '1')),
                                 _parse_span(node.attrib.get('rowspan', '1')),
                                 cell, *deque())
        else:
            new_node = TableTree(node.tag, None, None, None, *deque())
        if parent is not None:
            parent.children.append(new_node)
        if node.tag != 'td':
            for n in node.getchildren():
                self.load_html_tree(n, new_node)
        if parent is None:
            return new_node

    def _evaluate_single_table(self, pred_table, true_table) -> float:
        _normalize_html_table_element(pred_table)
        _normalize_html_table_element(true_table)
        if self.ignore_nodes:
            etree.strip_tags(pred_table, *self.ignore_nodes)
            etree.strip_tags(true_table, *self.ignore_nodes)
        tree_pred = self.load_html_tree(pred_table)
        tree_true = self.load_html_tree(true_table)
        n_nodes_pred = max(_count_tree_nodes(tree_pred) - 1, 0)
        n_nodes_true = max(_count_tree_nodes(tree_true) - 1, 0)
        n_nodes = max(n_nodes_pred, n_nodes_true)
        if n_nodes == 0:
            return 0.0
        if _lynx_distance_w is not None and _lynx_distance_s is not None and _lynx_text_costs is not None:
            distance = _lynx_tree_edit_distance(tree_pred, tree_true, self.structure_only)
        else:
            config = CustomConfig()
            if APTED is not None:
                distance = APTED(tree_pred, tree_true, config).compute_edit_distance()
            else:
                distance = _zhang_shasha_distance(tree_pred, tree_true, config)
        return max(0.0, 1.0 - (float(distance) / n_nodes))

    def _merge_tables(self, tables):
        merged = etree.Element('table')
        for t in tables:
            _normalize_html_table_element(t)
            for child in list(t):
                merged.append(child)
        return merged

    def evaluate(self, pred, true):
        ''' Computes TEDS score between the prediction and the ground truth of a
            given sample. When top-level table counts match, pairs tables in order
            and averages their TEDS scores; when counts differ, merges each side's
            tables in order into a single table before computing TEDS.
        '''
        if (not pred) or (not true):
            return 0.0
        parser = html.HTMLParser(remove_comments=True, encoding='utf-8')
        pred_doc = html.fromstring(pred, parser=parser)
        true_doc = html.fromstring(true, parser=parser)
        pred_tables = [t for t in pred_doc.xpath('.//table') if not t.xpath('ancestor::table')]
        true_tables = [t for t in true_doc.xpath('.//table') if not t.xpath('ancestor::table')]
        if not pred_tables or not true_tables:
            return 0.0
        if len(pred_tables) == len(true_tables):
            total = 0.0
            for pt, tt in zip(pred_tables, true_tables):
                total += self._evaluate_single_table(pt, tt)
            return total / len(true_tables)
        merged_pred = self._merge_tables(pred_tables)
        merged_true = self._merge_tables(true_tables)
        return self._evaluate_single_table(merged_pred, merged_true)

    def batch_evaluate(self, pred_json, true_json):
        ''' Computes TEDS score between the prediction and the ground truth of
            a batch of samples
            @params pred_json: {'FILENAME': 'HTML CODE', ...}
            @params true_json: {'FILENAME': {'html': 'HTML CODE'}, ...}
            @output: {'FILENAME': 'TEDS SCORE', ...}
        '''
        samples = true_json.keys()
        if self.n_jobs == 1:
            scores = [self.evaluate(pred_json.get(filename, ''), true_json[filename]['html']) for filename in tqdm(samples)]
        else:
            #inputs = [{'pred': pred_json.get(filename, ''), 'true': true_json[filename]['html']} for filename in samples]
            inputs = [{'pred': pred_json.get(filename, ''), 'true': true_json[filename]} for filename in samples]
            scores = parallel_process(inputs, self.evaluate, use_kwargs=True, n_jobs=self.n_jobs, front_num=1)
        scores = dict(zip(samples, scores))
        return scores


def convert_table_to_html_str(table_row_list=[]):
    """
    Given a list of table rows, build the corresponding html string, which is used to compute the TEDS score.
    We use the official code of PubTabNet to compute TEDS score, it does not consider '<th>' label.
    We also remove unneccessary spaces within a table cell and extra '\n' as they will influence the TEDS score.
    """
    html_table_str = "<html><body><table>" + '\n'
    for data_row in table_row_list:
        html_table_str += "<tr>"
        for cell_str in data_row:
            html_table_str += f"<td>{cell_str}</td>"
        html_table_str += "</tr>"
        html_table_str += '\n'
    html_table_str += "</table></body></html>"
    html_table_str = html_table_str.replace('\n','')
    return html_table_str


_MD_SEP_ROW_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_MD_SINGLE_COL_SEP_RE = re.compile(r"^\s*\|\s*:?-{2,}:?\s*\|\s*$")
_MD_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)


def _is_md_separator_line(line: str) -> bool:
    return bool(_MD_SEP_ROW_RE.match(line) or _MD_SINGLE_COL_SEP_RE.match(line))


def _split_md_row(row_str: str):
    s = row_str.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    # Split on unescaped '|'
    cells = re.split(r"(?<!\\)\|", s)
    cleaned_cells = []
    for cell in cells:
        c = cell.replace(r"\|", "|")
        c = _MD_BR_RE.sub(" ", c)
        # Symmetrically strip bold/italic markdown wrappers
        c = re.sub(r"\*\*(.+?)\*\*", r"\1", c)
        c = re.sub(r"__(.+?)__", r"\1", c)
        c = re.sub(r"\s+", " ", c).strip()
        c = html_lib.escape(c, quote=False)
        cleaned_cells.append(c)
    return cleaned_cells


def _merge_multiline_md_rows(lines):
    """Merge broken multi-line Markdown table rows (e.g. cells containing raw newlines)."""
    merged = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if (
            stripped.startswith("|")
            and not stripped.endswith("|")
            and not _is_md_separator_line(stripped)
        ):
            buf = [stripped]
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt or nxt.startswith("|") or _is_md_separator_line(nxt):
                    break
                buf.append(nxt)
                j += 1
                if nxt.endswith("|"):
                    break
            merged.append(" ".join(buf))
            i = j
        else:
            merged.append(line)
            i += 1
    return merged


def convert_markdown_table_to_html(markdown_table):
    """
    Converts one or more markdown tables to the corresponding html string for TEDS computation.
    Handles code fences, surrounding prose/captions, multiline cells, escaped pipes, and HTML escaping.
    """
    if not isinstance(markdown_table, str) or not markdown_table.strip():
        return ""
    cleaned = _strip_code_fences(markdown_table)
    raw_lines = cleaned.splitlines()
    lines = _merge_multiline_md_rows(raw_lines)

    tables_html = []
    i = 0
    n = len(lines)
    while i < n:
        if _is_md_separator_line(lines[i]):
            table_rows = []
            if i > 0 and "|" in lines[i - 1] and not _is_md_separator_line(lines[i - 1]):
                table_rows.append(_split_md_row(lines[i - 1]))
            j = i + 1
            while j < n:
                cur = lines[j].strip()
                if not cur or "|" not in cur:
                    break
                if _is_md_separator_line(cur):
                    j += 1
                    continue
                table_rows.append(_split_md_row(cur))
                j += 1
            if table_rows:
                rows_html = "".join(
                    "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
                    for row in table_rows
                )
                tables_html.append(f"<table>{rows_html}</table>")
            i = j
        else:
            i += 1

    if not tables_html:
        # Fallback: pipe-delimited rows without a separator line
        pipe_lines = [ln for ln in lines if "|" in ln and not _is_md_separator_line(ln)]
        if len(pipe_lines) >= 2:
            table_rows = [_split_md_row(ln) for ln in pipe_lines]
            rows_html = "".join(
                "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
                for row in table_rows
            )
            tables_html.append(f"<table>{rows_html}</table>")

    if not tables_html:
        return ""
    return "<html><body>" + "".join(tables_html) + "</body></html>"


def dict_to_html(data):
    html = "<html><body><table>\n"
    for key, value in data.items():
        if not isinstance(value, str):
            value = str(value)
        value_str = ' '.join(value)
        
        html += f"  <tr><td>{key}</td><td>{value_str}</td></tr>\n"
    html += "</table></body></html>"
    return html


def _extract_truncated_dict_pairs(text: str) -> dict:
    """Safely salvage complete key-value pairs from a truncated JSON/Python dict."""
    s = text.strip()
    fence_re = re.compile(r"```(?:python|json|dict)?\s*\n?(.*?)(?:```|$)", re.DOTALL | re.IGNORECASE)
    matches = fence_re.findall(s)
    cand = matches[-1] if matches else s
    l = cand.find("{")
    if l == -1:
        return {}
    frag = cand[l:]
    pair_re = re.compile(
        r'(["\'])((?:(?!\1)[^\\\n]|\\.)+)\1\s*:\s*'
        r'(?:"((?:[^"\\]|\\.)*)"'
        r"|\'((?:[^'\\]|\\.)*)\'"
        r'|(-?\d+(?:\.\d+)?|null|None|true|false|True|False))',
        re.DOTALL,
    )
    out = {}
    for pm in pair_re.finditer(frag):
        k = pm.group(2)
        if pm.group(3) is not None:
            v = pm.group(3).replace(r'\"', '"').replace(r"\\n", "\n")
        elif pm.group(4) is not None:
            v = pm.group(4).replace(r"\'", "'").replace(r"\\n", "\n")
        else:
            raw_v = pm.group(5)
            v = None if raw_v in ("null", "None") else raw_v
        out[k] = v
    return out


def convert_str_to_dict(predict_str: str):
    """
    Parses the 'predict' string and returns a flat {str: str} dictionary for KIE/KIM.
    Supports JSON/Python dicts, multiple code fences, '#' comments, trailing commas,
    list-value flattening, truncated dict pair salvage, and null/None preservation.
    """
    if isinstance(predict_str, dict):
        data = predict_str
    elif not isinstance(predict_str, str) or not predict_str.strip():
        return {}
    else:
        data = convert_str_to_multi_dict(predict_str)
        if not data:
            data = _extract_truncated_dict_pairs(predict_str)

    if not isinstance(data, dict) or not data:
        return {}

    result = {}
    for k, v in data.items():
        ks = str(k).strip()
        if v is None:
            result[ks] = ""
        elif isinstance(v, (list, tuple)):
            parts = ["" if x is None else str(x).strip() for x in v]
            result[ks] = ", ".join(p for p in parts if p)
        else:
            result[ks] = str(v).strip()
    return result


def _strip_python_comments_outside_strings(s: str) -> str:
    """Remove Python '#' comments without touching '#' inside string literals."""
    out = []
    in_quote = None
    escaped = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_quote:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
        else:
            if ch in ("'", '"'):
                in_quote = ch
                out.append(ch)
                i += 1
            elif ch == "#":
                while i < n and s[i] != "\n":
                    i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _expand_simple_ranges(s: str) -> str:
    """Safely expand simple list(range(a, b[, step])) literals into Python lists."""
    range_re = re.compile(
        r"(?:list\s*\(\s*)?range\s*\(\s*(-?\d+)\s*(?:,\s*(-?\d+)\s*(?:,\s*(-?\d+)\s*)?)?\)\s*\)?"
    )

    def _repl(m):
        nums = [int(g) for g in m.groups() if g is not None]
        if len(nums) == 1:
            r = range(nums[0])
        elif len(nums) == 2:
            r = range(nums[0], nums[1])
        else:
            if nums[2] == 0:
                return m.group(0)
            r = range(nums[0], nums[1], nums[2])
        if len(r) > 500:
            return m.group(0)
        return str(list(r))

    return range_re.sub(_repl, s)


def _try_parse_dict_candidate(raw: str):
    c = raw.strip()
    c = re.sub(r"^\s*[a-zA-Z_]\w*\s*=\s*", "", c, count=1)
    c = _strip_python_comments_outside_strings(c)
    c = _expand_simple_ranges(c)
    l = c.find("{")
    r = c.rfind("}")
    if l == -1 or r <= l:
        return None
    sub = c[l:r + 1]
    for candidate in (sub, re.sub(r",\s*([}\]])", r"\1", sub)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        try:
            obj = ast.literal_eval(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def convert_str_to_multi_dict(predict_str: str):
    """
    Parses the 'predict' string and returns a dictionary.
    Supports JSON and Python dicts, code fences, variable assignments,
    comments outside strings, and simple list(range(...)) expressions.
    """
    if isinstance(predict_str, dict):
        return predict_str
    if not isinstance(predict_str, str) or not predict_str.strip():
        return {}

    code_fence_pattern = r"```(?:python|json|dict)?\s*\n?(.*?)```"
    matches = re.findall(code_fence_pattern, predict_str, re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(matches)) + [predict_str]

    for cand in candidates:
        parsed = _try_parse_dict_candidate(cand)
        if isinstance(parsed, dict) and parsed:
            return parsed

    return {}


_CHART_META_KEYS = {
    "title", "chart_title", "main_title", "subtitle",
    "source", "data_source", "footnote", "note", "notes", "data_note",
    "x_title", "x_axis_title", "x_label", "x_axis",
    "y_title", "y2_title", "y_axis_title", "y_label", "y_axis",
    "y_axis_left", "y_axis_right", "left_y_axis_title", "right_y_axis_title",
    "axes", "axis_titles", "chart_type", "type", "legend", "unit", "units", "exhibit",
}


def _norm_chart_text(text: str) -> str:
    s = str(text).strip().lower()
    s = s.replace("–", "-").replace("—", "-").replace("−", "-").replace("_", " ")
    s = re.sub(r"\s*\(\s*", "(", s)
    s = re.sub(r"\s*\)\s*", ")", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _chart_text_sim(a: str, b: str) -> float:
    na, nb = _norm_chart_text(a), _norm_chart_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return max(0.0, 1.0 - float(_seq_edit_distance(na, nb)) / max(len(na), len(nb)))


def _flatten_meta_val(val) -> str:
    if val is None:
        return "none"
    if isinstance(val, (str, int, float, bool)):
        s = str(val).strip()
        return s if s else "none"
    if isinstance(val, list):
        parts = [_flatten_meta_val(x) for x in val]
        parts = [p for p in parts if p.lower() != "none"]
        return " ".join(parts) if parts else "none"
    if isinstance(val, dict):
        if "title" in val:
            return _flatten_meta_val(val["title"])
        parts = [_flatten_meta_val(v) for k, v in val.items() if str(k).lower() not in ("range", "ticks", "labels", "categories")]
        parts = [p for p in parts if p.lower() != "none"]
        return " ".join(parts) if parts else "none"
    return str(val).strip() or "none"


def _extract_chart_metadata(d: dict) -> dict:
    lower_map = {str(k).lower(): v for k, v in d.items()}

    # Title
    title = "none"
    for k in ("title", "chart_title", "main_title"):
        if k in lower_map:
            title = _flatten_meta_val(lower_map[k])
            break

    # Source
    source = "none"
    for k in ("source", "data_source", "footnote"):
        if k in lower_map:
            source = _flatten_meta_val(lower_map[k])
            break

    # X title
    x_title = "none"
    for k in ("x_title", "x_axis_title", "x_label"):
        if k in lower_map:
            x_title = _flatten_meta_val(lower_map[k])
            break
    if x_title.lower() == "none":
        if isinstance(lower_map.get("x_axis"), dict) and "title" in lower_map["x_axis"]:
            x_title = _flatten_meta_val(lower_map["x_axis"]["title"])
        elif isinstance(lower_map.get("axis_titles"), dict) and "x" in lower_map["axis_titles"]:
            x_title = _flatten_meta_val(lower_map["axis_titles"]["x"])
        elif isinstance(lower_map.get("axes"), dict):
            axes = {str(k).lower(): v for k, v in lower_map["axes"].items()}
            for ak in ("x", "x_axis"):
                if ak in axes:
                    x_title = _flatten_meta_val(axes[ak])
                    break

    # Y title (supports single and dual y-axes)
    y_parts = []
    if "y_title" in lower_map:
        y_parts.append(_flatten_meta_val(lower_map["y_title"]))
        if "y2_title" in lower_map:
            y_parts.append(_flatten_meta_val(lower_map["y2_title"]))
    elif "y_axis_title" in lower_map:
        y_parts.append(_flatten_meta_val(lower_map["y_axis_title"]))
    elif "y_label" in lower_map:
        y_parts.append(_flatten_meta_val(lower_map["y_label"]))
    else:
        for k in ("left_y_axis_title", "right_y_axis_title", "y_axis_left", "y_axis_right", "y_axis"):
            if k in lower_map:
                y_parts.append(_flatten_meta_val(lower_map[k]))
        if not y_parts and isinstance(lower_map.get("axis_titles"), dict):
            at = {str(k).lower(): v for k, v in lower_map["axis_titles"].items()}
            for k in ("y", "y_left", "y_right"):
                if k in at:
                    y_parts.append(_flatten_meta_val(at[k]))
        if not y_parts and isinstance(lower_map.get("axes"), dict):
            axes = {str(k).lower(): v for k, v in lower_map["axes"].items()}
            for k in ("y", "y_axis", "y_left", "y_right", "y_axis_left", "y_axis_right"):
                if k in axes:
                    y_parts.append(_flatten_meta_val(axes[k]))

    y_parts = [p for p in y_parts if p.lower() != "none"]
    y_title = " ".join(y_parts) if y_parts else "none"

    return {"title": title, "source": source, "x_title": x_title, "y_title": y_title}


def _find_x_categories(d: dict):
    lower_map = {str(k).lower(): v for k, v in d.items()}
    for k in ("x_categories", "x_labels", "categories", "labels", "x_values"):
        if isinstance(lower_map.get(k), list) and lower_map[k]:
            return [str(x) for x in lower_map[k]]
    for parent_k in ("x_axis", "axes"):
        sub = lower_map.get(parent_k)
        if isinstance(sub, dict):
            sub_l = {str(k).lower(): v for k, v in sub.items()}
            if parent_k == "axes":
                sub_x = sub_l.get("x_axis") or sub_l.get("x")
                if isinstance(sub_x, dict):
                    sub_l = {str(k).lower(): v for k, v in sub_x.items()}
            for k in ("categories", "labels", "values", "ticks"):
                if isinstance(sub_l.get(k), list) and sub_l[k]:
                    return [str(x) for x in sub_l[k]]
    return None


def _extract_chart_triples(d: dict):
    """Extract (series, x_label, raw_value) triples from flexible chart dict schemas."""
    x_cats = _find_x_categories(d)
    lower_map = {str(k).lower(): v for k, v in d.items()}

    container = None
    for k in ("values", "data", "series", "values_approximate", "chart_data", "datasets"):
        if k in lower_map and isinstance(lower_map[k], (dict, list)) and lower_map[k]:
            container = lower_map[k]
            break
    if container is None:
        for k, v in d.items():
            if str(k).lower() not in _CHART_META_KEYS and isinstance(v, (dict, list)) and v:
                container = v
                break
    if container is None:
        return []

    triples = []

    def _collect_from_series_dict(series_name: str, obj):
        if isinstance(obj, dict):
            # Unwrap wrapper dict like {"values": {...}} or {"data": [...]}
            sub_l = {str(k).lower(): v for k, v in obj.items()}
            if "values" in sub_l and isinstance(sub_l["values"], (dict, list)):
                _collect_from_series_dict(series_name, sub_l["values"])
                return
            if "data" in sub_l and isinstance(sub_l["data"], (dict, list)):
                _collect_from_series_dict(series_name, sub_l["data"])
                return
            for xk, xv in obj.items():
                if isinstance(xv, (dict, list)):
                    _collect_from_series_dict(f"{series_name} {xk}".strip(), xv)
                else:
                    triples.append((series_name, str(xk), xv))
        elif isinstance(obj, list):
            if x_cats and len(x_cats) == len(obj):
                for xc, xv in zip(x_cats, obj):
                    triples.append((series_name, str(xc), xv))
            else:
                for idx, xv in enumerate(obj):
                    if isinstance(xv, dict) and len(xv) == 2:
                        vals = list(xv.values())
                        triples.append((series_name, str(vals[0]), vals[1]))
                    else:
                        triples.append((series_name, str(idx), xv))
        else:
            triples.append(("", series_name, obj))

    if isinstance(container, dict):
        # If x-axis labels are nested inside the data dict itself, extract them as x_cats
        _x_key_names = {"x_labels", "x_categories", "categories", "labels", "x_values"}
        internal_x_keys = [
            k for k, v in container.items()
            if str(k).lower() in _x_key_names and isinstance(v, list) and v
        ]
        if internal_x_keys:
            if not x_cats:
                x_cats = [str(x) for x in container[internal_x_keys[0]]]
            container = {k: v for k, v in container.items() if k not in internal_x_keys}

        # Check if flat single-series dict (all values are scalars)
        if container and all(not isinstance(v, (dict, list)) for v in container.values()):
            for xk, xv in container.items():
                triples.append(("", str(xk), xv))
        else:
            for sk, sv in container.items():
                _collect_from_series_dict(str(sk), sv)
    elif isinstance(container, list):
        for idx, item in enumerate(container):
            if isinstance(item, dict):
                il = {str(k).lower(): v for k, v in item.items()}
                sname = str(il.get("name", il.get("label", il.get("series", il.get("legend", f"series_{idx}")))))
                if "values" in il:
                    _collect_from_series_dict(sname, il["values"])
                elif "data" in il:
                    _collect_from_series_dict(sname, il["data"])
                else:
                    rest = {k: v for k, v in item.items() if str(k).lower() not in ("name", "label", "series", "legend", "type", "unit", "axis", "y_axis")}
                    if rest:
                        _collect_from_series_dict(sname, rest)

    return triples


def _is_none_val(v) -> bool:
    if v is None:
        return True
    s = str(v).strip().lower()
    return s in ("none", "null", "nan", "n/a", "")


def _parse_chart_number(v):
    """Return (float_val, has_percent) or (None, False) if non-numeric."""
    if isinstance(v, bool) or v is None:
        return None, False
    if isinstance(v, (int, float)):
        return float(v), False
    s = str(v).strip()
    has_pct = "%" in s
    cleaned = s.replace(",", "").replace("%", "").replace("$", "").replace("€", "").replace("£", "").replace("¥", "")
    cleaned = cleaned.replace("−", "-").replace("–", "-").lstrip("~≈").strip()
    try:
        return float(cleaned), has_pct
    except ValueError:
        return None, False


def _chart_value_sim(pred_val, gt_val, rel_tol: float = 0.05) -> float:
    pv, p_pct = _parse_chart_number(pred_val)
    gv, g_pct = _parse_chart_number(gt_val)
    if pv is not None and gv is not None:
        if abs(gv) > 1e-9:
            rel_err = abs(pv - gv) / abs(gv)
            if rel_err <= rel_tol:
                return 1.0
            # Handle 0.52 vs 52% scaling when one side has '%' and the other doesn't
            if p_pct != g_pct:
                alt_pv = pv * 100.0 if g_pct else pv / 100.0
                if abs(alt_pv - gv) / abs(gv) <= rel_tol:
                    return 1.0
            return 0.0
        return 1.0 if abs(pv - gv) <= 1e-6 else 0.0
    return _chart_text_sim(str(pred_val), str(gt_val))


def _chart_key_sim(p_series: str, p_x: str, g_series: str, g_x: str, single_series: bool = False) -> float:
    gs_n = _norm_chart_text(g_series)
    if single_series or not gs_n:
        # Single-series chart: match x_label directly (ignore dummy/axis series wrapper names)
        ps_n = _norm_chart_text(p_series)
        px_n = _norm_chart_text(p_x)
        sim = _chart_text_sim(px_n, g_x) if px_n else _chart_text_sim(ps_n, g_x)
        return sim if sim >= 0.6 else 0.0
    s_sim = _chart_text_sim(p_series, g_series)
    x_sim = _chart_text_sim(p_x, g_x)
    if s_sim < 0.5 or x_sim < 0.5:
        return 0.0
    return 0.5 * s_sim + 0.5 * x_sim


def _triple_rms_f1_oriented(pred_triples, valid_gt, ignored_gt, rel_tol: float = 0.05) -> float:
    if not valid_gt or not pred_triples:
        return 0.0

    # Detect single-series chart (both sides have at most 1 unique series name)
    gt_series_set = {_norm_chart_text(gs) for gs, _, _ in valid_gt}
    pred_series_set = {_norm_chart_text(ps) for ps, _, _ in pred_triples}
    is_single_series = len(gt_series_set) <= 1 and len(pred_series_set) <= 1

    # Filter out pred triples that best correspond to ignored GT ('None') keys
    if ignored_gt:
        active_pred = []
        for ps, px, pv in pred_triples:
            best_ign = max((_chart_key_sim(ps, px, gs, gx, is_single_series) for gs, gx, _ in ignored_gt), default=0.0)
            best_val = max((_chart_key_sim(ps, px, gs, gx, is_single_series) for gs, gx, _ in valid_gt), default=0.0)
            if best_ign >= 0.8 and best_ign > best_val:
                continue
            active_pred.append((ps, px, pv))
    else:
        active_pred = pred_triples

    if not active_pred:
        return 0.0

    # Compute pairwise similarity weights and run greedy max-weight 1-to-1 matching
    candidates = []
    for pi, (ps, px, pv) in enumerate(active_pred):
        for gi, (gs, gx, gv) in enumerate(valid_gt):
            ksim = _chart_key_sim(ps, px, gs, gx, is_single_series)
            if ksim <= 0.0:
                continue
            vsim = _chart_value_sim(pv, gv, rel_tol=rel_tol)
            if vsim <= 0.0:
                continue
            candidates.append((ksim * vsim, pi, gi))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_p = set()
    used_g = set()
    matched_sim = 0.0
    for w, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matched_sim += w

    precision = matched_sim / len(active_pred)
    recall = matched_sim / len(valid_gt)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def chart_parsing_evaluation(predict, gt, meta_weight: float = 0.2, rel_tol: float = 0.05) -> float:
    """
    Evaluate chart parsing using Scheme A:
      meta_weight * metadata_score + (1 - meta_weight) * triple_RMS_F1
    - Metadata: order-invariant field matching over (title, source, x_title, y_title) with synonym keys.
    - Data: transpose-invariant (series, x_label, value) triple matching with 5% numeric relative tolerance.
    - GT 'None' values: ignored gracefully (falls back to metadata_score if all GT values are 'None').
    """
    pred_dict = predict if isinstance(predict, dict) else convert_str_to_multi_dict(predict)
    gt_dict = gt if isinstance(gt, dict) else convert_str_to_multi_dict(gt)
    if not isinstance(pred_dict, dict) or not pred_dict:
        return 0.0
    if not isinstance(gt_dict, dict) or not gt_dict:
        return 0.0

    # 1. Metadata score
    pred_meta = _extract_chart_metadata(pred_dict)
    gt_meta = _extract_chart_metadata(gt_dict)
    meta_scores = []
    for field in ("title", "source", "x_title", "y_title"):
        pv = _norm_chart_text(pred_meta[field])
        gv = _norm_chart_text(gt_meta[field])
        if field == "source":
            pv = re.sub(r"^(?:data\s+source|source)\s*[:：]\s*", "", pv)
            gv = re.sub(r"^(?:data\s+source|source)\s*[:：]\s*", "", gv)
        if gv in ("none", ""):
            meta_scores.append(1.0 if pv in ("none", "") else 0.0)
        else:
            meta_scores.append(0.0 if pv in ("none", "") else _chart_text_sim(pv, gv))
    meta_score = sum(meta_scores) / len(meta_scores)

    # 2. Data triple RMS-F1 (normal vs transposed)
    gt_triples = _extract_chart_triples(gt_dict)
    valid_gt = [(s, x, v) for s, x, v in gt_triples if not _is_none_val(v)]
    ignored_gt = [(s, x, v) for s, x, v in gt_triples if _is_none_val(v)]
    if not valid_gt:
        return meta_score

    pred_triples = _extract_chart_triples(pred_dict)
    if not pred_triples:
        return meta_weight * meta_score

    f1_normal = _triple_rms_f1_oriented(pred_triples, valid_gt, ignored_gt, rel_tol=rel_tol)
    transposed_pred = [(x, s, v) for s, x, v in pred_triples]
    f1_transposed = _triple_rms_f1_oriented(transposed_pred, valid_gt, ignored_gt, rel_tol=rel_tol)
    data_f1 = max(f1_normal, f1_transposed)

    return meta_weight * meta_score + (1.0 - meta_weight) * data_f1


def generate_combinations(input_dict):
    """
    Function to generate all possible combinations of values from a dictionary.
    """
    kie_answer = input_dict
    if not isinstance(kie_answer, dict):
        kie_answer = kie_answer.strip('"')
        try:
            kie_answer = json.loads(kie_answer)
        except json.JSONDecodeError:
            try:
                kie_answer = ast.literal_eval(kie_answer)
                if not isinstance(kie_answer, dict):
                    kie_answer = ast.literal_eval(kie_answer)
            except (ValueError, SyntaxError):
                print(f"Unable to parse 'answers' field: {kie_answer}")
                return {}
        
        # Ensure the parsed result is a dictionary.
        if not isinstance(kie_answer, dict):
            print("Parsed 'answers' is still not a dictionary.")
            raise ValueError("Input could not be parsed into a dictionary.")
    
        keys = list(kie_answer.keys())
        
        value_lists = []
        for single_key in keys:
            sinlge_value = kie_answer[single_key]
            if not isinstance(sinlge_value, list):
                sinlge_value = [sinlge_value]
            value_lists.append(sinlge_value)
    
        # Compute the Cartesian product of the value lists.
        combinations = list(product(*value_lists))
    
        # Create a dictionary for each combination of values.
        result = [dict(zip(keys, values)) for values in combinations]

        return result
    
    else:
        keys = list(input_dict.keys())
        value_lists = [input_dict[key] for key in keys]

        # Compute the Cartesian product of the value lists.
        combinations = list(product(*value_lists))

        # Create a dictionary for each combination of values.
        result = [dict(zip(keys, values)) for values in combinations]

        return result


_KIE_NULL_TOKENS = {"", "none", "null", "n/a", "na", "nil", "无", "空"}
_KIE_PLACEHOLDER_RE = re.compile(r"^[-—–−_/\\]+$")
_KIE_FULL_TO_HALF = str.maketrans("，。！？；：（）【】《》、％￥", ",.!?;:()[]<>,%¥")


def _norm_kie_key(key: str, lowercase: bool = True) -> str:
    s = str(key).strip()
    if lowercase:
        s = s.lower()
    s = s.translate(_KIE_FULL_TO_HALF)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(":.")
    return s


def _norm_kie_value(val, lang: str = "en") -> str:
    if val is None:
        return "<NULL>"
    s = str(val).strip()
    sl = re.sub(r"\s+", "", s.lower())
    if sl in _KIE_NULL_TOKENS or _KIE_PLACEHOLDER_RE.match(sl):
        return "<NULL>"
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("—", "-").replace("–", "-").replace("−", "-")
    s = s.translate(_KIE_FULL_TO_HALF)
    if lang == "cn":
        try:
            from page_ocr_metric import to_simplified_chinese
            s = to_simplified_chinese(s)
        except Exception:
            pass
    s = re.sub(r"\s+", "", s.lower())
    return "<NULL>" if (s in _KIE_NULL_TOKENS or _KIE_PLACEHOLDER_RE.match(s)) else s


def compute_f1_score(preds, gts, ignores=None, lang: str = "en"):
    """Compute Entity-level Micro-F1 for KIE/KIM between predicted and ground-truth dicts.

    Features:
    - Symmetric key normalization (lowercase unless GT has case-distinct duplicate keys,
      full-to-halfwidth, strip whitespace & trailing ':'/'.').
    - Symmetric value normalization (null & dash/slash placeholder equivalence, curly quotes/dashes,
      full-to-halfwidth, Chinese deterministic Trad->Simp, whitespace removal).
    - Multi-alternative value support: GT values may be a scalar or a list of acceptable values.
    - Null-field omission equivalence: when a GT field is <NULL> and prediction is a non-empty dict
      that omits that key, the omitted field is treated as <NULL> (not penalized).
    """
    if not isinstance(preds, dict) or not isinstance(gts, dict) or not preds or not gts:
        return 0.0

    # Preserve key case if lowercasing would collapse distinct keys in GT (e.g. 'Date' vs 'DATE')
    use_lower = len({_norm_kie_key(k, lowercase=True) for k in gts}) == len(gts)
    ignore_set = {_norm_kie_key(k, lowercase=use_lower) for k in (ignores or ())}

    p_map = {}
    for k, v in preds.items():
        nk = _norm_kie_key(k, lowercase=use_lower)
        if nk in ignore_set:
            continue
        p_map[nk] = _norm_kie_value(v, lang=lang)

    g_map = {}
    for k, v in gts.items():
        nk = _norm_kie_key(k, lowercase=use_lower)
        if nk in ignore_set:
            continue
        vals = v if isinstance(v, list) else [v]
        g_map[nk] = {_norm_kie_value(x, lang=lang) for x in vals}

    if not p_map or not g_map:
        return 0.0

    # Treat omitted keys as <NULL> when GT accepts <NULL> for that field
    for k, acc_set in g_map.items():
        if k not in p_map and "<NULL>" in acc_set:
            p_map[k] = "<NULL>"

    denom = len(p_map) + len(g_map)
    if denom == 0:
        return 0.0

    tp = sum(1 for k in (set(p_map) & set(g_map)) if p_map[k] in g_map[k])
    return (2.0 * tp) / denom


def _parse_kie_gt_dict(gt_item):
    if isinstance(gt_item, dict):
        return gt_item
    if not isinstance(gt_item, str):
        raise ValueError(f"Unsupported KIE GT type: {type(gt_item).__name__}")
    s = gt_item.strip()
    for candidate in (s, s.strip('"')):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        try:
            obj = ast.literal_eval(candidate)
            if isinstance(obj, str):
                obj = ast.literal_eval(obj)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    raise ValueError(f"Unable to parse KIE GT dict: {gt_item!r}")


def kie_evaluation(predict, answers, lang: str = "en") -> float:
    """Unified KIE/KIM evaluation entrypoint supporting single or multiple GT dict references."""
    if not isinstance(predict, str) or not predict.strip():
        return 0.0
    pred_dict = convert_str_to_dict(predict)
    if not pred_dict:
        return 0.0

    ref_list = answers if isinstance(answers, list) else [answers]
    best = 0.0
    for ref in ref_list:
        gt_dict = _parse_kie_gt_dict(ref)
        score = compute_f1_score(pred_dict, gt_dict, lang=lang)
        if score > best:
            best = score
    return best


def pre_clean(text):
    text = re.sub(r'<bos>|<eos>|<pad>|<unk>', '', text)
    text = re.sub(r'\s##(\S)', r'\1', text)
    text = re.sub(r'\\\s', r'\\', text)
    text = re.sub(r'\s\*\s\*\s', r'**', text)
    text = re.sub(r'{\s', r'{', text)
    text = re.sub(r'\s}', r'}', text)
    text = re.sub(r'\s}', r'}', text)
    text = re.sub(r'\\begin\s', r'\\begin', text)
    text = re.sub(r'\\end\s', r'\\end', text)
    text = re.sub(r'\\end{table}', r'\\end{table} \n\n', text)
    text = text.replace('\n', ' ')
    text = text.replace('*', ' ')
    text = text.replace('_', ' ')
    return text


def get_tree(input_str):
    tree = (Node('ROOT').addkid(Node('TITLE')))

    lines = input_str.split("\n")
    lines = [pre_clean(line) for line in lines]
    last_title = ''
    for line in lines:
        if line.startswith('#'):
            child = tree.get('ROOT')
            line = line.replace('#', '')
            child.addkid(Node(line))
            last_title = line
        else:
            if last_title == '':
                child = tree.get('TITLE')
                child.addkid(Node(line))
            else:
                child = tree.get(last_title)
                child.addkid(Node(line))
    return tree

def STEDS(pred_tree, ref_tree):
    def my_distance(pred, ref):
        if len(pred.split()) == 0 or len(ref.split()) == 0:
            return 1
        else:
            return 0
    total_distance = simple_distance(pred_tree, ref_tree, label_dist=my_distance)
    num_of_nodes = max(len(list(pred_tree.iter())), len(list(ref_tree.iter())))
    return 1-total_distance/num_of_nodes


_DOC_DISPLAY_MATH_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\begin\{(equation\*?|align\*?|gather\*?)\}(.+?)\\end\{\3\}",
    re.DOTALL,
)
_DOC_INLINE_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_DOC_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_MATH_INDICATOR_RE = re.compile(r"[\\^_=<>+\-*/×÷±≤≥≠∑∫√∞α-ωΑ-Ω]")
_CURRENCY_START_RE = re.compile(r"^\d+(?:[.,]\d+)*(?:\s+[a-zA-Z]|\s*$)")


def _is_genuine_inline_formula(content: str) -> bool:
    s = content.strip()
    if not s or len(s) > 120:
        return False
    # Reject currency spans like "$2.50 per loaf ... $2.49"
    if _CURRENCY_START_RE.match(s):
        return False
    if re.search(r"\.\s+[A-Z]", s):
        return False
    if _MATH_INDICATOR_RE.search(s):
        return True
    # Allow short variable expressions like $x$, $N$, $f(x)$
    if len(s) <= 8 and re.match(r"^[a-zA-Z][a-zA-Z0-9()_,'\-]*$", s):
        return True
    return False


def _extract_doc_tables_and_strip(text: str):
    """Extract all HTML and Markdown tables from a document, returning (combined_html, remaining_text)."""
    tables_inner = []
    # 1. Extract top-level <table>...</table> blocks
    tag_re = re.compile(r"<\s*(/?)\s*table\b[^>]*>", re.IGNORECASE)
    spans = []
    depth = 0
    start_idx = None
    for m in tag_re.finditer(text):
        if not m.group(1):
            if depth == 0:
                start_idx = m.start()
            depth += 1
        else:
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    spans.append((start_idx, m.end()))
                    start_idx = None
    if spans:
        parts = []
        last = 0
        for s_idx, e_idx in spans:
            parts.append(text[last:s_idx])
            tables_inner.append(text[s_idx:e_idx])
            last = e_idx
        parts.append(text[last:])
        text = "\n".join(parts)

    # 2. Extract Markdown table blocks via separator lines
    lines = _merge_multiline_md_rows(text.splitlines())
    keep_lines = []
    i = 0
    n = len(lines)
    while i < n:
        if _is_md_separator_line(lines[i]):
            tbl_rows = []
            if keep_lines and "|" in keep_lines[-1] and not _is_md_separator_line(keep_lines[-1]):
                header_line = keep_lines.pop()
                tbl_rows.append(_split_md_row(header_line))
            j = i + 1
            while j < n:
                cur = lines[j].strip()
                if not cur or "|" not in cur:
                    break
                if _is_md_separator_line(cur):
                    j += 1
                    continue
                tbl_rows.append(_split_md_row(cur))
                j += 1
            if tbl_rows:
                rows_html = "".join(
                    "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
                    for row in tbl_rows
                )
                tables_inner.append(f"<table>{rows_html}</table>")
            i = j
        else:
            keep_lines.append(lines[i])
            i += 1

    combined_html = f"<html><body>{''.join(tables_inner)}</body></html>" if tables_inner else ""
    return combined_html, "\n".join(keep_lines)


def _extract_doc_formulas_and_strip(text: str):
    """Extract display LaTeX formulas ($$...$$, \\[...\\], equation/align/gather) for CDM F1.

    Per OmniDocBench / PolyOCR v2.1 convention, inline $...$ / \\(...\\) (which often include
    footnote superscripts like $^{1}$, $^{①}$, $^{*}$, or inline units like $256\\times256$)
    remain in body text 1-NED rather than triggering a 50%-weight formula module.
    """
    formulas = []

    def _collect_display(m):
        for g in (m.group(1), m.group(2), m.group(4)):
            if g is not None and g.strip():
                formulas.append(g.strip())
                break
        return " "

    text = _DOC_DISPLAY_MATH_RE.sub(_collect_display, text)
    return formulas, text


_INLINE_LATEX_SYMBOLS = (
    (r"\times", "×"),
    (r"\div", "÷"),
    (r"\pm", "±"),
    (r"\cdot", "·"),
    (r"\circ", "°"),
    (r"\%", "%"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\theta", "θ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\pi", "π"),
    (r"\sigma", "σ"),
    (r"\omega", "ω"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\approx", "≈"),
    (r"\infty", "∞"),
)


def _unwrap_inline_math(s: str) -> str:
    def _clean_inner(inner: str) -> str:
        c = inner.strip()
        c = re.sub(r"[\^_]\{([^{}]*)\}", r"\1", c)
        c = re.sub(r"\\(?:mathrm|text|mathbf|mathit)\s*\{([^{}]*)\}", r"\1", c)
        for cmd, sym in _INLINE_LATEX_SYMBOLS:
            c = c.replace(cmd, sym)
        return c

    s = _DOC_INLINE_PAREN_MATH_RE.sub(lambda m: _clean_inner(m.group(1)), s)
    s = _DOC_INLINE_DOLLAR_RE.sub(
        lambda m: _clean_inner(m.group(1)) if _is_genuine_inline_formula(m.group(1)) else m.group(0),
        s,
    )
    return s


def _clean_doc_body_text(text: str, lang: str = "en") -> str:
    """Strip pure Markdown formatting symbols (headings/bold/lists) and normalize text."""
    s = text.replace("\\n", "\n")
    s = _unwrap_inline_math(s)
    # Replace markdown images ![alt](url) with alt text
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", s)
    # Replace markdown links [text](url) with text
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    # Strip HTML tags left in body text
    s = re.sub(r"<[^>]+>", " ", s)
    # Strip Markdown headings, horizontal rules, blockquotes, list bullets, bold/italic/backticks
    s = re.sub(r"(?m)^\s*#{1,6}\s*", "", s)
    s = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", s)
    s = re.sub(r"(?m)^\s*>\s?", "", s)
    s = re.sub(r"(?m)^\s*[-*+•]\s+", "", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"__(.+?)__", r"\1", s)
    s = s.replace("`", "").replace("*", "")
    # Unify curly quotes & dashes
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("—", "-").replace("–", "-").replace("−", "-")
    if lang == "cn":
        try:
            from page_ocr_metric import to_simplified_chinese
            s = to_simplified_chinese(s)
        except Exception:
            pass
        # Unify common full-width punctuation to half-width and strip whitespace
        full_to_half = str.maketrans("，。！？；：（）【】《》“”‘’、", ",.!?;:()[]<>\"\"'',")
        s = s.translate(full_to_half)
        s = re.sub(r"\s+", "", s)
    else:
        s = re.sub(r"\s+", " ", s).strip()
    return s


def _score_formula_lists_cdm(pred_formulas, gt_formulas, require_cdm: bool = False) -> float:
    """One-to-one greedy max-weight matching F1 over page formulas using CDM F1."""
    from cdm_metric import cdm_formula_f1

    if not pred_formulas and not gt_formulas:
        return 1.0
    if not pred_formulas or not gt_formulas:
        return 0.0

    # Cap pathological huge lists to prevent O(N^2) explosion while keeping exactness for normal pages
    if len(pred_formulas) * len(gt_formulas) <= 2500:
        candidates = []
        for pi, pf in enumerate(pred_formulas):
            for gi, gf in enumerate(gt_formulas):
                sim = cdm_formula_f1(pf, gf, require_tex=require_cdm)
                if sim > 0.0:
                    candidates.append((sim, pi, gi))
        candidates.sort(key=lambda x: x[0], reverse=True)
        used_p, used_g = set(), set()
        matched_sim = 0.0
        for sim, pi, gi in candidates:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            matched_sim += sim
    else:
        matched_sim = sum(
            cdm_formula_f1(pf, gf, require_tex=require_cdm)
            for pf, gf in zip(pred_formulas, gt_formulas)
        )

    return (2.0 * matched_sim) / (len(pred_formulas) + len(gt_formulas))


def _strip_outer_markdown_fence(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:markdown|md|text)?\s*\n(.*?)\n?```\s*$", s, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else s


def doc_parsing_evaluation(pred, gt, lang: str = "en", teds=None, require_cdm: bool = False):
    """OmniDocBench / PolyOCR v2.1 aligned md2md document parsing evaluation.

    Splits each page into up to 3 modules and averages equally over GT-present modules:
      1. Body text: Markdown formatting stripped -> normalized char-level 1-NED.
      2. Tables (when GT has tables): HTML & Markdown tables unified to HTML -> symmetric TEDS.
      3. Formulas (when GT has display formulas): display LaTeX -> CDM F1 (rendered when TeX available).
    When GT has no tables or no display formulas, any table/display-formula blocks in pred
    are unwrapped back into body text for 1-NED rather than triggering a 0-score penalty module.
    """
    if not isinstance(pred, str) or not pred.strip() or not isinstance(gt, str) or not gt.strip():
        return 0.0

    pred_clean = _strip_outer_markdown_fence(pred)
    gt_clean = _strip_outer_markdown_fence(gt)

    gt_tbl_html, gt_rest = _extract_doc_tables_and_strip(gt_clean)
    if gt_tbl_html:
        pred_tbl_html, pred_rest = _extract_doc_tables_and_strip(pred_clean)
    else:
        pred_tbl_html = ""
        p_tbl_probe, _ = _extract_doc_tables_and_strip(pred_clean)
        if p_tbl_probe:
            kept_lines = []
            for ln in pred_clean.splitlines():
                if _is_md_separator_line(ln):
                    continue
                if "|" in ln:
                    ln = ln.replace("|", " ")
                kept_lines.append(ln)
            pred_rest = "\n".join(kept_lines)
        else:
            pred_rest = pred_clean

    gt_formulas, gt_body_raw = _extract_doc_formulas_and_strip(gt_rest)
    if gt_formulas:
        pred_formulas, pred_body_raw = _extract_doc_formulas_and_strip(pred_rest)
    else:
        pred_formulas = []
        pred_body_raw = _DOC_DISPLAY_MATH_RE.sub(
            lambda m: " " + next((g.strip() for g in (m.group(1), m.group(2), m.group(4)) if g is not None), "") + " ",
            pred_rest,
        )
        pred_body_raw = _unwrap_inline_math(pred_body_raw)

    pred_body = _clean_doc_body_text(pred_body_raw, lang=lang)
    gt_body = _clean_doc_body_text(gt_body_raw, lang=lang)

    module_scores = []

    # Module 1: Body text 1-NED
    if gt_body or (not gt_tbl_html and not gt_formulas):
        if not pred_body and not gt_body:
            text_score = 1.0
        elif not pred_body or not gt_body:
            text_score = 0.0
        else:
            text_score = max(0.0, 1.0 - float(_seq_edit_distance(pred_body, gt_body)) / max(len(pred_body), len(gt_body)))
        module_scores.append(text_score)

    # Module 2: Tables TEDS (GT-gated)
    if gt_tbl_html:
        if pred_tbl_html:
            scorer = teds if teds is not None else TEDS(n_jobs=1)
            table_score = scorer.evaluate(pred_tbl_html, gt_tbl_html)
        else:
            table_score = 0.0
        module_scores.append(table_score)

    # Module 3: Formulas CDM F1 (GT-gated)
    if gt_formulas:
        formula_score = _score_formula_lists_cdm(pred_formulas, gt_formulas, require_cdm=require_cdm)
        module_scores.append(formula_score)

    return sum(module_scores) / len(module_scores) if module_scores else 0.0


def wrap_html_table(html_table):
    """
    The TEDS computation from PubTabNet code requires that the input html table should have <html>, <body>, and <table> tags.
    Add them if they are missing.
    """
    html_table = html_table.replace('\n','')
    # add missing <table> tag if missing
    if "<table" in html_table and "</table>" not in html_table:
        html_table = html_table + "</table>"
    elif "<table" not in html_table and "</table>" in html_table:
        html_table = "<table>" + html_table
    elif "<table" not in html_table and "</table>" not in html_table:
        html_table = "<table>" + html_table + "</table>"
    else:
        pass
    # add <body> and <html> tags if missing
    if '<body>' not in html_table:
        html_table = '<body>' + html_table + '</body>'
    if '<html>' not in html_table:
        html_table = '<html>' + html_table + '</html>'
    return html_table
    

def get_anls(s1, s2):
    try:
        s1 = s1.lower()
        s2 = s2.lower()
    except:
        pass
    if s1 == s2:
        return 1.0
    iou = 1 - editdistance.eval(s1, s2) / max(len(s1), len(s2))
    anls = iou
    return anls


def ocr_eval(references,predictions):
    socre_=0.0
    None_num=0
    for idx,ref_value in enumerate(references):
        pred_value = predictions[idx]
        pred_values, ref_values = [], []
        if isinstance(pred_value, str):
            pred_values.append(pred_value)
        else:
            pred_values = pred_value
        if isinstance(ref_value, str):
            ref_values.append(ref_value)
        else:
            ref_values = ref_value
        
        temp_score = 0.0
        temp_num = len(ref_values)
        
        for tmpidx, tmpref in enumerate(ref_values):
            tmppred = pred_values[tmpidx] if tmpidx < len(pred_values) else pred_values[0]
            if len(pred_values) == 1 and tmppred != "None" and "None" not in ref_values:  # pred 1, and not None
                temp_score = max(temp_score, get_anls(tmppred, tmpref))
                temp_num = len(ref_values)
            else:
                if tmppred=='None' and tmpref!='None':
                    temp_score += 0.0
                elif tmpref=='None':
                    temp_num -= 1
                else:
                    temp_score += get_anls(tmppred, tmpref)
        if temp_num == 0:
            ocr_score = 0.0
            None_num += 1
        else:
            ocr_score = temp_score / (temp_num)
        socre_ += ocr_score
    if None_num == len(references):
        return 9999
    else:
        return round(socre_ / (len(references)-None_num), 5)


def csv_eval(predictions,references,easy, pred_type='json'):
    predictions = predictions
    labels = references
    def is_int(val):
        try:
            int(val)
            return True
        except ValueError:
            return False

    def is_float(val):
        try:
            float(val)
            return True
        except ValueError:
            return False
    
    def convert_dict_to_list(data):
        """
        Convert a dictionary to a list of tuples, handling both simple and nested dictionaries.
        
        Args:
        data (dict): The input dictionary, which might be nested or simple.
        
        Returns:
        list: A list of tuples generated from the input dictionary.
        """
        # print(data)
        converted_list = []
        for key, value in data.items():
            # Check if the value is a dictionary (indicating a nested structure)
            if isinstance(value, dict):
                # Handle nested dictionary
                for subkey, subvalue in value.items():
                    # converted_list.append((key, subkey, subvalue))
                    converted_list.append((key, subkey, re.sub(r'[^\d.-]', '', str(subvalue))))

            else:
                # Handle simple key-value pair
                # converted_list.append((key, "value", value))
                converted_list.append((key, "value", re.sub(r'[^\d.-]', '', str(value))))
        return converted_list


    def csv2triples(csv, separator='\\t', delimiter='\\n'):  
        lines = csv.strip().split(delimiter)
        header = lines[0].split(separator) 
        triples = []
        for line in lines[1:]:   
            if not line:
                continue
            values = line.split(separator)
            entity = values[0]
            for i in range(1, len(values)):
                if i >= len(header):
                    break
                #---------------------------------------------------------
                temp = [entity.strip(), header[i].strip()]
                temp = [x if len(x)==0 or x[-1] != ':' else x[:-1] for x in temp]
                value = values[i].strip()
                value = re.sub(r'[^\d.-]', '', str(value))
                # value = value.replace("%","")     
                # value = value.replace("$","")     
                triples.append((temp[0], temp[1], value))
                #---------------------------------------------------------
        return triples
    
    def csv2triples_noheader(csv, separator='\\t', delimiter='\\n'):  
        lines = csv.strip().split(delimiter)
        maybe_header = [x.strip() for x in lines[0].split(separator)]
        not_header = False
        if len(maybe_header) > 2:
            for c in maybe_header[1:]:
                try:
                    num = float(c)
                    not_header = True
                except:
                    continue
                if not_header:
                    break
        header = None if not_header else maybe_header
        data_start = 0 if not_header and separator in lines[0] else 1
        triples = []
        for line in lines[data_start:]:   
            if not line:
                continue
            values = [x.strip() for x in line.split(separator)]
            entity = values[0]
            for i in range(1, len(values)):
                try:
                    temp = [entity if entity[-1]!=':' else entity[:-1], ""]
                except:
                    temp = [entity, ""]
                if header is not None:
                    try:
                        this_header = header[i]
                        temp = [entity, this_header]
                        temp = [x if x[-1] != ':' else x[:-1] for x in temp]
                    except:
                        this_header = entity.strip()
                value = values[i].strip()
                value = re.sub(r'[^\d.-]', '', str(value))
                # value = value.replace("%","")     
                # value = value.replace("$","")     
                triples.append((temp[0], temp[1], value))
                #---------------------------------------------------------
        return triples

    def process_triplets(triplets):
        new_triplets = []
        for triplet in triplets:
            new_triplet = []
            triplet_temp = []
            if len(triplet) > 2:
                if is_int(triplet[2]) or is_float(triplet[2]):
                    triplet_temp = (triplet[0].lower(), triplet[1].lower(), float(triplet[2]))
                else:
                    triplet_temp = (triplet[0].lower(), triplet[1].lower(), triplet[2].lower())
            else: 
                triplet_temp = (triplet[0].lower(), triplet[1].lower(), "no meaning")
            new_triplets.append(triplet_temp)
        return new_triplets

    def intersection_with_tolerance(a, b, tol_word, tol_num):
        a = set(a)
        b = set(b)
        c = set()
        for elem1 in a:
            for elem2 in b:
                if is_float(elem1[-1]) and is_float(elem2[-1]):
                    if ((Levenshtein.distance(''.join(elem1[:-1]),''.join(elem2[:-1])) <= tol_word) and (abs(elem1[-1] - elem2[-1]) / (abs(elem2[-1])+0.000001) <= tol_num))or \
                    ((''.join(elem1[:-1]) in ''.join(elem2[:-1])) and (abs(elem1[-1] - elem2[-1]) / (abs(elem2[-1])+0.000001) <= tol_num)) or \
                    ((''.join(elem2[:-1]) in ''.join(elem1[:-1])) and (abs(elem1[-1] - elem2[-1]) / (abs(elem2[-1])+0.000001) <= tol_num)):
                        c.add(elem1)
                else:
                    if (Levenshtein.distance(''.join([str(i) for i in elem1]),''.join([str(j) for j in elem2])) <= tol_word):
                        c.add(elem1)
        return list(c)

    def union_with_tolerance(a, b, tol_word, tol_num):
        c = set(a) | set(b)
        d = set(a) & set(b)
        e = intersection_with_tolerance(a, b, tol_word, tol_num)
        f = set(e)
        g = c-(f-d)
        return list(g)

    def get_eval_list(pred_csv, label_csv, separator='\\t', delimiter='\\n', tol_word=3, tol_num=0.05, pred_type='json'):

        if pred_type == 'json':
            pred_triple_list=[]
            for it in pred_csv:
                pred_triple_temp = convert_dict_to_list(it)
                pred_triple_pre = process_triplets(pred_triple_temp)
                pred_triple_list.append(pred_triple_pre) 
        else:
            pred_triple_list=[]
            for it in pred_csv:
                pred_triple_temp = csv2triples(it, separator=separator, delimiter=delimiter)
                # pred_triple_temp = csv2triples_noheader(it, separator=separator, delimiter=delimiter)
                pred_triple_pre = process_triplets(pred_triple_temp)
                pred_triple_list.append(pred_triple_pre) 

        label_triple_list=[]
        for it in label_csv:
            label_triple_temp = convert_dict_to_list(it)
            label_triple_pre = process_triplets(label_triple_temp)
            label_triple_list.append(label_triple_pre) 

            
        intersection_list=[]
        union_list=[]
        sim_list=[]
        # for each chart image
        for pred,label in zip(pred_triple_list, label_triple_list):
            for idx in range(len(pred)):
                try:
                    if label[idx][1] == "value" and "value" not in pred[idx][:2]:
                        pred[idx] = (pred[idx][0], "value", pred[idx][2]) 
                    temp_pred_head = sorted(pred[idx][:2])
                    temp_gt_head = sorted(label[idx][:2])
                    pred[idx] = (temp_pred_head[0], temp_pred_head[1], pred[idx][2])
                    label[idx] = (temp_gt_head[0], temp_gt_head[1], label[idx][2])
                except:
                    continue
            intersection = intersection_with_tolerance(pred, label, tol_word = tol_word, tol_num=tol_num)
            union = union_with_tolerance(pred, label, tol_word = tol_word, tol_num=tol_num)
            sim = len(intersection)/len(union)
            intersection_list.append(intersection)
            union_list.append(union)
            sim_list.append(sim)
        return intersection_list, union_list, sim_list

    def get_ap(predictions, labels, sim_threhold, tolerance, separator='\\t', delimiter='\\n', easy=1):
        if tolerance == 'strict':
            tol_word=0
            if easy == 1:
                tol_num=0
            else:
                tol_num=0.1

        elif tolerance == 'slight':
            tol_word=2
            if easy == 1:
                tol_num=0.05
            else:
                tol_num=0.3

        elif tolerance == 'high':
            tol_word= 5
            if easy == 1:
                tol_num=0.1
            else:
                tol_num=0.5      
        intersection_list, union_list, sim_list = get_eval_list(predictions, labels, separator=separator, delimiter=delimiter, tol_word=tol_word, tol_num=tol_num, pred_type=pred_type)
        ap = len([num for num in sim_list if num >= sim_threhold])/(len(sim_list)+1e-16)
        return ap   

    map_strict = 0
    map_slight = 0
    map_high = 0
    s="\\t"
    d="\\n"

    for sim_threhold in np.arange (0.5, 1, 0.05):
        map_temp_strict = get_ap(predictions, labels, sim_threhold=sim_threhold, tolerance='strict', separator=s, delimiter=d, easy=easy)
        map_temp_slight = get_ap(predictions, labels, sim_threhold=sim_threhold, tolerance='slight', separator=s, delimiter=d, easy=easy)
        map_temp_high = get_ap(predictions, labels, sim_threhold=sim_threhold, tolerance='high', separator=s, delimiter=d, easy=easy)
        map_strict += map_temp_strict/10
        map_slight += map_temp_slight/10
        map_high += map_temp_high/10

    em = get_ap(predictions, labels, sim_threhold=1, tolerance='strict', separator=s, delimiter=d, easy=easy)
    ap_50_strict = get_ap(predictions, labels, sim_threhold=0.5, tolerance='strict', separator=s, delimiter=d, easy=easy)
    ap_75_strict = get_ap(predictions, labels, sim_threhold=0.75, tolerance='strict', separator=s, delimiter=d, easy=easy)    
    ap_90_strict = get_ap(predictions, labels, sim_threhold=0.90, tolerance='strict', separator=s, delimiter=d, easy=easy)
    ap_50_slight = get_ap(predictions, labels, sim_threhold=0.5, tolerance='slight', separator=s, delimiter=d, easy=easy)
    ap_75_slight = get_ap(predictions, labels, sim_threhold=0.75, tolerance='slight', separator=s, delimiter=d, easy=easy)    
    ap_90_slight = get_ap(predictions, labels, sim_threhold=0.90, tolerance='slight', separator=s, delimiter=d, easy=easy)
    ap_50_high = get_ap(predictions, labels, sim_threhold=0.5, tolerance='high', separator=s, delimiter=d, easy=easy)
    ap_75_high = get_ap(predictions, labels, sim_threhold=0.75, tolerance='high', separator=s, delimiter=d, easy=easy)    
    ap_90_high = get_ap(predictions, labels, sim_threhold=0.90, tolerance='high', separator=s, delimiter=d, easy=easy)


    return em, map_strict, map_slight, map_high, ap_50_strict, ap_75_strict, ap_90_strict, ap_50_slight, ap_75_slight, ap_90_slight, ap_50_high, ap_75_high, ap_90_high

def draw_SCRM_table(em, map_strict, map_slight, map_high, ap_50_strict, ap_75_strict, ap_90_strict, ap_50_slight, ap_75_slight, ap_90_slight, ap_50_high, ap_75_high, ap_90_high,title_ocr_socre,source_ocr_socre,x_title_ocr_socre,y_title_ocr_socre,structure_accuracy):

    result=f'''
            -----------------------------------------------------------\n
            |  Metrics   |  Sim_threshold  |  Tolerance  |    Value    |\n
            -----------------------------------------------------------\n
            |             |                 |   strict    |    {'%.4f' % map_strict}    |     \n
            |             |                 ----------------------------\n
            |  mPrecison  |  0.5:0.05:0.95  |   slight    |    {'%.4f' % map_slight}    |\n
            |             |                  ---------------------------\n
            |             |                 |    high     |    {'%.4f' % map_high}    |\n
            -----------------------------------------------------------\n
            |             |                 |   strict    |    {'%.4f' % ap_50_strict}    |\n
            |             |                  ---------------------------\n
            |  Precison   |       0.5       |   slight    |    {'%.4f' % ap_50_slight }    |\n
            |             |                  ---------------------------\n
            |             |                 |    high     |    {'%.4f' % ap_50_high }    |\n
            -----------------------------------------------------------\n
            |             |                 |   strict    |    {'%.4f' % ap_75_strict}    |\n
            |             |                  ---------------------------\n
            |  Precison   |      0.75       |   slight    |    {'%.4f' % ap_75_slight}    |\n
            |             |                  ---------------------------\n
            |             |                 |    high     |    {'%.4f' % ap_75_high}    |\n
            -----------------------------------------------------------\n
            |             |                 |   strict    |    {'%.4f' % ap_90_strict}    |\n
            |             |                  ---------------------------\n
            |  Precison   |       0.9       |   slight    |    {'%.4f' % ap_90_slight }    |\n
            |             |                  ---------------------------\n
            |             |                 |    high     |    {'%.4f' % ap_90_high}    |\n
            -----------------------------------------------------------\n
            |Precison(EM) |                                    {'%.4f' % em}    |\n
            -----------------------------------------------------------\n
            |Title(EM)    |                                    {'%.4f' % title_ocr_socre}    |\n
            -----------------------------------------------------------\n
            |Source(EM)   |                                    {'%.4f' % source_ocr_socre}    |\n
            -----------------------------------------------------------\n
            |X_title(EM)  |                                    {'%.4f' % x_title_ocr_socre}    |\n
            -----------------------------------------------------------\n
            |Y_title(EM)  |                                    {'%.4f' % y_title_ocr_socre}    |\n
            -----------------------------------------------------------\n
            |structure_acc|                                    {'%.4f' % structure_accuracy}    |\n
            -----------------------------------------------------------\n


            '''
    return result


if __name__ == '__main__':
    import json
    import pprint

    # markdown structure for Table Parsing task
    pred_markdown = "| 1 | august 5 , 1972 | detroit lions | l 23 - 31 | 0 - 1 |\n| 2 | august 12 , 1972 | green bay packers | l 13 - 14 | 0 - 2 |\n| 3 | august 19 , 1972 | cincinnati bengals | w 35 - 17 | 1 - 2 |\n| 4 | august 25 , 1972 | atlanta falcons | w 24 - 10 | 2 - 2 |\n| 5 | august 31 , 1972 | washington redskins | l 24 - 27 | 2 - 3 |\n| 6 | september 10 , 1972 | minnesota vikings | w 21 - 19 | 3 - 3 |"
    true_markdown = "| week | date | opponent | result | record |\n| --- | --- | --- | --- | --- |\n| 1 | august 5 , 1972 | detroit lions | l 23 - 31 | 0 - 1 |\n| 2 | august 12 , 1972 | green bay packers | l 13 - 14 | 0 - 2 |\n| 3 | august 19 , 1972 | cincinnati bengals | w 35 - 17 | 1 - 2 |\n| 4 | august 25 , 1972 | atlanta falcons | w 24 - 10 | 2 - 2 |\n| 5 | august 31 , 1972 | washington redskins | l 24 - 27 | 2 - 3 |\n| 6 | september 10 , 1972 | minnesota vikings | w 21 - 19 | 3 - 3 |"
    teds = TEDS(n_jobs=4)
    pred_table_html = convert_markdown_table_to_html(pred_markdown)
    true_table_html = convert_markdown_table_to_html(true_markdown)

    scores = teds.evaluate(pred_table_html, true_table_html)

    pp = pprint.PrettyPrinter()
    pp.pprint(scores)

    # dict structure for Key Information Extraction task
    pred_dict = {
            "company": [
                "OLD TOWN "
            ],
            "date": [
                "2024"
            ],
            "address": [
                "SRI RAMPAI"
            ],
            "total": [
                "30"
            ]
        }
    true_dict = {
            "company": [
                "OLD TOWN KOPITAM SND BHD"
            ],
            "date": [
                "2024/9/27"
            ],
            "address": [
                "SRI RAMPAI"
            ],
            "total": [
                "30"
            ]
        }
    teds = TEDS(n_jobs=4)
    pred_dict_html = dict_to_html(pred_dict)
    true_dict_html = dict_to_html(true_dict)
    print(pred_dict_html)
    print(true_dict_html)

    scores = teds.evaluate(pred_dict_html, true_dict_html)

    pp = pprint.PrettyPrinter()
    pp.pprint(scores)
