"""Content guards for the isolated CONSOB copy (stdlib only)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import unittest

PAPER = Path(__file__).resolve().parents[2]
ORIGINAL = PAPER / 'mev_review_humanized_corrected.tex'
COPY = PAPER / 'consob/content'


def active(text: str) -> str:
    """Return active TeX for discovery without modifying the actual source."""
    text = re.sub(r'(?<!\\)%[^\n]*', '', text)
    return re.sub(r'\\iffalse\b.*?\\fi\b', '', text, flags=re.S)


def normalize(text: str) -> str:
    """Normalize whitespace only; do not normalize numbers or algebra."""
    return re.sub(r'\s+', ' ', text).strip()


def blocks(text: str, environment: str) -> list[str]:
    """Extract the manuscript's non-nested figure/table containers."""
    return re.findall(r'\\begin\{' + environment + r'\}.*?\\end\{'
                      + environment + r'\}', active(text), re.S)


def argument(text: str, start: int) -> tuple[str, int]:
    """Read a balanced TeX argument, preserving nested mathematics."""
    assert text[start] == '{'
    depth = 1
    for i in range(start + 1, len(text)):
        if text[i] in '{}' and (i == 0 or text[i - 1] != '\\'):
            depth += 1 if text[i] == '{' else -1
            if not depth:
                return text[start + 1:i], i + 1
    raise AssertionError('Unbalanced TeX argument')


def captions(text: str) -> list[str]:
    """Recover complete captions irrespective of editorial title splitting."""
    result = []
    for m in re.finditer(r'\\(?:caption|consobcaption)\{', active(text)):
        first, end = argument(active(text), m.end() - 1)
        if m.group().startswith('\\consobcaption'):
            second, end = argument(active(text), end)
            first += ' ' + second
        result.append(normalize(first))
    return result


def cells(text: str, environment: str) -> list[str]:
    """Read ordered scientific cells, excluding repeated longtable headers."""
    start = re.search(r'\\begin\{' + environment + r'\}', text)
    assert start
    i = start.end()
    while i < len(text) and text[i] in '[{':
        if text[i] == '[':
            i = text.index(']', i) + 1
        else:
            _, i = argument(text, i)
    payload = text[i:text.index('\\end{' + environment + '}', i)]
    if environment == 'longtable':
        payload = payload.split('\\endlastfoot', 1)[1]
    payload = re.sub(r'\\(?:toprule|midrule|bottomrule|consobheadrule|hline)\b', '', payload)
    # A single-column header changes only geometry; retain its complete text.
    while (match := re.search(r'\\multicolumn\{1\}', payload)) is not None:
        _, end = argument(payload, match.end())
        value, end = argument(payload, end)
        payload = payload[:match.start()] + value + payload[end:]
    # Unwrap only declared typography macros, never mathematical commands.
    for macro in ['consobhead', 'consobrowtitle', 'consobtotal']:
        while re.search(r'\\' + macro + r'\{', payload):
            m = re.search(r'\\' + macro + r'\{', payload)
            assert m is not None
            value, end = argument(payload, m.end() - 1)
            payload = payload[:m.start()] + value + payload[end:]
    return [normalize(c) for c in re.split(r'(?<!\\)&|\\\\(?:\[[^\]]*\])?', payload)
            if normalize(c)]


def content_signature(text: str) -> tuple:
    """Preserve prose, references, captions, ordered cells and numeric plots."""
    text = active(text)
    tables = []
    for env in ['tabularx', 'tabular', 'longtable']:
        tables.extend(cells(b, env) for b in blocks(text, env))
    prose = re.sub(r'\\begin\{(?:figure|table|longtable)\}.*?'
                   r'\\end\{(?:figure|table|longtable)\}', '<FLOAT>', text, flags=re.S)
    # Two documented narrative contexts use textcite; source keys stay literal.
    prose = re.sub(r'\\(?:textcite|parencite)\{', r'\\cite{', prose)
    return (normalize(prose), captions(text), tables,
            re.findall(r'\\label\{([^}]+)\}', text),
            [normalize(c) for c in re.findall(r'coordinates\s*\{([^}]+)\}', text)],
            re.findall(r'\\(?:cite\w*|textcite|parencite)\{([^}]+)\}', text))


def diagram_signature(text: str) -> tuple:
    """Preserve diagram node texts and directed edges, not display coordinates."""
    text = active(text)
    nodes = []
    for match in re.finditer(r'\\node(?:\[[^\]]*\])?\s*(?:\((\w+)\))?'
                             r'\s*at\s+[^;]*?\{', text):
        value, _ = argument(text, match.end() - 1)
        value = re.sub(r'\\rotatebox\{\d+\}\{([^}]+)\}', r'\1', value)
        nodes.append((match[1] or '', normalize(value.replace('\\\\', ' '))))
    edges = re.findall(r'\\draw\[[^\]]*\]\s*\((\w+)(?:\.[\w ]+)?\)'
                       r'\s*--\s*\((\w+)(?:\.[\w ]+)?\)', text)
    return nodes, edges


def protocol_bracket_signature(text: str) -> tuple:
    """Preserve the named protocol bracket and its actor attachments.

    This targeted guard handles the compound PBS path omitted by the simple
    edge matcher. Display coordinates and chosen north/south anchors may vary.
    It is not a general semantic parser for arbitrary TikZ paths.
    """
    paths = []
    for path in re.findall(r'\\draw\[[^\]]*\](.*?);', active(text), re.S):
        if '{MEV-Boost Protocol}' in path:
            actors = re.findall(r'\b([A-Za-z]+)\.(?:north|south|east|west|center)\b', path)
            paths.append(('MEV-Boost Protocol', tuple(dict.fromkeys(actors))))
    return tuple(paths)


class PreservationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original = ORIGINAL.read_text()
        self.body = self.original[self.original.index('\\section*{Introduction}'):
                                  self.original.index('\\bibliographystyle{abbrv}')]
        self.glossary = self.original[self.original.index('\\section*{Glossary of on-chain terms}'):
                                      self.original.index('\\end{document}')]

    def test_protected_bytes(self) -> None:
        manifest = json.loads((PAPER / 'consob/baseline_manifest.json').read_text())
        for name, expected in manifest['files'].items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), expected, name)

    def test_body_payload(self) -> None:
        self.assertEqual(content_signature(self.body),
                         content_signature((COPY / 'body.tex').read_text()))

    def test_glossary_payload(self) -> None:
        self.assertEqual(cells(self.glossary, 'longtable'),
                         cells((COPY / 'glossary.tex').read_text(), 'longtable'))
        self.assertEqual(captions(self.glossary), captions((COPY / 'glossary.tex').read_text()))

    def test_abstract_verbatim(self) -> None:
        match = re.search(r'\\begin\{abstract\}\n(.*?)\\end\{abstract\}',
                          self.original, re.S)
        assert match is not None
        expected = match[1]
        self.assertEqual((COPY / 'abstract_en.tex').read_text(), expected)

    def test_active_inventory(self) -> None:
        text = (COPY / 'body.tex').read_text() + (COPY / 'glossary.tex').read_text()
        self.assertEqual(len(blocks(text, 'figure')), 12)
        self.assertEqual(len(blocks(text, 'table')), 2)
        self.assertEqual(len(blocks(text, 'longtable')), 1)
        labels = re.findall(r'\\label\{([^}]+)\}', active(text))
        self.assertTrue(all(n == 1 for n in Counter(labels).values()))

    def test_negative_controls(self) -> None:
        signature = content_signature(self.body)
        for old, new in [('104.2', '104.3'), ('tokeninsight2025exchange', 'wrongkey'),
                         ('Chain &', 'Chain changed &'), ('(1+\\rho)B', '(1-\\rho)B')]:
            self.assertIn(old, self.body)
            self.assertNotEqual(signature, content_signature(self.body.replace(old, new, 1)))

    def test_fintech_typography(self) -> None:
        style = (PAPER / 'consob/style/consob.sty').read_text()
        self.assertIn('1.1\\consobsinglebaseline', style)
        self.assertIn('\\setlength{\\parskip}{6pt}', style)
        metadata = (PAPER / 'consob/metadata.tex').read_text()
        self.assertIn('{Quaderni FinTech}', metadata)
        self.assertNotIn('Quaderni di finanza', metadata)

    def test_captions_precede_graphics(self) -> None:
        for figure in blocks((COPY / 'body.tex').read_text(), 'figure'):
            cap = re.search(r'\\(?:caption|consobcaption)\{', figure)
            graphic = re.search(r'\\(?:begin\{tikzpicture\}|includegraphics)', figure)
            assert cap is not None and graphic is not None
            self.assertLess(cap.start(), graphic.start())

    def test_diagram_semantics(self) -> None:
        candidate = (COPY / 'body.tex').read_text()
        self.assertEqual(diagram_signature(self.body), diagram_signature(candidate))
        self.assertNotEqual(diagram_signature(self.body),
                            diagram_signature(self.body.replace('Searcher mints', 'User mints')))
        self.assertNotEqual(diagram_signature(self.body),
                            diagram_signature(self.body.replace('(ji1) -- (ji2)', '(ji2) -- (ji1)')))

    def test_quantitative_scales(self) -> None:
        pattern = r'\b(?:ymin|ymax|xmin|xmax|ytick|xtick|symbolic x coords|ylabel)\s*=\s*(\{[^}]*\}|[^,\n\]]+)'
        self.assertEqual(re.findall(pattern, self.body),
                         re.findall(pattern, (COPY / 'body.tex').read_text()))

    def test_protocol_bracket_scope(self) -> None:
        candidate = (COPY / 'body.tex').read_text()
        expected = protocol_bracket_signature(self.body)
        self.assertEqual(expected, (('MEV-Boost Protocol', ('builders', 'validator')),))
        self.assertEqual(expected, protocol_bracket_signature(candidate))
        self.assertNotEqual(expected, protocol_bracket_signature(
            candidate.replace('MEV-Boost Protocol', 'Other Protocol')))
        bracket = re.search(r'\\draw\[pbsOrange,line width=0.65pt\].*?;', candidate, re.S)
        assert bracket is not None
        changed = candidate[:bracket.start()] + bracket[0].replace(
            'validator.south', 'blockchain.south') + candidate[bracket.end():]
        self.assertNotEqual(expected, protocol_bracket_signature(changed))


if __name__ == '__main__':
    unittest.main()
