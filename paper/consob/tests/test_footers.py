"""Regression guards for the approved FinTech running-foot specifications."""
from pathlib import Path
import unittest


CONSOB = Path(__file__).resolve().parents[1]


class FooterTests(unittest.TestCase):
    def test_approved_publication_metadata(self):
        metadata = (CONSOB / 'metadata.tex').read_text()
        self.assertIn(r'\newcommand{\PublicationNumber}{20}', metadata)
        self.assertIn(r'\newcommand{\PublicationDate}{novembre 2026}', metadata)
        self.assertIn(r'\newcommand{\PublicationSeries}{Quaderni FinTech}', metadata)

    def test_title_and_subtitle_are_separate(self):
        metadata = (CONSOB / 'metadata.tex').read_text()
        self.assertIn(
            r'\newcommand{\PaperFooterTitle}{Maximal Extractable Value as\\'
            r'Blockchain Market Microstructure}', metadata)
        self.assertIn(
            r'\newcommand{\PaperFooterSubtitle}{Architectures, transaction handling, strategy}', metadata)
        self.assertIn(
            'Maximal Extractable Value as Blockchain Market Microstructure: '
            'Architectures, Transaction Handling, and Strategy Taxonomy', metadata)

    def test_font_units_colors_and_separator(self):
        style = (CONSOB / 'style/consob.sty').read_text()
        for fragment in [
            r'\newcommand{\consobfooterfont}{\sffamily\fontsize{11bp}{11bp}\selectfont\color{black}}',
            r'\consobserif\fontsize{5.5bp}{7bp}\selectfont\color{consobgray}',
            r'\fontsize{6.5bp}{7bp}\selectfont\color{consobblue}',
            r'\newcommand{\consobfooterseparator}{\textcolor{black}{\rule{.4pt}{.75cm}}}',
            r'\PublicationSeries', r'\PaperFooterTitle', r'\PaperFooterSubtitle',
        ]:
            self.assertIn(fragment, style)
        self.assertIn(r'\definecolor{consobblue}{HTML}{00437A}', style)
        self.assertIn(r'\definecolor{consobgray}{HTML}{737373}', style)

    def test_parity_and_numeric_only_pages(self):
        style = (CONSOB / 'style/consob.sty').read_text()
        self.assertIn(r'\fancyfoot[LE]{\consobevenfooter}', style)
        self.assertIn(r'\fancyfoot[RO]{\consoboddfooter}', style)
        self.assertIn(r'\fancypagestyle{consobnumeric}{\fancyhf{}\fancyfoot[LE,RO]{\consobfooterfont\thepage}', style)


if __name__ == '__main__':
    unittest.main()
