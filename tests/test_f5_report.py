"""``TINTOlib.morphology``: the basic report, the pages of the PDF and the counts of aggloKNN.

Synthetic data only; REFINED runs without MPI and Matplotlib with Agg.
"""

from __future__ import annotations

import ast
import html
import io
import re
import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from e4_support import ALL_TWELVE, make, np, require_arial, synthetic_frame  # noqa: E402
from test_f2_morphology import MorphologyBase, analyze, fit  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.morphology import (  # noqa: E402
    _document, _document_text, _practices, _practices_text, _render_pdf,
)
from TINTOlib.tinto import TINTO  # noqa: E402

LINKS = (
    "https://www.manuelcastillo.eu/blog/", "https://tintolib.readthedocs.io/en/latest/",
    "https://github.com/oeg-upm/TINTOlib", "https://pypi.org/project/TINTOlib/",
)


def flat(text):
    return " ".join(text.replace("`", "").split())


def pages(data):
    return len(re.findall(rb"/Type /Page\b", data))


def notes(report):
    return {note["id"]: note for note in _practices.notes(report, report._method)}


class Base(MorphologyBase):
    def tearDown(self):
        plt.close("all")
        super().tearDown()

    def report(self, model, frame, **kwargs):
        return analyze(fit(model, frame), frame, **kwargs)


# ----------------------------------------------------------------- the argument


class DetailTests(Base):
    def test_full_is_the_default(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 301))
        self.assertEqual(report.to_text(), report.to_text(detail="full"))
        self.assertEqual(report.to_text(width=60), report.to_text(width=60, detail="full"))

    def test_another_value_writes_and_draws_nothing(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 302))
        target = self.folder("nothing")
        target.mkdir()
        for value in ("Basic", "short", "", None, 1, ["basic"]):
            with self.subTest(repr(value)):
                with self.assertRaisesRegex(ValueError, '"full" or "basic"'):
                    report.to_text(detail=value)
                with patch.object(_document, "_figure_plan") as plan:
                    for suffix in (".html", ".md", ".pdf"):
                        with self.assertRaisesRegex(ValueError, '"full" or "basic"'):
                            report.save(target / f"r{suffix}", detail=value)
                plan.assert_not_called()
        self.assertEqual(list(target.iterdir()), [])


# ----------------------------------------------------------------- the basic report


class BasicTests(Base):
    def check_text(self, report, text):
        joined = flat(text)
        problems = [note for note in notes(report).values() if note["section"] == "problem"]
        for note in problems:
            self.assertIn(f"({note['id']})", joined)
            self.assertIn(flat(note["problem"]), joined)
            for line in (note["code"] or "").split("\n"):
                self.assertIn(line.encode("ascii", "backslashreplace").decode("ascii"), text)
        self.assertIn("(BP10)", joined)
        lines = [line.strip() for line in text.splitlines()]
        for address in LINKS:
            self.assertIn(address, lines)
        self.assertNotIn("\nREFERENCES\n", text)  # one reference, after how to cite
        references = [line for line in text.splitlines() if re.match(r"\[\d+\] ", line)]
        self.assertEqual(len(references), 1)
        self.assertIn("[1] Liu, Gonzalez-Fernandez", text)
        for absent in ("Why it matters.", "What has been published",
                       _document_text.SEMIVARIOGRAM_PUB[0]):
            self.assertNotIn(absent, joined)

    def check_html(self, report, written):
        for note in notes(report).values():
            if note["section"] == "problem" and note["code"]:
                self.assertIn(html.escape(note["code"]), written)
        self.assertIn("(BP10)", written)
        for address in LINKS:
            self.assertIn(f'href="{address}"', written)
        self.assertNotIn("<h2>References</h2>", written)
        self.assertEqual(written.split("<ol>")[-1].split("</ol>")[0].count("<li>"), 1)
        for article in re.findall(r"<article.*?</article>", written, flags=re.DOTALL):
            self.assertNotIn("Why it matters.", article)
        self.assertNotIn("What has been published", written)
        self.assertNotIn("TabMap", written)

    def check_markdown(self, report, written):
        for note in notes(report).values():
            if note["section"] == "problem" and note["code"]:
                self.assertIn(note["code"], written)
        self.assertIn("(BP10)", written)
        for address in LINKS:
            self.assertIn(f"<{address}>", written)
        self.assertNotIn("## References", written)
        self.assertEqual(len(re.findall(r"^\d+\. ", written, flags=re.MULTILINE)), 1)
        # Why it matters stays only in the captions of the figures, never in a note.
        self.assertIsNone(re.search(r"^\*\*Why it matters\.\*\*", written, flags=re.MULTILINE))
        self.assertNotIn("What has been published", written)
        self.assertNotIn("TabMap", written)

    def test_the_twelve_methods_and_the_three_formats(self):
        frame = synthetic_frame(20, 8, 303)
        for number, cls in enumerate(ALL_TWELVE):
            with self.subTest(cls.__name__), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                require_arial(self, cls)
                report = self.report(make(cls), frame)
                target = self.folder(f"basic{number}")
                target.mkdir()
                page, marked, printed = [
                    report.save(target / f"r{suffix}", detail="basic")
                    for suffix in (".html", ".md", ".pdf")
                ]
                text = report.to_text(detail="basic")
                text.encode("ascii")
                self.check_text(report, text)
                written = page.read_text(encoding="utf-8")
                self.check_html(report, written)
                self.check_markdown(report, marked.read_text(encoding="utf-8"))
                data = printed.read_bytes()
                self.assertTrue(data.startswith(b"%PDF"))
                for address in LINKS:
                    self.assertIn(address.encode(), data)

                self.assertLess(len(text), len(report.to_text()))
                whole = report.save(target / "full.html")
                self.assertLess(len(written), len(whole.read_text(encoding="utf-8")))
                self.assertLess(pages(data), pages(report.save(target / "full.pdf").read_bytes()))

    def test_the_blocks(self):
        frame = synthetic_frame(20, 8, 304)
        model = fit(make(TINTO), frame)
        report = analyze(model, frame)
        blocks = _document.build(report, detail="basic")
        headings = [block[1] for block in blocks if block[0] == "heading"]
        self.assertEqual(headings, [
            "1. What your synthetic images look like", "2. Problems and how to fix them",
            "3. Also worth knowing", "4. Learn more",
        ])
        texts = [block[1] for block in blocks if block[0] == "text"]
        self.assertEqual(texts[:2], [_document_text.GENERATED[0], _document_text.INTRO_LIMITS])
        self.assertIn(_document_text.BASIC_MORE, texts)
        self.assertNotIn(_document_text.INTRO, texts)
        self.assertEqual([block[0] for block in blocks if block[0] == "code"], [])

        grids = {block[1]: block for block in blocks if block[0] == "grid"}
        after = grids[_document_text.SPATIAL_TITLE][4]
        self.assertEqual(after[1], _document_text.BASIC_SPATIAL)  # after the rows behind the table
        for absent in (_document_text.SPATIAL_INTRO, _document_text.SPATIAL_WHY):
            self.assertNotIn(absent, " ".join(after))
        self.assertEqual(grids[_document_text.SIZES_TITLE][4], [_document_text.BASIC_SIZES])

        table = [block for block in blocks if block[0] == "table"]
        self.assertEqual(len(table), 1)
        other = [note for note in notes(report).values() if note["section"] != "problem"]
        self.assertEqual([row[0] for row in table[0][1]],
                         [f"{note['title']} ({note['id']})" for note in other])
        for row, note in zip(table[0][1], other):
            column = "what_to_do" if note["id"] == "BP10" else "problem"
            self.assertEqual(row[1:], (note[column], ()))

        for block in blocks:
            if block[0] == "note":
                note = block[1]
                for column in ("how_it_happens", "why_it_matters", "why_it_helps",
                               "how_to_check", "check_code", "published", "limits"):
                    self.assertIsNone(note[column], column)
                self.assertEqual(note["keys"], ())
        self.assertIn('report.save("report.html", detail="basic")',
                      " ".join(report.to_text(detail="basic").split()))

        def figures(**kwargs):
            found = _document.build(report, figures=True, detail="basic", **kwargs)
            return [name for block in found if block[0] == "figure" for name, _ in block[1]]

        self.assertEqual(figures(), ["pixels"])
        images = model.transform_to_arrays(frame.iloc[:2])
        self.assertEqual(figures(images=images), ["pixels", "images"])

    def test_not_checked_without_code(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 305), max_seconds=1e-9)
        blocks = _document.build(report, detail="basic")
        self.assertIn("Not checked", " ".join(b[1] for b in blocks if b[0] == "heading"))
        self.assertEqual([block[0] for block in blocks if block[0] == "code"], [])
        text = report.to_text(detail="basic")
        for item in report.not_checked():
            self.assertIn(flat(item["why"]), flat(text))
        self.assertNotIn("max_seconds=None", text)

    def test_three_pages_at_most(self):
        report = self.report(make(TINTO, image_size=(20, 20)), synthetic_frame(40, 13, 306))
        written = report.save(self.root / "basic.pdf", detail="basic")
        self.assertLessEqual(pages(written.read_bytes()), 3)


# ----------------------------------------------------------------- the pages of the PDF


TITLE = "1. What your synthetic images look like"


class Sink:
    """What ``_Pages`` writes to: it keeps the figure of each page."""

    def __init__(self):
        self.figures = []

    def savefig(self, figure):
        self.figures.append(figure)


def words(figure):
    return [item.get_text() for item in figure.texts]


def png(width, height):
    out = io.BytesIO()
    plt.imsave(out, np.ones((height, width, 3)), format="png")
    return out.getvalue()


class PageTests(unittest.TestCase):
    TOP = _render_pdf._Pages.HEIGHT - _render_pdf._Pages.MARGIN
    # the room of the title, of the one line of the caption and of the space above it
    HEADING, CAPTION = 14 + 13.5 * 1.45 + 6, 8.8 * 1.45

    def write(self, blocks, left=None):
        """``left``: points from the cursor to the bottom when the title comes."""
        sink = Sink()
        page = _render_pdf._Pages(sink)
        if left is not None:
            page.paragraph([("before", "text")])
            page.y = page.BOTTOM + left
        _render_pdf._block(page, "heading", [TITLE], {})
        for kind, *rest in blocks:
            _render_pdf._block(page, kind, rest, {})
        page.close()
        return sink.figures

    def natural(self):
        """Printed height of the figure of the pixels of these tests."""
        usable = _render_pdf._Pages.WIDTH - 2 * _render_pdf._Pages.MARGIN
        return 930 * min(usable / 1080, 450 / 930)

    def figure(self):
        return ("figure", [("pixels", png(1080, 930))], "What each pixel holds.", "Short.",
                "Short.")

    def height_of(self, figure):
        self.assertEqual(len(figure.axes), 1)
        return figure.axes[0].get_position().height * _render_pdf._Pages.HEIGHT

    def left_for(self, part):
        return self.HEADING + self.CAPTION + 4 + part * self.natural()

    def test_a_figure_that_fits_reduced(self):
        for part in (0.71, 0.85, 0.99):
            with self.subTest(part):
                found = self.write([self.figure()], left=self.left_for(part))
                self.assertEqual(len(found), 1)
                self.assertIn(TITLE, words(found[0]))
                self.assertIn("What each pixel holds.", words(found[0]))
                self.assertAlmostEqual(
                    self.height_of(found[0]), part * self.natural(), delta=0.1
                )

    def test_a_figure_that_does_not_fit(self):
        for left in (self.left_for(0.69), 200):
            with self.subTest(left):
                first, second = self.write([self.figure()], left=left)
                self.assertNotIn(TITLE, words(first))
                self.assertEqual(len(first.axes), 0)
                self.assertIn(TITLE, words(second))
                self.assertAlmostEqual(self.height_of(second), self.natural(), delta=0.1)
                title = next(item for item in second.texts if item.get_text() == TITLE)
                self.assertGreater(title.get_position()[1], second.axes[0].get_position().y1)

    def test_a_figure_with_room_keeps_its_size(self):
        found = self.write([self.figure()], left=600)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(self.height_of(found[0]), self.natural(), delta=0.1)

    def blocks(self):
        note = dict.fromkeys((
            "problem", "how_it_happens", "why_it_matters", "what_to_do", "why_it_helps", "code",
            "how_to_check", "check_code", "published", "limits",
        ))
        note.update(id="BP0", section="problem", title="A note", problem="Words.", keys=())
        return {
            "code": ("code", "\n".join(["marker = 1"] * 20)),
            "note": ("note", note),
            "grid": ("grid", "A grid", ["Head"], [["cell"]] * 8, []),
            "figure": ("figure", [("average", png(600, 400))], "A title.", "Words.", "Words."),
            "text": ("text", "Words. " * 60, ()),
            "table": ("table", [("Head", "Words. " * 40, ())]),
        }

    def with_title(self, found):
        """The page of the title; it holds something else under it."""
        holders = [figure for figure in found if TITLE in words(figure)]
        self.assertEqual(len(holders), 1)
        title = next(item for item in holders[0].texts if item.get_text() == TITLE)
        height = title.get_position()[1]
        below = [
            item for item in holders[0].texts
            if 40 / _render_pdf._Pages.HEIGHT < item.get_position()[1] < height
        ]
        self.assertTrue(below or holders[0].axes, "the title is the last thing of its page")
        return holders[0]

    def test_a_title_is_never_the_last_thing_of_a_page(self):
        for name, block in self.blocks().items():
            for left in (91, 120, 200, 400):
                with self.subTest(name, left=left):
                    self.with_title(self.write([block], left=left))

    def test_no_empty_page_before_a_block_taller_than_a_page(self):
        grid = ("grid", "A grid", ["Head"], [["cell"]] * 60, [])
        found = self.write([grid])
        self.assertIs(self.with_title(found), found[0])
        self.assertIn("A grid", words(found[0]))
        found = self.write([grid], left=300)
        self.assertIn("A grid", words(self.with_title(found)))


class SemivariogramSpaceTests(Base):
    def test_the_space_of_a_caption_after_the_sentence(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 307))
        found = [
            block for block in _document.build(report, figures=True)
            if block[0] == "text" and block[1] == _document_text.SEMIVARIOGRAM_PUB[0]
        ]
        self.assertEqual([block[3] for block in found], [14])


# ----------------------------------------------------------------- aggloKNN


class VoteCountTests(Base):
    def clusters(self, algorithm, **kwargs):
        model = Clusters(problem="unsupervised", algorithm=algorithm, n_clusters=4, **kwargs)
        return self.report(model, synthetic_frame(40, 8, 308))

    def set_samples(self, report, **channels):
        """The counts of each channel, written by hand."""
        for channel, sizes in channels.items():
            places = [p for p in report._layout["places"] if p["channel"] == channel]
            self.assertEqual(len(places), len(sizes), channel)
            for place, size in zip(places, sizes):
                place["n_samples"] = size

    def tile(self, report):
        tiles = [block for block in _document.build(report) if block[0] == "tiles"][0][1]
        return next(tile for tile in tiles if "samples to each" in tile[1])

    def test_a_cluster_without_samples_is_not_a_problem(self):
        report = self.clusters("aggloKNN")
        self.set_samples(report, L=[0, 0, 15, 25])
        note = notes(report)["BP8"]
        self.assertEqual(note["section"], "worth_knowing")
        self.assertIn(
            _practices_text.BP8_SIZES_KNN.format(low=0, high=25, N=40, median="7.5"),
            note["problem"],
        )
        self.assertIn(_practices_text.BP8_KNN_NONE.format(k=2, get="get"), note["problem"])
        self.assertNotIn("one sample or none", note["problem"])
        self.assertNotIn(_practices_text.BP8_WHY_SMALL, note["why_it_matters"])
        self.assertEqual(note["what_to_do"], _practices_text.BP8_TRY_CLUSTER)
        self.assertEqual(note["why_it_helps"], _practices_text.BP8_HELPS_KNN)
        self.assertIsNone(note["how_to_check"])
        self.assertIsNone(note["check_code"])
        self.assertNotIn("n_clusters=", note["code"])
        self.assertEqual(
            self.tile(report)[1:], ("the k-NN assigns between 0 and 25 samples to each", False)
        )
        self.assertTrue(_document._fewest_samples(report).startswith(
            "The clusters to which the k-NN assigns fewest of the 40 TRAIN samples are cluster "
        ))
        captions = [
            block[4] for block in _document.build(report, figures=True)
            if block[0] == "figure" and block[1][0][0] == "pixels"
        ]
        self.assertEqual(captions, [_document_text.CLUSTERS_WHY_KNN])

        self.set_samples(report, L=[0, 5, 15, 20])
        self.assertIn(
            _practices_text.BP8_KNN_NONE.format(k=1, get="gets"), notes(report)["BP8"]["problem"]
        )
        self.set_samples(report, L=[1, 4, 15, 20])
        note = notes(report)["BP8"]
        self.assertEqual(note["section"], "worth_knowing")
        self.assertNotIn("none", note["problem"])

    def test_mix_method_with_agglo(self):
        for algorithms, knn, other in (
            (["kmeans", "aggloKNN"], "G", "R"), (["aggloKNN", "kmeans"], "R", "G"),
        ):
            with self.subTest(algorithms=algorithms):
                report = self.clusters("mixMethod", ensamMethod=algorithms)
                sentence = _practices_text.BP8_MIX_KNN.format(channel=knn)
                self.set_samples(report, **{knn: [0, 0, 20, 20], other: [10, 10, 10, 10]})
                note = notes(report)["BP8"]
                self.assertEqual(note["section"], "worth_knowing")
                self.assertIn(sentence, note["problem"])
                self.assertNotIn("one sample or none", note["problem"])
                self.assertIsNone(note["check_code"])

                self.set_samples(report, **{other: [1, 9, 10, 20]})
                note = notes(report)["BP8"]
                self.assertEqual(note["section"], "problem")
                self.assertIn(" 1 of them has one sample or none.", note["problem"])
                self.assertIn(sentence, note["problem"])
                ast.parse(note["check_code"])
                space = {
                    "encoder": None, "report": report, "analyze_morphology": lambda *_: report,
                    "X_train": None,
                }
                exec(note["check_code"], space)
                last = note["check_code"].splitlines()[-1]
                self.assertEqual(int(eval(last, space)), 1)  # not the 0 of the k-NN channel

    def test_mix_method_without_agglo(self):
        report = self.clusters("mixMethod", ensamMethod=["kmeans", "gaussianMix"])
        self.set_samples(report, R=[10, 10, 10, 10], G=[0, 0, 20, 20])
        note = notes(report)["BP8"]
        self.assertEqual(note["section"], "problem")
        self.assertIn(" 2 of them have one sample or none.", note["problem"])
        self.assertNotIn("k-NN of aggloKNN", note["problem"])

    def test_kmeans_keeps_its_warning(self):
        report = self.clusters("kmeans", random_seed=1)
        self.set_samples(report, L=[1, 9, 10, 20])
        note = notes(report)["BP8"]
        self.assertEqual(note["section"], "problem")
        self.assertIn("one sample or none", note["problem"])
        self.assertTrue(_document._fewest_samples(report).startswith(
            "The clusters with fewest of the 40 TRAIN samples are cluster "
        ))


if __name__ == "__main__":
    unittest.main()
