"""Check the public documentation offline, without running or editing notebooks."""

import ast
import base64
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import posixpath
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
MULTIPLE = "notebooks/multiple_echo_estimation.ipynb"
FIGURE = "figures/case_iii_decomposition.png"
METHODS = {
    "Identical": "Identical guesses",
    "Envelope": "Smoothed envelope",
    "SPE": "Successive parameter estimation (SPE)",
}


def saved_outputs(cells, media_type):
    """Jupyter can store each output as a single string or a list of lines."""
    for cell in cells:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if media_type in data:
                yield "".join(data[media_type])


def initialization_table(markdown, source):
    """Find the SAGE table by header, independent of cell and method order."""
    tables = re.findall(r"^\| *SAGE initialization *\|.*(?:\n\|.*)+", markdown, re.MULTILINE)
    if len(tables) != 1:
        raise AssertionError(f"{source}: expected one SAGE initialization table")
    header, _, *rows = [
        [field.strip() for field in line.strip().strip("|").split("|")]
        for line in tables[0].splitlines()
    ]
    result = {}
    for row in rows:
        if row[0] in result:
            raise AssertionError(f"{source}: duplicate initialization {row[0]}")
        result[row[0]] = dict(zip(header, row, strict=True))
    return result


def public_files():
    """Apply this project's basename globs and root-relative exclusions without Git."""
    rules = [
        line.rstrip("/")
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    for directory, folders, files in os.walk(ROOT):
        parent = Path(directory).relative_to(ROOT)

        def included(name):
            path = "/" + (parent / name).as_posix()
            return not any(
                fnmatchcase(path if rule.startswith("/") else name, rule) for rule in rules
            )

        folders[:] = [d for d in folders if d != ".git" and included(d)]
        for name in files:
            if included(name):
                yield (parent / name).as_posix()


def inline_links(markdown):
    """Read inline Markdown links and images outside fenced code and code spans."""
    text = re.sub(r"^(```|~~~).*?^\1", "", markdown, flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r"`[^`\n]*`", "", text)
    for match in re.finditer(r"(!?)\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)", text):
        yield bool(match[1]), match[2].strip("<>")


class DocumentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")
        cls.cells = json.loads((ROOT / MULTIPLE).read_text(encoding="utf-8"))["cells"]

    def test_notebooks_do_not_import_standalone_scripts(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            for index, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
                if cell["cell_type"] != "code":
                    continue
                with self.subTest(notebook=path.name, cell=index):
                    for node in ast.walk(ast.parse("".join(cell["source"]))):
                        if isinstance(node, ast.Import):
                            names = [alias.name for alias in node.names]
                        elif isinstance(node, ast.ImportFrom):
                            names = [node.module or ""]
                        else:
                            continue
                        for name in names:
                            self.assertNotEqual(name.split(".")[0], "experiments")

    def test_readme_rates_match_saved_trial_counts(self):
        outputs = saved_outputs(self.cells, "text/markdown")
        saved = initialization_table("\n\n".join(outputs), MULTIPLE)
        shown = initialization_table(self.readme, "README.md")
        self.assertCountEqual(saved, METHODS)
        self.assertCountEqual(shown, METHODS.values())
        for method, label in METHODS.items():
            with self.subTest(method=method):
                row = saved[method]
                trials = int(row["Trials"])
                converged = int(row["Converged"])
                recovered = int(row["Within 10%"])
                self.assertEqual(converged + int(row["Failed fits"]), trials)
                self.assertEqual(recovered + int(row["Outside 10%"]), converged)
                # Failed fits count in both denominators.
                rate = f"{recovered / trials:.1%}"
                self.assertEqual(row["Success rate"], rate)
                self.assertEqual(shown[label]["Recovered spacing"], rate)
                self.assertEqual(shown[label]["Converged"], f"{converged / trials:.1%}")

    def test_case_iii_figure_matches_notebook_output(self):
        self.assertIn((True, FIGURE), list(inline_links(self.readme)))
        cells = [c for c in self.cells if c.get("id") == "decomposition-comparison"]
        images = list(saved_outputs(cells, "image/png"))
        self.assertEqual(len(images), 1, "Expected one saved Case III decomposition plot")
        saved = base64.b64decode("".join(images[0].split()), validate=True)
        self.assertTrue(
            saved == (ROOT / FIGURE).read_bytes(),
            f"Refresh {FIGURE} from the decomposition-comparison cell in {MULTIPLE}",
        )

    def test_public_links_and_images_resolve(self):
        files = set(public_files())
        directories = {d.as_posix() for f in files for d in Path(f).parents}
        for source in sorted(files):
            if source.endswith(".md"):
                markdown = (ROOT / source).read_text(encoding="utf-8")
            elif source.startswith("notebooks/") and source.endswith(".ipynb"):
                cells = json.loads((ROOT / source).read_text(encoding="utf-8"))["cells"]
                blocks = ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
                blocks.extend(saved_outputs(cells, "text/markdown"))
                markdown = "\n\n".join(blocks)
            else:
                continue
            for image, url in inline_links(markdown):
                link = urlsplit(url)
                if link.scheme in ("http", "https", "mailto") or not link.path:
                    continue
                relative = posixpath.join(posixpath.dirname(source), unquote(link.path))
                target = posixpath.normpath(relative)
                with self.subTest(source=source, url=url):
                    self.assertTrue(
                        target in files or (not image and target in directories),
                        f"{source} points to missing or excluded {target}",
                    )
