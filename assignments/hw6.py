"""Assignment 6 autograder — predicting Philadelphia sale prices, and fairness.

Like Assignments 4 and 5, this assignment is graded **without running the
notebook** (``execution: never`` in ``rubrics/hw6.yaml``). 2.1 downloads every
single-family sale of 2022 from the CARTO API, and 2.4 fits a GridSearchCV over
a random forest — k folds for every hyperparameter combination. A re-run would
repeat the download once per student, fail at once in the network-less
sandbox, and hold a grading machine for minutes per notebook.

What is graded is the file the student handed in, read the way HW5 reads it
(``HW5Grader`` supplies the machinery): each code cell under the ``### 2.x``
heading it sits beneath, and the outputs the student's own run saved. On top of
the per-step requirements in the rubric, three things are checked in code:

* the grid names **at least two** hyperparameters of the forest;
* ZIP code is **not** a feature — the instructions say neighbourhood instead;
* the percent error is the **signed** one, not its absolute value.

Each is a small deduction, and like every deduction it reaches a person. The
counts the shipped files fix (384 tracts, 159 neighbourhoods) and a test-set
R-squared between 0 and 1 only raise confidence; the number of sales depends on
the day the API was queried and is only reported.
"""

from __future__ import annotations

import re
from typing import Any

from grader.models import STATUS_FAIL, STATUS_PARTIAL, STATUS_PASS, RubricItemResult
from grader.rubric import RubricItem

from .base import GradingContext, register
from .hw4 import CORROBORATED_CONFIDENCE, DOUBT_CONFIDENCE, CodeCell
from .hw5 import HW5Grader

# Keys of a parameter grid: {"rf__max_depth": [...]} and dict(rf__max_depth=[...]).
# f-string keys too, as in the lecture: f"{model_step}__max_depth".
GRID_KEY_RE = re.compile(r"(?:\bf)?[\"']((?:\{\w+\})?\w+)[\"']\s*:|\b(\w+__\w+)\s*=")
# A list of column names: ``drop_cols = ["zip_code", ...]``, over several lines.
LIST_RE = re.compile(r"\b(\w+)\s*=\s*\[([^\]]*)\]")
# A grid key's step name that points at the forest, for a parameter not listed.
FOREST_STEP_RE = re.compile(r"(?i)forest|rf|regress|model|estimator")
STRING_RE = re.compile(r"[\"']([^\"'\n]*)[\"']")
# How a percent error is written; the same patterns as 2.5's requirement.
PERCENT_ERROR_RES = [
    re.compile(p) for p in (
        r"-[^\n]*\)\s*/", r"/[^\n]*-\s*1\b", r"/[^\n]*\*\s*100", r"100\s*\*[^\n]*/",
    )
]
# A map rendered as HTML rather than an image: folium, hvplot/bokeh, plotly.
HTML_MAP_RE = re.compile(r"(?i)leaflet|folium|bokeh|plotly|<iframe")
DROP_CALL_RE = re.compile(r"\bdrop\s*\(")
ASSIGN_RE = re.compile(r"^\s*(?P<target>[^=\n]+?)\s*(?<![=!<>])=(?!=)\s*(?P<value>.+)$")
# A line that summarises the error (a MAPE) rather than replacing it.
SUMMARY_RE = re.compile(r"\.(?:mean|median|describe|sum|std|agg)\s*\(|\b(?:mean|median)\s*\(")


class _Span:
    def __init__(self, text: str, start: int, end: int):
        self.start, self.end, self._text = start, end, text

    def group(self, _: int = 0) -> str:
        return self._text[self.start:self.end]


def _drop_call_spans(text: str) -> list[_Span]:
    """Every ``drop(...)`` call, to its closing parenthesis."""
    spans: list[_Span] = []
    position = 0
    for match in DROP_CALL_RE.finditer(text):
        if match.start() < position:
            continue
        depth, index, quote = 1, match.end(), ""
        while index < len(text) and depth:
            char = text[index]
            if quote:
                if char == quote:
                    quote = ""
            elif char in "\"'":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            index += 1
        spans.append(_Span(text, match.start(), index))
        position = index
    return spans


def _without_drop_calls(text: str) -> str:
    """The text with every ``drop(...)`` call removed, however many lines it spans."""
    out: list[str] = []
    position = 0
    for span in _drop_call_spans(text):
        out.append(text[position:span.start])
        position = span.end
    out.append(text[position:])
    return "".join(out)


@register
class HW6Grader(HW5Grader):
    assignment_id = "hw6"
    heading_label = "2.x"

    # -- shared helpers ------------------------------------------------------
    def _with_deduction(
        self, result: RubricItemResult, item: RubricItem, points: float, note: str,
        evidence_key: str, evidence_value: Any,
    ) -> RubricItemResult:
        """Take ``points`` off a result already scored, and say why."""
        score = max(result.automatic_score - points, 0.0)
        result.evidence[evidence_key] = evidence_value
        feedback = (note if result.status == STATUS_PASS else f"{result.feedback} {note}").strip()
        return self.result(
            item, score, STATUS_PARTIAL if score > 0 else STATUS_FAIL,
            result.confidence, feedback, result.evidence,
        )

    def _saved_text(self, ctx: GradingContext, cells: list[CodeCell]) -> str:
        texts = []
        for cell in cells:
            answer = self.answer_cell(ctx, cell.number)
            if answer is not None and answer.text and not answer.errored:
                texts.append(answer.text)
        return "\n".join(texts)

    # =====================================================================
    # Execution: the student's own saved run
    # =====================================================================
    def check_notebook_execution(
        self, ctx: GradingContext, item: RubricItem
    ) -> RubricItemResult:
        """HW4's check, except that the template's own cells are no run.

        The template ships its QCT list already executed, so an untouched
        notebook carries one execution count and would look partly run.
        """
        if any(cell.student.strip() for cell in self.code(ctx).cells):
            return super().check_notebook_execution(ctx, item)
        penalty = float(item.config.get("no_outputs_penalty", 7))
        score = max(float(item.points) - penalty, 0.0)
        return self.result(
            item, score, STATUS_PARTIAL if score > 0 else STATUS_FAIL, 0.9,
            "Deductions: the notebook holds no code of the student's own, only the "
            f"template's, so there is no record of it being run (-{penalty:g}).",
            {
                "graded_from": "the submitted notebook's saved outputs",
                "executed_by_grader": False,
                "why_not_executed": item.config.get("why_not_executed", ""),
                "n_code_cells": ctx.analysis.n_code_cells,
                "student_code_cells": 0,
            },
        )

    # =====================================================================
    # 2.1 — the CARTO query
    # =====================================================================
    def check_opa_sales(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        """The steps, and the number of sales the run showed — reported only.

        The count depends on the day the API was queried, so a number outside
        the range is said, not held against the step, unless the rubric's
        ``doubt_outside_range`` asks for that.
        """
        result = self.section_steps(ctx, item)
        low, high = item.config.get("count_range") or (0, 10**9)
        cells, _ = self.section_cells(ctx, str(item.config.get("section", "2.1")))
        counts = self._shown_counts(ctx, cells)
        result.evidence["sale_counts_shown"] = counts[:10]
        in_range = [n for n in counts if low <= n <= high]
        if in_range:
            if result.confidence >= DOUBT_CONFIDENCE:
                result.confidence = max(result.confidence, CORROBORATED_CONFIDENCE)
            result.feedback += f" The saved run shows {in_range[0]:,} sales."
        elif counts:
            result.feedback += (
                f" The saved run shows {counts[0]:,} sales, outside the usual "
                f"{low:,}-{high:,}."
            )
            if item.config.get("doubt_outside_range"):
                result.confidence = min(result.confidence, DOUBT_CONFIDENCE)
        return result

    # =====================================================================
    # 2.2 — the two shipped files
    # =====================================================================
    def check_regions(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        result = self.section_steps(ctx, item)
        cells, _ = self.section_cells(ctx, str(item.config.get("section", "2.2")))
        known = [int(v) for v in item.config.get("count_values") or []]
        printed = [
            int(v) for v in self._shown_floats(ctx, cells) if float(v).is_integer()
        ]
        seen = set(self._shown_counts(ctx, cells) + printed)
        shown = [n for n in known if n in seen]
        result.evidence["region_counts_shown"] = shown
        if shown:
            if result.confidence >= DOUBT_CONFIDENCE:
                result.confidence = max(result.confidence, CORROBORATED_CONFIDENCE)
            result.feedback += (
                " The saved run shows " + " and ".join(f"{n:,}" for n in shown) + " rows, "
                "as in the shipped files."
            )
        return result

    check_spatial_joins = HW5Grader.section_steps
    check_test_frame = HW5Grader.section_steps

    # =====================================================================
    # 2.4 — the model
    # =====================================================================
    def check_random_forest(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        config = item.config
        result = self.section_steps(ctx, item)
        cells, _ = self.section_cells(ctx, str(config.get("section", "2.4")))
        text = self.code(ctx).text(cells)

        # At least two hyperparameters in the grid.
        wanted = int(config.get("min_hyperparameters", 2))
        found = self._hyperparameters(text, config.get("hyperparameter_names") or [])
        result.evidence["hyperparameters"] = sorted(found)
        if len(found) < wanted and re.search(r"GridSearchCV\(", text):
            named = ", ".join(sorted(found)) or "none"
            result = self._with_deduction(
                result, item, float(config.get("hyperparameter_points", 3)),
                f"The grid searches {len(found)} hyperparameter(s) ({named}); the "
                f"instructions ask for at least {wanted} "
                f"(-{float(config.get('hyperparameter_points', 3)):g}).",
                "hyperparameters", sorted(found),
            )
        elif len(found) < wanted:
            # No GridSearchCV at all: that requirement already took its points,
            # and the grid's are part of the same missing step.
            result = self._with_deduction(
                result, item, float(config.get("hyperparameter_points", 3)),
                f"No grid of at least {wanted} hyperparameters "
                f"(-{float(config.get('hyperparameter_points', 3)):g}).",
                "hyperparameters", sorted(found),
            )

        # ZIP code as a feature.
        zips = self._zip_features(text, str(config.get("zip_pattern", r"(?i)\bzip")))
        if zips:
            penalty = float(config.get("zip_penalty", 2))
            result = self._with_deduction(
                result, item, penalty,
                f"ZIP code is used as a feature ({', '.join(zips)}); the instructions "
                f"ask for the neighbourhood instead of ZIP code (-{penalty:g}).",
                "zip_features", zips,
            )

        # The test-set R-squared the run showed.
        low, high = config.get("r2_range") or (0.0, 1.0)
        r2 = [
            value for value in self._shown_floats(ctx, cells)
            if low < value < high and value != int(value)
        ]
        result.evidence["r2_shown"] = r2[:5]
        if r2 and re.search(r"score\(", text):
            if result.confidence >= DOUBT_CONFIDENCE:
                result.confidence = max(result.confidence, CORROBORATED_CONFIDENCE)
            result.feedback += f" The saved run shows a score of {r2[-1]:.3f}."
        return result

    def _hyperparameters(self, text: str, names: list[str]) -> set[str]:
        """The distinct forest hyperparameters a parameter grid names."""
        listed = set(names)
        found: set[str] = set()
        for quoted, keyword in GRID_KEY_RE.findall(text):
            key = quoted or keyword
            step, _, base = key.rpartition("__")
            step = step.strip("{}")
            if base in listed or (step and FOREST_STEP_RE.search(step)):
                found.add(base)
        return found

    def _zip_features(self, text: str, pattern: str) -> list[str]:
        """Column names that say ZIP, outside a ``drop``.

        Only string literals are read, so Python's ``zip()`` never counts, and a
        ``drop(...)`` call — on one line or several — is the student removing
        the column, not using it.
        """
        found: list[str] = []
        calls = [m.group(0) for m in _drop_call_spans(text)]
        # A list named for dropping, or one passed to a drop call, lists
        # columns being removed (``drop_cols = ["zip_code", ...]``). Only that
        # list's own span is cut: the same names in a feature list still count.
        dropped = [
            match.span(2) for match in LIST_RE.finditer(text)
            if re.search(r"(?i)drop|exclude|remove", match.group(1)) or any(
                re.search(rf"\b{re.escape(match.group(1))}\b", call) for call in calls
            )
        ]
        for start, end in reversed(dropped):
            text = text[:start] + text[end:]
        for line in _without_drop_calls(text).splitlines():
            if re.search(r"\bdel\b|exclude", line):
                continue
            for literal in STRING_RE.findall(line):
                if re.search(pattern, literal) and literal not in found:
                    found.append(literal)
        return found

    def _shown_floats(self, ctx: GradingContext, cells: list[CodeCell]) -> list[float]:
        values: list[float] = []
        for cell in cells:
            answer = self.answer_cell(ctx, cell.number)
            if answer is None or answer.errored:
                continue
            values.extend(float(v) for v in answer.shown)
            values.extend(
                float(v) for v in re.findall(r"(?<![\d.])0\.\d+", answer.text or "")
            )
        return values

    # =====================================================================
    # 2.5 — the percent error
    # =====================================================================
    def check_percent_error(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        """The steps, and the signed error rather than its absolute value.

        2.6 says "make sure to use the percent error and not the absolute
        percent error". Students often compute both — a MAPE to report and the
        signed error to map — so the deduction is taken when every line that
        computes a percent error, in 2.5 and 2.6, takes its absolute value, or
        when a signed error is later replaced by its absolute value
        (``test_sales["error"] = percent_error.abs()``). A MAPE summarised from
        it (``.abs().mean()``) is a report, not a replacement.
        """
        config = item.config
        result = self.section_steps(ctx, item)
        cells, _ = self.section_cells(ctx, str(config.get("section", "2.5")))
        later, _ = self.section_cells(ctx, "2.6")
        lines = [
            line for line in self.code(ctx).text(cells + later).splitlines()
            if any(p.search(line) for p in PERCENT_ERROR_RES)
        ]
        absolute = re.compile(str(config.get("absolute_pattern", r"\babs\(")))
        replaced = self._abs_replacements(
            self.code(ctx).text(cells + later), absolute
        )
        if replaced:
            lines = replaced
        if lines and (replaced or all(absolute.search(line) for line in lines)):
            penalty = float(config.get("absolute_penalty", 2))
            result = self._with_deduction(
                result, item, penalty,
                "The percent error is taken as an absolute value; the instructions ask "
                f"for the signed percent error, not the absolute one (-{penalty:g}).",
                "absolute_error_lines", lines[:3],
            )
        return result

    def _abs_replacements(self, text: str, absolute: re.Pattern) -> list[str]:
        """Lines that store the absolute value of a signed percent error.

        Names carrying the signed error are followed through plain assignments
        (``test_sales["error"] = percent_error``); a later assignment that takes
        ``abs`` of one of them, without summarising it, is the mistake.
        """
        signed: list[str] = []
        found: list[str] = []
        for line in text.splitlines():
            match = ASSIGN_RE.match(line)
            if not match:
                continue
            target = match.group("target").strip()
            value = match.group("value")
            computes = any(p.search(line) for p in PERCENT_ERROR_RES)
            uses = any(re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", value) for name in signed)
            if SUMMARY_RE.search(value):
                continue
            if absolute.search(value) and uses and not computes:
                found.append(line.strip())
            elif (computes and not absolute.search(value)) or (uses and not absolute.search(value)):
                if target not in signed:
                    signed.append(target)
        return found

    # =====================================================================
    # 2.8 — the map
    # =====================================================================
    def check_error_map(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        config = item.config
        result = self.section_steps(ctx, item)
        cells, _ = self.section_cells(ctx, str(config.get("section", "2.8")))
        rendered = self._rendered(ctx, cells)
        result.evidence["rendered_in_cells"] = rendered
        if not rendered:
            points = float(config.get("rendered_points", 2))
            note = f"the rendered map in the submitted notebook's output (-{points:g})"
            if result.feedback.startswith("Not found: "):
                result.feedback = result.feedback.replace(
                    "Not found: ", f"Not found: {note}; ", 1
                )
                note = ""
            result = self._with_deduction(
                result, item, points, f"Not found: {note}." if note else "",
                "rendered_in_cells", [],
            )
        elif result.status == STATUS_PASS:
            result.confidence = max(result.confidence, CORROBORATED_CONFIDENCE)
            result.feedback = (
                f"The median percent error by tract is mapped, rendered in code cell "
                f"{rendered[0]}."
            )
        return result

    def _rendered(self, ctx: GradingContext, cells: list[CodeCell]) -> list[int]:
        """Cells whose saved output is a figure, or an interactive map's HTML."""
        outputs = self.raw_outputs(ctx)
        found: list[int] = []
        for cell in cells:
            answer = self.answer_cell(ctx, cell.number)
            if answer is not None and answer.errored:
                continue
            if answer is not None and (answer.images or answer.figures):
                found.append(cell.number)
                continue
            for output in outputs.get(cell.number, []):
                data = output.get("data") or {}
                if any(key.startswith("image/") for key in data):
                    found.append(cell.number)
                    break
                html = str(data.get("text/html") or "")
                if any("holoviews" in key or "bokeh" in key for key in data) or (
                    html and HTML_MAP_RE.search(html)
                ):
                    found.append(cell.number)
                    break
        return found

    # =====================================================================
    # 2.9 — Qualifying Census Tracts
    # =====================================================================
    def check_qct_comparison(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        """The steps; matching the QCT names against GEOIDs goes to a person.

        The template's list holds tract names ("28.01"), so ``GEOID10.isin(qct)``
        marks no sale at all and the comparison has one group. That is not taken
        off automatically — a student may have converted the list — but it is
        named, and the confidence drops so a person looks.
        """
        config = item.config
        result = self.section_steps(ctx, item)
        cells, _ = self.section_cells(ctx, str(config.get("section", "2.9")))
        result = self._credit_shown_flag(ctx, item, result, cells)
        text = self.code(ctx).text(cells)
        saved = self._saved_text(ctx, cells)
        if saved:
            result.evidence["saved_output"] = saved[:800]
        pattern = config.get("geoid_pattern")
        if pattern and re.search(str(pattern), text):
            result.evidence["qct_matched_on_geoid"] = True
            result.confidence = min(result.confidence, DOUBT_CONFIDENCE)
            result.feedback += (
                " The QCT list is matched against a GEOID column, but it holds tract "
                "names such as \"28.01\" (NAME10); please check that any sale is "
                "marked as in a QCT."
            )
        return result

    def _credit_shown_flag(
        self, ctx: GradingContext, item: RubricItem, result: RubricItemResult,
        cells: list[CodeCell],
    ) -> RubricItemResult:
        """Credit the True/False column when the saved run grouped by one.

        A table whose column (or index) holds both ``False`` and ``True`` is the
        column at work. The code that made it may be missing — a cell deleted
        after it ran — so the points are given but a person is asked to look.
        """
        requirements = item.config.get("requirements") or []
        flagged = {
            str(r.get("label")): float(r.get("points", 0))
            for r in requirements if r.get("shown_as_flag_groups")
        }
        missing = list(result.evidence.get("requirements_missing") or [])
        restore = [label for label in missing if label in flagged]
        if not restore:
            return result
        column = self._flag_groups_shown(ctx, cells)
        if column is None:
            return result
        evidence = dict(result.evidence)
        evidence["requirements_missing"] = [m for m in missing if m not in restore]
        evidence["requirements_met"] = list(evidence.get("requirements_met") or []) + restore
        evidence["flag_column_shown"] = column or "(index)"
        deductions = [
            (float(r.get("points", 0)), str(r.get("label")))
            for r in requirements if str(r.get("label")) in evidence["requirements_missing"]
        ]
        note = (
            f"The saved run groups the test sales by a True/False column "
            f"(`{column or 'index'}`), so the QCT column existed, but the code that "
            "creates it is not in the notebook; please check."
        )
        return self.scored(
            item, deductions, evidence, min(result.confidence, DOUBT_CONFIDENCE),
            "Both parts of step 2.9 are shown in the saved run.", [note],
        )

    def _flag_groups_shown(self, ctx: GradingContext, cells: list[CodeCell]) -> str | None:
        """The name of a shown column holding both False and True, "" for the index."""
        for cell in cells:
            answer = self.answer_cell(ctx, cell.number)
            if answer is None or answer.errored:
                continue
            for table in answer.tables:
                for name, values in table.items():
                    if {"False", "True"} <= {str(v).strip() for v in values}:
                        return name
            # Printed as text: a Series ("is_qct\nFalse    8.3\nTrue ...") or a
            # frame with its row number first ("0   False   3336 ...").
            lines = (answer.text or "").splitlines()
            leading = {token for line in lines for token in line.split()[:2]}
            if {"False", "True"} <= leading:
                header = lines[0].split() if lines else []
                return header[0] if header else ""
        return None
