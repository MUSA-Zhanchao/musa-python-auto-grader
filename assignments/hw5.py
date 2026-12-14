"""Assignment 5 autograder — Yelp restaurants and census income.

Like Assignment 4, this assignment is graded **without running the notebook**
(``execution: never`` in ``rubrics/hw5.yaml``). 1.1 queries the Census API
through cenpy and 1.2 downloads TIGER tracts through pygris, so a re-run would
repeat both downloads once per student. And the restaurants come from the Yelp
Dataset Challenge, 8 GB in full: a notebook that reads the full dump rather
than the 400 KB Philadelphia extract would take minutes and exhaust the grading
machine's memory. Nothing here opens a data file — not the extract, not the
dump. A notebook that reads the dump is named in 1.3's feedback, not penalised.

What is graded is the file the student handed in, read the way HW4 reads it
(``HW4Grader`` supplies the shared machinery): the code they wrote, and the
outputs their own run saved. The one difference is how code is assigned to a
step. The template has a ``### 1.x`` heading above each step's empty cell, so
each code cell is graded under the heading it sits beneath — otherwise the
``merge`` written for 1.5 would also satisfy 1.2's merge.

Reference numbers — 7,350 restaurants, Philadelphia's ~408 tracts — only raise
confidence; a number outside its range sends an item to a person.
"""

from __future__ import annotations

import re
from typing import Any

import nbformat

from grader import charts as chartlib
from grader.models import STATUS_FAIL, STATUS_PARTIAL, STATUS_PASS, RubricItemResult
from grader.rubric import RubricItem

from .base import GradingContext, register
from .hw4 import (
    CORROBORATED_CONFIDENCE,
    DOUBT_CONFIDENCE,
    SOURCE_CONFIDENCE,
    CodeCell,
    HW4Grader,
    strip_comments,
)

# "### 1.3 Load the restaurants data" -> "1.3".
SECTION_RE = re.compile(r"^\s*#{1,6}\s*(?:\*\*)?\s*(\d+\.\d+)\b", re.M)
# The same heading with its title: ("1.3", "Load the restaurants data").
HEADING_RE = re.compile(r"^\s*#{1,6}\s*(?:\*\*)?\s*(\d+\.\d+)\b[ \t.:)*-]*(.*)$", re.M)

# A sentence of the 1.6 answer printed by code rather than typed in markdown.
PRINTED_ANSWER_RE = re.compile(
    r"(?i)\b(?:correlat|associat|relationship|no clear|weak|strong|moderate|trend)\w*"
)


# A comment block that answers 1.6 rather than describing the code: it names a
# relationship and says which way it goes.
COMMENT_FINDING_RE = re.compile(
    r"(?i)\b(?:positive|negative|weak|strong|moderate|no clear|little|increas|decreas|"
    r"higher|lower|rises?|falls?)\w*"
)


def _normalise(text: str) -> str:
    return " ".join((text or "").split())


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


@register
class HW5Grader(HW4Grader):
    assignment_id = "hw5"
    # How the template numbers its steps, for feedback ("no 1.x headings").
    heading_label = "1.x"

    # -- which step each cell belongs to ----------------------------------
    def layout(self, ctx: GradingContext) -> dict[str, Any]:
        """Code-cell numbers and the student's own markdown, by ``1.x`` heading.

        Lines copied from the template's markdown are left out of ``markdown``,
        so only what the student wrote — the answer to 1.6's question, in a new
        cell or typed into the template's own — is kept.
        """
        cached = ctx.cache.get("hw5_layout")
        if cached is not None:
            return cached
        template_lines: set[str] = set()
        # A heading's title -> the template's number for it, so a student who
        # renumbers ("### 1.5 Make a plot of ...", having dropped the template's
        # 1.5) is still graded under the step the title names.
        template_titles: dict[str, str] = {}
        template = self.template_path()
        if template is not None and template.is_file():
            try:
                for cell in nbformat.read(str(template), as_version=4).cells:
                    if cell.get("cell_type") == "markdown":
                        source = cell.get("source") or ""
                        template_lines |= {_normalise(line) for line in source.splitlines()}
                        for number, title in HEADING_RE.findall(source):
                            if _title_key(title):
                                template_titles[_title_key(title)] = number
            except Exception:
                pass
        renumbered: dict[str, str] = {}
        code_cells: dict[str, list[int]] = {}
        markdown: dict[str, list[str]] = {}
        try:
            notebook = nbformat.read(str(ctx.analysis.path), as_version=4)
            cells = notebook.cells
        except Exception:
            cells = []
        section = ""
        number = 0
        for cell in cells:
            source = cell.get("source") or ""
            if cell.get("cell_type") == "markdown":
                headings = HEADING_RE.findall(source)
                if headings:
                    written, title = headings[-1]
                    section = template_titles.get(_title_key(title), written)
                    if section != written:
                        renumbered[written] = section
                own = "\n".join(
                    line for line in source.splitlines()
                    if _normalise(line) and _normalise(line) not in template_lines
                    and not SECTION_RE.match(line)
                )
                if own:
                    markdown.setdefault(section, []).append(own)
            elif cell.get("cell_type") == "code":
                number += 1
                code_cells.setdefault(section, []).append(number)
        cached = {"code": code_cells, "markdown": markdown,
                  "has_headings": any(key for key in code_cells),
                  "renumbered": renumbered}
        ctx.cache["hw5_layout"] = cached
        return cached

    def section_cells(
        self, ctx: GradingContext, section: str
    ) -> tuple[list[CodeCell], str]:
        """The student's code under a heading, and a note when that failed.

        A notebook whose headings were all deleted is graded on all its code. A
        step with no code under its heading earns nothing from code written for
        other steps — the 1.5 merge must not count as 1.2's — but the note sends
        it to a person, in case the step was done somewhere else.
        """
        cells = self.code(ctx).cells
        layout = self.layout(ctx)
        numbers = set(layout["code"].get(section, []))
        mine = [c for c in cells if c.number in numbers and c.student.strip()]
        if mine:
            return mine, ""
        if not layout["has_headings"]:
            return list(cells), (
                f"The notebook has no {self.heading_label} headings, so all its code was read."
            )
        return [], (
            f"There is no code under the {section} heading; if the step was done "
            "elsewhere in the notebook, please grade it by hand."
        )

    def section_steps(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        """A step graded on the code under its heading, backed by the saved run."""
        section = str(item.config.get("section", ""))
        cells, placement = self.section_cells(ctx, section)
        requirements = item.config.get("requirements") or []
        deductions, met = self.run_requirements(requirements, self.code(ctx).text(cells))
        deductions, moved = self._found_elsewhere(ctx, requirements, deductions, cells)
        met += moved
        confidence, note = self.run_state(ctx, cells)
        notes = [n for n in (placement, note, self._renumber_note(ctx, section)) if n]
        if moved:
            notes.append(
                "Found outside the " + section + " cells: " + "; ".join(moved) + "."
            )
        if placement:
            confidence = min(confidence, DOUBT_CONFIDENCE)
        evidence: dict[str, Any] = {
            "graded_from": "the submitted notebook's code (not executed)",
            "section": section,
            "requirements_met": met,
            "requirements_missing": [why for _, why in deductions],
            "cells": [cell.number for cell in cells][:8],
            "code": "\n\n".join(cell.student for cell in cells)[:1500],
        }
        if notes:
            evidence["notes"] = notes
        return self.scored(
            item, deductions, evidence, confidence,
            f"All {len(met)} parts of step {section} are in the notebook.", notes,
        )

    def _found_elsewhere(
        self,
        ctx: GradingContext,
        requirements: list[dict[str, Any]],
        deductions: list[tuple[float, str]],
        cells: list[CodeCell],
    ) -> tuple[list[tuple[float, str]], list[str]]:
        """Requirements met outside the step's own cells, where the rubric allows it.

        ``elsewhere_any`` searches the whole notebook and ``earlier_any`` the
        cells before the step — for clean-up that is often done a cell early or
        late (negatives dropped in 1.2's cell, reprojecting at the end of 1.3).
        The patterns are narrower than the step's own, so a ``> 0`` about review
        counts does not pass as removing the negative incomes.
        """
        by_label = {str(r.get("label", "requirement")): r for r in requirements}
        all_cells = self.code(ctx).cells
        first = min((c.number for c in cells), default=None)
        kept: list[tuple[float, str]] = []
        moved: list[str] = []
        for points, label in deductions:
            requirement = by_label.get(label) or {}
            elsewhere = self.code(ctx).text(all_cells)
            earlier = self.code(ctx).text(
                [c for c in all_cells if first is not None and c.number < first]
            )
            if any(re.search(p, elsewhere) for p in requirement.get("elsewhere_any") or []) \
                    or any(re.search(p, earlier) for p in requirement.get("earlier_any") or []):
                moved.append(label)
            else:
                kept.append((points, label))
        return kept, moved

    def _renumber_note(self, ctx: GradingContext, section: str) -> str:
        renumbered = self.layout(ctx).get("renumbered") or {}
        wrong = [number for number, meant in renumbered.items() if meant == section]
        if not wrong:
            return ""
        return (
            f"The heading for this step is numbered {wrong[0]} in the notebook; it was "
            f"graded as {section} from its title."
        )

    def _corroborate_count(
        self, result: RubricItemResult, ctx: GradingContext, item: RubricItem, what: str
    ) -> RubricItemResult:
        """Check the count the student's run showed against the expected range.

        Inside the range raises confidence. Outside it sends the item to a
        person — never a deduction, since the student's data may differ.
        """
        low, high = item.config.get("count_range") or item.config.get("tract_count_range")
        cells, _ = self.section_cells(ctx, str(item.config.get("section", "")))
        counts = self._shown_counts(ctx, cells)
        in_range = [n for n in counts if low <= n <= high]
        result.evidence[f"{what}_counts_shown"] = counts[:10]
        result.evidence[f"expected_{what}"] = f"{low:,}-{high:,}"
        if in_range:
            if result.confidence >= DOUBT_CONFIDENCE:
                result.confidence = max(result.confidence, CORROBORATED_CONFIDENCE)
            result.feedback += f" The saved run shows {in_range[0]:,} {what}."
        elif counts:
            result.confidence = min(result.confidence, DOUBT_CONFIDENCE)
            result.feedback += (
                f" The saved run shows {counts[0]:,} {what}, outside the expected "
                f"{low:,}-{high:,}; please check this step."
            )
        return result

    def _shown_counts(self, ctx: GradingContext, cells: list[CodeCell]) -> list[int]:
        """Row counts these cells' saved output shows.

        Only what is a count — a table's "N rows", a shape, or a cell whose whole
        output is one integer (``len(df)``) — never every number in a printed
        table, where incomes and tract codes would read as counts.
        """
        wanted = {cell.number for cell in cells}
        counts: list[int] = []
        for answer in self.answers(ctx).cells:
            if answer.code_cell not in wanted or answer.errored:
                continue
            values = list(answer.row_counts) + [rows for rows, _ in answer.shapes]
            if re.fullmatch(r"\s*\d[\d,]*\s*", answer.text or ""):
                values.append(int(answer.text.replace(",", "")))
            counts.extend(int(v) for v in values if v >= 10)
        return counts

    # =====================================================================
    # Part 1
    # =====================================================================
    check_census_tracts = section_steps
    check_spatial_join = section_steps

    def check_income_merge(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        """1.5, or 1.4's join when that already brought the income along.

        The rubric counts "a spatial join with tracts that already carry income".
        Students who merged income onto the tracts in 1.2 and joined those
        tracts in 1.4 often leave 1.5 empty ("done in the previous step"); that
        is the same result, so 1.4's join is graded here instead of nothing.
        """
        config = item.config
        section = str(config.get("section", "1.5"))
        cells, placement = self.section_cells(ctx, section)
        joined = config.get("joined_in_section")
        needs = config.get("joined_requires") or {}
        if cells or not placement or not joined:
            return self.section_steps(ctx, item)
        join_cells, _ = self.section_cells(ctx, str(joined))
        merge_cells, _ = self.section_cells(ctx, str(needs.get("income_merged_in", "")))
        join_text = self.code(ctx).text(join_cells)
        merge_text = self.code(ctx).text(merge_cells)
        if not (join_cells and merge_cells
                and re.search(str(needs.get("join", r"sjoin\(")), join_text)
                and re.search(str(needs.get("merge", r"merge\(")), merge_text)):
            return self.section_steps(ctx, item)
        kept, why = self._join_keeps_income(ctx, join_text)
        if kept is False:
            # The join selected the tracts' columns and left income out: the
            # restaurants never got it. Grade 1.5 as empty, for a person to see.
            result = self.section_steps(ctx, item)
            result.feedback += " " + why
            result.evidence["join_keeps_income"] = why
            return result
        deductions, met = self.run_requirements(config.get("requirements") or [], join_text)
        note = (
            f"There is no code under the {section} heading, but the {joined} spatial "
            f"join used the tracts that {needs.get('income_merged_in')} merged the "
            f"income into. {why}"
        )
        evidence = {
            "graded_from": "the submitted notebook's code (not executed)",
            "section": section,
            "graded_from_section": joined,
            "requirements_met": met,
            "requirements_missing": [why for _, why in deductions],
            "cells": [cell.number for cell in join_cells][:8],
            "code": join_text[:1500],
            "notes": [note],
        }
        confidence, run_note = self.run_state(ctx, join_cells)
        confidence = min(confidence, SOURCE_CONFIDENCE if kept else DOUBT_CONFIDENCE)
        evidence["join_keeps_income"] = why
        return self.scored(
            item, deductions, evidence, confidence,
            "The income was added to the restaurants by the spatial join.",
            [note] + ([run_note] if run_note else []),
        )

    def check_census_income(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        result = self.section_steps(ctx, item)
        source = "\n".join(c.code for c in self.code(ctx).cells)
        philadelphia = any(
            re.search(p, source) for p in item.config.get("philadelphia_patterns") or []
        )
        result.evidence["philadelphia"] = philadelphia
        if not philadelphia:
            # The template lets students choose a county, but the restaurants
            # are all in Philadelphia, so another county joins to almost none.
            result.feedback += (
                " The query does not name Philadelphia (county 101); the Yelp "
                "restaurants are all in Philadelphia, so please check the county."
            )
            result.confidence = min(result.confidence, DOUBT_CONFIDENCE)
            return result
        return self._corroborate_count(result, ctx, item, "tracts")

    def check_restaurants(self, ctx: GradingContext, item: RubricItem) -> RubricItemResult:
        """The steps, latitude passed as x, and whether the 8 GB dump is read."""
        config = item.config
        result = self.section_steps(ctx, item)
        cells, _ = self.section_cells(ctx, str(config.get("section", "")))
        swapped = self._swapped_coordinates(
            cells, config.get("x_column", "longitude"), config.get("y_column", "latitude")
        )
        if swapped:
            penalty = float(config.get("swapped_coordinates_penalty", 2))
            score = max(result.automatic_score - penalty, 0.0)
            result.evidence["swapped_coordinates"] = swapped
            note = (
                f"Latitude is passed as x: `{swapped}`. points_from_xy takes longitude "
                f"as x and latitude as y (-{penalty:g})."
            )
            result = self.result(
                item, score, STATUS_PARTIAL if score > 0 else STATUS_FAIL,
                result.confidence,
                note if result.status == STATUS_PASS else f"{result.feedback} {note}",
                result.evidence,
            )

        full_dump = sorted({
            match.group(0)
            for cell in self.code(ctx).cells
            for pattern in config.get("full_dataset_patterns") or []
            for match in [re.search(pattern, strip_comments(cell.source))]
            if match
        })
        if full_dump:
            result.evidence["reads_full_yelp_dataset"] = full_dump
            result.feedback += (
                " The notebook reads the full Yelp dataset ("
                + ", ".join(full_dump)
                + ") rather than the provided restaurants_philly.json.gz; that is not "
                "penalised, but it is 8 GB and the grader does not open it."
            )
        return self._corroborate_count(result, ctx, item, "restaurants")

    # -- 1.6 ----------------------------------------------------------------
    def check_stars_income_plot(
        self, ctx: GradingContext, item: RubricItem
    ) -> RubricItemResult:
        config = item.config
        section = str(config.get("section", "1.6"))
        cells, placement = self.section_cells(ctx, section)
        plot_cells = [
            c for c in cells
            if any(re.search(p, c.student) for p in config.get("plot_any") or [])
        ]
        text = "\n".join(c.student for c in plot_cells)
        deductions: list[tuple[float, str]] = []

        if not plot_cells:
            deductions.append((float(config.get("plot_points", 3))
                               + float(config.get("seaborn_points", 1)),
                               "a line plot of average income by star rating"))
        elif not any(re.search(p, text) for p in config.get("seaborn_any") or []):
            deductions.append((float(config.get("seaborn_points", 1)),
                               "the plot drawn with seaborn.lineplot"))
        if not any(re.search(p, text) for p in config.get("stars_x") or []):
            deductions.append((float(config.get("stars_x_points", 2)), "stars on the x axis"))
        # y must be the income column 1.1 produced. A column the grader cannot
        # place (a rename through `.columns = [...]`) goes to a person instead.
        y_column = re.search(r"\by\s*=\s*[\"'](\w+)[\"']", text) or re.search(
            r"groupby\(\s*[\"']stars[\"']\s*\)\s*\[\s*[\"'](\w+)[\"']", text
        )
        income_columns = self._income_columns(ctx, config)
        y_name = y_column.group(1) if y_column else ""
        unplaced_y = ""
        if not y_name or y_name == "stars":
            deductions.append((float(config.get("income_y_points", 2)),
                               "median household income on the y axis"))
        elif y_name not in income_columns:
            unplaced_y = (
                f"The y axis is `{y_name}`, which is not the income column from 1.1 "
                f"({', '.join(sorted(income_columns))}); please check it is income."
            )

        rendered = []
        for cell in plot_cells:
            answer = self.answer_cell(ctx, cell.number)
            if answer is not None and answer.images and not answer.errored:
                rendered.append(cell.number)
        if not rendered:
            deductions.append((float(config.get("rendered_points", 4)),
                               "the rendered plot in the submitted notebook's output"))

        labels = chartlib.aesthetic_signals(text) if text else {}
        labelled = [k for k in ("title", "x_label", "y_label") if labels.get(k)]
        if len(labelled) < 2:
            deductions.append((float(config.get("labels_points", 1)),
                               "a title and axis labels on the figure"))

        min_words = int(config.get("answer_min_words", 12))
        pattern = str(config.get("answer_pattern", "income"))
        written = [
            text_ for text_ in self.layout(ctx)["markdown"].get(section, [])
            if len(text_.split()) >= min_words and re.search(pattern, text_)
        ]
        if not written:
            written = self._printed_answer(ctx, cells, min_words)
        comment_note = ""
        if not written:
            written = self._comment_answer(cells, min_words)
            if written:
                comment_note = (
                    "The answer to the question is written as a code comment in the "
                    "plot cell rather than in a markdown cell."
                )
        if not written:
            deductions.append((float(config.get("answer_points", 2)),
                               "a written answer on whether ratings and income are correlated"))

        evidence = {
            "graded_from": "the submitted notebook (not executed)",
            "plot_cells": [c.number for c in plot_cells],
            "rendered_in_cells": rendered,
            "labels": labels,
            "code": text[:1200],
            "written_answer": written[-1][:800] if written else "",
            "y_column": y_name,
            "income_columns": sorted(income_columns),
        }
        notes = [n for n in (placement, unplaced_y) if n]
        confidence = CORROBORATED_CONFIDENCE if rendered else 0.85
        if notes:
            confidence = min(confidence, DOUBT_CONFIDENCE)
        renumbered = self._renumber_note(ctx, section)
        if renumbered:
            notes.append(renumbered)
        if comment_note:
            notes.append(comment_note)
        return self.scored(
            item, deductions, evidence, confidence,
            f"The line plot of income by stars is drawn in code cell "
            f"{rendered[0] if rendered else '?'}, labelled, and the question is answered.",
            notes,
        )

    def _join_keeps_income(self, ctx: GradingContext, join_text: str) -> tuple[bool | None, str]:
        """Did the spatial join carry the income column onto the restaurants?

        True when a column list in the join names income, or when the joined
        frame is later used with an income column. False when the join selects
        columns and none is income (``tracts[["GEOID", "geometry"]]``). None
        when the code cannot tell — credited, but sent to a person.
        """
        plot_config = next(
            (i.config for i in self.rubric.items if i.id == "stars_income_plot"), {}
        )
        income = self._income_columns(ctx, plot_config)
        source = "\n".join(cell.student for cell in self.code(ctx).cells)
        lists = {
            name: re.findall(r"[\"'](\w+)[\"']", body)
            for name, body in re.findall(r"(\w+)\s*=\s*\[([^\]]*)\]", source)
        }
        selected: list[list[str]] = [
            re.findall(r"[\"'](\w+)[\"']", body)
            for body in re.findall(r"\w+\s*\[\s*\[([^\]]*)\]\s*\]", join_text)
        ]
        selected += [
            lists[name] for name in re.findall(r"\w+\s*\[\s*(\w+)\s*\]", join_text)
            if name in lists
        ]
        if any(set(columns) & income for columns in selected):
            return True, "The join's column list keeps the income column."
        if selected:
            return False, (
                "The 1.4 join selects the tracts' columns without the income column, "
                "so the restaurants do not carry it."
            )
        results = re.findall(r"(\w+)\s*=\s*(?:\w+\.)?sjoin\(", join_text)
        later = [
            line for line in source.splitlines()
            if any(re.search(rf"\b{re.escape(r)}\b", line) for r in results)
            and any(re.search(rf"[\"']{re.escape(c)}[\"']", line) for c in income)
        ]
        if later:
            return True, "The joined frame is used with the income column afterwards."
        return None, "Please check that the joined frame carries the income column."

    def _printed_answer(
        self, ctx: GradingContext, cells: list[CodeCell], min_words: int
    ) -> list[str]:
        """The answer when the student's code printed it (``print`` or Markdown).

        Only printed text and rendered Markdown are read — never a table's
        text/plain, where column names alone would pass for an answer. And it
        must say something about the relationship, not just give the number.
        """
        outputs = self.raw_outputs(ctx)
        found: list[str] = []
        for cell in cells:
            pieces: list[str] = []
            for output in outputs.get(cell.number, []):
                if output.get("output_type") == "stream":
                    pieces.append(str(output.get("text") or ""))
                data = output.get("data") or {}
                if "text/markdown" in data:
                    pieces.append(str(data["text/markdown"]))
            text = " ".join(pieces)
            prose = [
                line for line in text.splitlines()
                if PRINTED_ANSWER_RE.search(line) and len(re.findall(r"[A-Za-z]{2,}", line)) >= 4
            ]
            joined = " ".join(prose)
            if prose and len(joined.split()) >= min_words:
                found.append(joined)
        return found

    def _comment_answer(self, cells: list[CodeCell], min_words: int) -> list[str]:
        """The answer when it was typed as ``#`` comments in a 1.6 code cell.

        Comments are stripped from the code the rest of the grader reads, so
        they are read here from the raw source, a block of consecutive comment
        lines at a time. A block counts only when it reads as a finding — it
        names the relationship and its direction — so a comment that describes
        the plotting code does not pass for an answer.
        """
        found: list[str] = []
        for cell in cells:
            block: list[str] = []
            for line in (cell.source or "").splitlines() + [""]:
                stripped = line.strip()
                if stripped.startswith("#"):
                    block.append(stripped.lstrip("#").strip())
                    continue
                text = " ".join(part for part in block if part)
                block = []
                if (len(text.split()) >= min_words and PRINTED_ANSWER_RE.search(text)
                        and COMMENT_FINDING_RE.search(text)):
                    found.append(text)
        return found

    def _income_columns(self, ctx: GradingContext, config: dict[str, Any]) -> set[str]:
        """The names the income column goes by: the ACS code and what it was renamed to."""
        source = "\n".join(cell.code for cell in self.code(ctx).cells)
        variable = str(config.get("income_variable", "B19013_001E"))
        names = {variable}
        names |= set(re.findall(
            rf"[\"']{re.escape(variable)}[\"']\s*:\s*[\"'](\w+)[\"']", source
        ))
        names |= {
            name for name in re.findall(r"[\"'](\w+)[\"']", source)
            if re.search(str(config.get("income_name_pattern", r"(?i)income")), name)
        }
        return names
