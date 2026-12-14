"""Assignment 5: graded without running the notebook or opening its data.

Two properties the design rests on. **Grading never reaches the network** —
the notebooks query the Census API and download TIGER tracts. And **grading
never opens a data file** — the restaurants come from the Yelp Dataset
Challenge, 8 GB in full, and loading it once per student would take minutes
and run the grading machine out of memory. So the demo submissions are graded
with notebook execution, subprocesses, sockets and every pandas/geopandas
reader wired to fail. The rest pin the grades the demo submissions earn.
"""

from __future__ import annotations

import importlib.util
import socket
import subprocess
from pathlib import Path

import pytest

from grader.executor import MODE_DOCKER, MODE_LOCAL, MODE_NOT_EXECUTED
from grader.models import STATUS_PASS
from grader.rubric import load_rubric
from grader.service import GraderSettings, GradingService

from conftest import ROOT

RUBRIC = ROOT / "rubrics" / "hw5.yaml"
PART1 = {
    "census_income", "census_tracts", "restaurants", "spatial_join",
    "income_merge", "stars_income_plot",
}


def _builder():
    spec = importlib.util.spec_from_file_location(
        "make_hw5_submissions", ROOT / "examples" / "make_hw5_submissions.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def submissions(tmp_path_factory) -> Path:
    return _builder().build_submissions(tmp_path_factory.mktemp("hw5") / "submissions")


def _tripwire(monkeypatch) -> None:
    """Every way grading could run the notebook, go online or load the data."""
    import pandas

    def forbidden(what):
        def fail(*args, **kwargs):
            raise AssertionError(f"Assignment 5 grading must not {what}: {args[:1]}")
        return fail

    monkeypatch.setattr("grader.service.execute_submission", forbidden("execute a notebook"))
    monkeypatch.setattr("grader.executor.execute_submission", forbidden("execute a notebook"))
    monkeypatch.setattr(socket.socket, "connect", forbidden("open a connection"))
    monkeypatch.setattr(socket, "create_connection", forbidden("open a connection"))
    monkeypatch.setattr(subprocess, "run", forbidden("start a process"))
    monkeypatch.setattr(subprocess, "Popen", forbidden("start a process"))
    for reader in ("read_json", "read_csv", "read_parquet"):
        monkeypatch.setattr(pandas, reader, forbidden("read a data file"))
    # The grader's own install has no geopandas (only the sandbox image does),
    # which already keeps it from reading a shapefile; trip it where it exists.
    try:
        import geopandas
    except ImportError:
        return
    monkeypatch.setattr(geopandas, "read_file", forbidden("read a data file"))


def _grade(submissions, root, mode):
    service = GradingService.from_rubric_path(RUBRIC, GraderSettings(execution_mode=mode))
    loaded = service.load_submissions(submissions)
    session = service.new_session(loaded.source)
    session.root = root / session.session_id
    return service.run(loaded.candidates, session=session, workdir_root=root / "work")


@pytest.fixture(scope="module")
def graded(submissions, tmp_path_factory):
    patcher = pytest.MonkeyPatch()
    try:
        _tripwire(patcher)
        session = _grade(submissions, tmp_path_factory.mktemp("graded"), MODE_DOCKER)
    finally:
        patcher.undo()
    return session


def _items(session, student):
    return {item.rubric_id: item for item in session.results[student].items}


# ---------------------------------------------------------------------------
# The rubric
# ---------------------------------------------------------------------------

def test_rubric_forbids_execution_and_splits_90_10():
    rubric = load_rubric(RUBRIC)
    assert rubric.never_executes
    assert rubric.total_points == 100
    points = {item.id: item.points for item in rubric.items}
    assert points["notebook_execution"] == 10
    assert sum(points[i] for i in PART1) == 90
    assert set(points) == PART1 | {"notebook_execution"}


# ---------------------------------------------------------------------------
# Never a live request, never a data file
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [MODE_LOCAL, MODE_DOCKER])
def test_grading_runs_nothing_and_reads_no_data(submissions, tmp_path, monkeypatch, mode):
    _tripwire(monkeypatch)
    session = _grade(submissions, tmp_path, mode)

    assert len(session.results) == 4
    for result in session.results.values():
        assert result.status == "graded", result.error
        assert result.execution.attempted is False
        assert result.execution.mode == MODE_NOT_EXECUTED
        assert not any(i.evidence.get("grader_error") for i in result.items)


# ---------------------------------------------------------------------------
# The grades the demo submissions earn
# ---------------------------------------------------------------------------

def test_a_complete_submission_earns_full_marks_without_review(graded):
    result = graded.results["student_complete"]
    assert result.total_score == 100
    assert not result.needs_review, result.review_reasons
    assert all(item.status == STATUS_PASS for item in result.items)
    items = _items(graded, "student_complete")
    assert "388 tracts" in items["census_income"].feedback
    assert "7,350 restaurants" in items["restaurants"].feedback


def test_the_usual_mistakes_are_named(graded):
    items = _items(graded, "student_mistakes")
    assert "negative placeholder" in items["census_income"].feedback
    assert items["census_income"].automatic_score == 17
    assert "merged with the income data" in items["census_tracts"].feedback
    restaurants = items["restaurants"]
    assert "Latitude is passed as x" in restaurants.feedback
    assert restaurants.automatic_score == 13
    plot = items["stars_income_plot"]
    assert "written answer" in plot.feedback and "title and axis labels" in plot.feedback
    assert graded.results["student_mistakes"].needs_review


def test_reading_the_full_yelp_dump_is_named_not_penalised(graded):
    restaurants = _items(graded, "student_mistakes")["restaurants"]
    assert "full Yelp dataset" in restaurants.feedback
    assert restaurants.evidence["reads_full_yelp_dataset"]
    clean = _items(graded, "student_complete")["restaurants"]
    assert "reads_full_yelp_dataset" not in clean.evidence


def test_a_step_is_graded_on_the_code_under_its_own_heading(graded):
    """The crashed notebook merges in 1.2 but never reaches 1.5."""
    items = _items(graded, "student_crashed")
    assert items["census_tracts"].automatic_score == 15
    merge = items["income_merge"]
    assert merge.automatic_score == 0
    assert "no code under the 1.5 heading" in merge.feedback
    assert merge.confidence < 0.8


def test_a_crash_partway_is_flagged(graded):
    items = _items(graded, "student_crashed")
    restaurants = items["restaurants"]
    assert "ValueError" in restaurants.feedback
    assert restaurants.confidence < 0.8
    assert items["stars_income_plot"].automatic_score == 0


def test_the_untouched_template_earns_almost_nothing(graded):
    result = graded.results["student_template"]
    assert result.total_score <= 5
    assert all(
        item.automatic_score == 0 for item in result.items
        if item.rubric_id != "notebook_execution"
    )
    assert result.needs_review


def test_an_answer_typed_into_the_template_cell_counts(submissions, tmp_path):
    import nbformat

    builder = _builder()
    nb = builder.good_notebook()
    nb.cells.pop()  # the separate answer cell
    question = next(
        c for c in nb.cells if c.cell_type == "markdown" and "### 1.6" in c.source
    )
    question.source += "\n\n" + builder.GOOD_ANSWER
    folder = tmp_path / "subs" / "student_inline"
    folder.mkdir(parents=True)
    nbformat.write(nb, str(folder / "assignment-5.ipynb"))
    session = _grade(tmp_path / "subs", tmp_path, MODE_LOCAL)
    plot = _items(session, "student_inline")["stars_income_plot"]
    assert plot.automatic_score == 15, plot.feedback


# ---------------------------------------------------------------------------
# Review fixes: what must not pass unreviewed
# ---------------------------------------------------------------------------

def _grade_variant(tmp_path, edit):
    """Grade the complete demo notebook after ``edit(nb)`` changes it."""
    import nbformat

    nb = _builder().good_notebook()
    edit(nb)
    folder = tmp_path / "subs" / "student_variant"
    folder.mkdir(parents=True)
    nbformat.write(nb, str(folder / "assignment-5.ipynb"))
    session = _grade(tmp_path / "subs", tmp_path, MODE_LOCAL)
    return _items(session, "student_variant")


def _replace(nb, old, new):
    cell = next(c for c in nb.cells if c.cell_type == "code" and old in c.source)
    cell.source = cell.source.replace(old, new)
    return cell


def test_an_out_of_range_count_goes_to_a_person_without_a_deduction(tmp_path):
    def edit(nb):
        _replace(nb, "len(restaurants)", "len(restaurants)").outputs[0]["data"]["text/plain"] = "50"

    restaurants = _grade_variant(tmp_path, edit)["restaurants"]
    assert restaurants.automatic_score == 15
    assert restaurants.confidence < 0.8
    assert "outside the expected" in restaurants.feedback


@pytest.mark.parametrize("filter_line", [
    'income = income.loc[income["B19013_001E"] < 0]\n',
    'missing = -666666666\n',
])
def test_keeping_the_negative_incomes_is_not_removing_them(tmp_path, filter_line):
    def edit(nb):
        _replace(nb, 'income = income.loc[income["B19013_001E"] > 0]\n', filter_line)

    income = _grade_variant(tmp_path, edit)["census_income"]
    assert "negative placeholder" in income.feedback
    assert income.automatic_score == 17


@pytest.mark.parametrize("filter_line", [
    'income = income.loc[~(income["B19013_001E"] < 0)]\n',
    'income = income.loc[income["B19013_001E"] != -666666666]\n',
])
def test_the_ways_of_excluding_negative_incomes_count(tmp_path, filter_line):
    def edit(nb):
        _replace(nb, 'income = income.loc[income["B19013_001E"] > 0]\n', filter_line)

    assert _grade_variant(tmp_path, edit)["census_income"].automatic_score == 20


def test_a_plot_of_something_other_than_income_goes_to_a_person(tmp_path):
    def edit(nb):
        _replace(nb, 'y="median_income"', 'y="latitude"')

    plot = _grade_variant(tmp_path, edit)["stars_income_plot"]
    assert plot.confidence < 0.8
    assert "`latitude`" in plot.feedback
    assert plot.evidence["y_column"] == "latitude"


# ---------------------------------------------------------------------------
# Calibration on the real class (HW5, Nov 2026): false negatives
# ---------------------------------------------------------------------------

GOOD_FILTER = 'income = income.loc[income["B19013_001E"] > 0]\n'
GOOD_RENAME = 'income = income.rename(columns={"B19013_001E": "median_income"})\n'


def _code_cell(nb, text):
    return next(c for c in nb.cells if c.cell_type == "code" and text in c.source)


def test_ge_zero_and_a_new_income_column_count(tmp_path):
    def edit(nb):
        _replace(nb, GOOD_FILTER + GOOD_RENAME,
                 'income["median_income"] = income["B19013_001E"]\n'
                 'income = income.loc[income["median_income"].ge(0)]\n')

    income = _grade_variant(tmp_path, edit)["census_income"]
    assert income.automatic_score == 20, income.feedback


def test_negatives_dropped_in_the_next_cell_count(tmp_path):
    def edit(nb):
        _replace(nb, GOOD_FILTER, "")
        _replace(nb, "tracts.head()", 'tracts = tracts.loc[tracts["median_income"] >= 0]\ntracts.head()')

    income = _grade_variant(tmp_path, edit)["census_income"]
    assert income.automatic_score == 20, income.feedback
    assert "Found outside the 1.1 cells" in income.feedback


def test_an_unrelated_positive_filter_elsewhere_does_not_count(tmp_path):
    def edit(nb):
        _replace(nb, GOOD_FILTER, "")
        _replace(nb, "len(restaurants)",
                 'restaurants = restaurants.loc[restaurants["review_count"] > 0]\nlen(restaurants)')

    income = _grade_variant(tmp_path, edit)["census_income"]
    assert income.automatic_score == 17


def test_pygris_tracts_under_an_alias_count(tmp_path):
    def edit(nb):
        _replace(nb, 'import pygris\n\ntracts = pygris.tracts(',
                 'from pygris import tracts as download_tracts\n\ntracts = download_tracts(')

    assert _grade_variant(tmp_path, edit)["census_tracts"].automatic_score == 15


def test_reprojecting_at_the_end_of_1_3_counts_for_1_4(tmp_path):
    def edit(nb):
        _replace(nb, "restaurants = restaurants.to_crs(tracts.crs)\n", "")
        _replace(nb, "len(restaurants)", "restaurants = restaurants.to_crs(tracts.crs)\nlen(restaurants)")

    join = _grade_variant(tmp_path, edit)["spatial_join"]
    assert join.automatic_score == 15, join.feedback


DEMO_JOIN = 'tracts[["GEOID", "geometry"]]'
INCOME_JOIN = 'tracts[["GEOID", "median_income", "geometry"]]'


def _empty_1_5(nb):
    cell = _code_cell(nb, "restaurants_income = joined.merge")
    cell.source = "# done in the previous step"
    cell.outputs = []


def test_an_empty_1_5_after_a_join_that_drops_income_earns_nothing(tmp_path):
    """The demo joins only GEOID and geometry: income never reaches the restaurants."""
    merge = _grade_variant(tmp_path, _empty_1_5)["income_merge"]
    assert merge.automatic_score == 0, merge.feedback
    assert "without the income column" in merge.feedback
    assert merge.confidence < 0.8


def test_an_empty_1_5_after_a_join_that_keeps_income_counts(tmp_path):
    def edit(nb):
        _empty_1_5(nb)
        _replace(nb, DEMO_JOIN, INCOME_JOIN)

    merge = _grade_variant(tmp_path, edit)["income_merge"]
    assert merge.automatic_score == 10, merge.feedback
    assert "1.4 spatial join" in merge.feedback
    assert merge.confidence >= 0.8


def test_an_empty_1_5_after_joining_the_whole_frame_counts_when_income_is_used(tmp_path):
    def edit(nb):
        _empty_1_5(nb)
        _replace(nb, DEMO_JOIN, "tracts")
        _replace(nb, "data=restaurants_income", "data=joined")

    merge = _grade_variant(tmp_path, edit)["income_merge"]
    assert merge.automatic_score == 10, merge.feedback
    assert merge.confidence >= 0.8


def test_an_empty_1_5_after_joining_the_whole_frame_goes_to_a_person_otherwise(tmp_path):
    def edit(nb):
        _empty_1_5(nb)
        _replace(nb, DEMO_JOIN, "tracts")

    merge = _grade_variant(tmp_path, edit)["income_merge"]
    assert merge.automatic_score == 10, merge.feedback
    assert merge.confidence < 0.8
    assert "Please check" in merge.feedback


def test_a_renumbered_heading_is_graded_by_its_title(tmp_path):
    def edit(nb):
        heading = next(c for c in nb.cells if c.cell_type == "markdown" and "### 1.5" in c.source)
        index = nb.cells.index(heading)
        del nb.cells[index:index + 2]  # the 1.5 heading and its code cell
        plot = next(c for c in nb.cells if c.cell_type == "markdown" and "### 1.6" in c.source)
        plot.source = plot.source.replace("### 1.6", "### 1.5")
        _replace(nb, DEMO_JOIN, INCOME_JOIN)

    items = _grade_variant(tmp_path, edit)
    assert items["stars_income_plot"].automatic_score == 15, items["stars_income_plot"].feedback
    assert "numbered 1.5" in items["stars_income_plot"].feedback
    assert items["income_merge"].automatic_score == 10, items["income_merge"].feedback


def _printed_answer(nb, text):
    nb.cells.pop()  # the markdown answer cell
    plot = _code_cell(nb, "sns.lineplot")
    plot.outputs.append(nbformat_stream(text))


def nbformat_stream(text):
    import nbformat
    return nbformat.v4.new_output("stream", name="stdout", text=text)


def test_an_answer_printed_by_code_counts(tmp_path):
    def edit(nb):
        _printed_answer(nb, "Pearson correlation: 0.107\n"
                            "There is a weak positive linear association in this sample.\n"
                            "This association does not show that income causes ratings.\n")

    plot = _grade_variant(tmp_path, edit)["stars_income_plot"]
    assert plot.automatic_score == 15, plot.feedback


def test_a_printed_coefficient_alone_is_not_an_answer(tmp_path):
    def edit(nb):
        _printed_answer(nb, "Correlation coefficient: 0.108\n")

    plot = _grade_variant(tmp_path, edit)["stars_income_plot"]
    assert plot.automatic_score == 13
    assert "written answer" in plot.feedback


def _silent_cells(nb, keep_counts):
    for cell in nb.cells:
        if cell.cell_type == "code" and "lineplot" not in cell.source:
            cell.outputs = []
            if not keep_counts:
                cell.execution_count = None


def test_cells_that_ran_without_printing_count_as_run(tmp_path):
    execution = _grade_variant(tmp_path, lambda nb: _silent_cells(nb, True))["notebook_execution"]
    assert execution.automatic_score == 10, execution.feedback


def test_unnumbered_silent_cells_still_look_partly_run(tmp_path):
    execution = _grade_variant(tmp_path, lambda nb: _silent_cells(nb, False))["notebook_execution"]
    assert execution.automatic_score == 7


def test_a_truncated_notebook_is_named_not_graded_as_empty(tmp_path):
    import nbformat

    folder = tmp_path / "subs" / "student_cut"
    folder.mkdir(parents=True)
    text = nbformat.writes(_builder().good_notebook())
    (folder / "assignment-5.ipynb").write_text(text[: len(text) // 2])
    result = _grade(tmp_path / "subs", tmp_path, MODE_LOCAL).results["student_cut"]
    assert result.total_score == 0
    assert result.needs_review
    assert all("truncated or corrupt" in item.feedback for item in result.items)


# ---------------------------------------------------------------------------
# Calibration, Dec 2026: the 1.1 query under the 1.2 heading, and an answer
# typed as comments
# ---------------------------------------------------------------------------

IMPORTS_1_1 = "import cenpy\nimport pandas as pd\n\n"


def _move_query_to_1_2(nb):
    query = _code_cell(nb, "APIConnection")
    body = query.source.replace(IMPORTS_1_1, "")
    query.source = IMPORTS_1_1.strip()
    query.outputs = []
    tracts = _code_cell(nb, "pygris.tracts(")
    tracts.source = body + "\n\n" + tracts.source


def test_the_1_1_query_written_under_the_1_2_heading_counts(tmp_path):
    income = _grade_variant(tmp_path, _move_query_to_1_2)["census_income"]
    assert income.automatic_score == 20, income.feedback
    assert "Found outside the 1.1 cells" in income.feedback


def test_pygris_code_elsewhere_does_not_pass_for_the_1_1_query(tmp_path):
    """`pygris.tracts(county=..., year=2021)` names a county, tracts and 2021."""
    def edit(nb):
        query = _code_cell(nb, "APIConnection")
        query.source = ""
        query.outputs = []

    income = _grade_variant(tmp_path, edit)["census_income"]
    missing = income.evidence["requirements_missing"]
    assert "the 2021 ACS 5-year data set is used" in missing
    assert "income is requested by tract for a county" in missing
    assert "the Census API is queried (cenpy, or the API directly)" in missing


def test_a_rename_split_over_lines_in_another_cell_counts(tmp_path):
    def edit(nb):
        _replace(nb, GOOD_RENAME, "")
        _replace(nb, "tracts.head()",
                 'tracts = tracts.rename(\n    columns={"B19013_001E": "median_income"}\n)\n'
                 "tracts.head()")

    income = _grade_variant(tmp_path, edit)["census_income"]
    assert income.automatic_score == 20, income.feedback


def _comment_in_plot(nb, comment):
    nb.cells.pop()  # the markdown answer cell
    plot = _code_cell(nb, "sns.lineplot")
    plot.source += "\n\n" + comment


def test_an_answer_written_as_comments_in_the_plot_cell_counts(tmp_path):
    def edit(nb):
        _comment_in_plot(nb, (
            "## There is a generally positive relationship between neighborhood income\n"
            "#  and restaurant star ratings: higher-rated restaurants sit in richer tracts,\n"
            "#  though the trend tapers off at 5 stars."
        ))

    plot = _grade_variant(tmp_path, edit)["stars_income_plot"]
    assert plot.automatic_score == 15, plot.feedback
    assert "code comment" in plot.feedback


def test_a_comment_describing_the_code_is_not_an_answer(tmp_path):
    def edit(nb):
        _comment_in_plot(nb, (
            "# Plot the average median household income for each star rating\n"
            "# with seaborn's lineplot, which draws a 95% interval around each mean."
        ))

    plot = _grade_variant(tmp_path, edit)["stars_income_plot"]
    assert plot.automatic_score == 13
    assert "written answer" in plot.feedback
