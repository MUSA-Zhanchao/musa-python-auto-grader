"""Assignment 6: graded without running the notebook or opening its data.

2.1 queries the CARTO API and 2.4 fits a GridSearchCV over a random forest, so
the demo submissions are graded with notebook execution, subprocesses, sockets
and every pandas/geopandas reader wired to fail. The rest pin the grades the
demo submissions earn, the three mistakes checked in code (too few
hyperparameters, ZIP code as a feature, the absolute percent error), and the
legitimate variants that must not cost a point.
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

RUBRIC = ROOT / "rubrics" / "hw6.yaml"
STEPS = {
    "opa_sales", "regions", "spatial_joins", "random_forest", "percent_error",
    "test_frame", "error_map", "qct_comparison",
}


def _builder():
    spec = importlib.util.spec_from_file_location(
        "make_hw6_submissions", ROOT / "examples" / "make_hw6_submissions.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def submissions(tmp_path_factory) -> Path:
    return _builder().build_submissions(tmp_path_factory.mktemp("hw6") / "submissions")


def _tripwire(monkeypatch) -> None:
    """Every way grading could run the notebook, go online or load the data."""
    import pandas

    def forbidden(what):
        def fail(*args, **kwargs):
            raise AssertionError(f"Assignment 6 grading must not {what}: {args[:1]}")
        return fail

    monkeypatch.setattr("grader.service.execute_submission", forbidden("execute a notebook"))
    monkeypatch.setattr("grader.executor.execute_submission", forbidden("execute a notebook"))
    monkeypatch.setattr(socket.socket, "connect", forbidden("open a connection"))
    monkeypatch.setattr(socket, "create_connection", forbidden("open a connection"))
    monkeypatch.setattr(subprocess, "run", forbidden("start a process"))
    monkeypatch.setattr(subprocess, "Popen", forbidden("start a process"))
    for reader in ("read_json", "read_csv", "read_parquet"):
        monkeypatch.setattr(pandas, reader, forbidden("read a data file"))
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
    assert sum(points[i] for i in STEPS) == 90
    assert set(points) == STEPS | {"notebook_execution"}


def test_every_requirement_adds_up_to_its_item():
    """Each step's requirement points, plus its checks in code, equal its points."""
    in_code = {
        "random_forest": "hyperparameter_points",
        "error_map": "rendered_points",
    }
    for item in load_rubric(RUBRIC).items:
        if item.id not in STEPS:
            continue
        total = sum(float(r["points"]) for r in item.config["requirements"])
        if item.id in in_code:
            total += float(item.config[in_code[item.id]])
        assert total == item.points, item.id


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
    assert "24,512 sales" in items["opa_sales"].feedback
    assert "384 and 159" in items["regions"].feedback
    assert "0.612" in items["random_forest"].feedback
    assert items["random_forest"].evidence["hyperparameters"] == ["max_depth", "n_estimators"]
    assert "rendered in code cell" in items["error_map"].feedback


def test_the_usual_mistakes_are_named(graded):
    items = _items(graded, "student_mistakes")
    forest = items["random_forest"]
    assert "70/30" in forest.feedback
    assert "1 hyperparameter(s)" in forest.feedback
    assert "ZIP code is used as a feature (zip_code)" in forest.feedback
    assert forest.automatic_score == 22
    error = items["percent_error"]
    assert "absolute value" in error.feedback
    assert error.automatic_score == 8
    assert items["error_map"].automatic_score == 7
    assert "rendered map" in items["error_map"].feedback
    qct = items["qct_comparison"]
    assert qct.automatic_score == 6
    assert "GEOID" in qct.feedback and qct.confidence < 0.8
    result = graded.results["student_mistakes"]
    assert result.total_score == 88
    assert result.needs_review


def test_a_crash_partway_is_flagged(graded):
    items = _items(graded, "student_crashed")
    forest = items["random_forest"]
    assert "ValueError" in forest.feedback
    assert forest.confidence < 0.8
    for later in ("percent_error", "test_frame", "error_map", "qct_comparison"):
        assert items[later].automatic_score == 0
    assert "no code under the 2.5 heading" in items["percent_error"].feedback
    assert items["error_map"].feedback.count("Not found") == 1
    assert graded.results["student_crashed"].needs_review


def test_the_untouched_template_earns_almost_nothing(graded):
    result = graded.results["student_template"]
    assert result.total_score <= 5
    assert all(
        item.automatic_score == 0 for item in result.items
        if item.rubric_id != "notebook_execution"
    )
    assert result.needs_review


def test_the_provided_qct_list_earns_nothing(graded):
    """The template's QCT list is scaffold, not the student's 2.9 code."""
    qct = _items(graded, "student_template")["qct_comparison"]
    assert qct.automatic_score == 0


# ---------------------------------------------------------------------------
# Variants: what must not cost a point, and what must
# ---------------------------------------------------------------------------

def _grade_variant(tmp_path, edit):
    """Grade the complete demo notebook after ``edit(nb)`` changes it."""
    import nbformat

    nb = _builder().good_notebook()
    edit(nb)
    folder = tmp_path / "subs" / "student_variant"
    folder.mkdir(parents=True)
    nbformat.write(nb, str(folder / "assignment-6.ipynb"))
    session = _grade(tmp_path / "subs", tmp_path, MODE_LOCAL)
    return _items(session, "student_variant")


def _replace(nb, old, new):
    cell = next(c for c in nb.cells if c.cell_type == "code" and old in c.source)
    cell.source = cell.source.replace(old, new)
    return cell


GRID = (
    "grid = {\n"
    '    "randomforestregressor__n_estimators": [50, 100, 200],\n'
    '    "randomforestregressor__max_depth": [5, 10, 20, None],\n'
    "}\n"
)


def test_a_grid_written_with_dict_counts(tmp_path):
    def edit(nb):
        _replace(nb, GRID, "grid = dict(rf__n_estimators=[100, 200], rf__min_samples_leaf=[1, 5])\n")

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.automatic_score == 30, forest.feedback
    assert forest.evidence["hyperparameters"] == ["min_samples_leaf", "n_estimators"]


def test_a_grid_over_preprocessing_only_is_not_two_forest_hyperparameters(tmp_path):
    def edit(nb):
        _replace(nb, GRID,
                 'grid = {"columntransformer__num__with_mean": [True, False],\n'
                 '        "randomforestregressor__n_estimators": [100, 200]}\n')

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.automatic_score == 27
    assert "1 hyperparameter(s)" in forest.feedback


def test_python_zip_and_dropping_the_zip_column_are_not_zip_features(tmp_path):
    def edit(nb):
        _replace(nb, 'cat_cols = ["MAPNAME"]\n',
                 'cat_cols = ["MAPNAME"]\n'
                 'sales = sales.drop(columns=["zip_code"])\n'
                 "pairs = list(zip(num_cols, num_cols))\n")

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.automatic_score == 30, forest.feedback
    assert "zip_features" not in forest.evidence


def test_train_size_point_seven_is_a_70_30_split(tmp_path):
    def edit(nb):
        _replace(nb, "test_size=0.3", "train_size=0.70")

    assert _grade_variant(tmp_path, edit)["random_forest"].automatic_score == 30


def test_a_transformed_target_needs_no_exp_in_2_5(tmp_path):
    def edit(nb):
        _replace(nb, "pipe = make_pipeline(",
                 "from sklearn.compose import TransformedTargetRegressor\n"
                 "model = TransformedTargetRegressor(func=np.log, inverse_func=np.exp)\n"
                 "pipe = make_pipeline(")
        _replace(nb, "predicted = np.exp(search.best_estimator_.predict(test))",
                 "predicted = search.best_estimator_.predict(test)")

    error = _grade_variant(tmp_path, edit)["percent_error"]
    assert error.automatic_score == 10, error.feedback


def test_a_mape_beside_the_signed_error_is_not_the_absolute_error(tmp_path):
    def edit(nb):
        _replace(nb, "percent_error.describe()",
                 "mape = np.abs(predicted - actual) / actual * 100\n"
                 "percent_error.describe()")

    error = _grade_variant(tmp_path, edit)["percent_error"]
    assert error.automatic_score == 10, error.feedback


def test_a_ratio_minus_one_is_a_percent_error(tmp_path):
    def edit(nb):
        _replace(nb, "percent_error = (predicted - actual) / actual * 100",
                 "percent_error = (predicted / actual - 1) * 100")

    assert _grade_variant(tmp_path, edit)["percent_error"].automatic_score == 10


def test_an_interactive_map_counts_as_rendered(tmp_path):
    import nbformat

    def edit(nb):
        cell = _replace(nb, 'ax = by_tract.plot(column="percent_error", cmap="RdBu_r", legend=True, figsize=(10, 10))\n'
                            'ax.set_title("Median percent error by census tract")',
                        'by_tract.explore(column="percent_error", cmap="RdBu_r")')
        cell.outputs = [nbformat.v4.new_output(
            "execute_result",
            data={"text/html": '<div><iframe srcdoc="&lt;script src=leaflet.js&gt;"></iframe></div>',
                  "text/plain": "<folium.folium.Map at 0x1>"},
            execution_count=7,
        )]

    error_map = _grade_variant(tmp_path, edit)["error_map"]
    assert error_map.automatic_score == 9, error_map.feedback


def test_a_sales_count_outside_the_range_is_reported_not_doubted(tmp_path):
    def edit(nb):
        cell = next(c for c in nb.cells if c.cell_type == "code" and "requests.get" in c.source)
        cell.outputs[0]["data"]["text/plain"] = "500"

    sales = _grade_variant(tmp_path, edit)["opa_sales"]
    assert sales.automatic_score == 12
    assert sales.confidence >= 0.8
    assert "500 sales" in sales.feedback


def test_carto2gpd_counts_as_the_api_query(tmp_path):
    def edit(nb):
        _replace(nb,
                 'response = requests.get(carto_url, params={"q": query, "format": "geojson"})\n'
                 'sales = gpd.GeoDataFrame.from_features(response.json(), crs="EPSG:4326")\n',
                 'sales = carto2gpd.get(carto_url, "opa_properties_public", where=where)\n')

    sales = _grade_variant(tmp_path, edit)["opa_sales"]
    assert sales.automatic_score == 12, sales.feedback


def test_code_written_without_running_it_shows_no_run(tmp_path):
    def edit(nb):
        for cell in nb.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None

    execution = _grade_variant(tmp_path, edit)["notebook_execution"]
    assert execution.automatic_score == 3


# ---------------------------------------------------------------------------
# PR #41 review: a multiline drop, and an absolute value stored later
# ---------------------------------------------------------------------------

def test_a_zip_column_dropped_over_several_lines_is_not_a_feature(tmp_path):
    def edit(nb):
        _replace(nb, 'cat_cols = ["MAPNAME"]\n',
                 'cat_cols = ["MAPNAME"]\n'
                 "sales = sales.drop(\n"
                 '    columns=["zip_code"]\n'
                 ")\n")

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.automatic_score == 30, forest.feedback
    assert "zip_features" not in forest.evidence


def test_a_zip_feature_after_a_drop_call_is_still_found(tmp_path):
    def edit(nb):
        _replace(nb, 'cat_cols = ["MAPNAME"]\n',
                 'sales = sales.drop(\n    columns=["index_right"]\n)\n'
                 'cat_cols = ["MAPNAME", "zip_code"]\n')

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.automatic_score == 28
    assert forest.evidence["zip_features"] == ["zip_code"]


@pytest.mark.parametrize("assignment", [
    'test_sales["percent_error"] = percent_error.abs()',
    'test_sales["percent_error"] = np.abs(percent_error)',
])
def test_a_signed_error_stored_as_its_absolute_value_is_found(tmp_path, assignment):
    def edit(nb):
        _replace(nb, 'test_sales["percent_error"] = percent_error', assignment)

    error = _grade_variant(tmp_path, edit)["percent_error"]
    assert error.automatic_score == 8, error.feedback
    assert "absolute value" in error.feedback


def test_a_column_made_absolute_in_place_is_found(tmp_path):
    def edit(nb):
        _replace(nb, 'test_sales["percent_error"] = percent_error',
                 'test_sales["percent_error"] = percent_error\n'
                 'test_sales["percent_error"] = test_sales["percent_error"].abs()')

    assert _grade_variant(tmp_path, edit)["percent_error"].automatic_score == 8


def test_a_mape_summarised_from_the_signed_error_is_not_a_replacement(tmp_path):
    def edit(nb):
        _replace(nb, 'test_sales["percent_error"] = percent_error',
                 'test_sales["percent_error"] = percent_error\n'
                 "mape = percent_error.abs().mean()")

    assert _grade_variant(tmp_path, edit)["percent_error"].automatic_score == 10


# ---------------------------------------------------------------------------
# Calibration on the real class (HW6, Dec 2026): false negatives
# ---------------------------------------------------------------------------

def test_f_string_grid_keys_from_the_lecture_count(tmp_path):
    def edit(nb):
        _replace(nb, GRID,
                 'model_step = "randomforestregressor"\n'
                 "grid = {\n"
                 '    f"{model_step}__n_estimators": [50, 100],\n'
                 '    f"{model_step}__max_depth": [10, None],\n'
                 "}\n")

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.automatic_score == 30, forest.feedback
    assert forest.evidence["hyperparameters"] == ["max_depth", "n_estimators"]


def test_rows_made_a_geodataframe_before_the_join_count_for_2_1(tmp_path):
    def edit(nb):
        _replace(nb, 'sales = gpd.GeoDataFrame.from_features(response.json(), crs="EPSG:4326")\n',
                 'sales = pd.DataFrame(response.json()["rows"])\n')
        _replace(nb, 'sales = gpd.sjoin(sales, hoods',
                 'sales = gpd.GeoDataFrame(sales, geometry=gpd.points_from_xy(sales["lng"], sales["lat"]), crs=4326)\n'
                 'sales = gpd.sjoin(sales, hoods')

    assert _grade_variant(tmp_path, edit)["opa_sales"].automatic_score == 12


def test_an_error_column_added_in_2_5_on_a_split_frame_counts_for_2_6(tmp_path):
    def edit(nb):
        _replace(nb, "percent_error.describe()",
                 'test_pred = sales.loc[test.index].copy()\n'
                 'test_pred["pct_error"] = (predicted - actual) / actual * 100\n'
                 "percent_error.describe()")
        _replace(nb, 'test_sales = sales.loc[test.index].copy()\ntest_sales["percent_error"] = percent_error\n',
                 'test_sales = test_pred[["sale_price", "pct_error", "GEOID10", "geometry"]]\n')

    frame = _grade_variant(tmp_path, edit)["test_frame"]
    assert frame.automatic_score == 7, frame.feedback


def test_zip_in_a_list_of_columns_to_drop_is_not_a_feature(tmp_path):
    def edit(nb):
        _replace(nb, 'cat_cols = ["MAPNAME"]\n',
                 'cat_cols = ["MAPNAME"]\n'
                 'unused = [\n    "zip_code",\n    "owner_1",\n]\n'
                 "sales = sales.drop(columns=[c for c in unused if c in sales.columns])\n")

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.automatic_score == 30, forest.feedback


def test_predicting_the_test_set_at_the_end_of_2_4_counts_for_2_5(tmp_path):
    def edit(nb):
        _replace(nb, 'print("test R^2:", search.score(test, y_test))',
                 "y_pred = search.best_estimator_.predict(test)\n"
                 'print("test R^2:", search.score(test, y_test))')
        _replace(nb, "predicted = np.exp(search.best_estimator_.predict(test))",
                 "predicted = np.exp(y_pred)")

    assert _grade_variant(tmp_path, edit)["percent_error"].automatic_score == 10


def test_a_worker_error_before_the_cells_own_result_is_not_a_failed_run(tmp_path):
    import nbformat

    def edit(nb):
        cell = _code_cell(nb, "search.fit(train, y_train)")
        cell.outputs = [
            nbformat.v4.new_output("error", ename="UnicodeDecodeError", evalue="codec", traceback=[]),
            nbformat.v4.new_output("execute_result", data={"text/plain": "GridSearchCV(cv=3)"},
                                   execution_count=4),
        ] + list(cell.outputs)

    items = _grade_variant(tmp_path, edit)
    assert items["notebook_execution"].automatic_score == 10, items["notebook_execution"].feedback
    assert items["random_forest"].confidence >= 0.8


def _code_cell(nb, text):
    return next(c for c in nb.cells if c.cell_type == "code" and text in c.source)


def test_zip_in_a_feature_list_counts_even_when_also_in_a_drop_list(tmp_path):
    """PR #43 review: cutting a drop list must not erase the same names elsewhere."""
    def edit(nb):
        _replace(nb, 'cat_cols = ["MAPNAME"]\n',
                 'drop_cols = ["zip_code"]\n'
                 "metadata = sales.drop(columns=drop_cols)\n"
                 'cat_cols = ["MAPNAME", "zip_code"]\n')

    forest = _grade_variant(tmp_path, edit)["random_forest"]
    assert forest.evidence["zip_features"] == ["zip_code"]
    assert forest.automatic_score == 28


def test_an_abs_column_beside_a_signed_one_that_2_6_stores_is_not_a_deduction(tmp_path):
    """Seen in a real run: `abs_pct_error` added beside `pct_error`, 2.6 stores the signed one."""
    def edit(nb):
        _replace(nb, "percent_error = (predicted - actual) / actual * 100\n",
                 "results = pd.DataFrame({'actual': actual, 'predicted': predicted})\n"
                 'results["pct_error"] = (results["predicted"] - results["actual"]) / results["actual"] * 100\n'
                 'results["abs_pct_error"] = results["pct_error"].abs()\n'
                 'percent_error = results["pct_error"]\n')

    error = _grade_variant(tmp_path, edit)["percent_error"]
    assert error.automatic_score == 10, error.feedback


def test_storing_the_abs_column_in_2_6_is_still_a_deduction(tmp_path):
    def edit(nb):
        _replace(nb, "percent_error = (predicted - actual) / actual * 100\n",
                 "results = pd.DataFrame({'actual': actual, 'predicted': predicted})\n"
                 'results["pct_error"] = (results["predicted"] - results["actual"]) / results["actual"] * 100\n'
                 'results["abs_pct_error"] = results["pct_error"].abs()\n'
                 'percent_error = results["abs_pct_error"]\n')

    error = _grade_variant(tmp_path, edit)["percent_error"]
    assert error.automatic_score == 8, error.feedback
