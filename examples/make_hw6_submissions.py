"""Build demo submissions that exercise the HW6 grader.

Four cases a TA meets: a submission that does everything, one that misses in the
ways students really miss on this assignment (ZIP code kept as a feature, a
grid over one hyperparameter, an 80/20 split, the absolute percent error, the
QCT list matched against GEOIDs, and a map that never rendered), one whose run
dies at 2.4, and the untouched template.

Like HW4's and HW5's, these notebooks are **not executed**: running them would
query the CARTO API and fit a grid search. The saved outputs a student's own run
would leave behind are written in directly, in the shapes Jupyter saves them in.

    python examples/make_hw6_submissions.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import nbformat
from nbformat.v4 import new_output

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = ROOT / "assignment_template" / "assignment-6.ipynb"
SUBMISSIONS = HERE / "hw6_submissions"

PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA"
    "60e6kgAAAABJRU5ErkJggg=="
)

# Template cell index -> the step it answers. 2.9 has the provided QCT list in
# cell 17 and two empty cells after it.
CELL = {"2.1": 3, "2.2": 5, "2.3": 7, "2.4": 9, "2.5": 11, "2.6": 13, "2.8": 15, "2.9": 18}


def result(text: str, count: int = 1):
    return new_output("execute_result", data={"text/plain": text}, execution_count=count)


def stream(text: str):
    return new_output("stream", name="stdout", text=text)


def figure():
    return new_output(
        "display_data",
        data={"image/png": PNG, "text/plain": "<Figure size 1000x1000 with 2 Axes>"},
    )


def error(ename: str, evalue: str):
    return new_output("error", ename=ename, evalue=evalue, traceback=[f"{ename}: {evalue}"])


GOOD = {
    "2.1": (
        "import requests\n"
        "import geopandas as gpd\n\n"
        'carto_url = "https://phl.carto.com/api/v2/sql"\n'
        "where = \"sale_date >= '2022-01-01' AND sale_date < '2023-01-01'\"\n"
        "where += \" AND category_code = '1'\"\n"
        'query = f"SELECT * FROM opa_properties_public WHERE {where}"\n'
        'response = requests.get(carto_url, params={"q": query, "format": "geojson"})\n'
        'sales = gpd.GeoDataFrame.from_features(response.json(), crs="EPSG:4326")\n'
        "len(sales)",
        [result("24512")],
    ),
    "2.2": (
        'tracts = gpd.read_file("assignment6-data/Census_Tracts_2010.geojson")\n'
        'hoods = gpd.read_file("assignment6-data/philadelphia-neighborhoods.geojson")\n'
        'print(len(tracts), len(hoods))',
        [stream("384 159\n")],
    ),
    "2.3": (
        'sales = gpd.sjoin(sales, hoods[["MAPNAME", "geometry"]], predicate="within")\n'
        'sales = sales.drop(columns=["index_right"])\n'
        'sales = gpd.sjoin(sales, tracts[["GEOID10", "NAME10", "geometry"]], predicate="within")\n'
        "len(sales)",
        [result("24301")],
    ),
    "2.4": (
        "import numpy as np\n"
        "from sklearn.compose import ColumnTransformer\n"
        "from sklearn.ensemble import RandomForestRegressor\n"
        "from sklearn.model_selection import GridSearchCV, train_test_split\n"
        "from sklearn.pipeline import make_pipeline\n"
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n\n"
        'sales = sales.loc[(sales["sale_price"] > 3000) & (sales["sale_price"] < 1e6)]\n'
        'num_cols = ["total_livable_area", "total_area", "number_of_bedrooms", "number_of_bathrooms"]\n'
        'cat_cols = ["MAPNAME"]\n'
        "features = sales[num_cols + cat_cols].dropna()\n"
        "train, test = train_test_split(features, test_size=0.3, random_state=42)\n"
        'y_train = np.log(sales.loc[train.index, "sale_price"])\n'
        'y_test = np.log(sales.loc[test.index, "sale_price"])\n'
        "transformer = ColumnTransformer([\n"
        '    ("num", StandardScaler(), num_cols),\n'
        '    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),\n'
        "])\n"
        "pipe = make_pipeline(transformer, RandomForestRegressor(random_state=42))\n"
        "grid = {\n"
        '    "randomforestregressor__n_estimators": [50, 100, 200],\n'
        '    "randomforestregressor__max_depth": [5, 10, 20, None],\n'
        "}\n"
        "search = GridSearchCV(pipe, grid, cv=3)\n"
        "search.fit(train, y_train)\n"
        'print("best:", search.best_params_)\n'
        'print("test R^2:", search.score(test, y_test))',
        [stream("best: {'randomforestregressor__max_depth': 20, "
                "'randomforestregressor__n_estimators': 200}\n"
                "test R^2: 0.6123\n")],
    ),
    "2.5": (
        "predicted = np.exp(search.best_estimator_.predict(test))\n"
        'actual = sales.loc[test.index, "sale_price"]\n'
        "percent_error = (predicted - actual) / actual * 100\n"
        "percent_error.describe()",
        [result("count    7206.0\nmean       21.4\nName: sale_price, dtype: float64")],
    ),
    "2.6": (
        "test_sales = sales.loc[test.index].copy()\n"
        'test_sales["percent_error"] = percent_error\n'
        "test_sales.shape",
        [result("(7206, 85)")],
    ),
    "2.8": (
        'by_tract = test_sales.groupby("GEOID10")["percent_error"].median().reset_index()\n'
        'by_tract = tracts.merge(by_tract, on="GEOID10")\n'
        'ax = by_tract.plot(column="percent_error", cmap="RdBu_r", legend=True, figsize=(10, 10))\n'
        'ax.set_title("Median percent error by census tract")',
        [figure()],
    ),
    "2.9": (
        'test_sales["is_qct"] = test_sales["NAME10"].isin(qct)\n'
        'test_sales.groupby("is_qct")["percent_error"].median()',
        [result("is_qct\nFalse     8.31\nTrue     34.72\nName: percent_error, dtype: float64")],
    ),
}


def _template() -> nbformat.NotebookNode:
    return nbformat.read(str(TEMPLATE), as_version=4)


def _fill(nb, cells: dict) -> int:
    count = 1
    qct = nb.cells[CELL["2.9"] - 1]
    for key, (source, outputs) in cells.items():
        if key == "2.9":
            qct["execution_count"] = count
            count += 1
        cell = nb.cells[CELL[key]]
        cell["source"] = source
        cell["outputs"] = outputs
        cell["execution_count"] = count
        count += 1
    return count


def good_notebook() -> nbformat.NotebookNode:
    nb = _template()
    _fill(nb, GOOD)
    return nb


def partial_notebook() -> nbformat.NotebookNode:
    """The mistakes students really make on this assignment."""
    nb = _template()
    cells = dict(GOOD)
    cells["2.4"] = (
        cells["2.4"][0]
        .replace('cat_cols = ["MAPNAME"]', 'cat_cols = ["MAPNAME", "zip_code"]')
        .replace("test_size=0.3", "test_size=0.2")
        .replace('    "randomforestregressor__max_depth": [5, 10, 20, None],\n', ""),
        cells["2.4"][1],
    )
    cells["2.5"] = (
        cells["2.5"][0].replace(
            "percent_error = (predicted - actual) / actual * 100",
            "percent_error = np.abs(predicted - actual) / actual * 100",
        ),
        cells["2.5"][1],
    )
    cells["2.8"] = (cells["2.8"][0], [])
    cells["2.9"] = (
        cells["2.9"][0].replace('test_sales["NAME10"]', 'test_sales["GEOID10"]'),
        [result("is_qct\nFalse     12.40\nName: percent_error, dtype: float64")],
    )
    _fill(nb, cells)
    return nb


def broken_notebook() -> nbformat.NotebookNode:
    """The student's run dies at 2.4 (a NaN reached the forest); nothing after it ran."""
    nb = _template()
    cells = {key: GOOD[key] for key in ("2.1", "2.2", "2.3")}
    count = _fill(nb, cells)
    cell = nb.cells[CELL["2.4"]]
    cell["source"] = GOOD["2.4"][0].replace(".dropna()", "")
    cell["outputs"] = [error("ValueError", "Input X contains NaN.")]
    cell["execution_count"] = count
    return nb


NOTEBOOKS = {
    "hw6_good_submission.ipynb": good_notebook,
    "hw6_partial_submission.ipynb": partial_notebook,
    "hw6_broken_submission.ipynb": broken_notebook,
}

LAYOUT = {
    "student_complete": "hw6_good_submission.ipynb",
    "student_mistakes": "hw6_partial_submission.ipynb",
    "student_crashed": "hw6_broken_submission.ipynb",
    "student_template": "__template__",
}


def build_submissions(dest: Path) -> Path:
    """Lay out the demo submissions under ``dest``; returns ``dest``."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    for student, source in LAYOUT.items():
        folder = dest / student
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "assignment-6.ipynb"
        if source == "__template__":
            shutil.copy2(TEMPLATE, target)
        else:
            nbformat.write(NOTEBOOKS[source](), str(target))
    return dest


def main() -> None:
    for filename, build in NOTEBOOKS.items():
        nbformat.write(build(), str(HERE / filename))
        print(f"wrote examples/{filename}")
    build_submissions(SUBMISSIONS)
    print(f"wrote {len(LAYOUT)} submissions to examples/hw6_submissions/ "
          "(not executed: grading them needs no network and no data)")


if __name__ == "__main__":
    main()
