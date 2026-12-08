import re
from textwrap import dedent

import pytest
from metric_config_parser import AnalysisUnit
from mozilla_nimbus_schemas import AnalysisBasis

from mozanalysis.experiment import TimeLimits
from mozanalysis.exposure import ExposureSignal
from mozanalysis.metrics import DataSource, Metric
from mozanalysis.segments import SegmentDataSource
from mozanalysis.types import MissingGleanClientIdColumn


@pytest.mark.parametrize(
    "experiments_column_type",
    [None, "simple", "native", "glean", "events_stream", "nimbus_events"],
)
def test_datasource_constructor_succeeds(experiments_column_type):
    DataSource(
        name="foo",
        from_expr="my_table.name",
        experiments_column_type=experiments_column_type,
    )


@pytest.mark.parametrize(
    "analysis_unit", [AnalysisUnit.CLIENT, AnalysisUnit.PROFILE_GROUP]
)
def test_datasource_build_query_analysis_units(analysis_unit):
    ds = DataSource(
        name="foo",
        from_expr="my_table.name",
        experiments_column_type=None,
    )
    tl = TimeLimits.for_single_analysis_window(
        first_enrollment_date="2019-01-01",
        last_date_full_data="2019-01-14",
        analysis_start_days=0,
        analysis_length_dates=14,
    )
    empty_str = ""
    fddr = tl.first_date_data_required
    lddr = tl.last_date_data_required

    expected_query = f"""SELECT
            e.analysis_id,
            e.branch,
            e.analysis_window_start,
            e.analysis_window_end,
            e.num_exposure_events,
            e.exposure_date,
            {empty_str}
        FROM enrollments e
            LEFT JOIN my_table.name ds
                ON ds.{analysis_unit.value} = e.analysis_id
                AND ds.submission_date BETWEEN '{fddr}' AND '{lddr}'
                AND ds.submission_date BETWEEN
                    DATE_ADD(e.enrollment_date, interval e.analysis_window_start day)
                    AND DATE_ADD(e.enrollment_date, interval e.analysis_window_end day)
                {empty_str}
        GROUP BY
            e.analysis_id,
            e.branch,
            e.num_exposure_events,
            e.exposure_date,
            e.analysis_window_start,
            e.analysis_window_end"""

    query = ds.build_query([], tl, "", None, AnalysisBasis.ENROLLMENTS, analysis_unit)

    assert query == expected_query


@pytest.mark.parametrize(
    ("use_glean_ids", "expected_id"),
    [
        (True, "glean_client_id"),
        (False, "legacy_telemetry_client_id"),
        (None, "client_id"),
    ],
)
def test_datasource_build_query_glean_ids(use_glean_ids, expected_id):
    ds = DataSource(
        name="foo",
        from_expr="my_table.name",
        experiments_column_type=None,
        client_id_column="client_id",
        glean_client_id_column="glean_client_id",
        legacy_client_id_column="legacy_telemetry_client_id",
    )
    tl = TimeLimits.for_single_analysis_window(
        first_enrollment_date="2019-01-01",
        last_date_full_data="2019-01-14",
        analysis_start_days=0,
        analysis_length_dates=14,
    )
    empty_str = ""
    fddr = tl.first_date_data_required
    lddr = tl.last_date_data_required

    expected_query = f"""SELECT
            e.analysis_id,
            e.branch,
            e.analysis_window_start,
            e.analysis_window_end,
            e.num_exposure_events,
            e.exposure_date,
            {empty_str}
        FROM enrollments e
            LEFT JOIN my_table.name ds
                ON ds.{expected_id} = e.analysis_id
                AND ds.submission_date BETWEEN '{fddr}' AND '{lddr}'
                AND ds.submission_date BETWEEN
                    DATE_ADD(e.enrollment_date, interval e.analysis_window_start day)
                    AND DATE_ADD(e.enrollment_date, interval e.analysis_window_end day)
                {empty_str}
        GROUP BY
            e.analysis_id,
            e.branch,
            e.num_exposure_events,
            e.exposure_date,
            e.analysis_window_start,
            e.analysis_window_end"""

    query = ds.build_query(
        [],
        tl,
        "",
        None,
        AnalysisBasis.ENROLLMENTS,
        AnalysisUnit.CLIENT,
        use_glean_ids=use_glean_ids,
    )

    assert query == expected_query


@pytest.mark.parametrize("data_source_class", [DataSource, SegmentDataSource])
def test_build_query_glean_ids_requires_glean_client_id_column(data_source_class):
    ds = data_source_class(
        name="foo",
        from_expr="my_table.name",
        client_id_column="client_id",
    )
    tl = TimeLimits.for_single_analysis_window(
        first_enrollment_date="2019-01-01",
        last_date_full_data="2019-01-14",
        analysis_start_days=0,
        analysis_length_dates=14,
    )

    with pytest.raises(MissingGleanClientIdColumn, match="foo"):
        ds.build_query(
            [], tl, "", None, analysis_unit=AnalysisUnit.CLIENT, use_glean_ids=True
        )

    # profile groups don't depend on glean_client_id_column
    ds.build_query(
        [], tl, "", None, analysis_unit=AnalysisUnit.PROFILE_GROUP, use_glean_ids=True
    )
    # legacy IDs still fall back to client_id_column
    assert "ds.client_id = e.analysis_id" in ds.build_query(
        [], tl, "", None, analysis_unit=AnalysisUnit.CLIENT, use_glean_ids=False
    )


def test_exposure_signal_build_query_glean_ids_requires_glean_client_id_column():
    signal = ExposureSignal(
        name="exposures",
        data_source=DataSource(
            name="foo", from_expr="my_table.name", client_id_column="client_id"
        ),
        select_expr="TRUE",
        friendly_name="Exposure",
        description="Exposure",
    )
    tl = TimeLimits.for_single_analysis_window(
        first_enrollment_date="2019-01-01",
        last_date_full_data="2019-01-14",
        analysis_start_days=0,
        analysis_length_dates=14,
    )

    with pytest.raises(MissingGleanClientIdColumn, match="foo"):
        signal.build_query(tl, AnalysisUnit.CLIENT, use_glean_ids=True)

    signal.build_query(tl, AnalysisUnit.PROFILE_GROUP, use_glean_ids=True)


def test_datasource_build_query_union_metric_rows():
    ds = DataSource(
        name="foo",
        from_expr="my_table.name",
        experiments_column_type=None,
    )

    metrics_list = []
    for i in range(2):
        m = Metric(name=f"test_metric_{i}", data_source=ds, select_expr=f"SELECT {i}")
        metrics_list.append(m)

    expected_query = """
                SELECT
                    * EXCEPT (test_metric_0, test_metric_1),
                    'test_metric_0' AS metric_slug,
                    SAFE_CAST(test_metric_0 AS STRING) AS metric_value
                FROM metrics

UNION ALL

                SELECT
                    * EXCEPT (test_metric_0, test_metric_1),
                    'test_metric_1' AS metric_slug,
                    SAFE_CAST(test_metric_1 AS STRING) AS metric_value
                FROM metrics"""

    query = ds.build_query_union_metric_rows(metrics_list, "test-experiment")

    assert expected_query == dedent(query.rstrip())


@pytest.mark.parametrize(
    ("name", "from_expr", "experiments_column_type", "error"),
    [
        (None, "mytable", "simple", TypeError),
        ("name", None, "simple", TypeError),
        ("name", "mytable", "wrong", ValueError),
    ],
)
def test_datasource_constructor_fails(name, from_expr, experiments_column_type, error):
    with pytest.raises(error):
        DataSource(
            name=name,
            from_expr=from_expr,
            experiments_column_type=experiments_column_type,
        )


def test_events_stream_experiments_column_day0_guard():
    """The 'events_stream' type must gate day-0 events on the client-level JSON
    ``experiments`` map (JSON_VALUE), not on per-event ``event_extra``.
    Regression test for the day-0 undercount when using ``event_extra``."""
    ds = DataSource(
        name="foo",
        from_expr="my_table.name",
        experiments_column_type="events_stream",
    )
    tl = TimeLimits.for_single_analysis_window(
        first_enrollment_date="2019-01-01",
        last_date_full_data="2019-01-14",
        analysis_start_days=0,
        analysis_length_dates=14,
    )
    metric = Metric(name="m", data_source=ds, select_expr="COUNTIF(TRUE)")

    query = ds.build_query(
        [metric],
        tl,
        "my-experiment",
        None,
        AnalysisBasis.ENROLLMENTS,
        AnalysisUnit.CLIENT,
    )

    # day-0 rows are kept when the client-level JSON experiments map names the slug
    assert "JSON_VALUE(" in query
    assert "ds.experiments, '$.\"my-experiment\".branch'" in query
    assert "IS NOT NULL" in query
    # must NOT fall back to the per-event event_extra field
    assert "event_extra" not in query


def test_events_stream_experiments_column_sanity_metrics():
    ds = DataSource(
        name="foo",
        from_expr="my_table.name",
        experiments_column_type="events_stream",
    )

    sanity = {m.name: m.select_expr for m in ds.get_sanity_metrics("my-experiment")}

    assert set(sanity) == {"foo_has_contradictory_branch", "foo_has_non_enrolled_data"}
    for expr in sanity.values():
        assert "ds.experiments, '$.\"my-experiment\".branch'" in expr
        assert "event_extra" not in expr
    assert "!= e.branch" in sanity["foo_has_contradictory_branch"]
    assert "IS NULL" in sanity["foo_has_non_enrolled_data"]


def test_nimbus_events_experiments_column_uses_event_extra():
    ds = DataSource(
        name="foo",
        from_expr="my_table.name",
        experiments_column_type="nimbus_events",
    )

    sanity = {m.name: m.select_expr for m in ds.get_sanity_metrics("my-experiment")}

    assert set(sanity) == {"foo_has_contradictory_branch", "foo_has_non_enrolled_data"}
    for expr in sanity.values():
        assert "JSON_VALUE(ds.event_extra, '$.experiment') = 'my-experiment'" in expr
        assert "JSON_VALUE(ds.event_extra, '$.branch')" in expr
    assert "event_extra" in ds.experiments_column_expr


def test_complains_about_template_without_default():
    with pytest.raises(
        ValueError,
        match=re.escape(
            "foo: from_expr contains a dataset template but no value was provided."
        ),
    ):
        DataSource(
            name="foo",
            from_expr="moz-fx-data-shared-prod.{dataset}.foo",
        )
    DataSource(
        name="foo",
        from_expr="moz-fx-data-shared-prod.{dataset}.foo",
        default_dataset="dataset",
    )
