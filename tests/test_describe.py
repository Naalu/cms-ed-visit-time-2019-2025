"""Tests for descriptive summaries (hand-computed expectations)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import AnalysisConfig
from src.describe import (
    GAINED_LABEL,
    LOST_LABEL,
    MATCHED_LABEL,
    NEVER_LABEL,
    attrition_summary,
    change_bands,
    codes_in,
    count_type_changes,
    display_table,
    extreme_values,
    footnote_glossary,
    funnel_steps,
    largest_changes,
    link_lost_by_address,
    not_available_codes,
    reporting_groups,
    selection_facts,
    share_not_available_with_any,
    tier_summary,
    year_summary,
)

CONFIG = AnalysisConfig()


def _hospitals() -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "ccn": ["000001", "000002", "000003", "000004", "000005"],
            "op18b_2019_min": [100.0, 140.0, 120.0, 90.0, None],
            "op18b_2025_min": [130.0, 150.0, None, None, 160.0],
            "tier_2018": ["low", "very high", "low", "low", None],
            "hospital_type": [
                "Critical Access Hospitals",
                "Acute Care Hospitals",
                "Critical Access Hospitals",
                "Acute Care Hospitals",
                "Acute Care Hospitals",
            ],
            "hospital_type_2025": [
                "Critical Access Hospitals",
                "Acute Care Hospitals",
                "Rural Emergency Hospital",
                None,
                "Acute Care Hospitals",
            ],
            "sample_2025": [100.0, 300.0, None, None, 50.0],
            "in_file_2025": [1, 1, 0, 1, 1],
            "footnotes_2019": ["", "", "3", "", ""],
            "footnotes_2025": ["", "", "", "5", ""],
        }
    )
    table["change_min"] = table["op18b_2025_min"] - table["op18b_2019_min"]
    return table


def test_attrition_summary_collapses_footnotes_and_shares_sum_to_one() -> None:
    attrition = pd.DataFrame(
        {
            "status_2019": ["numeric", "not available", "not available", "numeric"],
            "status_2025": ["numeric", "numeric", "numeric", "not listed"],
            "footnotes_2019": ["-", "5", "19", "-"],
            "footnotes_2025": ["-", "-", "-", "-"],
            "n_hospitals": [6, 1, 2, 1],
        }
    )
    summary = attrition_summary(attrition)
    columns = ["status_2019", "status_2025", "n_hospitals"]
    assert summary[columns].to_numpy().tolist() == [
        ["numeric", "numeric", 6],
        ["not available", "numeric", 3],
        ["numeric", "not listed", 1],
    ]
    assert summary["share"].sum() == pytest.approx(1.0)


def test_reporting_groups_partition_the_table() -> None:
    table = reporting_groups(_hospitals(), CONFIG).set_index("group")
    # Matched: 000001 (100->130), 000002 (140->150). Lost: 000003 (120),
    # 000004 (90). Gained: 000005 (->160). Never usable: none.
    assert table["n"].to_dict() == {
        MATCHED_LABEL: 2,
        LOST_LABEL: 2,
        GAINED_LABEL: 1,
        NEVER_LABEL: 0,
    }
    assert table["n"].sum() == len(_hospitals())
    assert table.loc[MATCHED_LABEL, "median 2019 (min)"] == 120.0
    assert table.loc[LOST_LABEL, "median 2019 (min)"] == 105.0
    assert table.loc[GAINED_LABEL, "median 2025 (min)"] == 160.0
    assert table.loc[MATCHED_LABEL, "critical access"] == 0.5
    assert table.loc[LOST_LABEL, "tier low"] == 1.0
    assert table.loc[GAINED_LABEL, "no 2018 tier"] == 1.0  # tier is None


def test_funnel_steps_count_hand_examples() -> None:
    # 5 listed; 4 usable in 2019; of those, 000003 is not in the 2025 file;
    # 000004 is listed but not usable in 2025.
    assert [n for _, n in funnel_steps(_hospitals())] == [5, 4, 3, 2]


def _info(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["facility_id", "address", "zip_code", "hospital_type"]
    )


def test_link_lost_by_address_finds_other_ccns_at_same_address() -> None:
    hospitals = _hospitals()
    # 000003 is lost and absent from the 2025 file. Its address reappears in
    # 2025 under 000099 (a Rural Emergency Hospital, new since 2019) and
    # under 000002, a matched hospital that already existed in 2019.
    # Punctuation, case and ZIP+4 differ but should not matter. 000004 is
    # lost but still listed in 2025, so it is not a candidate.
    info_2019 = _info(
        [
            ("000003", "12 Main St.", "86001", "Critical Access Hospitals"),
            ("000004", "1 Elm Rd", "86002", "Acute Care Hospitals"),
            ("000002", "9 Oak Ave", "86003", "Acute Care Hospitals"),
        ]
    )
    info_2025 = _info(
        [
            ("000099", "12 MAIN ST", "86001-1234", "Rural Emergency Hospital"),
            ("000002", "12 Main St", "86001", "Acute Care Hospitals"),
            ("000098", "1 Elm Rd", "86002", "Acute Care Hospitals"),
            ("000005", "12 Main St", "99999", "Acute Care Hospitals"),
        ]
    )
    linked = link_lost_by_address(hospitals, info_2019, info_2025)
    assert linked.sort_values("new_ccn").to_dict("records") == [
        {
            "ccn": "000003",
            "new_ccn": "000002",
            "new_type": "Acute Care Hospitals",
            "new_ccn_existed_2019": True,
            "new_ccn_group": MATCHED_LABEL,
        },
        {
            "ccn": "000003",
            "new_ccn": "000099",
            "new_type": "Rural Emergency Hospital",
            "new_ccn_existed_2019": False,
            "new_ccn_group": "not in either outcome file",
        },
    ]


def test_selection_facts_match_hand_counts() -> None:
    hospitals = _hospitals()
    hospitals.loc[4, "tier_2018"] = "not available"  # the gained hospital
    linked = pd.DataFrame(
        {
            "ccn": ["000003", "000003", "000003"],
            "new_ccn": ["000005", "000077", "000002"],
            "new_type": [
                "Critical Access Hospitals",
                "Rural Emergency Hospital",
                "Acute Care Hospitals",
            ],
            "new_ccn_existed_2019": [False, False, True],
            "new_ccn_group": [
                GAINED_LABEL,
                "not in either outcome file",
                MATCHED_LABEL,
            ],
        }
    )
    facts = selection_facts(hospitals, linked, CONFIG)
    assert (facts.n_matched, facts.n_lost, facts.n_gained, facts.n_never) == (
        2,
        2,
        1,
        0,
    )
    # All usable 2019 scores: 100, 140, 120, 90 -> median 110.
    assert facts.median_2019_all_usable == 110.0
    assert facts.median_2019_matched == 120.0
    # All usable 2025 scores: 130, 150, 160 -> median 150.
    assert facts.median_2025_all_usable == 150.0
    assert facts.gained_share_no_tier == 1.0
    assert facts.n_lost_unlisted == 1  # only 000003 is absent from 2025
    # One old CCN with three links, counted once in every hospital count.
    assert facts.n_address_matches == 1 and facts.n_links == 3
    assert facts.n_to_existing_ccn == 1 and facts.n_to_new_ccn == 1
    assert facts.n_to_new_critical_access == 1
    assert facts.n_to_new_rural_emergency == 1
    assert facts.n_to_new_conversion == 1  # one hospital, two conversion links
    assert facts.n_new_ccn_gained == 1


def test_largest_changes_ranks_by_absolute_change() -> None:
    matched = (
        _hospitals().dropna(subset=["change_min"]).assign(sample_2019=[50.0, 60.0])
    )
    matched.loc[1, "change_min"] = -45.0  # make the second change the largest
    table = largest_changes(matched, n=2)
    assert table["d (min)"].tolist() == [-45.0, 30.0]
    assert "ccn" not in table.columns


def test_share_with_any_code_counts_each_hospital_year_once() -> None:
    attrition = pd.DataFrame(
        {
            "status_2019": ["not available", "not available", "numeric"],
            "status_2025": ["numeric", "not available", "not available"],
            "footnotes_2019": ["5,19", "1", "-"],
            "footnotes_2025": ["-", "19", "7"],
            "n_hospitals": [10, 3, 2],
        }
    )
    # Not-available hospital-years: 2019 -> 10 (5,19) + 3 (1); 2025 -> 3 (19)
    # + 2 (7). Total 18; with 5 or 19: 10 + 3 = 13.
    assert share_not_available_with_any(attrition, {"5", "19"}) == pytest.approx(
        13 / 18
    )


def test_extreme_values_lists_largest_scores_across_years() -> None:
    nan = float("nan")
    hospitals = _hospitals().assign(
        op18b_2018_min=[95.0, nan, 500.0, nan, nan],
        sample_2018=[40.0, nan, 30.0, nan, nan],
        sample_2019=[50.0, 60.0, 70.0, 80.0, nan],
        footnotes_2018=["", "", "3", "", ""],
    )
    table = extreme_values(hospitals, n=3)
    assert table["OP-18b (min)"].tolist() == [500.0, 160.0, 150.0]
    assert table["year"].tolist() == ["2018", "2025", "2025"]
    assert table.loc[0, "footnotes"] == "3"
    assert table.loc[0, "charts"] == 30.0
    assert table["in matched set"].tolist() == [False, False, True]


def test_footnote_glossary_uses_crosswalk_text_and_rejects_unknown_codes() -> None:
    old = pd.DataFrame({"Footnote": ["1", "19"], "Footnote Text": ["few", "old"]})
    new = pd.DataFrame(
        {"Footnote": ["1", "19", "a"], "Footnote Text": ["few", "new", "x"]}
    )
    glossary = footnote_glossary({"19", "1"}, {"2021": old, "2026": new})
    assert glossary.to_dict("list") == {
        "code": ["1", "19"],
        "CMS text (2021 release)": ["few", "old"],
        "CMS text (2026 release)": ["few", "new"],
    }
    with pytest.raises(KeyError, match="42"):
        footnote_glossary({"42"}, {"2021": old})


def test_codes_in_splits_lists_and_ignores_blanks() -> None:
    assert codes_in(pd.Series(["1,19", "", None, "5", "19"])) == {"1", "5", "19"}


def test_not_available_codes_counts_hospital_years() -> None:
    attrition = pd.DataFrame(
        {
            "status_2019": ["numeric", "not available", "not available"],
            "status_2025": ["not available", "not available", "numeric"],
            "footnotes_2019": ["-", "5", "1,3"],
            "footnotes_2025": ["19", "5", "-"],
            "n_hospitals": [4, 10, 2],
        }
    )
    table = not_available_codes(attrition).set_index("code")
    # Not-available hospital-years: 2019 -> 10 + 2; 2025 -> 4 + 10. Total 26.
    assert table["hospital_years"].to_dict() == {"5": 20, "19": 4, "1": 2, "3": 2}
    assert table.loc["5", "share"] == pytest.approx(20 / 26)


def test_count_type_changes_ignores_missing_2025_type() -> None:
    matched = pd.DataFrame(
        {
            "hospital_type": ["A", "A", "B"],
            "hospital_type_2025": ["A", "B", None],
        }
    )
    assert count_type_changes(matched) == 1


def test_year_summary_uses_matched_rows() -> None:
    matched = _hospitals().dropna(subset=["op18b_2019_min", "op18b_2025_min"])
    summary = year_summary(matched).set_index("quantity (min)")
    assert summary.loc["2019", "median"] == 120.0
    assert summary.loc["2025", "median"] == 140.0
    assert summary.iloc[2]["median"] == 20.0  # changes are 30 and 10
    assert summary.iloc[2]["mean"] == 20.0
    assert summary["n"].tolist() == [2, 2, 2]


def test_change_bands_partition_hospitals_at_the_thresholds() -> None:
    # Boundaries: -15 is "faster up to 15"; -5 and +5 are negligible;
    # +15 is "slower by 15 or more".
    change = pd.Series([-20.0, -15.0, -5.0, 0.0, 5.0, 5.5, 14.5, 15.0, None])
    table = change_bands(change, CONFIG)
    assert table["hospitals"].tolist() == [1, 1, 3, 2, 1]
    assert table["hospitals"].sum() == 8
    assert table["share"].sum() == pytest.approx(1.0)


def test_tier_summary_orders_tiers_and_labels_missing() -> None:
    hospitals = _hospitals()
    hospitals.loc[4, "op18b_2019_min"] = 150.0  # make 000005 a matched pair too
    hospitals["change_min"] = hospitals["op18b_2025_min"] - hospitals["op18b_2019_min"]
    matched = hospitals.dropna(subset=["change_min"])
    summary = tier_summary(matched, CONFIG)
    assert summary["2018 volume tier"].tolist() == ["low", "very high", "missing"]
    assert summary["median change (min)"].tolist() == [30.0, 10.0, 10.0]


def test_display_table_hides_index_and_formats_numbers() -> None:
    frame = pd.DataFrame({"n": [1234], "share": [0.12345], "minutes": [3.14159]})
    html = display_table(frame, percent=("share",)).to_html()
    assert "1,234" in html
    assert "12.3%" in html
    assert "3.1" in html and "3.14" not in html
    assert '<th class="blank level0"' not in html  # index column is hidden


def test_display_table_html_is_deterministic() -> None:
    frame = pd.DataFrame({"n": [1, 2], "label": ["a", "b"]})
    first = display_table(frame).to_html()
    assert first == display_table(frame.copy()).to_html()
    other = display_table(frame.assign(n=[1, 3])).to_html()
    assert first != other
