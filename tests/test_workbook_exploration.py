from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from openpyxl import Workbook
import pytest

from ledgerflow.ingestion.explore import SectionSpec, explore, read_workbook


def test_profile_sections_and_keep_original_bytes(tmp_path: Path) -> None:
    source = tmp_path / "workbook.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Report"
    sheet.append(["Title"])
    sheet.append(["ID", None, "Amount"])
    sheet.append(["A", None, 10])
    sheet.append([])
    sheet.append(["A", None, 10])
    sheet.append([None, None, "10"])
    sheet.append(["Total", None, "=SUM(C3:C6)"])
    sheet.append(["Item", "Amount"])
    sheet.append(["Fee", 3])
    workbook.create_sheet("Empty")
    workbook.save(source)
    before = sha256(source.read_bytes()).digest()

    report, empty = explore(read_workbook(source), {"Report": (
        SectionSpec(2, 7, keys=(("ID",),)), SectionSpec(8, 9, "second section"),
    )})["worksheets"]

    assert report["observed_dimensions"] == [9, 3]
    assert report["empty_rows_within_extent"] == [4]
    assert report["formulas"] == 1
    assert report["formulas_with_saved_values"] == 0
    first, second = report["sections"]
    assert first["summary_rows"] == [7]
    assert first["record_count"] == 3
    assert first["candidate_keys"] == [{"columns": ["ID"], "missing_rows": 1, "groups": 1, "excess_rows": 1}]
    assert first["exact_duplicates"] == {"groups": 1, "excess_rows": 1}
    assert first["columns"][1]["missing"] == 3
    assert first["columns"][2]["types"] == {"n": 2, "s": 1}
    assert first["columns"][2]["mixed_types"] is True
    assert second["record_count"] == 1
    assert empty["observed_dimensions"] == [0, 0]
    assert empty["sections"] == []
    assert sha256(source.read_bytes()).digest() == before


def test_formula_zero_cache_and_underreported_dimension(tmp_path: Path) -> None:
    source = tmp_path / "original.xlsx"
    patched = tmp_path / "underreported.xlsx"
    workbook = Workbook()
    workbook.active.append(["Reference", "Amount", None, "Notes"])
    workbook.active.append(["R1", "=1-1", None, "valid zero"])
    workbook.save(source)
    with ZipFile(source) as original, ZipFile(patched, "w") as result:
        for name in original.namelist():
            content = original.read(name)
            if name == "xl/worksheets/sheet1.xml":
                namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
                tree = ElementTree.fromstring(content)
                dimension = tree.find(f"{namespace}dimension")
                dimension.set("ref", "A1:A1")
                formula = tree.find(f".//{namespace}c[@r='B2']/{namespace}v")
                formula.text = "0"
                content = ElementTree.tostring(tree)
            result.writestr(name, content)

    sheets = read_workbook(patched)
    report, = explore(sheets)["worksheets"]
    assert report["declared_dimensions"] == [1, 1]
    assert report["observed_dimensions"] == [2, 4]
    assert report["empty_columns_within_extent"] == ["C"]
    assert report["formulas_with_saved_values"] == 1
    assert sheets["Sheet"].rows[1].cell(2).effective_value == 0


def test_invalid_configured_header_is_explicit(tmp_path: Path) -> None:
    source = tmp_path / "workbook.xlsx"
    workbook = Workbook()
    workbook.active.append(["ID", "Amount"])
    workbook.save(source)
    with pytest.raises(ValueError, match="Invalid section range"):
        explore(read_workbook(source), {"Sheet": (SectionSpec(3),)})
