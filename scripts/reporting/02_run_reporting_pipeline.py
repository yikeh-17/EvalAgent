#!/usr/bin/env python3
"""
Run the reporting pipeline for benchmark evaluation results.

Pipeline:
    1. Read benchmark evaluation summary and error cases.
    2. Build JSON and Markdown diagnostic reports.
    3. Validate the generated report files.
    4. Print a concise final report summary.

Example:
    python scripts/reporting/02_run_reporting_pipeline.py \
        --summary data/benchmark_evaluation/results/qwen_vl_plus_summary.json \
        --errors data/benchmark_evaluation/results/qwen_vl_plus_error_cases.jsonl \
        --model-key qwen_vl_plus \
        --overwrite
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_BUILDER = (
    PROJECT_ROOT
    / "scripts/reporting/01_build_diagnostic_report.py"
)

DEFAULT_SUMMARY_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/results/"
    "qwen_vl_plus_summary.json"
)

DEFAULT_ERROR_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/results/"
    "qwen_vl_plus_error_cases.jsonl"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/reports"
)


def validate_file(
    path: Path,
    description: str,
) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{description} does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"{description} is not a file: {path}"
        )


def read_json(path: Path) -> dict[str, Any]:
    validate_file(path, "JSON file")

    value = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(value, dict):
        raise ValueError(
            f"Expected a JSON object in: {path}"
        )

    return value


def count_jsonl_rows(path: Path) -> int:
    validate_file(path, "JSONL file")

    with path.open("r", encoding="utf-8") as file:
        return sum(
            1
            for line in file
            if line.strip()
        )


def run_command(
    command: list[str],
    step_name: str,
) -> None:
    print()
    print("=" * 80)
    print(step_name)
    print("=" * 80)
    print("Command:")
    print(" ".join(command))
    print()

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{step_name} failed with exit code "
            f"{result.returncode}."
        )


def infer_model_key(
    summary: dict[str, Any],
    fallback: str | None,
) -> str:
    if fallback:
        return fallback.strip()

    model_keys = summary.get("model_keys")

    if isinstance(model_keys, list) and model_keys:
        model_key = str(model_keys[0]).strip()

        if model_key:
            return model_key

    return "unknown_model"


def build_output_paths(
    output_dir: Path,
    model_key: str,
) -> tuple[Path, Path, Path]:
    json_output = (
        output_dir
        / f"{model_key}_diagnostic_report.json"
    )

    markdown_output = (
        output_dir
        / f"{model_key}_diagnostic_report.md"
    )

    docx_output = (
        output_dir
        / f"{model_key}_diagnostic_report.docx"
    )

    return json_output, markdown_output, docx_output


def clean_inline_markdown(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)

    for marker in ["**", "__", "*", "_"]:
        text = text.replace(marker, "")

    return text.strip()


def xml_text(text: str) -> str:
    return escape(text, {'"': "&quot;"})


def docx_paragraph(
    text: str,
    style: str | None = None,
) -> str:
    text_xml = xml_text(text)
    style_xml = ""
    if style:
        style_xml = (
            "<w:pPr>"
            f'<w:pStyle w:val="{style}"/>'
            "</w:pPr>"
        )

    return (
        "<w:p>"
        f"{style_xml}"
        "<w:r>"
        f'<w:t xml:space="preserve">{text_xml}</w:t>'
        "</w:r>"
        "</w:p>"
    )


def is_table_separator(cells: list[str]) -> bool:
    if not cells:
        return False

    return all(
        bool(re.fullmatch(r":?-{3,}:?", cell.strip()))
        for cell in cells
    )


def parse_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]

    return [
        clean_inline_markdown(cell)
        for cell in stripped.split("|")
    ]


def docx_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""

    max_columns = max(len(row) for row in rows)
    cell_width = max(1200, int(9000 / max_columns))

    row_xml_parts: list[str] = []
    for row in rows:
        padded_row = row + [""] * (max_columns - len(row))
        cell_xml_parts = []
        for cell in padded_row:
            cell_xml_parts.append(
                "<w:tc>"
                "<w:tcPr>"
                f'<w:tcW w:w="{cell_width}" w:type="dxa"/>'
                "</w:tcPr>"
                f"{docx_paragraph(cell)}"
                "</w:tc>"
            )
        row_xml_parts.append(
            "<w:tr>"
            f"{''.join(cell_xml_parts)}"
            "</w:tr>"
        )

    borders = (
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        "</w:tblBorders>"
    )

    return (
        "<w:tbl>"
        "<w:tblPr>"
        '<w:tblW w:w="0" w:type="auto"/>'
        f"{borders}"
        "</w:tblPr>"
        f"{''.join(row_xml_parts)}"
        "</w:tbl>"
    )


def markdown_to_docx(markdown_path: Path, docx_path: Path) -> None:
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    body_parts: list[str] = []
    index = 0
    in_code_block = False

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_block = not in_code_block
            index += 1
            continue

        if in_code_block:
            if stripped:
                body_parts.append(
                    docx_paragraph(
                        stripped,
                        style="CodeBlock",
                    )
                )
            index += 1
            continue

        if not stripped:
            index += 1
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            rows: list[list[str]] = []
            while index < len(lines):
                table_line = lines[index].strip()
                if not (table_line.startswith("|") and "|" in table_line[1:]):
                    break
                cells = parse_table_row(table_line)
                if not is_table_separator(cells):
                    rows.append(cells)
                index += 1
            body_parts.append(docx_table(rows))
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            level = min(len(heading_match.group(1)), 3)
            body_parts.append(
                docx_paragraph(
                    clean_inline_markdown(heading_match.group(2)),
                    style=f"Heading{level}",
                )
            )
            index += 1
            continue

        bullet_match = re.match(r"^[-+]\s+(.+)$", stripped)
        if bullet_match:
            body_parts.append(
                docx_paragraph(
                    f"- {clean_inline_markdown(bullet_match.group(1))}"
                )
            )
            index += 1
            continue

        numbered_match = re.match(r"^\d+[.)]\s+(.+)$", stripped)
        if numbered_match:
            body_parts.append(
                docx_paragraph(
                    clean_inline_markdown(stripped)
                )
            )
            index += 1
            continue

        body_parts.append(
            docx_paragraph(
                clean_inline_markdown(stripped)
            )
        )
        index += 1

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" '
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        'xmlns:o="urn:schemas-microsoft-com:office:office" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
        'xmlns:v="urn:schemas-microsoft-com:vml" '
        'xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:w10="urn:schemas-microsoft-com:office:word" '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
        'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" '
        'xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk" '
        'xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml" '
        'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
        'mc:Ignorable="w14 wp14">'
        "<w:body>"
        f"{''.join(body_parts)}"
        "<w:sectPr>"
        '<w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="720" w:footer="720" w:gutter="0"/>'
        "</w:sectPr>"
        "</w:body>"
        "</w:document>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/>'
        '<w:qFormat/>'
        "</w:style>"
        '<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/>'
        '<w:basedOn w:val="Normal"/>'
        '<w:next w:val="Normal"/>'
        '<w:qFormat/>'
        '<w:pPr><w:spacing w:before="240" w:after="120"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="32"/></w:rPr>'
        "</w:style>"
        '<w:style w:type="paragraph" w:styleId="Heading2">'
        '<w:name w:val="heading 2"/>'
        '<w:basedOn w:val="Normal"/>'
        '<w:next w:val="Normal"/>'
        '<w:qFormat/>'
        '<w:pPr><w:spacing w:before="200" w:after="100"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="26"/></w:rPr>'
        "</w:style>"
        '<w:style w:type="paragraph" w:styleId="Heading3">'
        '<w:name w:val="heading 3"/>'
        '<w:basedOn w:val="Normal"/>'
        '<w:next w:val="Normal"/>'
        '<w:qFormat/>'
        '<w:pPr><w:spacing w:before="160" w:after="80"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="22"/></w:rPr>'
        "</w:style>"
        '<w:style w:type="paragraph" w:styleId="CodeBlock">'
        '<w:name w:val="Code Block"/>'
        '<w:basedOn w:val="Normal"/>'
        '<w:pPr><w:spacing w:before="60" w:after="60"/></w:pPr>'
        '<w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/><w:sz w:val="19"/></w:rPr>'
        "</w:style>"
        "</w:styles>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" '
        'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        "</Types>"
    )

    package_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
        'Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" '
        'Target="docProps/app.xml"/>'
        "</Relationships>"
    )

    document_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        "</Relationships>"
    )

    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        "<dc:title>EvalAgent Diagnostic Report</dc:title>"
        "<dc:creator>EvalAgent</dc:creator>"
        "</cp:coreProperties>"
    )

    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        "<Application>EvalAgent</Application>"
        "</Properties>"
    )

    docx_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with zipfile.ZipFile(
        docx_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml)
        archive.writestr("_rels/.rels", package_rels_xml)
        archive.writestr("word/document.xml", document_xml)
        archive.writestr("word/styles.xml", styles_xml)
        archive.writestr("word/_rels/document.xml.rels", document_rels_xml)
        archive.writestr("docProps/core.xml", core_xml)
        archive.writestr("docProps/app.xml", app_xml)


def print_final_summary(
    report_path: Path,
    markdown_path: Path,
    docx_path: Path,
    error_count: int,
) -> None:
    report = read_json(report_path)

    overall = report.get("overall", {})
    review_status = report.get(
        "review_status",
        {},
    )

    strengths = report.get(
        "strengths",
        [],
    )

    weaknesses = report.get(
        "weaknesses",
        [],
    )

    recommendations = report.get(
        "recommendations",
        [],
    )

    print()
    print("=" * 80)
    print("Reporting pipeline completed")
    print("=" * 80)
    print(
        "Model:",
        report.get("model_key"),
    )
    print(
        "Total:",
        overall.get("total"),
    )
    print(
        "Correct:",
        overall.get("correct"),
    )
    print(
        "Incorrect:",
        overall.get("incorrect"),
    )
    print(
        "Accuracy:",
        overall.get("accuracy"),
    )
    print(
        "Performance level:",
        overall.get("level_label"),
    )
    print(
        "Strength count:",
        len(strengths),
    )
    print(
        "Weakness count:",
        len(weaknesses),
    )
    print(
        "Error case count:",
        error_count,
    )
    print(
        "Recommendation count:",
        len(recommendations),
    )
    print(
        "Needs manual review:",
        bool(
            review_status.get(
                "needs_manual_review",
                False,
            )
        ),
    )
    print()
    print(
        "JSON report:",
        report_path,
    )
    print(
        "Markdown report:",
        markdown_path,
    )
    print(
        "DOCX report:",
        docx_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run capability diagnostic report generation."
        )
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_FILE,
        help="Evaluation summary JSON file.",
    )

    parser.add_argument(
        "--errors",
        type=Path,
        default=DEFAULT_ERROR_FILE,
        help="Evaluation error cases JSONL file.",
    )

    parser.add_argument(
        "--model-key",
        default=None,
        help=(
            "Model key used in output filenames. "
            "If omitted, infer it from summary.json."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated reports.",
    )

    parser.add_argument(
        "--min-samples",
        type=int,
        default=3,
        help=(
            "Minimum sample count required before "
            "assigning strong/moderate/weak labels."
        ),
    )

    parser.add_argument(
        "--strong-threshold",
        type=float,
        default=0.75,
        help="Accuracy threshold for strong performance.",
    )

    parser.add_argument(
        "--moderate-threshold",
        type=float,
        default=0.50,
        help="Accuracy threshold for moderate performance.",
    )

    parser.add_argument(
        "--max-error-cases",
        type=int,
        default=5,
        help="Maximum representative error cases.",
    )

    parser.add_argument(
        "--recommendation-trace",
        type=Path,
        default=None,
        help="Optional KAG-lite recommendation trace JSONL.",
    )

    parser.add_argument(
        "--stability-report",
        type=Path,
        default=None,
        help="Optional prediction stability report JSON.",
    )

    parser.add_argument(
        "--kag-dir",
        type=Path,
        default=None,
        help="Optional directory containing global KAG profile JSONL files.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing report files.",
    )

    args = parser.parse_args()

    summary_path = args.summary.resolve()
    error_path = args.errors.resolve()
    output_dir = args.output_dir.resolve()

    validate_file(
        REPORT_BUILDER,
        "Report builder script",
    )
    validate_file(
        summary_path,
        "Evaluation summary",
    )
    validate_file(
        error_path,
        "Error cases file",
    )
    if args.recommendation_trace is not None:
        validate_file(
            args.recommendation_trace.resolve(),
            "Recommendation trace file",
        )
    if args.stability_report is not None:
        validate_file(
            args.stability_report.resolve(),
            "Prediction stability report",
        )
    if args.kag_dir is not None and not args.kag_dir.resolve().is_dir():
        raise NotADirectoryError(
            f"KAG profile directory does not exist: {args.kag_dir.resolve()}"
        )

    if args.min_samples <= 0:
        raise ValueError(
            "--min-samples must be greater than 0."
        )

    if not (
        0.0
        <= args.moderate_threshold
        <= args.strong_threshold
        <= 1.0
    ):
        raise ValueError(
            "Thresholds must satisfy: "
            "0 <= moderate <= strong <= 1."
        )

    if args.max_error_cases < 0:
        raise ValueError(
            "--max-error-cases must be non-negative."
        )

    summary = read_json(summary_path)

    model_key = infer_model_key(
        summary=summary,
        fallback=args.model_key,
    )

    json_output, markdown_output, docx_output = (
        build_output_paths(
            output_dir=output_dir,
            model_key=model_key,
        )
    )

    if not args.overwrite:
        existing_files = [
            path
            for path in [
                json_output,
                markdown_output,
                docx_output,
            ]
            if path.exists()
        ]

        if existing_files:
            existing_text = "\n".join(
                str(path)
                for path in existing_files
            )

            raise FileExistsError(
                "Report output already exists. "
                "Use --overwrite to replace it:\n"
                f"{existing_text}"
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        sys.executable,
        str(REPORT_BUILDER),
        "--summary",
        str(summary_path),
        "--errors",
        str(error_path),
        "--json-output",
        str(json_output),
        "--markdown-output",
        str(markdown_output),
        "--min-samples",
        str(args.min_samples),
        "--strong-threshold",
        str(args.strong_threshold),
        "--moderate-threshold",
        str(args.moderate_threshold),
        "--max-error-cases",
        str(args.max_error_cases),
    ]
    if args.recommendation_trace is not None:
        command.extend(
            [
                "--recommendation-trace",
                str(args.recommendation_trace.resolve()),
            ]
        )
    if args.stability_report is not None:
        command.extend(
            [
                "--stability-report",
                str(args.stability_report.resolve()),
            ]
        )
    if args.kag_dir is not None:
        command.extend(
            [
                "--kag-dir",
                str(args.kag_dir.resolve()),
            ]
        )

    run_command(
        command,
        "Step 1/3: Building diagnostic report",
    )

    validate_file(
        json_output,
        "Generated JSON report",
    )
    validate_file(
        markdown_output,
        "Generated Markdown report",
    )

    print()
    print("=" * 80)
    print("Step 2/3: Exporting Word report")
    print("=" * 80)
    markdown_to_docx(
        markdown_path=markdown_output,
        docx_path=docx_output,
    )
    validate_file(
        docx_output,
        "Generated DOCX report",
    )
    report_data = read_json(json_output)
    output_files = report_data.setdefault(
        "output_files",
        {},
    )
    if isinstance(output_files, dict):
        output_files["docx"] = str(docx_output.resolve())
        json_output.write_text(
            json.dumps(
                report_data,
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        "DOCX report exists:",
        docx_output.exists(),
    )

    error_count = count_jsonl_rows(
        error_path
    )

    print()
    print("=" * 80)
    print("Step 3/3: Validating generated reports")
    print("=" * 80)
    print(
        "JSON report exists:",
        json_output.exists(),
    )
    print(
        "Markdown report exists:",
        markdown_output.exists(),
    )
    print(
        "DOCX report exists:",
        docx_output.exists(),
    )
    print(
        "Error cases:",
        error_count,
    )

    print_final_summary(
        report_path=json_output,
        markdown_path=markdown_output,
        docx_path=docx_output,
        error_count=error_count,
    )


if __name__ == "__main__":
    main()
