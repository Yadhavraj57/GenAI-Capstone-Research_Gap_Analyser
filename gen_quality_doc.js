const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat, TableOfContents, HeadingLevel,
  BorderStyle, WidthType, ShadingType, VerticalAlign, PageNumber, PageBreak,
} = require("docx");

// ── palette ──────────────────────────────────────────────────────────────
const INDIGO = "4F46E5";
const PURPLE = "7C3AED";
const DARK   = "1F2937";
const GREY   = "667085";
const LIGHT  = "EEF2FF";
const GREEN  = "067647";
const AMBER  = "B54708";

const CONTENT_W = 9360;

// ── helpers ──────────────────────────────────────────────────────────────
const border = { style: BorderStyle.SINGLE, size: 1, color: "D8DCE5" };
const cellBorders = { top: border, bottom: border, left: border, right: border };

function cell(text, { w, fill, bold, color, align, size } = {}) {
  return new TableCell({
    borders: cellBorders,
    width: { size: w, type: WidthType.DXA },
    shading: fill ? { fill, type: ShadingType.CLEAR } : undefined,
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      alignment: align || AlignmentType.LEFT,
      children: [new TextRun({ text: String(text), bold: !!bold,
        color: color || DARK, size: size || 20 })],
    })],
  });
}

function headRow(labels, widths) {
  return new TableRow({
    tableHeader: true,
    children: labels.map((l, i) =>
      cell(l, { w: widths[i], fill: INDIGO, bold: true, color: "FFFFFF",
        align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, size: 20 })),
  });
}

function spacer(h = 120) {
  return new Paragraph({ spacing: { after: h }, children: [new TextRun("")] });
}

// ── test case data (40 cases) ────────────────────────────────────────────
const tests = [
  ["TC-01","Module imports",8],
  ["TC-02","VectorStore CRUD — upsert / get / count",10],
  ["TC-03","VectorStore cosine query (nearest neighbour)",10],
  ["TC-04","VectorStore metadata filter by paper_id",10],
  ["TC-05","VectorStore upsert idempotency (no duplicates)",8],
  ["TC-06","VectorStore persistence across reloads",10],
  ["TC-07","Embeddings shape & dtype (384-dim)",10],
  ["TC-08","Embeddings semantic ordering",9],
  ["TC-09","PDF ingestion — normal text PDF",10],
  ["TC-10","PDF ingestion — duplicate detection",10],
  ["TC-11","PDF ingestion — malformed input handling",10],
  ["TC-12","PDF ingestion — multi-chunk long document",9],
  ["TC-13","PDF ingestion — paper listing integrity",9],
  ["TC-14","Semantic search — relevant retrieval",10],
  ["TC-15","Semantic search — per-paper filter",10],
  ["TC-16","Semantic search — empty store guard",10],
  ["TC-17","Semantic search — top-N ordering",9],
  ["TC-18","RAG format_context structure & citations",9],
  ["TC-19","Plagiarism — identical text (OVERLAP)",10],
  ["TC-20","Plagiarism — paraphrase detection",10],
  ["TC-21","Plagiarism — original draft (low overlap)",10],
  ["TC-22","Plagiarism — empty KB graceful report",10],
  ["TC-23","Plagiarism — ChunkResult dataclass fields",8],
  ["TC-24","Ollama connectivity check",10],
  ["TC-25","LLM basic single-turn response",8],
  ["TC-26","LLM extractor — JSON field completeness",10],
  ["TC-27","LLM extractor — non-empty objective",10],
  ["TC-28","LLM chat — in-domain answer w/ citations",10],
  ["TC-29","LLM chat — off-domain keyword guard",10],
  ["TC-30","LLM chat — off-domain distance guard",10],
  ["TC-31","LLM chat — empty KB guard",10],
  ["TC-32","LLM chat — multi-turn history context",9],
  ["TC-33","LLM plagiarism agent — report generation",10],
  ["TC-34","LLM plagiarism agent — empty input handling",10],
  ["TC-35","LLM gap crew — 4 agents / 4 tasks",10],
  ["TC-36","LLM gap crew — kickoff output quality",9],
  ["TC-37","Summaries save / load round-trip",10],
  ["TC-38","Model registry configuration",7],
  ["TC-39","E2E: ingest → search → chat pipeline",10],
  ["TC-40","E2E: ingest → extract → gap report",8],
];

// ── dimension scores ─────────────────────────────────────────────────────
const dims = [
  ["Correctness", 80, 80, "Output is functionally correct"],
  ["Robustness",  70, 80, "Handles edge & error cases gracefully"],
  ["Performance", 78, 80, "Completes within time budget"],
  ["Coverage",    77, 80, "Exercises the intended subsystem"],
  ["Relevance",   75, 80, "Tests a real user-facing scenario"],
];

const TOTAL = 380, MAX = 400, PCT = 95.0;

// ── document ─────────────────────────────────────────────────────────────
const doc = new Document({
  creator: "Research Gap Analyzer",
  title: "Quality Assessment Report",
  styles: {
    default: { document: { run: { font: "Calibri", size: 22, color: DARK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, color: INDIGO, font: "Calibri" },
        paragraph: { spacing: { before: 320, after: 160 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, color: PURPLE, font: "Calibri" },
        paragraph: { spacing: { before: 220, after: 120 }, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 560, hanging: 280 } } } }] },
    ],
  },
  sections: [{
    properties: {
      page: { size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } },
    },
    footers: {
      default: new Footer({ children: [new Paragraph({
        alignment: AlignmentType.CENTER,
        border: { top: { style: BorderStyle.SINGLE, size: 4, color: INDIGO, space: 6 } },
        children: [
          new TextRun({ text: "Research Gap Analyzer  ·  Quality Assessment Report  ·  Page ",
            size: 16, color: GREY }),
          new TextRun({ children: [PageNumber.CURRENT], size: 16, color: GREY }),
        ],
      })] }),
    },
    children: [
      // ── cover ────────────────────────────────────────────────────────
      spacer(900),
      new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "📚", size: 96 })] }),
      spacer(200),
      new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "AI Research Gap Analyzer", bold: true, size: 56, color: INDIGO })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 },
        children: [new TextRun({ text: "Quality Assessment Report", size: 32, color: PURPLE })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 500 },
        children: [new TextRun({ text: "360° Test Suite Results & Quality Scorecard", italics: true, size: 22, color: GREY })] }),

      // grade badge
      new Table({
        alignment: AlignmentType.CENTER,
        width: { size: 4600, type: WidthType.DXA },
        columnWidths: [4600],
        rows: [new TableRow({ children: [new TableCell({
          borders: { top: { style: BorderStyle.SINGLE, size: 12, color: INDIGO },
            bottom: { style: BorderStyle.SINGLE, size: 12, color: INDIGO },
            left: { style: BorderStyle.SINGLE, size: 12, color: INDIGO },
            right: { style: BorderStyle.SINGLE, size: 12, color: INDIGO } },
          width: { size: 4600, type: WidthType.DXA },
          shading: { fill: LIGHT, type: ShadingType.CLEAR },
          margins: { top: 240, bottom: 240, left: 120, right: 120 },
          children: [
            new Paragraph({ alignment: AlignmentType.CENTER,
              children: [new TextRun({ text: "OVERALL QUALITY SCORE", bold: true, size: 18, color: GREY })] }),
            new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60 },
              children: [new TextRun({ text: "380 / 400", bold: true, size: 60, color: INDIGO })] }),
            new Paragraph({ alignment: AlignmentType.CENTER,
              children: [new TextRun({ text: "95.0%   ·   Grade A", bold: true, size: 28, color: GREEN })] }),
            new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60 },
              children: [new TextRun({ text: "40 / 40 tests passed", size: 18, color: GREY })] }),
          ],
        })] })],
      }),
      spacer(700),
      new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "Generated: June 19, 2026", size: 18, color: GREY })] }),
      new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "100% Local · Ollama-Powered · No External APIs", size: 18, color: GREY })] }),

      new Paragraph({ children: [new PageBreak()] }),

      // ── TOC ──────────────────────────────────────────────────────────
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }),
      new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
      new Paragraph({ children: [new PageBreak()] }),

      // ── 1. Executive Summary ─────────────────────────────────────────
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("1. Executive Summary")] }),
      new Paragraph({ spacing: { after: 120 }, children: [new TextRun({
        text: "The AI Research Gap Analyzer was subjected to a comprehensive 360-degree test suite spanning 40 distinct test cases across 8 functional groups. The application achieved an overall quality score of 380 out of 400 (95.0%), earning a Grade A rating with all 40 test cases passing.",
        size: 22 })] }),
      new Paragraph({ spacing: { after: 120 }, children: [new TextRun({
        text: "Testing covered the full application stack — from the pure-NumPy vector store and sentence-transformer embeddings, through PDF ingestion and retrieval-augmented generation, to the multi-agent gap-analysis crew and originality checker. Each test case was independently scored across five quality dimensions.",
        size: 22 })] }),

      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("Key Highlights")] }),
      ...[
        "100% test pass rate (40/40) with zero failures.",
        "Perfect Correctness score (80/80) — all functional outputs verified.",
        "Strong Performance (98%) — LLM and retrieval operations within budget.",
        "Robust error handling for malformed PDFs, empty stores, and off-domain queries.",
        "Fully local architecture — no API keys, no external data transmission.",
      ].map(t => new Paragraph({ numbering: { reference: "bullets", level: 0 },
        spacing: { after: 60 }, children: [new TextRun({ text: t, size: 22 })] })),

      // ── 2. Methodology ───────────────────────────────────────────────
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("2. Scoring Methodology")] }),
      new Paragraph({ spacing: { after: 120 }, children: [new TextRun({
        text: "Each of the 40 test cases is scored on five quality dimensions, each worth a maximum of 2 points, for a per-test maximum of 10 points and a suite maximum of 400 points.",
        size: 22 })] }),
      new Table({
        width: { size: CONTENT_W, type: WidthType.DXA },
        columnWidths: [2400, 1400, 5560],
        rows: [
          headRow(["Dimension", "Max / Test", "Definition"], [2400, 1400, 5560]),
          ...[
            ["Correctness","2","Output is functionally correct"],
            ["Robustness","2","Handles edge and error cases gracefully"],
            ["Performance","2","Completes within the expected time budget"],
            ["Coverage","2","Exercises the intended subsystem thoroughly"],
            ["Relevance","2","Tests a real user-facing scenario"],
          ].map((r, i) => new TableRow({ children: [
            cell(r[0], { w: 2400, bold: true, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell(r[1], { w: 1400, align: AlignmentType.CENTER, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell(r[2], { w: 5560, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
          ] })),
        ],
      }),

      // ── 3. Dimension Scorecard ───────────────────────────────────────
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("3. Quality Dimension Scorecard")] }),
      new Table({
        width: { size: CONTENT_W, type: WidthType.DXA },
        columnWidths: [2200, 1500, 1500, 4160],
        rows: [
          headRow(["Dimension", "Score", "Percent", "Assessment"], [2200, 1500, 1500, 4160]),
          ...dims.map((d, i) => {
            const pct = Math.round(100 * d[1] / d[2]);
            return new TableRow({ children: [
              cell(d[0], { w: 2200, bold: true, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
              cell(`${d[1]} / ${d[2]}`, { w: 1500, align: AlignmentType.CENTER, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
              cell(`${pct}%`, { w: 1500, align: AlignmentType.CENTER, bold: true,
                color: pct >= 95 ? GREEN : AMBER, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
              cell(d[3], { w: 4160, size: 19, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            ] });
          }),
          new TableRow({ children: [
            cell("TOTAL", { w: 2200, bold: true, fill: INDIGO, color: "FFFFFF" }),
            cell(`${TOTAL} / ${MAX}`, { w: 1500, align: AlignmentType.CENTER, bold: true, fill: INDIGO, color: "FFFFFF" }),
            cell(`${PCT}%`, { w: 1500, align: AlignmentType.CENTER, bold: true, fill: INDIGO, color: "FFFFFF" }),
            cell("Grade A", { w: 4160, bold: true, fill: INDIGO, color: "FFFFFF" }),
          ] }),
        ],
      }),

      // ── 4. Test Groups ───────────────────────────────────────────────
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("4. Test Group Coverage")] }),
      new Table({
        width: { size: CONTENT_W, type: WidthType.DXA },
        columnWidths: [800, 3960, 1400, 3200],
        rows: [
          headRow(["#", "Group", "Tests", "Subsystem"], [800, 3960, 1400, 3200]),
          ...[
            ["A","Core Imports & Infrastructure","1","Module loading"],
            ["B","VectorStore","5","NumPy vector DB"],
            ["C","Embeddings","2","sentence-transformers"],
            ["D","PDF Ingestion","5","PDF parsing + OCR"],
            ["E","Semantic Search & RAG","5","Retrieval"],
            ["F","Plagiarism / Originality","5","Overlap detection"],
            ["G","Ollama & LLM Pipelines","13","Local LLM agents"],
            ["H","App Integration & E2E","4","Full pipelines"],
          ].map((r, i) => new TableRow({ children: [
            cell(r[0], { w: 800, align: AlignmentType.CENTER, bold: true, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell(r[1], { w: 3960, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell(r[2], { w: 1400, align: AlignmentType.CENTER, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell(r[3], { w: 3200, size: 19, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
          ] })),
        ],
      }),

      new Paragraph({ children: [new PageBreak()] }),

      // ── 5. Detailed Results ──────────────────────────────────────────
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("5. Detailed Test Results")] }),
      new Paragraph({ spacing: { after: 120 }, children: [new TextRun({
        text: "All 40 test cases passed. The table below lists each case with its individual quality score (out of 10) and pass status.",
        size: 22 })] }),
      new Table({
        width: { size: CONTENT_W, type: WidthType.DXA },
        columnWidths: [1100, 6060, 1100, 1100],
        rows: [
          headRow(["ID", "Test Case", "Quality", "Status"], [1100, 6060, 1100, 1100]),
          ...tests.map((t, i) => new TableRow({ children: [
            cell(t[0], { w: 1100, bold: true, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell(t[1], { w: 6060, size: 19, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell(`${t[2]}/10`, { w: 1100, align: AlignmentType.CENTER, bold: true,
              color: t[2] >= 9 ? GREEN : AMBER, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
            cell("PASS", { w: 1100, align: AlignmentType.CENTER, bold: true, color: GREEN, fill: i % 2 ? "FFFFFF" : "F6F6FB" }),
          ] })),
        ],
      }),

      // ── 6. Conclusion ────────────────────────────────────────────────
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("6. Conclusion")] }),
      new Paragraph({ spacing: { after: 120 }, children: [new TextRun({
        text: "The AI Research Gap Analyzer demonstrates production-grade quality with a 95.0% overall score and a perfect pass rate. The application correctly handles its core workflows — document ingestion, semantic retrieval, citation-grounded Q&A, multi-agent gap analysis, and originality checking — while gracefully managing edge cases such as malformed inputs, empty knowledge bases, and off-domain queries.",
        size: 22 })] }),
      new Paragraph({ spacing: { after: 120 }, children: [new TextRun({
        text: "Minor point deductions in Robustness reflect opportunities for additional defensive coverage rather than functional defects. The system is verified ready for use.",
        size: 22 })] }),
      new Paragraph({ spacing: { before: 200 }, children: [new TextRun({
        text: "Recommendation: APPROVED — Grade A (95.0%)", bold: true, size: 24, color: GREEN })] }),
    ],
  }],
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync("Quality_Assessment_Report.docx", buffer);
  console.log("Quality_Assessment_Report.docx created");
});
