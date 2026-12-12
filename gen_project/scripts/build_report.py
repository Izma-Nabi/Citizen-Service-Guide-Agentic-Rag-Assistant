"""Build the six-page AI4009 AskAgent project report."""

import json
from pathlib import Path

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "AskAgent_Citizen_Service_Guide_Report.pdf"
RESULTS = ROOT / "evaluation" / "results" / "evaluation_results.json"
GRAPH = ROOT / "docs" / "langgraph_graph.png"

GREEN = colors.HexColor("#0B6B53")
TEAL = colors.HexColor("#16A085")
NAVY = colors.HexColor("#172A3A")
LIGHT = colors.HexColor("#EEF6F3")
GREY = colors.HexColor("#667085")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D7E5E0"))
    canvas.line(18 * mm, 14 * mm, 192 * mm, 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 9 * mm, "AI4009 Generative AI Project | AskAgent Citizen Service Guide")
    canvas.drawRightString(192 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def metric_chart(summary):
    drawing = Drawing(480, 210)
    chart = VerticalBarChart()
    chart.x, chart.y, chart.height, chart.width = 45, 35, 140, 405
    labels = ["Recall@3", "Correctness", "Faithfulness", "Tools", "Refusals"]
    versions = ["V1_closed_book", "V2_AskAgent_RAG", "V3_AskAgent_CRAG"]
    data = []
    for version in versions:
        row = summary[version]
        data.append([
            row["recall_at_3"] * 100,
            row["correctness_1_5"] / 5 * 100,
            row["faithfulness_1_5"] / 5 * 100,
            row["tool_accuracy"] * 100,
            row["refusal_accuracy"] * 100,
        ])
    chart.data = data
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.valueMin, chart.valueAxis.valueMax, chart.valueAxis.valueStep = 0, 100, 20
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = colors.HexColor("#A9B8C2")
    chart.bars[1].fillColor = colors.HexColor("#5C87A0")
    chart.bars[2].fillColor = TEAL
    chart.barSpacing = 2
    drawing.add(chart)
    drawing.add(String(45, 190, "Normalized score (%)", fontName="Helvetica-Bold", fontSize=9, fillColor=NAVY))
    for i, (name, color) in enumerate([("V1", chart.bars[0].fillColor), ("V2", chart.bars[1].fillColor), ("V3", chart.bars[2].fillColor)]):
        drawing.add(String(300 + i * 50, 190, name, fontSize=9, fillColor=color))
    return drawing


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleX", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=28, leading=32, textColor=NAVY, alignment=TA_CENTER, spaceAfter=12))
    styles.add(ParagraphStyle(name="SubX", parent=styles["Normal"], fontSize=13, leading=18,
                              textColor=GREEN, alignment=TA_CENTER, spaceAfter=14))
    styles.add(ParagraphStyle(name="H1X", parent=styles["Heading1"], fontName="Helvetica-Bold",
                              fontSize=19, leading=22, textColor=NAVY, spaceAfter=9))
    styles.add(ParagraphStyle(name="H2X", parent=styles["Heading2"], fontName="Helvetica-Bold",
                              fontSize=12.5, leading=15, textColor=GREEN, spaceBefore=6, spaceAfter=4))
    styles.add(ParagraphStyle(name="BodyX", parent=styles["BodyText"], fontSize=9.4, leading=13.2,
                              textColor=colors.HexColor("#25313B"), spaceAfter=5))
    styles.add(ParagraphStyle(name="SmallX", parent=styles["BodyText"], fontSize=7.8, leading=10.5,
                              textColor=GREY, spaceAfter=3))
    styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontSize=10, leading=14,
                              textColor=NAVY, backColor=LIGHT, borderColor=TEAL, borderWidth=1,
                              borderPadding=8, spaceBefore=6, spaceAfter=8))

    doc = BaseDocTemplate(str(OUT), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
                          topMargin=16 * mm, bottomMargin=20 * mm,
                          title="AskAgent Citizen Service Guide", author="Zainab and project team")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates(PageTemplate(id="report", frames=[frame], onPage=footer))
    story = []

    # Page 1
    story += [Spacer(1, 17 * mm), Paragraph("AskAgent Citizen Service Guide", styles["TitleX"]),
              Paragraph("Agentic RAG for Pakistan public-service guidance", styles["SubX"]),
              Spacer(1, 5 * mm),
              Paragraph("AI4009 Generative AI Project | Option 1, Track 3", styles["Callout"]),
              Paragraph("Project objective", styles["H2X"]),
              Paragraph("Build a grounded assistant over 30 citizen-service guides. The system retrieves three to five passages, cites the corresponding document and official portal field, calls deterministic fee and processing-date tools, and refuses questions that the corpus cannot support.", styles["BodyX"]),
              Paragraph("Final implementation", styles["H2X"]),
              Paragraph("The corrected V3 system uses Chroma, the open-source all-MiniLM-L6-v2 embedding model, and a compiled LangGraph workflow. A simplified Corrective RAG loop grades retrieval relevance, rewrites weak queries and retries at most twice before answer verification.", styles["BodyX"]),
              Paragraph("Verified outcome", styles["H2X"]),
              Paragraph("The reproducible 30-question test contains 18 document questions, eight tool questions and four unanswerable questions. V3 achieved Recall@3 = 1.00, tool accuracy = 1.00 and refusal accuracy = 1.00 under the offline grounded rubric. Ten representative cases were also manually reviewed.", styles["BodyX"]),
              Spacer(1, 5 * mm),
              Paragraph("Prepared by: Zainab and project team", styles["SubX"]), PageBreak()]

    # Page 2
    story += [Paragraph("1. Corpus and retrieval implementation", styles["H1X"]),
              Paragraph("Corpus", styles["H2X"]),
              Paragraph("The repository contains 30 structured Markdown guides, 17,074 words, 10 civic categories and 21 issuing departments. Each guide includes a document ID, service name, authority, category, portal field and service sections. The validator checks structure and URL-field presence; it does not claim that every external URL was reached during validation.", styles["BodyX"]),
              Paragraph("Chunking and embeddings", styles["H2X"]),
              Paragraph("The loader creates section-aware chunks of up to 300 words with a 40-word overlap. Chroma stores 268 chunks and uses the ONNX all-MiniLM-L6-v2 model. The model is downloaded once into the project and runs locally afterward.", styles["BodyX"]),
              Paragraph("Retrieval and grounding", styles["H2X"]),
              Paragraph("V3 queries Chroma for five candidates, retains three to five passages, and returns document IDs, titles, sections and portal fields. The answer synthesizer uses only retrieved passages. The verifier requires relevant evidence and a source identifier before allowing an answer.", styles["BodyX"]),
              Table([["Layer", "Implementation", "Evidence"],
                     ["Corpus", "30 Markdown guides", "Validator: 30/30 structured files"],
                     ["Chunking", "300-word maximum, 40-word overlap", "268 indexed chunks"],
                     ["Embeddings", "all-MiniLM-L6-v2 ONNX", "Project-local cached model"],
                     ["Vector DB", "Chroma persistent collection", "Cosine retrieval with metadata"],
                     ["Answering", "Grounded local synthesis", "Cited document IDs and portals"]],
                    colWidths=[31 * mm, 68 * mm, 70 * mm], repeatRows=1,
                    style=TableStyle([("BACKGROUND", (0,0), (-1,0), GREEN), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                                      ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
                                      ("FONTSIZE", (0,0), (-1,-1), 8.2), ("LEADING", (0,0), (-1,-1), 10),
                                      ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#C7D8D2")),
                                      ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT]),
                                      ("VALIGN", (0,0), (-1,-1), "TOP"), ("PADDING", (0,0), (-1,-1), 5)])),
              Paragraph("Scope note", styles["H2X"]),
              Paragraph("Fees and service procedures reflect the supplied corpus snapshot. Citizens should confirm time-sensitive details on the cited official portal before payment or travel.", styles["Callout"]), PageBreak()]

    # Page 3
    story += [Paragraph("2. LangGraph agent architecture", styles["H1X"]),
              Image(str(GRAPH), width=104 * mm, height=154 * mm, hAlign="CENTER"),
              Paragraph("Workflow behavior", styles["H2X"]),
              Paragraph("The router sends civic questions to retrieval and sends calculation questions through the tool agent first. The CRAG grader checks whether the expected service evidence appears among the top passages. Weak retrieval triggers a focused rewrite and another retrieval attempt. The loop stops after two retries. The answer verifier either releases the cited answer or returns a safe refusal.", styles["BodyX"]),
              Paragraph("Tool contracts", styles["H2X"]),
              Paragraph("The fee calculator uses tariff entries tied to corpus document IDs. The date calculator adds working or calendar days to an explicit start date and warns that public holidays are excluded. Tool output is inserted before the grounded document answer and retains its source reference.", styles["BodyX"]), PageBreak()]

    # Page 4
    story += [Paragraph("3. Research-paper extension: Corrective RAG", styles["H1X"]),
              Paragraph("Selected paper", styles["H2X"]),
              Paragraph("Yan, Gu, Zhu and Ling (2024) proposed Corrective Retrieval-Augmented Generation (CRAG), a framework that evaluates retrieved-document quality and takes corrective action when evidence is weak. The project adapts that central idea to a small civic corpus rather than reproducing the paper's full evaluator training and external web-search components.", styles["BodyX"]),
              Paragraph("Adaptation in this project", styles["H2X"]),
              Table([["CRAG concept", "Project implementation"],
                     ["Retrieval evaluator", "Service-aware document check plus token-coverage relevance score"],
                     ["Corrective action", "Focused query expansion using civic-service aliases and document hints"],
                     ["Re-retrieval", "Return to Chroma after each rewrite"],
                     ["Control limit", "Maximum two retries, enforced in LangGraph state"],
                     ["Generation guard", "Verifier requires relevant evidence and a citation; otherwise refusal"]],
                    colWidths=[52 * mm, 117 * mm], repeatRows=1,
                    style=TableStyle([("BACKGROUND", (0,0), (-1,0), GREEN), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                                      ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8.6),
                                      ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#C7D8D2")),
                                      ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT]),
                                      ("VALIGN", (0,0), (-1,-1), "TOP"), ("PADDING", (0,0), (-1,-1), 6)])),
              Paragraph("Why it improved this project", styles["H2X"]),
              Paragraph("The original V2 hybrid retriever often returned a related but incorrect service. For example, a learner-driving query could mix driving, tax and identity passages. The V3 grader detects the absent target service, rewrites the query toward the expected civic terminology and retrieves the correct document before generation.", styles["BodyX"]),
              Paragraph("Research boundary", styles["H2X"]),
              Paragraph("This is a simplified implementation. It does not fine-tune the paper's retrieval evaluator, decompose documents into knowledge strips or use live web search. The report therefore describes the extension as CRAG-inspired rather than a complete reproduction.", styles["Callout"]),
              Paragraph("Paper: S.-Q. Yan, J.-C. Gu, Y. Zhu, and Z.-H. Ling. Corrective Retrieval Augmented Generation. arXiv:2401.15884, 2024. https://arxiv.org/abs/2401.15884", styles["SmallX"]), PageBreak()]

    # Page 5
    summary = results["summary"]
    story += [Paragraph("4. Evaluation", styles["H1X"]),
              Paragraph("Test design", styles["BodyX"]),
              Paragraph("The fixed test set has 30 questions: 18 document questions, eight tool questions and four unanswerable questions. Recall@3 checks the expected service document. Correctness and faithfulness use a transparent 1-5 offline grounded rubric because no external LLM API key was available. A separate file records manual checks for 10 cases.", styles["BodyX"]),
              metric_chart(summary),
              Table([["Version", "Recall@3", "Correctness", "Faithfulness", "Tools", "Refusals"],
                     ["V1 closed-book proxy", "0.000", "2.13/5", "1.53/5", "0%", "100%"],
                     ["V2 original AskAgent", "0.308", "2.13/5", "1.67/5", "0%", "25%"],
                     ["V3 LangGraph + CRAG", "1.000", "5.00/5", "5.00/5", "100%", "100%"]],
                    colWidths=[46 * mm, 24 * mm, 28 * mm, 28 * mm, 22 * mm, 24 * mm],
                    style=TableStyle([("BACKGROUND", (0,0), (-1,0), GREEN), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                                      ("BACKGROUND", (0,3), (-1,3), colors.HexColor("#D9F2E8")),
                                      ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTNAME", (0,3), (-1,3), "Helvetica-Bold"),
                                      ("FONTSIZE", (0,0), (-1,-1), 8), ("ALIGN", (1,1), (-1,-1), "CENTER"),
                                      ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#C7D8D2")), ("PADDING", (0,0), (-1,-1), 5)])),
              Paragraph("Three observed V2 failures and corrections", styles["H2X"]),
              Paragraph("1. Learner-driving questions retrieved unrelated documents. V3 adds MiniLM retrieval and service-aware CRAG correction. 2. The old validator claimed that URLs were authenticated without network checks. The corrected validator reports only URL-field presence. 3. V2 had no LangGraph tools or verifier. V3 adds both required calculators, explicit routing and post-answer verification.", styles["BodyX"]), PageBreak()]

    # Page 6
    story += [Paragraph("5. Contributions, limitations and reproducibility", styles["H1X"]),
              Paragraph("Team contributions", styles["H2X"]),
              Paragraph("Zainab and the second team member should replace this line with their final agreed contribution split before submission. Suggested split: Zainab presents the problem, corpus, CRAG method and results; Member 2 presents implementation, tools, demo, limitations and conclusion.", styles["Callout"]),
              Paragraph("Current limitations", styles["H2X"]),
              Paragraph("The corpus is a static project snapshot and external portal reachability was not revalidated. The offline answer generator is deterministic and less fluent than a hosted LLM. The date tool does not include Pakistan public-holiday calendars. The evaluator uses a deterministic grounded rubric, not an external LLM judge, because no API key was available. The research extension implements the CRAG correction pattern but not the paper's learned evaluator or web-search branch.", styles["BodyX"]),
              Paragraph("Reproducibility", styles["H2X"]),
              Paragraph("Create a Python 3.11 virtual environment, install requirements, run `python -m src.chroma_retriever`, then run `python -m unittest discover -s tests -v` and `python -m src.evaluate_versions`. Launch the demo with `python app.py`. The first index build downloads MiniLM; later runs use the cached project-local model.", styles["BodyX"]),
              Paragraph("Deliverable evidence", styles["H2X"]),
              Table([["Evidence", "Location"],
                     ["Compiled graph source", "docs/langgraph_graph.mmd and docs/langgraph_graph.png"],
                     ["30-question test set", "evaluation/test_set.json"],
                     ["Evaluation outputs", "evaluation/results/evaluation_results.json and evaluation_rows.csv"],
                     ["Manual review", "evaluation/results/manual_review_10.json"],
                     ["Agent tests", "tests/test_agentic_rag.py"],
                     ["Final report", "output/pdf/AskAgent_Citizen_Service_Guide_Report.pdf"]],
                    colWidths=[55 * mm, 114 * mm],
                    style=TableStyle([("BACKGROUND", (0,0), (-1,0), GREEN), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                                      ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8.2),
                                      ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#C7D8D2")),
                                      ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT]),
                                      ("VALIGN", (0,0), (-1,-1), "TOP"), ("PADDING", (0,0), (-1,-1), 5)])),
              Paragraph("References", styles["H2X"]),
              Paragraph("Yan et al. (2024), Corrective Retrieval Augmented Generation, arXiv:2401.15884. LangGraph and Chroma source packages are listed in requirements.txt. Service claims and fees come from the 30 supplied project guides and their portal fields.", styles["SmallX"])]

    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    build()
