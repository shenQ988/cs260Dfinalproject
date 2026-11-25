"""Generate the course's one-page project summary from saved experiment data."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def pct(summary, key):
    metric = summary[key]
    return f"{100 * metric['mean']:.1f}% ± {100 * metric['std']:.1f}"


def main():
    baseline = json.loads(Path("outputs/jtt/summary.json").read_text())
    intervention = json.loads(Path("outputs/interventions/summary.json").read_text())
    causal = json.loads(Path("outputs/interventions/counterfactual_summary.json").read_text())
    dense = intervention["dense"]
    pruning = intervention["pruning"]
    out = Path("output/pdf")
    out.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out / "one_page_project_summary.pdf"), pagesize=(612, 792),
                            leftMargin=43, rightMargin=43, topMargin=30, bottomMargin=28)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("SummaryTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16,
                           leading=19, alignment=TA_CENTER, textColor=colors.HexColor("#183153"), spaceAfter=6)
    body = ParagraphStyle("SummaryBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.6,
                          leading=13.5, spaceAfter=6)
    section = ParagraphStyle("SummaryHeading", parent=body, fontName="Helvetica-Bold", fontSize=11.3,
                             leading=13.5, spaceBefore=4, spaceAfter=2, textColor=colors.HexColor("#183153"))
    story = [Paragraph("When Models Have More Than One Shortcut", title),
             Paragraph("CS 260D project summary · Preliminary results", ParagraphStyle("Sub", parent=body, alignment=TA_CENTER))]
    def add(heading, text):
        story.append(Paragraph(heading, section))
        story.append(Paragraph(text, body))
    add("Problem and idea", "A classifier may exploit multiple features that predict a label during training but fail under distribution shift. We ask whether weakening one shortcut exposes another, and whether error-based weighting, background interventions, and weight pruning can work together.")
    add("Prior work", "DebiAN introduced Multi-Color MNIST to study multiple biases [1]. Just Train Twice (JTT) upweights early model errors [2], while pruning can affect groups unequally [3]. We combine these ideas in a controlled class-project comparison and measure each background separately.")
    add("Setup", "A small CNN predicts digits on Multi-Color MNIST. Left and right colors match the digit in approximately 99% and 95% of training images. We compare ERM, hard-example deletion, JTT, and randomization of left, right, or both backgrounds. Original MNIST pixels preserve digit shape. JTT plus both-side randomization combines weighting and intervention. We evaluate four aligned/conflicting groups over three training seeds, then prune 30%, 50%, or 70% of convolutional and linear weights by magnitude without fine-tuning.")
    add("Preliminary findings", f"Worst-group accuracy (mean ± seed standard deviation): ERM {pct(baseline['erm'], 'worst_group_accuracy')}; hard deletion {pct(baseline['hard_prune'], 'worst_group_accuracy')}; JTT {pct(baseline['jtt'], 'worst_group_accuracy')}; left-only {pct(dense['left'], 'worst_group_accuracy')}; right-only {pct(dense['right'], 'worst_group_accuracy')}; both-side {pct(dense['both'], 'worst_group_accuracy')}; combined {pct(dense['combined'], 'worst_group_accuracy')}. At 50% weight sparsity, ERM and both-side models achieve {pct(pruning['erm_0.5'], 'worst_group_accuracy')} and {pct(pruning['both_0.5'], 'worst_group_accuracy')}, respectively. In a paired color-change test, ERM predictions changed on {pct(causal['erm'], 'left_flips')} of examples after left color randomization and {pct(causal['erm'], 'right_flips')} after right randomization.")
    add("Limitations and next steps", "Results are exploratory: the official validation split was previously used to select JTT weight and data-pruning ratio, so it is not an untouched test set. The four groups pool all digits and the smallest contains 100 examples. We will reserve fresh evaluation data, test more architectures and datasets, compare matched compute, and study pruning with fine-tuning and per-class-by-group accuracy.")
    add("References", '[1] Li et al., ECCV 2022, <link href="https://github.com/zhihengli-UR/DebiAN">DebiAN / Multi-Color MNIST</link>. [2] Liu et al., ICML 2021, <link href="https://proceedings.mlr.press/v139/liu21f.html">Just Train Twice</link>. [3] Tran et al., NeurIPS 2022, <link href="https://proceedings.neurips.cc/paper_files/paper/2022/file/7087c949df293f13c0052ac825936e6f-Paper-Conference.pdf">Pruning Has a Disparate Impact on Model Accuracy</link>.')
    def white_page(canvas, _doc):
        canvas.saveState()
        canvas.setFillColor(colors.white)
        canvas.rect(0, 0, 612, 792, stroke=0, fill=1)
        canvas.restoreState()
    doc.build(story, onFirstPage=white_page, onLaterPages=white_page)
    print(out / "one_page_project_summary.pdf")


if __name__ == "__main__":
    main()
