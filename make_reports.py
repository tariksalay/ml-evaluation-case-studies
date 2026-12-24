"""Build a short PDF report for each case study, plus one combined PDF of all four.

Run the case studies first (they write the charts and the results/ tables), then:
    python make_reports.py
"""
from pathlib import Path

import matplotlib
import pandas as pd
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"   # DejaVu ships with matplotlib on every OS
pdfmetrics.registerFont(TTFont("Sans", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Sans-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))

NAVY, MINT, INK, MUTED, RULE = "#0f1722", "#6cd4b4", "#191919", "#666666", "#dcdcdc"
RED, BLUE, TILE = "#d63c3d", "#1f6fd0", "#f4f7f9"
W = A4[0] - 36 * mm

h2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=12.5, leading=16, textColor=INK, spaceBefore=10, spaceAfter=4)
body = ParagraphStyle("body", fontName="Sans", fontSize=9.6, leading=14, textColor=INK, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8.4, leading=11.5, textColor=MUTED)
lead = ParagraphStyle("lead", parent=body, fontSize=10.8, leading=16)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2)


def header(number, title, env):
    t = Table([[Paragraph(f'<font color="{MINT}" size="9">CASE STUDY {number} · {env.upper()}</font>', body)],
               [Paragraph(f'<font name="Sans-Bold" size="19" color="white">{title}</font>', ParagraphStyle("t", leading=24))]],
              colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 14),
                           ("TOPPADDING", (0, 0), (0, 0), 12), ("BOTTOMPADDING", (0, -1), (-1, -1), 14)]))
    return t


def tiles(items):
    """Before -> after metric tiles: (label, before, after)."""
    cells = []
    for label, before, after in items:
        cells.append([Paragraph(f'<font color="{MUTED}" size="8">{label.upper()}</font>', body),
                      Paragraph(f'<font name="Sans-Bold" size="15" color="{RED}">{before}</font>'
                                f'<font size="12" color="{MUTED}">  →  </font>'
                                f'<font name="Sans-Bold" size="15" color="{BLUE}">{after}</font>',
                                ParagraphStyle("k", leading=20))])
    t = Table([[c for c in cells]], colWidths=[W / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TILE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEAFTER", (0, 0), (-2, -1), 3, "white"), ("TOPPADDING", (0, 0), (-1, -1), 9),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 10), ("LEFTPADDING", (0, 0), (-1, -1), 10)]))
    return t


def table(df, widths=None):
    data = [[Paragraph(f"<b>{c}</b>", small) for c in df.columns]]
    data += [[Paragraph(str(v), body) for v in row] for row in df.itertuples(index=False)]
    t = Table(data, colWidths=widths or [W / len(df.columns)] * len(df.columns), repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4)]))
    return t


def img(path, width=W):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5); canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(18 * mm, 10 * mm, "github.com/tariksalay/ml-evaluation-case-studies · synthetic data, fully reproducible")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Tarik Salay · page {doc.page}")
    canvas.restoreState()


def section(title, *paras):
    out = [Paragraph(title, h2)]
    for p in paras:
        out.append(Paragraph(p, body) if not p.startswith("• ") else Paragraph(p[2:], bullet, bulletText="•"))
    return out


def build(path, story):
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=path.stem, author="Tarik Salay")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def pct(v, d=1):
    return f"{v:.{d}%}"


def fmt(df, cols, nd=3):
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: f"{v:.{nd}f}")
    return out


# ---------------------------------------------------------------- case 1
c1 = ROOT / "01-leakage-audit-pycharm"
r1 = pd.read_csv(c1 / "reports" / "audit_results.csv")
final = r1.iloc[-1]
story1 = [
    header("01", "Leakage audit of a loan default model", "PyCharm project"), Spacer(1, 10),
    Paragraph("An inherited default model reports a perfect test AUC. A perfect score on a hard problem is almost always "
              "a leak, so this audit removes one source of leakage at a time and re-measures on data the model has not seen, "
              "until the number is one the credit team can plan with.", lead), Spacer(1, 10),
    tiles([("Test AUC", f"{r1.auc.iloc[0]:.2f}", f"{final.auc:.2f}"),
           ("Precision in top 10%", pct(r1.precision_top10.iloc[0], 0), pct(final.precision_top10, 0)),
           ("Leaks found", "3", "0")]),
    *section("Problem", "The model was trained and tested on a random split of 6,042 loan applications from 2,000 customers. "
             "It used every column in the table, including a customer level default rate computed from all rows."),
    *section("What I did",
             "• Removed <b>post outcome columns</b> (days past due, collections flag): they only exist after a loan defaults.",
             "• Removed the <b>target encoding built on all rows</b>: each test row carried its own label inside the feature.",
             "• Split <b>by customer</b>, because the same person applies up to five times and a row split leaks identity.",
             "• Trained on 2023 to 2024 and tested on <b>2025</b>, the closest estimate of how the model will be used."),
    Spacer(1, 6), img(c1 / "reports" / "auc_by_step.png", W * 0.95),
    PageBreak(),
    *section("Results", "Each row removes one more leak. The last row is the honest estimate."),
    table(fmt(r1, ["auc", "precision_top10", "base_rate"]).rename(columns={"step": "Audit step", "test_rows": "Test rows", "auc": "AUC",
                              "precision_top10": "Precision top 10%", "base_rate": "Base rate"}),
          [W * 0.42, W * 0.12, W * 0.12, W * 0.18, W * 0.16]),
    Spacer(1, 10), img(c1 / "reports" / "lift_top10.png"),
    *section("Result", f"The model is useful, just not perfect: AUC <b>{final.auc:.2f}</b> on next year's applicants, and the "
             f"top 10% of scores contain defaults at <b>{final.precision_top10 / final.base_rate:.1f} times</b> the base rate. "
             "Four pytest checks now guard the pipeline: no post outcome features, no customer in both train and test, "
             "no training on future data, and no test labels inside any encoding."),
    *section("Limitations", "The data is synthetic. A real audit would also check label timing, policy changes between "
             "years, and whether the 2025 default rate shift continues."),
]

# ---------------------------------------------------------------- case 2
c2 = ROOT / "02-benchmark-contamination-kaggle"
g2 = pd.read_csv(c2 / "results" / "gain_by_split.csv")
ci2 = pd.read_csv(c2 / "results" / "x_vs_y_intervals.csv", index_col=0)
story2 = [
    header("02", "Benchmark contamination in a code model evaluation", "Kaggle notebook"), Spacer(1, 10),
    Paragraph("A new model version passes 8.1 points more problems on a code benchmark, and the team wants to publish it. "
              "This analysis checks how much of that gain comes from benchmark problems that were already in the training "
              "data, and whether a second decision, which of two release candidates is better, survives an honest "
              "uncertainty estimate.", lead), Spacer(1, 10),
    tiles([("Reported gain (points)", f"+{g2.gain_pts.iloc[0]:.1f}", f"+{g2.gain_pts.iloc[3]:.1f}"),
           ("X vs Y interval, low end", f"+{ci2.loc['by problem', '2.5%']:.1f}", f"{ci2.loc['by repository', '2.5%']:.1f}"),
           ("Is X better?", "yes", "unproven")]),
    *section("Problem", "Each of the 431 problems comes from a source repository (2 to 8 problems each). A scan measured "
             "the share of every problem's reference solution found in the new training corpus."),
    *section("What I did",
             "• Split the gain by overlap: problems that overlap the corpus gain <b>32 points</b>, the rest far less.",
             "• Cleaned at the <b>repository level</b>, not per problem: a crawled repository makes all its problems easier.",
             "• Checked the cutoff both ways (0.3 and 0.5): the clean gain is the same, so the number does not depend on the line.",
             "• Compared candidates X and Y with a bootstrap that resamples <b>repositories</b>, because related problems are not independent."),
    Spacer(1, 6), img(c2 / "figures" / "gain_by_split.png", W * 0.95),
    PageBreak(),
    img(c2 / "figures" / "overlap_hist.png", W * 0.9),
    *section("Gain on each version of the benchmark", ""),
    table(fmt(g2, ["v1", "v2"]).rename(columns={"split": "Benchmark version", "problems": "Problems", "repos": "Repos", "v1": "v1 pass",
                             "v2": "v2 pass", "gain_pts": "Gain (pts)"}),
          [W * 0.36, W * 0.12, W * 0.11, W * 0.13, W * 0.13, W * 0.15]),
    Spacer(1, 8), img(c2 / "figures" / "x_vs_y_intervals.png", W * 0.92),
    *section("Result", f"Measured on repositories that never reached the training corpus, v2 gains <b>{g2.gain_pts.iloc[3]:.1f} "
             f"points</b> (95% interval {ci2.clean_v2_gain_lo.iloc[0]:.1f} to {ci2.clean_v2_gain_hi.iloc[0]:.1f}), so the release note "
             f"should not claim an improvement. X leads Y by {ci2.estimate.iloc[0]:.1f} points, but the repository level interval "
             "includes zero: the honest answer is to add clean repositories before choosing."),
    *section("Limitations", "Overlap is measured line by line, so paraphrased or translated leaks can still hide in the clean set."),
]

# ---------------------------------------------------------------- case 3
c3 = ROOT / "03-reward-model-length-bias-databricks"
b3 = pd.read_csv(c3 / "results" / "best_of_n.csv")
rm3 = pd.read_csv(c3 / "results" / "reward_model.csv", index_col=0).iloc[:, 0]
piv = b3.pivot(index="n", columns="score", values=["human_score", "tokens"])
story3 = [
    header("03", "Best of n with a length biased reward model", "Databricks notebook"), Spacer(1, 10),
    Paragraph("We sample 16 answers per prompt and keep the one a reward model scores highest. The reward model agrees with "
              f"people on {rm3['agreement']:.0%} of held out pairs, which sounds usable. This analysis checks what it actually "
              "rewards, whether more samples give answers people prefer, and how to fix the selection.", lead), Spacer(1, 10),
    tiles([("Human score gain, best of 16", f"+{piv.loc[16, ('human_score', 'reward')] - piv.loc[1, ('human_score', 'reward')]:.2f}",
            f"+{piv.loc[16, ('human_score', 'controlled')] - piv.loc[1, ('human_score', 'controlled')]:.2f}"),
           ("Picked answer length", f"{piv.loc[16, ('tokens', 'reward')]:.0f}", f"{piv.loc[16, ('tokens', 'controlled')]:.0f}"),
           ("Agreement vs 'longer wins'", f"{rm3['agreement']:.0%}", f"{rm3['longer_wins']:.0%}")]),
    *section("Problem", "The reward model is a Bradley Terry style logistic regression on feature differences, trained on "
             "3,000 human preference pairs collected on an older model that rarely padded its answers."),
    *section("What I did",
             f"• Compared it with a rule that always prefers the longer answer: that rule reaches {rm3['longer_wins']:.0%}, almost all of the model's {rm3['agreement']:.0%}.",
             "• Measured the human score and length of the picked answer at 1, 2, 4, 8 and 16 samples.",
             "• Built a <b>length controlled</b> score by removing the reward's linear trend in length, and compared both with an oracle that picks the answer people rated best."),
    Spacer(1, 6), img(c3 / "figures" / "best_of_n.png", W * 0.95),
    PageBreak(),
    *section("Best of n results", "Human score (1 to 10) and length of the picked answer, averaged over 300 prompts."),
    table(pd.DataFrame({"Samples (n)": piv.index,
                        "Raw reward: score": piv[("human_score", "reward")].values,
                        "Raw reward: tokens": piv[("tokens", "reward")].astype(int).values,
                        "Length controlled: score": piv[("human_score", "controlled")].values,
                        "Length controlled: tokens": piv[("tokens", "controlled")].astype(int).values,
                        "Oracle: score": piv[("human_score", "human_score")].values}).round(2)),
    *section("Result", "With the raw reward, extra samples are spent on finding padded answers: length rises by two thirds "
             "and the human score does not move. With length controlled, length stays flat and the score rises with every "
             "doubling of n. The durable fix is fresh preference pairs on the current model's outputs; the length control "
             "is the stopgap until then."),
    *section("Limitations", "A linear length correction also removes the part of length that reflects real completeness; "
             "the oracle line shows how much headroom remains."),
]

# ---------------------------------------------------------------- case 4
c4 = ROOT / "04-review-routing-databricks"
p4 = pd.read_csv(c4 / "results" / "per_language_test.csv").set_index("language").loc[["en", "de", "es", "tr"]]
names = {"en": "English", "de": "German", "es": "Spanish", "tr": "Turkish"}
m4 = pd.read_csv(c4 / "data" / "moderation_scores.csv").query("split == 'test'")
review_share = lambda low: ((m4.score >= low) & (m4.score < 0.9)).mean()
rev_global, rev_per = review_share(0.25), review_share(m4.language.map(p4.threshold))
over = lambda col: int((p4[col] > 0.05).sum())
story4 = [
    header("04", "Human review routing for a moderation classifier", "Databricks notebook"), Spacer(1, 10),
    Paragraph("A toxicity classifier removes comments scored 0.9 or more, publishes comments below a lower threshold, and "
              "sends the rest to human reviewers. The policy allows at most 5% of harmful comments to be published unreviewed "
              "in every language, and at most 25% of comments to be reviewed. One global threshold meets the limit on "
              "average; this analysis checks it per language and replaces it.", lead), Spacer(1, 10),
    tiles([("Turkish harmful missed", pct(p4.loc["tr", "global_miss"]), pct(p4.loc["tr", "per_language_miss"])),
           ("Languages over the 5% limit", f"{over('global_miss')} of 4", f"{over('per_language_miss')} of 4"),
           ("Overall review share", pct(rev_global), pct(rev_per))]),
    *section("Problem", "The classifier separates harmful Turkish comments much less well than the other languages, so a "
             "threshold tuned on the overall miss rate lets almost one in five harmful Turkish comments through."),
    *section("What I did",
             "• Checked the global threshold per language instead of on average.",
             "• Showed that the single threshold that protects Turkish (0.10) would send over half of all comments to review.",
             "• Chose a threshold <b>per language on the calibration split</b> at a 4% target, leaving a margin for sampling noise "
             "(tuning exactly to 5% put Spanish right at the limit on test).",
             "• Verified the thresholds <b>once</b> on an untouched test split."),
    Spacer(1, 6), img(c4 / "figures" / "per_language_routing.png", W * 0.95),
    PageBreak(),
    *section("Test split results", "Thresholds were chosen on the calibration split and checked once on the test split."),
    table(pd.DataFrame({"Language": [names[l] for l in p4.index],
                        "Threshold": p4.threshold.values,
                        "Global 0.25: missed": [pct(v) for v in p4.global_miss],
                        "Per language: missed": [pct(v) for v in p4.per_language_miss],
                        "Global 0.25: reviewed": [pct(v) for v in p4.global_review],
                        "Per language: reviewed": [pct(v) for v in p4.per_language_review]})),
    *section("Result", "Every language stays under the 5% limit on the test split, with about a fifth of all comments "
             "reviewed. Turkish now needs most of its comments reviewed: the real fix is more Turkish training data for the "
             "classifier, and the thresholds should be recalibrated after every model update."),
    *section("Limitations", "Each language has a few hundred harmful comments in each split, so the per language miss "
             "rates carry noticeable sampling noise; the 4% target is the guard against it."),
]

# ---------------------------------------------------------------- build
outputs = []
for folder, story in [(c1, story1), (c2, story2), (c3, story3), (c4, story4)]:
    path = folder / "report.pdf"
    build(path, story)
    outputs.append(path)
    print("wrote", path.relative_to(ROOT))

cover = ROOT / "assets" / "_cover.pdf"
cover_story = [Spacer(1, 30 * mm), img(ROOT / "assets" / "banner.png"), Spacer(1, 12),
               Paragraph("Four short reports. Each starts from a result that looked ready to ship, finds what was "
                         "inflating it, and ends with a number or a decision that holds up on data the model has not seen.", lead),
               Spacer(1, 10)]
for i, (t, e) in enumerate([("Leakage audit of a loan default model", "PyCharm"),
                            ("Benchmark contamination in a code model evaluation", "Kaggle"),
                            ("Best of n with a length biased reward model", "Databricks"),
                            ("Human review routing for a moderation classifier", "Databricks")], 1):
    cover_story.append(Paragraph(f'<font name="Sans-Bold">0{i}</font>  {t}  <font color="{MUTED}">· {e}</font>', body))
build(cover, cover_story)
writer = PdfWriter()
for p in [cover] + outputs:
    for page in PdfReader(str(p)).pages:
        writer.add_page(page)
with open(ROOT / "ML_Evaluation_Case_Studies.pdf", "wb") as f:
    writer.write(f)
cover.unlink()
print("wrote ML_Evaluation_Case_Studies.pdf")
