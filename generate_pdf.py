from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

OUTPUT = "/home/user/dream11-teampredictor/enterprise_architecture_blueprint.pdf"

doc = SimpleDocTemplate(
    OUTPUT,
    pagesize=A4,
    rightMargin=2*cm, leftMargin=2*cm,
    topMargin=2*cm, bottomMargin=2*cm,
)

styles = getSampleStyleSheet()

# Custom styles
title_style = ParagraphStyle(
    "Title", parent=styles["Title"],
    fontSize=20, spaceAfter=6, textColor=colors.HexColor("#1a1a2e"),
    fontName="Helvetica-Bold",
)
subtitle_style = ParagraphStyle(
    "Subtitle", parent=styles["Normal"],
    fontSize=11, spaceAfter=16, textColor=colors.HexColor("#555555"),
    fontName="Helvetica-Oblique", alignment=TA_CENTER,
)
h1_style = ParagraphStyle(
    "H1", parent=styles["Heading1"],
    fontSize=14, spaceBefore=18, spaceAfter=6,
    textColor=colors.HexColor("#0f3460"),
    fontName="Helvetica-Bold", borderPad=4,
)
h2_style = ParagraphStyle(
    "H2", parent=styles["Heading2"],
    fontSize=12, spaceBefore=12, spaceAfter=4,
    textColor=colors.HexColor("#16213e"),
    fontName="Helvetica-Bold",
)
body_style = ParagraphStyle(
    "Body", parent=styles["Normal"],
    fontSize=10, leading=15, spaceAfter=8,
    textColor=colors.HexColor("#222222"),
    alignment=TA_JUSTIFY,
)
bullet_style = ParagraphStyle(
    "Bullet", parent=body_style,
    leftIndent=16, bulletIndent=4, spaceAfter=4,
)
code_style = ParagraphStyle(
    "Code", parent=styles["Normal"],
    fontSize=9, fontName="Courier",
    textColor=colors.HexColor("#003366"),
    backColor=colors.HexColor("#f0f4ff"),
    borderPad=6, leading=14,
    leftIndent=12, rightIndent=12, spaceAfter=8,
)

def h1(text): return Paragraph(text, h1_style)
def h2(text): return Paragraph(text, h2_style)
def body(text): return Paragraph(text, body_style)
def bullet(text): return Paragraph(f"• {text}", bullet_style)
def code(text): return Paragraph(text, code_style)
def sp(n=6): return Spacer(1, n)
def hr(): return HRFlowable(width="100%", thickness=1, color=colors.HexColor("#ccddee"), spaceAfter=4, spaceBefore=4)

story = []

# Title block
story.append(sp(10))
story.append(Paragraph("Enterprise Architecture Blueprint", title_style))
story.append(Paragraph("Stochastic MILP Fantasy Sports Engine", ParagraphStyle("ST", parent=subtitle_style, fontSize=14, textColor=colors.HexColor("#0f3460"), fontName="Helvetica-Bold")))
story.append(Paragraph("Dream11 Team Predictor — Industry-Level System Design", subtitle_style))
story.append(hr())
story.append(sp(8))

# Intro
story.append(body(
    "This blueprint scales full-stack execution to enterprise-level distributed systems, combining "
    "heavy university-tier algorithmic theory with high-performance cloud infrastructure. It discards "
    "deterministic, single-point projection models in favor of a <b>stochastic, game-theory-driven engine</b> "
    "that treats a T20 cricket match as a sequential Markov Decision Process (MDP)."
))
story.append(sp(4))

# Section 1
story.append(h1("1. System Overview &amp; Core Philosophy"))
story.append(hr())
story.append(body(
    "The engine uses a <b>Mixed-Integer Linear Programming (MILP) solver</b> to maximize expected fantasy points "
    "while strictly controlling for variance and player covariance. Every lineup decision is grounded in "
    "probabilistic reasoning — not heuristics."
))
story.append(sp(4))
story.append(h2("Core Tech Stack"))

stack_data = [
    ["Layer", "Technology"],
    ["Language", "Python 3.11+"],
    ["Data Processing", "Pandas, NumPy, Apache Spark (backtesting)"],
    ["ML / Statistics", "Scikit-Learn, PyMC (Bayesian), SciPy"],
    ["Optimization Solver", "Google OR-Tools / Gurobi (licensed)"],
    ["Infrastructure", "AWS (Lambda, Kinesis, ElastiCache) or GCP"],
    ["Event Streaming", "Apache Kafka / WebSockets"],
]
table = Table(stack_data, colWidths=[4.5*cm, 11*cm])
table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0f3460")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 9),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f5f8ff"), colors.white]),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#c0cce0")),
    ("LEFTPADDING", (0,0), (-1,-1), 8),
    ("RIGHTPADDING", (0,0), (-1,-1), 8),
    ("TOPPADDING", (0,0), (-1,-1), 5),
    ("BOTTOMPADDING", (0,0), (-1,-1), 5),
]))
story.append(table)
story.append(sp(12))

# Section 2
story.append(h1("2. Data Engineering &amp; MLOps Pipeline"))
story.append(hr())
story.append(body(
    "To operate at the deadline (7:00 PM IST toss), the system requires an <b>event-driven, low-latency "
    "data pipeline</b>. All feature computation is pre-cached so the solver performs only a lightning-fast "
    "read at match time."
))

story.append(h2("A. Data Sources"))
story.append(bullet("<b>Historical Data:</b> Cricsheet (YAML/JSON ball-by-ball) for training baseline transition matrices."))
story.append(bullet("<b>Live Match Data:</b> Premium sports API (Sportradar, Roanuz Cricket API) via WebSockets for toss, playing XI, and weather updates."))

story.append(h2("B. Feature Store (Low-Latency Caching)"))
story.append(bullet("<b>Infrastructure:</b> Redis (AWS ElastiCache)"))
story.append(bullet("<b>Dynamic Features:</b> Player ELO ratings (batter vs. pace/spin), Venue Bayesian Priors (historical run rates, wicket ratios), EWMA of recent form."))
story.append(bullet("<b>State:</b> Feature store updated asynchronously — at 7:00 PM the solver reads instantly with zero compute overhead."))
story.append(sp(10))

# Section 3
story.append(h1("3. Probabilistic Modeling Layer"))
story.append(hr())
story.append(body(
    "The engine does not predict a static score. It calculates the <b>probability distribution</b> of each "
    "player's performance across <b>10,000 simulated iterations</b> of the match."
))

story.append(h2("A. Ball-by-Ball Monte Carlo Simulation"))
story.append(body(
    "The match is simulated delivery-by-delivery. Each ball's outcome is drawn from a transition matrix "
    "weighted by the specific Batter vs. Bowler matchup, the phase of play (Powerplay / Middle / Death overs), "
    "and venue conditions."
))
story.append(body("For each player <i>i</i>, the simulation outputs:"))
story.append(code("μ_i  =  Expected fantasy score (mean across 10,000 simulations)\nσ²_i =  Variance in fantasy score"))

story.append(h2("B. Covariance Matrix"))
story.append(body(
    "Treating players as independent is a mathematical flaw. The system computes a full covariance matrix "
    "<b>C</b> where <i>C_ij</i> represents the correlation between Player <i>i</i> and Player <i>j</i>."
))
story.append(bullet("<b>Negative correlation:</b> Opening batter vs. opening bowler (one's success directly suppresses the other's)."))
story.append(bullet("<b>Positive correlation:</b> Middle-order batter and non-striker; Wicket-keeper and primary spinner."))
story.append(sp(10))

# Section 4
story.append(h1("4. MILP Optimization Engine"))
story.append(hr())
story.append(body(
    "This is the mathematical core. The engine translates Monte Carlo outputs into a rigid "
    "<b>constraint satisfaction problem</b> to generate the optimal 11-man lineup."
))

story.append(h2("Decision Variables"))
story.append(code(
    "x_i  ∈ {0,1}   — Draft player i\n"
    "c_i  ∈ {0,1}   — Make player i Captain  (2× points)\n"
    "v_i  ∈ {0,1}   — Make player i Vice-Captain (1.5× points)\n"
    "S_i            — Salary cost of player i\n"
    "B              — Maximum salary budget (e.g. 100 credits)\n"
    "λ              — Risk-tolerance hyperparameter"
))

story.append(h2("Objective Function"))
story.append(body("Maximize the <b>risk-adjusted expected fantasy points</b>:"))
story.append(code(
    "Maximize:  Σ μ_i · x_i  +  (c_i · μ_i)  +  (0.5 · v_i · μ_i)\n"
    "           − λ · x^T · C · x           (variance penalty)"
))

story.append(h2("Hard Constraints"))
constraints = [
    ("Salary Cap", "Σ S_i · x_i  ≤  B"),
    ("Team Size", "Σ x_i  =  11"),
    ("Role Requirements", "Min/max limits for WK, BAT, AR, BOWL as per platform rules"),
    ("Foreign Player Limit", "Σ (overseas players) x_i  ≤  4"),
    ("Captaincy", "Σ c_i = 1  and  Σ v_i = 1"),
    ("Dependency", "c_i ≤ x_i  and  v_i ≤ x_i  (cannot captain undrafted player)"),
]
for name, expr in constraints:
    story.append(bullet(f"<b>{name}:</b>  <font name='Courier' size='9'>{expr}</font>"))
story.append(sp(10))

# Section 5
story.append(h1("5. Deployment &amp; Execution Architecture"))
story.append(hr())
story.append(body(
    "To guarantee execution within the <b>30-minute window</b> between toss and first ball, "
    "the infrastructure is fully automated and event-driven."
))

steps = [
    ("Trigger", 'Live API pushes "Toss Completed &amp; Playing XI Announced" payload via Webhook.'),
    ("Compute", "AWS Lambda (or GCP Cloud Run container) wakes instantly on the event."),
    ("Feature Read", "Reads 22 active players from the payload; pulls pre-calculated states from Redis Feature Store."),
    ("Simulation", "Executes 10,000 Monte Carlo simulations, parallelized via NumPy/C extensions."),
    ("Optimization", "Passes μ and covariance arrays into Google OR-Tools MILP solver."),
    ("Output", "Solver returns the optimal lineup (with Captain &amp; Vice-Captain) — written to PostgreSQL or a UI dashboard within seconds."),
]

step_data = [["Step", "Action"]] + [[f"{i+1}. {s}", d] for i, (s, d) in enumerate(steps)]
step_table = Table(step_data, colWidths=[3.5*cm, 12*cm])
step_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#16213e")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 9),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f5f8ff"), colors.white]),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#c0cce0")),
    ("VALIGN", (0,0), (-1,-1), "TOP"),
    ("LEFTPADDING", (0,0), (-1,-1), 8),
    ("RIGHTPADDING", (0,0), (-1,-1), 8),
    ("TOPPADDING", (0,0), (-1,-1), 6),
    ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ("FONTNAME", (0,1), (0,-1), "Helvetica-Bold"),
    ("TEXTCOLOR", (0,1), (0,-1), colors.HexColor("#0f3460")),
]))
story.append(step_table)

story.append(sp(20))
story.append(hr())
story.append(Paragraph(
    "Dream11 Team Predictor — Enterprise Architecture Blueprint",
    ParagraphStyle("Footer", parent=styles["Normal"], fontSize=8, textColor=colors.grey, alignment=TA_CENTER)
))

doc.build(story)
print(f"PDF generated: {OUTPUT}")
