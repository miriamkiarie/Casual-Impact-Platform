"""
report_generator.py
=====================
Generates a self-contained, stakeholder-ready HTML report from an
ExperimentDesigner analysis. Uses Jinja2 templating (no external rendering
service or heavyweight PDF library required, HTML opens anywhere, prints
to PDF from any browser if a literal PDF file is needed).

This intentionally produces HTML rather than a server-rendered PDF: it has
zero fragile system dependencies (no headless browser, no wkhtmltopdf, no
WeasyPrint font/library issues), it's instantly previewable, and "Print to
PDF" from any browser produces an equivalent PDF in one click if needed.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from jinja2 import Template

REPORT_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Experiment Design Report, {{ metric_name }}</title>
<style>
  :root {
    --blue: #1F4E79; --accent: #2E75B6; --green: #2E7D32;
    --yellow: #B8860B; --red: #C62828; --gray: #F4F6F8;
  }
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, 'Segoe UI', Arial, sans-serif;
    color: #1a1a1a; max-width: 920px; margin: 0 auto; padding: 40px 24px;
    background: white; line-height: 1.55;
  }
  h1 { color: var(--blue); font-size: 30px; margin-bottom: 4px; }
  h2 { color: var(--accent); font-size: 20px; margin-top: 36px;
       border-bottom: 2px solid var(--accent); padding-bottom: 6px; }
  .subtitle { color: #666; font-size: 14px; margin-top: 0; }
  .verdict-banner {
    padding: 20px 24px; border-radius: 12px; margin: 24px 0;
    font-size: 18px; font-weight: 700; color: white;
  }
  .verdict-green  { background: linear-gradient(135deg, #2E7D32, #43A047); }
  .verdict-yellow { background: linear-gradient(135deg, #B8860B, #D4A017); }
  .verdict-red    { background: linear-gradient(135deg, #C62828, #E53935); }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }
  .kpi-card {
    background: var(--gray); border-radius: 10px; padding: 16px;
    text-align: center; border-left: 4px solid var(--accent);
  }
  .kpi-value { font-size: 24px; font-weight: 700; color: var(--blue); }
  .kpi-label { font-size: 12px; color: #666; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 14px; }
  th { background: var(--blue); color: white; padding: 10px 12px; text-align: left; }
  td { padding: 9px 12px; border-bottom: 1px solid #e0e0e0; }
  tr:nth-child(even) { background: #fafbfc; }
  .summary-box {
    background: #EEF4FA; border-left: 4px solid var(--accent);
    padding: 16px 20px; border-radius: 0 10px 10px 0; margin: 16px 0; font-size: 15px;
  }
  .footer { margin-top: 50px; padding-top: 16px; border-top: 1px solid #e0e0e0;
            color: #999; font-size: 12px; text-align: center; }
  .ref-list { font-size: 13px; color: #555; }
</style>
</head>
<body>

<h1>Experiment Design Report</h1>
<p class="subtitle">{{ metric_name }} · Generated {{ generated_at }}</p>

<div class="verdict-banner verdict-{{ verdict_color|lower }}">
  {{ verdict_icon }} {{ verdict_text }}
</div>

<h2>Executive Summary</h2>
<div class="summary-box">{{ plain_language_summary }}</div>

<h2>Key Numbers</h2>
<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-value">{{ "{:,}".format(n_per_variant) }}</div>
    <div class="kpi-label">Users per variant</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">{{ "{:,}".format(n_total_buffered) }}</div>
    <div class="kpi-label">Total (with attrition buffer)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">{{ "%.0f"|format(power*100) }}%</div>
    <div class="kpi-label">Statistical power</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">{{ "%.1f"|format(baseline_rate*100) }}%</div>
    <div class="kpi-label">Baseline rate</div>
  </div>
</div>

<h2>Test Design Parameters</h2>
<table>
  <tr><th>Parameter</th><th>Value</th></tr>
  <tr><td>Baseline rate</td><td>{{ "%.2f"|format(baseline_rate*100) }}%</td></tr>
  <tr><td>Minimum detectable effect (relative)</td><td>{{ "%.0f"|format(mde_relative*100) }}%</td></tr>
  <tr><td>Significance level (α)</td><td>{{ "%.2f"|format(alpha*100) }}%</td></tr>
  <tr><td>Target power</td><td>{{ "%.0f"|format(power*100) }}%</td></tr>
  <tr><td>Attrition buffer</td><td>{{ "%.0f"|format(attrition_pct*100) }}%</td></tr>
  <tr><td>Required users per variant</td><td>{{ "{:,}".format(n_per_variant) }}</td></tr>
  <tr><td>Total required (with buffer)</td><td>{{ "{:,}".format(n_total_buffered) }}</td></tr>
</table>

{% if cost_benefit %}
<h2>Cost-Benefit Analysis</h2>
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td>Statistically-required N per variant</td><td>{{ "{:,}".format(cost_benefit.n_per_variant_statistical) }}</td></tr>
  <tr><td>ROI-optimal N per variant</td><td>{{ "{:,}".format(cost_benefit.n_per_variant_optimal) }}</td></tr>
  <tr><td>Expected net profit at optimal N</td><td>${{ "{:,.0f}".format(cost_benefit.expected_net_profit) }}</td></tr>
  <tr><td>Cost per treated user</td><td>${{ "%.2f"|format(cost_benefit.cost_per_unit) }}</td></tr>
  <tr><td>Revenue per success (LTV)</td><td>${{ "{:,.0f}".format(cost_benefit.revenue_per_success) }}</td></tr>
</table>
{% endif %}

{% if bayesian %}
<h2>Bayesian Cross-Check</h2>
<div class="summary-box">
  Probability of a decisive Bayesian result (Pr(treatment&gt;control | data) &gt; 95%):
  <strong>{{ "%.0f"|format(bayesian.probability_of_decisive_result*100) }}%</strong>
</div>
{% endif %}

{% if e_value %}
<h2>Sensitivity to Unmeasured Confounding</h2>
<div class="summary-box">
  E-value: <strong>{{ "%.2f"|format(e_value) }}</strong>, an unmeasured confounder
  would need a risk ratio of at least {{ "%.2f"|format(e_value) }} with both
  treatment assignment and the outcome to fully explain away this result.
</div>
{% endif %}

<h2>References</h2>
<p class="ref-list">
  Cohen, J. (1988). <em>Statistical Power Analysis for the Behavioral Sciences.</em><br>
  Lakens, D. (2013). Calculating and reporting effect sizes. <em>Frontiers in Psychology.</em><br>
  O'Brien, P.C. &amp; Fleming, T.R. (1979). A multiple testing procedure for clinical trials. <em>Biometrics.</em><br>
  Pocock, S.J. (1977). Group sequential methods in clinical trials. <em>Biometrika.</em><br>
  VanderWeele, T.J. &amp; Ding, P. (2017). Sensitivity analysis: the E-value. <em>Annals of Internal Medicine.</em>
</p>

<div class="footer">
  Generated by ExperimentDesigner · Causal Impact Platform<br>
  This report is for internal decision-making support and does not replace statistical review for high-stakes decisions.
</div>

</body>
</html>
"""


def generate_html_report(
    metric_name: str,
    baseline_rate: float,
    mde_relative: float,
    alpha: float,
    power: float,
    n_per_variant: int,
    n_total_buffered: int,
    attrition_pct: float,
    plain_language_summary: str,
    verdict_color: str = "GREEN",
    verdict_text: str = "Proceed as designed",
    cost_benefit: dict | None = None,
    bayesian: dict | None = None,
    e_value: float | None = None,
    output_path: str = "reports/experiment_design_report.html",
) -> Path:
    """
    Render the experiment design report to a self-contained HTML file.

    Pass `cost_benefit` (a CostBenefitResult-like object with attribute
    access), `bayesian` (dict from bayesian_decisive_probability), and
    `e_value` (float) to include those optional sections.
    """
    icon_map = {"GREEN": "", "YELLOW": "", "RED": ""}

    template = Template(REPORT_TEMPLATE)
    html = template.render(
        metric_name=metric_name,
        generated_at=datetime.now().strftime("%B %d, %Y at %H:%M"),
        baseline_rate=baseline_rate,
        mde_relative=mde_relative,
        alpha=alpha,
        power=power,
        n_per_variant=n_per_variant,
        n_total_buffered=n_total_buffered,
        attrition_pct=attrition_pct,
        plain_language_summary=plain_language_summary,
        verdict_color=verdict_color,
        verdict_text=verdict_text,
        verdict_icon=icon_map.get(verdict_color, ""),
        cost_benefit=cost_benefit,
        bayesian=bayesian,
        e_value=e_value,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
