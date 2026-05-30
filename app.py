import joblib
import numpy as np
import warnings
from flask import Flask, request, jsonify, render_template_string

warnings.filterwarnings("ignore")

app = Flask(__name__)

bundle = joblib.load("loan_scoring_model.pkl")
model         = bundle["model"]
scaler        = bundle["scaler"]
le_emp        = bundle["label_encoder_employment"]
feature_cols  = bundle["feature_cols"]

# Employment options as (display_label, encoded_value)
EMPLOYMENT_OPTIONS = [(cls, i) for i, cls in enumerate(le_emp.classes_)]

HTML = """
<!DOCTYPE html>
<html lang="mn">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Зээлийн Скор Тооцоолол</title>
<style>
  *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    min-height: 100vh;
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 2rem 1rem;
  }

  .card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 28px;
    padding: 3rem 2.5rem;
    width: 100%;
    max-width: 500px;
    box-shadow: 0 32px 64px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.1);
  }

  .header { text-align: center; margin-bottom: 2.5rem; }

  .logo-wrap {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 72px; height: 72px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 20px;
    font-size: 32px;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 28px rgba(102,126,234,0.45);
  }

  h1 {
    color: #fff;
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin-bottom: 0.35rem;
  }

  .subtitle { color: rgba(255,255,255,0.45); font-size: 0.9rem; }

  .form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.25rem;
  }

  .form-group { display: flex; flex-direction: column; gap: 0.45rem; }
  .form-group.full { grid-column: 1 / -1; }

  label {
    color: rgba(255,255,255,0.65);
    font-size: 0.77rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }

  .input-wrap { position: relative; }

  .prefix {
    position: absolute;
    left: 1rem;
    top: 50%;
    transform: translateY(-50%);
    color: rgba(255,255,255,0.35);
    font-size: 0.9rem;
    pointer-events: none;
    user-select: none;
  }

  input, select {
    width: 100%;
    padding: 0.8rem 1rem;
    background: rgba(255,255,255,0.07);
    border: 1.5px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    color: #fff;
    font-size: 0.95rem;
    outline: none;
    appearance: none;
    -webkit-appearance: none;
    transition: border-color 0.2s, background 0.2s, box-shadow 0.2s;
  }

  .input-wrap.has-prefix input { padding-left: 2.6rem; }

  input::placeholder { color: rgba(255,255,255,0.25); }

  input:focus, select:focus {
    border-color: #667eea;
    background: rgba(102,126,234,0.1);
    box-shadow: 0 0 0 3px rgba(102,126,234,0.2);
  }

  select option { background: #302b63; color: #fff; }

  .select-wrap { position: relative; }
  .select-arrow {
    position: absolute;
    right: 1rem;
    top: 50%;
    transform: translateY(-50%);
    pointer-events: none;
    color: rgba(255,255,255,0.4);
    font-size: 0.7rem;
  }

  .submit-btn {
    width: 100%;
    padding: 1rem;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border: none;
    border-radius: 14px;
    color: #fff;
    font-size: 1rem;
    font-weight: 700;
    cursor: pointer;
    margin-top: 1.75rem;
    letter-spacing: 0.04em;
    transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s;
    box-shadow: 0 8px 20px rgba(102,126,234,0.4);
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
  }

  .submit-btn:hover:not(:disabled) {
    opacity: 0.92;
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(102,126,234,0.5);
  }

  .submit-btn:active:not(:disabled) { transform: translateY(0); }
  .submit-btn:disabled { opacity: 0.6; cursor: not-allowed; }

  .spinner {
    display: none;
    width: 18px; height: 18px;
    border: 2.5px solid rgba(255,255,255,0.35);
    border-top-color: #fff;
    border-radius: 50%;
    animation: spin 0.65s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* ---------- Result ---------- */
  #result { display: none; }

  .divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.1);
    margin: 2rem 0;
  }

  .result-header { text-align: center; margin-bottom: 1.75rem; }

  .ring-wrap {
    display: inline-flex;
    position: relative;
    width: 150px;
    height: 150px;
    margin-bottom: 0.5rem;
  }

  .ring-svg { width: 150px; height: 150px; transform: rotate(-90deg); }
  .ring-bg { fill: none; stroke: rgba(255,255,255,0.07); stroke-width: 11; }
  .ring-prog {
    fill: none;
    stroke-width: 11;
    stroke-linecap: round;
    stroke-dasharray: 408;
    stroke-dashoffset: 408;
    transition: stroke-dashoffset 1.3s cubic-bezier(.35,0,.15,1), stroke 0.5s ease;
  }

  .ring-center {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }

  .score-num {
    color: #fff;
    font-size: 2.2rem;
    font-weight: 900;
    line-height: 1;
    letter-spacing: -0.03em;
  }

  .score-denom {
    color: rgba(255,255,255,0.4);
    font-size: 0.72rem;
    font-weight: 600;
    margin-top: 0.1rem;
  }

  .verdict-badge {
    border-radius: 16px;
    padding: 0.9rem 1.4rem;
    font-weight: 700;
    font-size: 1rem;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.6rem;
    letter-spacing: 0.01em;
  }

  .verdict-badge.approve {
    background: rgba(16,185,129,0.15);
    border: 1.5px solid rgba(16,185,129,0.4);
    color: #34d399;
  }
  .verdict-badge.manual {
    background: rgba(251,191,36,0.13);
    border: 1.5px solid rgba(251,191,36,0.4);
    color: #fbbf24;
  }
  .verdict-badge.reject {
    background: rgba(239,68,68,0.13);
    border: 1.5px solid rgba(239,68,68,0.4);
    color: #f87171;
  }

  .stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-top: 1rem;
  }

  .stat-box {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 0.8rem 0.6rem;
    text-align: center;
  }

  .stat-val {
    color: #fff;
    font-weight: 800;
    font-size: 1rem;
  }

  .stat-lbl {
    color: rgba(255,255,255,0.38);
    font-size: 0.68rem;
    margin-top: 0.2rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }

  .prob-bars { margin-top: 1.25rem; }
  .prob-row { margin-bottom: 0.65rem; }
  .prob-label-row {
    display: flex;
    justify-content: space-between;
    color: rgba(255,255,255,0.5);
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 0.25rem;
  }
  .prob-bar-track {
    height: 6px;
    background: rgba(255,255,255,0.07);
    border-radius: 3px;
    overflow: hidden;
  }
  .prob-bar-fill {
    height: 100%;
    border-radius: 3px;
    width: 0;
    transition: width 1.2s cubic-bezier(.35,0,.15,1);
  }

  .reset-btn {
    width: 100%;
    margin-top: 1rem;
    padding: 0.75rem;
    background: transparent;
    border: 1.5px solid rgba(255,255,255,0.13);
    border-radius: 12px;
    color: rgba(255,255,255,0.45);
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.2s;
    letter-spacing: 0.02em;
  }
  .reset-btn:hover {
    border-color: rgba(255,255,255,0.3);
    color: rgba(255,255,255,0.8);
  }

  .error-toast {
    display: none;
    margin-top: 1rem;
    padding: 0.9rem 1rem;
    background: rgba(239,68,68,0.12);
    border: 1.5px solid rgba(239,68,68,0.35);
    border-radius: 12px;
    color: #fca5a5;
    font-size: 0.88rem;
    text-align: center;
  }

  @media (max-width: 400px) {
    .card { padding: 2rem 1.5rem; }
    .form-grid { grid-template-columns: 1fr; }
    .form-group.full { grid-column: 1; }
  }
</style>
</head>
<body>
<div class="card">
  <!-- Header -->
  <div class="header">
    <div class="logo-wrap">💳</div>
    <h1>Зээлийн Скор</h1>
    <p class="subtitle">Таны зээлийн хүсэлтийг хялбар тооцоол</p>
  </div>

  <!-- Form -->
  <form id="loanForm">
    <div class="form-grid">
      <div class="form-group">
        <label>Сарын цалин</label>
        <div class="input-wrap has-prefix">
          <span class="prefix">₮</span>
          <input type="number" id="salary" placeholder="1,500,000" min="1" required>
        </div>
      </div>

      <div class="form-group">
        <label>Ажилласан жил</label>
        <div class="input-wrap has-prefix">
          <span class="prefix">⌛</span>
          <input type="number" id="years" placeholder="3" min="0" max="50" step="0.5" required>
        </div>
      </div>

      <div class="form-group full">
        <label>Хүссэн зээлийн дүн</label>
        <div class="input-wrap has-prefix">
          <span class="prefix">₮</span>
          <input type="number" id="amount" placeholder="5,000,000" min="1" required>
        </div>
      </div>

      <div class="form-group full">
        <label>Ажил эрхлэлтийн төрөл</label>
        <div class="select-wrap">
          <select id="employment" required>
            <option value="" disabled selected>Ажлын төрлөө сонгоно уу</option>
            {% for label, idx in employment_options %}
            <option value="{{ idx }}">{{ label }}</option>
            {% endfor %}
          </select>
          <span class="select-arrow">▼</span>
        </div>
      </div>
    </div>

    <button type="submit" class="submit-btn" id="submitBtn">
      <span id="btnText">Скор тооцоол</span>
      <div class="spinner" id="spinner"></div>
    </button>
  </form>

  <div class="error-toast" id="errorToast"></div>

  <!-- Result -->
  <div id="result">
    <hr class="divider">

    <div class="result-header">
      <div class="ring-wrap">
        <svg class="ring-svg" viewBox="0 0 140 140">
          <circle class="ring-bg" cx="70" cy="70" r="65"/>
          <circle class="ring-prog" id="ringProg" cx="70" cy="70" r="65"/>
        </svg>
        <div class="ring-center">
          <span class="score-num" id="scoreNum">0</span>
          <span class="score-denom">/ 1000</span>
        </div>
      </div>

      <div class="verdict-badge" id="verdictBadge" style="margin-top:1rem;"></div>
    </div>

    <!-- Stats row -->
    <div class="stats">
      <div class="stat-box">
        <div class="stat-val" id="statDti">—</div>
        <div class="stat-lbl">Өр/Орлого</div>
      </div>
      <div class="stat-box">
        <div class="stat-val" id="statRisk">—</div>
        <div class="stat-lbl">Эрсдэл</div>
      </div>
      <div class="stat-box">
        <div class="stat-val" id="statExp">—</div>
        <div class="stat-lbl">Туршлага</div>
      </div>
    </div>

    <!-- Probability bars -->
    <div class="prob-bars" style="margin-top:1.5rem;">
      <div class="prob-row">
        <div class="prob-label-row">
          <span>✅ Зөвшөөрөх</span><span id="pApprove">0%</span>
        </div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" id="barApprove" style="background:#34d399;"></div>
        </div>
      </div>
      <div class="prob-row">
        <div class="prob-label-row">
          <span>🔍 Гар шалгалт</span><span id="pManual">0%</span>
        </div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" id="barManual" style="background:#fbbf24;"></div>
        </div>
      </div>
      <div class="prob-row">
        <div class="prob-label-row">
          <span>❌ Татгалзах</span><span id="pReject">0%</span>
        </div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" id="barReject" style="background:#f87171;"></div>
        </div>
      </div>
    </div>

    <button class="reset-btn" onclick="reset()">↺ Дахин тооцоол</button>
  </div>
</div>

<script>
const CIRC = 2 * Math.PI * 65; // ≈ 408.4

document.getElementById("loanForm").addEventListener("submit", async (e) => {
  e.preventDefault();

  const btn = document.getElementById("submitBtn");
  const btnText = document.getElementById("btnText");
  const spinner = document.getElementById("spinner");
  const toast = document.getElementById("errorToast");

  btn.disabled = true;
  btnText.style.display = "none";
  spinner.style.display = "block";
  toast.style.display = "none";

  const payload = {
    salary:     +document.getElementById("salary").value,
    years:      +document.getElementById("years").value,
    amount:     +document.getElementById("amount").value,
    employment: +document.getElementById("employment").value,
  };

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Тооцоолоход алдаа гарлаа");
    showResult(data, payload);
  } catch (err) {
    toast.textContent = "⚠️ " + err.message;
    toast.style.display = "block";
  } finally {
    btn.disabled = false;
    btnText.style.display = "inline";
    spinner.style.display = "none";
  }
});

function showResult(data, payload) {
  const resultDiv = document.getElementById("result");
  resultDiv.style.display = "block";
  setTimeout(() => resultDiv.scrollIntoView({ behavior: "smooth", block: "nearest" }), 50);

  const score = data.score;
  const proba = data.proba; // [p_approve, p_manual, p_reject]

  // Ring color
  let ringColor;
  if (score >= 700)      ringColor = "#34d399";
  else if (score >= 450) ringColor = "#fbbf24";
  else                   ringColor = "#f87171";

  const ring = document.getElementById("ringProg");
  ring.style.stroke = ringColor;
  const offset = CIRC * (1 - score / 1000);
  setTimeout(() => { ring.style.strokeDashoffset = offset; }, 60);

  // Count-up
  const numEl = document.getElementById("scoreNum");
  let cur = 0;
  const target = score;
  const frames = 75;
  const inc = target / frames;
  const t = setInterval(() => {
    cur = Math.min(cur + inc, target);
    numEl.textContent = Math.round(cur);
    if (cur >= target) clearInterval(t);
  }, 16);

  // Verdict badge
  const badge = document.getElementById("verdictBadge");
  if (score >= 700) {
    badge.className = "verdict-badge approve";
    badge.innerHTML = "<span>✅</span><span>Зээл зөвшөөрөгдлөө</span>";
  } else if (score >= 450) {
    badge.className = "verdict-badge manual";
    badge.innerHTML = "<span>🔍</span><span>Гар шалгалт шаардлагатай</span>";
  } else {
    badge.className = "verdict-badge reject";
    badge.innerHTML = "<span>❌</span><span>Зээл татгалзагдлаа</span>";
  }

  // Stats
  const dti = payload.salary > 0 ? (payload.amount / (payload.salary * 12)) : 0;
  document.getElementById("statDti").textContent = dti.toFixed(1) + "x";

  let risk;
  if (score >= 700) risk = "Бага";
  else if (score >= 450) risk = "Дунд";
  else risk = "Өндөр";
  document.getElementById("statRisk").textContent = risk;

  const y = payload.years;
  document.getElementById("statExp").textContent = y < 1 ? "< 1 жил" : y + " жил";

  // Probability bars
  animateBar("barApprove", "pApprove", proba[0]);
  animateBar("barManual",  "pManual",  proba[1]);
  animateBar("barReject",  "pReject",  proba[2]);
}

function animateBar(barId, lblId, p) {
  const pct = Math.round(p * 100);
  document.getElementById(lblId).textContent = pct + "%";
  setTimeout(() => {
    document.getElementById(barId).style.width = pct + "%";
  }, 100);
}

function reset() {
  document.getElementById("loanForm").reset();
  document.getElementById("result").style.display = "none";
  document.getElementById("errorToast").style.display = "none";
  const ring = document.getElementById("ringProg");
  ring.style.strokeDashoffset = CIRC;
  document.getElementById("scoreNum").textContent = "0";
  ["barApprove","barManual","barReject"].forEach(id => {
    document.getElementById(id).style.width = "0%";
  });
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML, employment_options=EMPLOYMENT_OPTIONS)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    try:
        salary     = float(data["salary"])
        years      = float(data["years"])
        amount     = float(data["amount"])
        emp_idx    = int(data["employment"])
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Буруу өгөгдөл: {e}"}), 400

    if salary <= 0 or amount <= 0:
        return jsonify({"error": "Цалин болон зээлийн дүн 0-ээс их байх ёстой"}), 400
    if emp_idx < 0 or emp_idx >= len(le_emp.classes_):
        return jsonify({"error": "Ажил эрхлэлтийн төрөл буруу"}), 400

    # Build derived features matching training pipeline
    amount_to_income_ratio = amount / salary
    annual_dti             = amount / (salary * 12)
    log_income             = np.log1p(salary)
    log_amount             = np.log1p(amount)
    employment_type_enc    = float(emp_idx)

    features = np.array([[
        salary,
        years,
        amount,
        amount_to_income_ratio,
        annual_dti,
        log_income,
        log_amount,
        employment_type_enc,
    ]])

    features_scaled = scaler.transform(features)
    proba = model.predict_proba(features_scaled)[0]  # [p_approve, p_manual, p_reject]

    # Score: weighted sum mapping onto 0-1000
    # P(approve)*1000 + P(manual)*500 + P(reject)*100 — thresholds land at 700/450
    raw_score = proba[0] * 1000 + proba[1] * 500 + proba[2] * 100
    score = int(max(0, min(1000, round(raw_score))))

    if score >= 700:
        decision = "approve"
    elif score >= 450:
        decision = "manual"
    else:
        decision = "reject"

    return jsonify({
        "score":    score,
        "decision": decision,
        "proba":    [round(float(p), 4) for p in proba],
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True, port=5000)
