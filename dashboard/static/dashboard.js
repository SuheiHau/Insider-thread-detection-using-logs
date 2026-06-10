(() => {
  const fmt = (n) => Number(n).toLocaleString();
  const grid = "rgba(255,255,255,0.05)";
  const text = "#8893b3";

  Chart.defaults.color = text;
  Chart.defaults.borderColor = grid;
  Chart.defaults.font.family = "Segoe UI, Inter, system-ui, sans-serif";

  const $ = (id) => document.getElementById(id);

  // Human-readable names for internal pattern identifiers
  const PATTERN_NAMES = {
    off_hours_usb_exfil:          "After-Hours USB File Transfer",
    sensitive_then_disconnect:    "Sensitive File Access + Device Removal",
    after_hours_logon_sensitive:  "Late-Night Login with Sensitive File Access",
    logon_sensitive_logoff:       "Quick Login → Sensitive Files → Logout",
    rapid_sensitive_burst:        "Rapid Sensitive File Activity",
  };
  function friendlyPattern(name) {
    return PATTERN_NAMES[name] || name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  async function fetchJSON(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url} -> ${r.status}`);
    return r.json();
  }

  async function loadSummary() {
    const s = await fetchJSON("/api/summary");
    $("kpi-users").textContent = fmt(s.unique_users);
    $("kpi-userdays").textContent = fmt(s.total_user_days);
    $("kpi-alerts").textContent = fmt(s.alerts_high_or_critical);
    $("kpi-critical").textContent = fmt(s.threat_counts.Critical);
    $("kpi-topuser").textContent = s.top_user_avg_risk;
    $("meta-window").textContent = `Data window: ${s.date_min}  →  ${s.date_max}`;
    renderThreatChart(s.threat_counts);
  }

  function renderThreatChart(counts) {
    new Chart($("threat-chart"), {
      type: "doughnut",
      data: {
        labels: ["Critical (81–100)", "High (61–80)", "Medium (31–60)", "Low (0–30)"],
        datasets: [{
          data: [counts.Critical, counts.High, counts.Medium, counts.Low],
          backgroundColor: ["#FF0000", "#FF7F50", "#FFFF00", "#008000"],
          borderWidth: 0,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom" } },
        cutout: "62%",
      },
    });
  }

  async function loadTimeline() {
    const t = await fetchJSON("/api/timeline");
    new Chart($("timeline-chart"), {
      type: "line",
      data: {
        labels: t.labels,
        datasets: [{
          label: "Employees flagged high or critical risk",
          data: t.alerts,
          borderColor: "#ff8a3d",
          backgroundColor: "rgba(255,138,61,0.15)",
          fill: true,
          tension: 0.3,
          pointRadius: 0,
          borderWidth: 2,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { maxTicksLimit: 12 }, grid: { color: grid } },
          y: { beginAtZero: true, grid: { color: grid } },
        },
      },
    });
  }

  async function loadUsers() {
    const users = await fetchJSON("/api/users");
    $("users-count").textContent = `(top ${users.length})`;
    const tbody = document.querySelector("#users-table tbody");
    tbody.innerHTML = "";
    users.forEach((u, i) => {
      const tr = document.createElement("tr");
      tr.dataset.user = u.user;
      tr.innerHTML = `
        <td>${i + 1}</td>
        <td><strong>${u.user}</strong></td>
        <td>${u.avg_risk} / 100</td>
        <td>${u.max_risk} / 100</td>
        <td>${u.days}</td>
        <td>${u.critical_days}</td>
        <td>${u.high_days}</td>
        <td><span class="badge ${u.worst_level}">${u.worst_level}</span></td>
        <td><button type="button" data-explain="${u.user}">Analyze</button></td>
      `;
      tr.querySelector("td:nth-child(2)").onclick = () => loadUserDetail(u.user, tr);
      tr.querySelector("[data-explain]").onclick = (ev) => {
        ev.stopPropagation();
        explainViaLLM(u.user, ev.currentTarget);
      };
      tbody.appendChild(tr);
    });
  }

  let detailChart = null;

  async function loadUserDetail(userId, row) {
    document.querySelectorAll("#users-table tbody tr").forEach((r) => r.classList.remove("active"));
    if (row) row.classList.add("active");
    const d = await fetchJSON(`/api/user/${encodeURIComponent(userId)}`);
    const card = $("detail-card");
    card.hidden = false;
    $("detail-title").textContent = `Employee ${d.user} — Risk History`;
    $("detail-summary").innerHTML = `
      <div class="pill">Days monitored <strong>${d.summary.days}</strong></div>
      <div class="pill">Average risk <strong>${d.summary.avg_risk} / 100</strong></div>
      <div class="pill">Peak risk <strong>${d.summary.max_risk} / 100</strong></div>
      <div class="pill">Urgent days <strong>${d.summary.critical_days}</strong></div>
      <div class="pill">High-risk days <strong>${d.summary.high_days}</strong></div>
    `;
    const labels = d.timeline.map((p) => p.day);
    const scores = d.timeline.map((p) => p.risk_score);
    if (detailChart) detailChart.destroy();
    detailChart = new Chart($("detail-chart"), {
      type: "line",
      data: {
        labels,
        datasets: [{
          label: "Daily risk score (0 = safe, 100 = critical)",
          data: scores,
          borderColor: "#4dd2ff",
          backgroundColor: "rgba(77,210,255,0.12)",
          fill: true,
          tension: 0.25,
          pointRadius: 2,
          borderWidth: 2,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: true, position: "top" } },
        scales: {
          x: { ticks: { maxTicksLimit: 14 }, grid: { color: grid } },
          y: { min: 0, max: 100, grid: { color: grid }, title: { display: true, text: "Risk Score" } },
        },
      },
    });
    $("detail-hint").textContent = `Showing ${d.timeline.length} days of activity. Click another employee in the table to switch.`;
    $("explain-pane").hidden = true;
    $("explain-btn").dataset.user = userId;
    $("explain-btn").disabled = false;
    $("explain-btn").textContent = "Get AI Assessment";
    loadShap(userId);
    loadSequences(userId);
    card.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function loadSequences(userId) {
    const pane = $("sequence-pane");
    const list = $("sequence-list");
    list.innerHTML = "";
    try {
      const s = await fetchJSON(`/api/user/${encodeURIComponent(userId)}/sequences`);
      if (!s.matches.length) {
        pane.hidden = true;
        return;
      }
      $("sequence-count").textContent = `${s.total} pattern(s) found, showing ${s.matches.length}`;
      s.matches.forEach((m) => {
        const li = document.createElement("li");
        const eventChain = (m.events || []).join(" → ");
        li.innerHTML = `
          <span class="pattern">${friendlyPattern(m.pattern)}</span>
          <span class="events">${m.window_end.slice(0, 10)} — ${eventChain}</span>
          <span class="boost">+${m.severity_boost} pts</span>
        `;
        list.appendChild(li);
      });
      pane.hidden = false;
    } catch (err) {
      pane.hidden = true;
      console.error("sequence load failed", err);
    }
  }

  let shapChart = null;

  async function loadShap(userId) {
    try {
      const s = await fetchJSON(`/api/user/${encodeURIComponent(userId)}/shap`);
      $("shap-day").textContent = `Based on highest-risk day: ${s.day}`;
      const labels = s.attributions.map((a) => {
        const name = a.feature.replace(/_/g, " ");
        return `${name} (${a.value})`;
      });
      const values = s.attributions.map((a) => a.shap_value);
      const colors = s.attributions.map((a) =>
        a.direction === "anomaly" ? "#ff4d6d" : "#3ddc97"
      );
      if (shapChart) shapChart.destroy();
      shapChart = new Chart($("shap-chart"), {
        type: "bar",
        data: {
          labels,
          datasets: [{
            label: "Impact on risk score",
            data: values,
            backgroundColor: colors,
            borderWidth: 0,
          }],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { grid: { color: grid }, title: { display: true, text: "← more suspicious  |  less suspicious →" } },
            y: { grid: { display: false } },
          },
        },
      });
    } catch (err) {
      console.error("SHAP load failed", err);
      $("shap-day").textContent = `Analysis unavailable: ${err.message}`;
    }
  }

  async function loadExplanation(userId) {
    const btn = $("explain-btn");
    btn.disabled = true;
    btn.textContent = "Analyzing…";
    try {
      const e = await fetchJSON(`/api/user/${encodeURIComponent(userId)}/explanation`);
      $("explain-summary").textContent = e.summary;
      const ul = $("explain-reasons");
      ul.innerHTML = "";
      e.reasons.forEach((r) => {
        const li = document.createElement("li");
        li.textContent = r;
        ul.appendChild(li);
      });
      $("explain-rec").textContent = e.recommendation;
      const pill = $("explain-mode");
      pill.textContent = e.mode === "llm" ? "AI-Powered" : "Auto-Generated";
      pill.className = "mode-pill " + (e.mode === "llm" ? "llm" : "");
      $("explain-pane").hidden = false;
    } catch (err) {
      $("explain-summary").textContent = `Assessment failed: ${err.message}`;
      $("explain-reasons").innerHTML = "";
      $("explain-rec").textContent = "";
      $("explain-pane").hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = "Refresh Assessment";
    }
  }

  $("explain-btn").addEventListener("click", () => {
    const user = $("explain-btn").dataset.user;
    if (user) loadExplanation(user);
  });

  async function explainViaLLM(user, button) {
    button.disabled = true;
    const original = button.textContent;
    button.textContent = "Loading…";
    try {
      const r = await fetch(`/api/explain/${encodeURIComponent(user)}`);
      const data = await r.json();
      if (data.error) {
        alert(`Error: ${data.error}`);
      } else {
        alert(
          `EMPLOYEE: ${data.user}\n` +
          `RISK SCORE: ${data.risk_score.toFixed(1)} / 100\n` +
          `RISK LEVEL: ${data.threat_level}\n\n` +
          `AI SECURITY ASSESSMENT:\n${data.explanation}`
        );
      }
    } catch (err) {
      alert(`Failed to load assessment: ${err.message}`);
    } finally {
      button.disabled = false;
      button.textContent = original;
    }
  }

  // ---------- Security alert feeds ------------------------------------ //

  async function loadAlertsFeed() {
    try {
      const data = await fetchJSON("/api/alerts");
      const feed = $("siem-alerts-feed");
      $("siem-alerts-meta").textContent = `(${data.total} total)`;
      if (!data.recent.length) return;
      feed.innerHTML = "";
      data.recent.slice(0, 50).forEach((a) => {
        const li = document.createElement("li");
        li.innerHTML = `
          <span class="when">${a.sent_at.slice(0, 19).replace("T", " ")}</span>
          <span class="who">${a.user}</span>
          <span>${a.risk_score.toFixed(1)}</span>
          <span><span class="badge ${a.threat_level}">${a.threat_level}</span></span>
          <span class="channels">${(a.channels || []).join(", ")}</span>
        `;
        feed.appendChild(li);
      });
    } catch (err) {
      console.error("alerts feed failed", err);
    }
  }

  async function loadCriticalFeed() {
    try {
      const data = await fetchJSON("/api/recent_critical?limit=30");
      const feed = $("siem-critical-feed");
      feed.innerHTML = "";
      data.forEach((r) => {
        const li = document.createElement("li");
        li.innerHTML = `
          <span class="when">${r.day}</span>
          <span class="who">${r.user}</span>
          <span>${r.risk_score.toFixed(1)}</span>
          <span><span class="badge ${r.threat_level}">${r.threat_level}</span></span>
          <span class="channels">click to view</span>
        `;
        li.style.cursor = "pointer";
        li.onclick = () => loadUserDetail(r.user, null);
        feed.appendChild(li);
      });
    } catch (err) {
      console.error("critical feed failed", err);
    }
  }

  // ---------- Live activity monitor ------------------------------------ //

  let liveSource = null;

  function fmtTick(t) {
    const pad = (n, w) => String(n).padStart(w);
    const crit = t.critical
      ? `<span class="crit">CRITICAL: ${pad(t.critical, 2)}</span>`
      : `<span class="quiet">CRITICAL:  0</span>`;
    const high = t.high
      ? `<span class="high">HIGH: ${pad(t.high, 2)}</span>`
      : `<span class="quiet">HIGH:  0</span>`;
    const seq = t.sequence_matches
      ? `<span class="high">Patterns: ${pad(t.sequence_matches, 2)}</span>`
      : `<span class="quiet">Patterns:  0</span>`;
    const top = (t.top_alerts && t.top_alerts[0])
      ? `  Most at risk: ${t.top_alerts[0].user}  score ${t.top_alerts[0].risk_score.toFixed(0)}/100 (${t.top_alerts[0].threat_level})`
      : "";
    return `<span class="day">[${t.day}]</span>  ${pad(t.user_days, 3)} employees  ${crit}  ${high}  ${seq}${top}\n`;
  }

  function startReplay() {
    if (liveSource) liveSource.close();
    const params = new URLSearchParams({
      from: $("live-from").value,
      to: $("live-to").value,
      delay: $("live-delay").value || "0.2",
      skip_quiet: $("live-skip-quiet").checked ? "1" : "0",
    });
    const tape = $("live-tape");
    tape.innerHTML = "";
    let count = 0;
    $("live-status").textContent = "Running…";
    $("live-start").disabled = true;
    $("live-stop").disabled = false;

    liveSource = new EventSource(`/api/simulate/stream?${params.toString()}`);
    liveSource.onmessage = (e) => {
      const tick = JSON.parse(e.data);
      tape.insertAdjacentHTML("beforeend", fmtTick(tick));
      tape.scrollTop = tape.scrollHeight;
      count += 1;
      $("live-status").textContent = `Running… ${count} days processed.`;
    };
    liveSource.addEventListener("done", () => {
      $("live-status").textContent = `Completed. ${count} days replayed.`;
      stopReplay();
    });
    liveSource.onerror = () => {
      $("live-status").textContent = `Stream ended (${count} days).`;
      stopReplay();
    };
  }

  function stopReplay() {
    if (liveSource) {
      liveSource.close();
      liveSource = null;
    }
    $("live-start").disabled = false;
    $("live-stop").disabled = true;
  }

  $("live-start").addEventListener("click", startReplay);
  $("live-stop").addEventListener("click", stopReplay);

  Promise.all([
    loadSummary(),
    loadTimeline(),
    loadUsers(),
    loadAlertsFeed(),
    loadCriticalFeed(),
  ]).catch((e) => {
    console.error(e);
    document.body.insertAdjacentHTML(
      "afterbegin",
      `<div style="background:#ff4d6d;color:#fff;padding:14px;text-align:center">Dashboard error: ${e.message}. Make sure you have run train.py first.</div>`
    );
  });
})();
