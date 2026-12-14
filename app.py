import os
import json
import requests
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai

app = FastAPI()

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Matchup Predictor</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 560px; margin: 24px auto; padding: 0 16px; background: #0f172a; color: #f8fafc; }
    select, input, button { width: 100%; padding: 12px; margin: 8px 0; border-radius: 8px; border: 1px solid #334155; font-size: 16px; box-sizing: border-box; }
    select, input { background: #1e293b; color: #f8fafc; }
    button { background: #22c55e; color: #052e16; font-weight: 700; border: none; cursor: pointer; }
    button:hover { background: #16a34a; }
    .card { background: #1e293b; padding: 16px; border-radius: 8px; margin-top: 12px; line-height: 1.6; }
    .note { color: #94a3b8; font-size: 13px; }
    .warn { color: #fbbf24; font-size: 13px; margin-top: 8px; }
  </style>
</head>
<body>
  <h2>Matchup Predictor</h2>
  <p class="note">30% Recent Form / 70% Season Model — Informational & entertainment use only.</p>

  <select id="sport">
    <option value="football">Football</option>
    <option value="basketball">Basketball</option>
  </select>
  <input id="teamA" placeholder="Team A (Home), e.g. Hearts of Oak or Lakers" />
  <input id="teamB" placeholder="Team B (Away), e.g. Asante Kotoko or Celtics" />
  <input id="league" placeholder="League / Country (optional, e.g. Ghana Premier League, Championship, EuroLeague)" />
  <input id="season" placeholder="Season (optional, e.g. 2026 or 2026-2027)" />
  <button id="go">Predict Matchup</button>

  <div id="out" class="card">Enter two teams and tap Predict Matchup.</div>

  <script>
    function normalCDF(x, mean, stdDev) {
      const z = (x - mean) / (stdDev > 0 ? stdDev : 1);
      const t = 1 / (1 + 0.2316419 * Math.abs(z));
      const d = 0.3989423 * Math.exp((-z * z) / 2);
      let prob = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
      if (z > 0) prob = 1 - prob;
      return prob;
    }

    function factorial(n) {
      if (n <= 1) return 1;
      let res = 1;
      for (let i = 2; i <= n; i++) res *= i;
      return res;
    }

    function poissonPMF(k, lambda) {
      const safeLam = Math.max(0.05, lambda);
      return (Math.pow(safeLam, k) * Math.exp(-safeLam)) / factorial(k);
    }

    function predictBasketball({
      teamASeasonOrtg, teamALast10Ortg, teamAPace,
      teamBSeasonDrtg, teamBLast10Drtg, teamBPace,
      teamBSeasonOrtg, teamBLast10Ortg,
      teamASeasonDrtg, teamALast10Drtg,
      leagueAvgOrtg = 114.5, hcaAdj = 3.0,
      fatigueAdjA = 0.0, fatigueAdjB = 0.0,
      injuryAdjA = 0.0, injuryAdjB = 0.0,
      spreadLine = 0.0, totalLine = 225.5,
      stdSpread = 12.0, stdTotal = 14.5
    }) {
      const safeLg = leagueAvgOrtg > 0 ? leagueAvgOrtg : 100;
      const aOrtg = 0.70 * teamASeasonOrtg + 0.30 * (teamALast10Ortg ?? teamASeasonOrtg);
      const bDrtg = 0.70 * teamBSeasonDrtg + 0.30 * (teamBLast10Drtg ?? teamBSeasonDrtg);
      const bOrtg = 0.70 * teamBSeasonOrtg + 0.30 * (teamBLast10Ortg ?? teamBSeasonOrtg);
      const aDrtg = 0.70 * teamASeasonDrtg + 0.30 * (teamALast10Drtg ?? teamASeasonDrtg);
      const projOrtgA = (aOrtg * bDrtg) / safeLg + hcaAdj / 2 + fatigueAdjA + injuryAdjA;
      const projOrtgB = (bOrtg * aDrtg) / safeLg - hcaAdj / 2 + fatigueAdjB + injuryAdjB;
      const expectedPace = (teamAPace + teamBPace) / 2;
      const projScoreA = projOrtgA * (expectedPace / 100);
      const projScoreB = projOrtgB * (expectedPace / 100);
      const projSpread = projScoreA - projScoreB;
      const projTotal = projScoreA + projScoreB;
      const winProbA = 1 - normalCDF(0, projSpread, stdSpread);
      const coverProbA = 1 - normalCDF(-spreadLine, projSpread, stdSpread);
      const overProb = 1 - normalCDF(totalLine, projTotal, stdTotal);
      return {
        projScoreA: Number(projScoreA.toFixed(1)),
        projScoreB: Number(projScoreB.toFixed(1)),
        projSpread: Number(projSpread.toFixed(1)),
        projTotal: Number(projTotal.toFixed(1)),
        winProbA: Number((winProbA * 100).toFixed(1)),
        winProbB: Number(((1 - winProbA) * 100).toFixed(1)),
        coverProbA: Number((coverProbA * 100).toFixed(1)),
        overProb: Number((overProb * 100).toFixed(1)),
        underProb: Number(((1 - overProb) * 100).toFixed(1))
      };
    }

    function dixonColesTau(x, y, lamH, lamA, rho = -0.11) {
      if (x === 0 && y === 0) return Math.max(0.01, 1 - lamH * lamA * rho);
      if (x === 1 && y === 0) return Math.max(0.01, 1 + lamA * rho);
      if (x === 0 && y === 1) return Math.max(0.01, 1 + lamH * rho);
      if (x === 1 && y === 1) return Math.max(0.01, 1 - rho);
      return 1.0;
    }

    function predictFootball({
      homeSeasonNpxg, homeRecentNpxg, homeSeasonNpxga, homeRecentNpxga,
      awaySeasonNpxg, awayRecentNpxg, awaySeasonNpxga, awayRecentNpxga,
      leagueAvgHomeGoals = 1.5, leagueAvgAwayGoals = 1.2,
      squadAdjHome = 1.0, squadAdjAway = 1.0, rho = -0.11, maxGoals = 10
    }) {
      const safeLgH = leagueAvgHomeGoals > 0 ? leagueAvgHomeGoals : 1.5;
      const safeLgA = leagueAvgAwayGoals > 0 ? leagueAvgAwayGoals : 1.2;
      const homeAtt = 0.70 * homeSeasonNpxg + 0.30 * (homeRecentNpxg ?? homeSeasonNpxg);
      const homeDef = 0.70 * homeSeasonNpxga + 0.30 * (homeRecentNpxga ?? homeSeasonNpxga);
      const awayAtt = 0.70 * awaySeasonNpxg + 0.30 * (awayRecentNpxg ?? awaySeasonNpxg);
      const awayDef = 0.70 * awaySeasonNpxga + 0.30 * (awayRecentNpxga ?? awaySeasonNpxga);
      const lamH = Math.max(0.05, (homeAtt / safeLgH) * (awayDef / safeLgH) * safeLgH * squadAdjHome);
      const lamA = Math.max(0.05, (awayAtt / safeLgA) * (homeDef / safeLgA) * safeLgA * squadAdjAway);
      const matrix = Array.from({ length: maxGoals }, () => Array(maxGoals).fill(0));
      let totalProb = 0;
      for (let x = 0; x < maxGoals; x++) {
        for (let y = 0; y < maxGoals; y++) {
          const prob = dixonColesTau(x, y, lamH, lamA, rho) * poissonPMF(x, lamH) * poissonPMF(y, lamA);
          matrix[x][y] = prob;
          totalProb += prob;
        }
      }
      const safeTotal = totalProb > 0 ? totalProb : 1;
      let homeWin = 0, draw = 0, awayWin = 0, btts = 0, over25 = 0;
      let bestScore = "0-0", bestScoreProb = -1;
      for (let x = 0; x < maxGoals; x++) {
        for (let y = 0; y < maxGoals; y++) {
          const p = matrix[x][y] / safeTotal;
          if (x > y) homeWin += p;
          else if (x === y) draw += p;
          else awayWin += p;
          if (x >= 1 && y >= 1) btts += p;
          if (x + y > 2.5) over25 += p;
          if (p > bestScoreProb) { bestScoreProb = p; bestScore = `${x}-${y}`; }
        }
      }
      return {
        homeXg: Number(lamH.toFixed(2)),
        awayXg: Number(lamA.toFixed(2)),
        homeWin: Number((homeWin * 100).toFixed(1)),
        draw: Number((draw * 100).toFixed(1)),
        awayWin: Number((awayWin * 100).toFixed(1)),
        bttsYes: Number((btts * 100).toFixed(1)),
        over25: Number((over25 * 100).toFixed(1)),
        under25: Number(((1 - over25) * 100).toFixed(1)),
        exactScore: bestScore,
        exactScoreProb: Number((bestScoreProb * 100).toFixed(1))
      };
    }

    function escapeHtml(str) {
      return String(str).replace(/[&<>"']/g, m => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[m]));
    }

    document.getElementById("go").addEventListener("click", async () => {
      const sport = document.getElementById("sport").value;
      const teamA = document.getElementById("teamA").value.trim();
      const teamB = document.getElementById("teamB").value.trim();
      const league = document.getElementById("league").value.trim();
      const season = document.getElementById("season").value.trim();
      const out = document.getElementById("out");

      if (!teamA || !teamB) {
        out.textContent = "Please enter both Team A and Team B.";
        return;
      }

      out.textContent = "Loading matchup data...";
      try {
        const qs = new URLSearchParams({ sport, teamA, teamB, autoPick: "1" });
        if (league) qs.set("league", league);
        if (season) qs.set("season", season);
        const res = await fetch(`/api/matchup?${qs}`);
        const raw = await res.text();
        let data;
        try { data = JSON.parse(raw); } catch { throw new Error(`Server error (${res.status}). Check /api/matchup.`); }
        if (!res.ok) { out.textContent = data.error || "Lookup failed."; return; }

        const nameA = escapeHtml(data.resolved.teamA.name);
        const nameB = escapeHtml(data.resolved.teamB.name);
        const leagueLabel = escapeHtml(data.league);
        const warnHtml = (data.warnings || []).map(w => `<div class="warn">• ${escapeHtml(w)}</div>`).join("");

        if (sport === "basketball") {
          const p = predictBasketball(data.modelInputs);
          out.innerHTML = `
            <strong>${nameA} vs ${nameB}</strong> (${leagueLabel})<br/>
            Last 5 (${nameA}): ${escapeHtml(data.last5.teamA.join(", "))}<br/>
            Last 5 (${nameB}): ${escapeHtml(data.last5.teamB.join(", "))}<hr/>
            <strong>Projected Score:</strong> ${nameA} ${p.projScoreA} – ${p.projScoreB} ${nameB}<br/>
            <strong>Win %:</strong> ${nameA} ${p.winProbA}% | ${nameB} ${p.winProbB}%<br/>
            <strong>Projected Total:</strong> ${p.projTotal} (Over ${p.overProb}% / Under ${p.underProb}%)
            ${warnHtml}
          `;
        } else {
          const p = predictFootball(data.modelInputs);
          out.innerHTML = `
            <strong>${nameA} vs ${nameB}</strong> (${leagueLabel})<br/>
            Last 5 (${nameA}): ${escapeHtml(data.last5.teamA.join(", "))}<br/>
            Last 5 (${nameB}): ${escapeHtml(data.last5.teamB.join(", "))}<hr/>
            <strong>Projected xG:</strong> ${nameA} ${p.homeXg} – ${p.awayXg} ${nameB}<br/>
            <strong>1X2:</strong> Home ${p.homeWin}% | Draw ${p.draw}% | Away ${p.awayWin}%<br/>
            <strong>Likeliest Score:</strong> ${p.exactScore} (${p.exactScoreProb}%)<br/>
            <strong>BTTS Yes:</strong> ${p.bttsYes}% | <strong>Over 2.5:</strong> ${p.over25}%
            ${warnHtml}
          `;
        }
      } catch (err) {
        out.textContent = err.message;
      }
    });
  </script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE

def resolve_global_matchup(sport: str, team_a: str, team_b: str, league_hint: str | None = None):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in Vercel Environment Variables.")
    client = genai.Client(api_key=api_key)

    hint_text = f'User League/Country Hint: "{league_hint}"' if league_hint else "No league hint provided."
    prompt = f"""
    Identify the {sport} league and official team names for:
    Home: "{team_a}"
    Away: "{team_b}"
    {hint_text}
    
    Provide the exact ESPN API sport path and league slug. Examples:
    - Football: "soccer/eng.1" (EPL), "soccer/eng.2" (Championship), "soccer/eng.3" (League One), 
      "soccer/gha.1" (Ghana Premier League), "soccer/nga.1" (NPFL), "soccer/rsa.1" (South Africa PSL),
      "soccer/egy.1" (Egyptian Premier League), "soccer/esp.1" (La Liga), "soccer/ned.1" (Eredivisie), 
      "soccer/por.1" (Primeira Liga), "soccer/bra.1" (Brasileirao), "soccer/uefa.champions", etc.
    - Basketball: "basketball/nba", "basketball/mens-college-basketball" (NCAA), "basketball/wnba", 
      "basketball/eur.1" (EuroLeague), etc.

    Return ONLY valid JSON:
    {{"espnPath": "sport/league_slug", "leagueName": "Readable League Name", "teamA": "Official Name", "teamB": "Official Name"}}
    """
    res = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )
    return json.loads(res.text)

def fetch_espn_team_stats(espn_path: str, target_name: str):
    teams_url = f"https://espn.com{espn_path}/teams?limit=500"
    resp = requests.get(teams_url, timeout=10).json()
    
    leagues = resp.get("sports", [{}])[0].get("leagues", [{}])
    teams_list = leagues[0].get("teams", []) if leagues else []

    matched_team = None
    for item in teams_list:
        t = item.get("team", {})
        full = f"{t.get('displayName', '')} {t.get('shortDisplayName', '')} {t.get('name', '')}".lower()
        if target_name.lower() in full:
            matched_team = t
            break

    if not matched_team:
        raise ValueError(f"Team '{target_name}' not found in {espn_path}. Try typing the League name.")

    team_id = matched_team["id"]
    sched_url = f"https://espn.com{espn_path}/teams/{team_id}/schedule"
    sched = requests.get(sched_url, timeout=10).json()

    completed = []
    for ev in sched.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        if comp.get("status", {}).get("type", {}).get("completed"):
            competitors = comp.get("competitors", [])
            me = next((c for c in competitors if c.get("id") == team_id), None)
            opp = next((c for c in competitors if c.get("id") != team_id), None)
            if me and opp and "score" in me and "score" in opp:
                my_pts = float(me["score"].get("value", 0))
                opp_pts = float(opp["score"].get("value", 0))
                res_char = "W" if my_pts > opp_pts else ("L" if my_pts < opp_pts else "D")
                completed.append({"for": my_pts, "against": opp_pts, "res": res_char})

    if not completed:
        raise ValueError(f"No completed matches found yet for {matched_team['displayName']}.")

    recent = completed[-10:]
    last5 = [g["res"] for g in completed[-5:]]

    season_for = sum(g["for"] for g in completed) / len(completed)
    season_against = sum(g["against"] for g in completed) / len(completed)
    recent_for = sum(g["for"] for g in recent) / len(recent)
    recent_against = sum(g["against"] for g in recent) / len(recent)

    return matched_team["displayName"], last5, season_for, recent_for, season_against, recent_against

@app.get("/api/matchup")
def matchup(
    sport: str = Query(...),
    teamA: str = Query(...),
    teamB: str = Query(...),
    league: str | None = None,
    season: str | None = None
):
    try:
        info = resolve_global_matchup(sport, teamA, teamB, league)
        path = info["espnPath"]

        name_a, last5_a, s_for_a, r_for_a, s_ag_a, r_ag_a = fetch_espn_team_stats(path, info["teamA"])
        name_b, last5_b, s_for_b, r_for_b, s_ag_b, r_ag_b = fetch_espn_team_stats(path, info["teamB"])

        if sport == "basketball":
            est_pace = 98.0 if "nba" in path else 70.0
            scale = 100.0 / est_pace
            model_inputs = {
                "teamASeasonOrtg": round(s_for_a * scale, 1),
                "teamALast10Ortg": round(r_for_a * scale, 1),
                "teamAPace": est_pace,
                "teamBSeasonDrtg": round(s_ag_b * scale, 1),
                "teamBLast10Drtg": round(r_ag_b * scale, 1),
                "teamBPace": est_pace,
                "teamBSeasonOrtg": round(s_for_b * scale, 1),
                "teamBLast10Ortg": round(r_for_b * scale, 1),
                "teamASeasonDrtg": round(s_ag_a * scale, 1),
                "teamALast10Drtg": round(r_ag_a * scale, 1),
                "leagueAvgOrtg": round(((s_for_a + s_for_b) / 2) * scale, 1),
                "totalLine": round((s_for_a + s_for_b + s_ag_a + s_ag_b) / 2, 1)
            }
        else:
            model_inputs = {
                "homeSeasonNpxg": round(s_for_a, 3),
                "homeRecentNpxg": round(r_for_a, 3),
                "homeSeasonNpxga": round(s_ag_a, 3),
                "homeRecentNpxga": round(r_ag_a, 3),
                "awaySeasonNpxg": round(s_for_b, 3),
                "awayRecentNpxg": round(r_for_b, 3),
                "awaySeasonNpxga": round(s_ag_b, 3),
                "awayRecentNpxga": round(r_ag_b, 3),
            }

        return {
            "league": info["leagueName"],
            "resolved": {"teamA": {"name": name_a}, "teamB": {"name": name_b}},
            "last5": {"teamA": last5_a, "teamB": last5_b},
            "modelInputs": model_inputs,
            "warnings": ["Powered by live global match logs."]
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

LEAGUE_MAP = {
    "epl": ("soccer/eng.1", "English Premier League"),
    "premier league": ("soccer/eng.1", "English Premier League"),
    "championship": ("soccer/eng.2", "EFL Championship"),
    "league one": ("soccer/eng.3", "EFL League One"),
    "league two": ("soccer/eng.4", "EFL League Two"),
    "ghana": ("soccer/gha.1", "Ghana Premier League"),
    "ghana premier league": ("soccer/gha.1", "Ghana Premier League"),
    "nigeria": ("soccer/nga.1", "Nigeria NPFL"),
    "south africa": ("soccer/rsa.1", "South Africa PSL"),
    "egypt": ("soccer/egy.1", "Egyptian Premier League"),
    "la liga": ("soccer/esp.1", "La Liga"),
    "bundesliga": ("soccer/ger.1", "Bundesliga"),
    "serie a": ("soccer/ita.1", "Serie A"),
    "ligue 1": ("soccer/fra.1", "Ligue 1"),
    "eredivisie": ("soccer/ned.1", "Eredivisie"),
    "champions league": ("soccer/uefa.champions", "UEFA Champions League"),
    "nba": ("basketball/nba", "NBA"),
    "ncaa": ("basketball/mens-college-basketball", "NCAA Basketball"),
    "wnba": ("basketball/wnba", "WNBA"),
    "euroleague": ("basketball/eur.1", "EuroLeague"),
}

def resolve_global_matchup(sport: str, team_a: str, team_b: str, league_hint: str | None = None):
    warnings = []
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()

    if api_key:
        try:
            client = genai.Client(api_key=api_key)
            hint_text = f'User League/Country Hint: "{league_hint}"' if league_hint else "No league hint provided."
            prompt = f"""
            Identify the {sport} league and official team names for:
            Home: "{team_a}"
            Away: "{team_b}"
            {hint_text}
            Provide the exact ESPN API sport path and league slug (e.g. "soccer/eng.1", "soccer/gha.1", "basketball/nba").
            Return ONLY valid JSON:
            {{"espnPath": "sport/league_slug", "leagueName": "Readable League Name", "teamA": "Official Name", "teamB": "Official Name"}}
            """
            res = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={"response_mime_type": "application/json"}
            )
            data = json.loads(res.text)
            data["warnings"] = warnings
            return data
        except Exception as ai_err:
            warnings.append(f"Gemini note: {ai_err} (Using direct league lookup instead)")
    else:
        warnings.append("GEMINI_API_KEY not detected in Vercel (Using direct league lookup instead)")

    # Built-in fallback if Gemini key is missing or busy
    key = (league_hint or "").strip().lower()
    if key in LEAGUE_MAP:
        path, lname = LEAGUE_MAP[key]
    else:
        path = "basketball/nba" if sport == "basketball" else "soccer/eng.1"
        lname = "NBA" if sport == "basketball" else "Premier League (add League name if different)"

    return {"espnPath": path, "leagueName": lname, "teamA": team_a, "teamB": team_b, "warnings": warnings}

def fetch_espn_team_stats(espn_path: str, target_name: str):
    teams_url = f"https://espn.com{espn_path}/teams?limit=500"
    resp = requests.get(teams_url, timeout=10).json()
    
    leagues = resp.get("sports", [{}])[0].get("leagues", [{}])
    teams_list = leagues[0].get("teams", []) if leagues else []

    matched_team = None
    for item in teams_list:
        t = item.get("team", {})
        full = f"{t.get('displayName', '')} {t.get('shortDisplayName', '')} {t.get('name', '')}".lower()
        if target_name.lower() in full:
            matched_team = t
            break

    if not matched_team:
        raise ValueError(f"Team '{target_name}' not found in {espn_path}. Try typing the League name (e.g. Ghana, EPL, Championship, NBA).")

    team_id = matched_team["id"]
    sched_url = f"https://espn.com{espn_path}/teams/{team_id}/schedule"
    sched = requests.get(sched_url, timeout=10).json()

    completed = []
    for ev in sched.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        if comp.get("status", {}).get("type", {}).get("completed"):
            competitors = comp.get("competitors", [])
            me = next((c for c in competitors if c.get("id") == team_id), None)
            opp = next((c for c in competitors if c.get("id") != team_id), None)
            if me and opp and "score" in me and "score" in opp:
                my_pts = float(me["score"].get("value", 0))
                opp_pts = float(opp["score"].get("value", 0))
                res_char = "W" if my_pts > opp_pts else ("L" if my_pts < opp_pts else "D")
                completed.append({"for": my_pts, "against": opp_pts, "res": res_char})

    if not completed:
        raise ValueError(f"No completed matches found yet for {matched_team['displayName']}.")

    recent = completed[-10:]
    last5 = [g["res"] for g in completed[-5:]]

    season_for = sum(g["for"] for g in completed) / len(completed)
    season_against = sum(g["against"] for g in completed) / len(completed)
    recent_for = sum(g["for"] for g in recent) / len(recent)
    recent_against = sum(g["against"] for g in recent) / len(recent)

    return matched_team["displayName"], last5, season_for, recent_for, season_against, recent_against

@app.get("/api/matchup")
def matchup(
    sport: str = Query(...),
    teamA: str = Query(...),
    teamB: str = Query(...),
    league: str | None = None,
    season: str | None = None
):
    try:
        info = resolve_global_matchup(sport, teamA, teamB, league)
        path = info["espnPath"]

        name_a, last5_a, s_for_a, r_for_a, s_ag_a, r_ag_a = fetch_espn_team_stats(path, info["teamA"])
        name_b, last5_b, s_for_b, r_for_b, s_ag_b, r_ag_b = fetch_espn_team_stats(path, info["teamB"])

        if sport == "basketball":
            est_pace = 98.0 if "nba" in path else 70.0
            scale = 100.0 / est_pace
            model_inputs = {
                "teamASeasonOrtg": round(s_for_a * scale, 1),
                "teamALast10Ortg": round(r_for_a * scale, 1),
                "teamAPace": est_pace,
                "teamBSeasonDrtg": round(s_ag_b * scale, 1),
                "teamBLast10Drtg": round(r_ag_b * scale, 1),
                "teamBPace": est_pace,
                "teamBSeasonOrtg": round(s_for_b * scale, 1),
                "teamBLast10Ortg": round(r_for_b * scale, 1),
                "teamASeasonDrtg": round(s_ag_a * scale, 1),
                "teamALast10Drtg": round(r_ag_a * scale, 1),
                "leagueAvgOrtg": round(((s_for_a + s_for_b) / 2) * scale, 1),
                "totalLine": round((s_for_a + s_for_b + s_ag_a + s_ag_b) / 2, 1)
            }
        else:
            model_inputs = {
                "homeSeasonNpxg": round(s_for_a, 3),
                "homeRecentNpxg": round(r_for_a, 3),
                "homeSeasonNpxga": round(s_ag_a, 3),
                "homeRecentNpxga": round(r_ag_a, 3),
                "awaySeasonNpxg": round(s_for_b, 3),
                "awayRecentNpxg": round(r_for_b, 3),
                "awaySeasonNpxga": round(s_ag_b, 3),
                "awayRecentNpxga": round(r_ag_b, 3),
            }

        return {
            "league": info["leagueName"],
            "resolved": {"teamA": {"name": name_a}, "teamB": {"name": name_b}},
            "last5": {"teamA": last5_a, "teamB": last5_b},
            "modelInputs": model_inputs,
            "warnings": info.get("warnings", [])
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


