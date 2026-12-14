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
    .card { background: #1e293b; padding: 16px; border-radius: 8px; margin-top: 12px; line-height: 1.65; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 13px; margin-bottom: 8px; }
    .strong { background: #166534; color: #bbf7d0; }
    .moderate { background: #854d0e; color: #fef08a; }
    .skip { background: #991b1b; color: #fecaca; }
    .h2h-box { background: #0f172a; padding: 10px 12px; border-radius: 6px; margin-top: 10px; font-size: 13.5px; border-left: 3px solid #38bdf8; }
    .note { color: #94a3b8; font-size: 13px; }
    .warn { color: #fbbf24; font-size: 13px; margin-top: 8px; }
  </style>
</head>
<body>
  <h2>Matchup Predictor</h2>
  <p class="note">30% Recent Form / 70% Season + Common Opponents + Supporter Edge</p>

  <select id="sport">
    <option value="football">Football</option>
    <option value="basketball">Basketball</option>
  </select>
  <input id="teamA" placeholder="Team A (Home), e.g. Hearts of Oak or Lakers" />
  <input id="teamB" placeholder="Team B (Away), e.g. Asante Kotoko or Celtics" />
  <input id="league" placeholder="League / Country (optional, e.g. Ghana, Championship, NBA)" />
  <select id="support">
    <option value="normal">Home Supporters: Normal Home Crowd</option>
    <option value="strong">Home Supporters: Strong Fortress / Derby Crowd</option>
    <option value="neutral">Home Supporters: Neutral Venue / Behind Closed Doors</option>
  </select>
  <input id="season" placeholder="Season (optional, e.g. 2026)" />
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
      commonOppAdjA = 0.0, commonOppAdjB = 0.0,
      totalLine = 225.5, stdSpread = 12.0, stdTotal = 14.5
    }) {
      const safeLg = leagueAvgOrtg > 0 ? leagueAvgOrtg : 100;
      const aOrtg = 0.70 * teamASeasonOrtg + 0.30 * (teamALast10Ortg ?? teamASeasonOrtg);
      const bDrtg = 0.70 * teamBSeasonDrtg + 0.30 * (teamBLast10Drtg ?? teamBSeasonDrtg);
      const bOrtg = 0.70 * teamBSeasonOrtg + 0.30 * (teamBLast10Ortg ?? teamBSeasonOrtg);
      const aDrtg = 0.70 * teamASeasonDrtg + 0.30 * (teamALast10Drtg ?? teamASeasonDrtg);
      const projOrtgA = (aOrtg * bDrtg) / safeLg + hcaAdj / 2 + commonOppAdjA;
      const projOrtgB = (bOrtg * aDrtg) / safeLg - hcaAdj / 2 + commonOppAdjB;
      const expectedPace = (teamAPace + teamBPace) / 2;
      const projScoreA = projOrtgA * (expectedPace / 100);
      const projScoreB = projOrtgB * (expectedPace / 100);
      const projSpread = projScoreA - projScoreB;
      const projTotal = projScoreA + projScoreB;
      const winProbA = 1 - normalCDF(0, projSpread, stdSpread);
      const overProb = 1 - normalCDF(totalLine, projTotal, stdTotal);
      return {
        projScoreA: Number(projScoreA.toFixed(1)),
        projScoreB: Number(projScoreB.toFixed(1)),
        projTotal: Number(projTotal.toFixed(1)),
        winProbA: Number((winProbA * 100).toFixed(1)),
        winProbB: Number(((1 - winProbA) * 100).toFixed(1)),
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
      leagueAvgHomeGoals = 1.45, leagueAvgAwayGoals = 1.15,
      squadAdjHome = 1.08, squadAdjAway = 0.95, rho = -0.11, maxGoals = 10
    }) {
      const safeLgH = leagueAvgHomeGoals > 0 ? leagueAvgHomeGoals : 1.45;
      const safeLgA = leagueAvgAwayGoals > 0 ? leagueAvgAwayGoals : 1.15;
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

    function getEdgeBadge(topProb) {
      if (topProb >= 62) return `<div class="badge strong">STRONG STATISTICAL EDGE (${topProb}%)</div>`;
      if (topProb >= 52) return `<div class="badge moderate">MODERATE LEAN (${topProb}%)</div>`;
      return `<div class="badge skip">HIGH VARIANCE / COIN-FLIP (${topProb}%)</div>`;
    }

    document.getElementById("go").addEventListener("click", async () => {
      const sport = document.getElementById("sport").value;
      const teamA = document.getElementById("teamA").value.trim();
      const teamB = document.getElementById("teamB").value.trim();
      const league = document.getElementById("league").value.trim();
      const support = document.getElementById("support").value;
      const season = document.getElementById("season").value.trim();
      const out = document.getElementById("out");

      if (!teamA || !teamB) {
        out.textContent = "Please enter both Team A and Team B.";
        return;
      }

      out.textContent = "Checking live stats & 5 common opponents...";
      try {
        const qs = new URLSearchParams({ sport, teamA, teamB, support, autoPick: "1" });
        if (league) qs.set("league", league);
        if (season) qs.set("season", season);
        const res = await fetch(`/api/matchup?${qs}`);
        const raw = await res.text();
        let data;
        try { data = JSON.parse(raw); } catch { throw new Error(`Server error (${res.status}).`); }
        if (!res.ok) { out.textContent = data.error || "Lookup failed."; return; }

        const nameA = escapeHtml(data.resolved.teamA.name);
        const nameB = escapeHtml(data.resolved.teamB.name);
        const leagueLabel = escapeHtml(data.league);
        const warnHtml = (data.warnings || []).map(w => `<div class="warn">• ${escapeHtml(w)}</div>`).join("");

        const commonList = data.commonOpponents || [];
        const commonHtml = commonList.length > 0
          ? `<div class="h2h-box"><strong>Common Opponents (Last ${commonList.length} Shared):</strong><br/>` +
            commonList.map(c => `• vs <strong>${escapeHtml(c.opponent)}</strong>: ${nameA} (${escapeHtml(c.scoreA)}) | ${nameB} (${escapeHtml(c.scoreB)})`).join("<br/>") +
            `<br/><em>${escapeHtml(data.commonSummary || "")}</em></div>`
          : `<div class="h2h-box">No shared recent opponents found yet between these two teams.</div>`;

        if (sport === "basketball") {
          const p = predictBasketball(data.modelInputs);
          const topProb = Math.max(p.winProbA, p.winProbB);
          out.innerHTML = `
            ${getEdgeBadge(topProb)}<br/>
            <strong>${nameA} vs ${nameB}</strong> (${leagueLabel})<br/>
            Last 5 (${nameA}): ${escapeHtml(data.last5.teamA.join(", "))}<br/>
            Last 5 (${nameB}): ${escapeHtml(data.last5.teamB.join(", "))}<hr/>
            <strong>Projected Score:</strong> ${nameA} ${p.projScoreA} – ${p.projScoreB} ${nameB}<br/>
            <strong>Win %:</strong> ${nameA} ${p.winProbA}% | ${nameB} ${p.winProbB}%<br/>
            <strong>Projected Total:</strong> ${p.projTotal} (Over ${p.overProb}% / Under ${p.underProb}%)
            ${commonHtml}
            ${warnHtml}
          `;
        } else {
          const p = predictFootball(data.modelInputs);
          const topProb = Math.max(p.homeWin, p.draw, p.awayWin);
          out.innerHTML = `
            ${getEdgeBadge(topProb)}<br/>
            <strong>${nameA} vs ${nameB}</strong> (${leagueLabel})<br/>
            Last 5 (${nameA}): ${escapeHtml(data.last5.teamA.join(", "))}<br/>
            Last 5 (${nameB}): ${escapeHtml(data.last5.teamB.join(", "))}<hr/>
            <strong>Projected Goals:</strong> ${nameA} ${p.homeXg} – ${p.awayXg} ${nameB}<br/>
            <strong>1X2:</strong> Home ${p.homeWin}% | Draw ${p.draw}% | Away ${p.awayWin}%<br/>
            <strong>Likeliest Score:</strong> ${p.exactScore} (${p.exactScoreProb}%)<br/>
            <strong>BTTS Yes:</strong> ${p.bttsYes}% | <strong>Over 2.5:</strong> ${p.over25}% | <strong>Under 2.5:</strong> ${p.under25}%
            ${commonHtml}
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
            warnings.append(f"Gemini note: {ai_err} (Using direct league lookup)")
    else:
        warnings.append("Using direct league lookup (type League name if not EPL/NBA).")

    key = (league_hint or "").strip().lower()
    if key in LEAGUE_MAP:
        path, lname = LEAGUE_MAP[key]
    else:
        path = "basketball/nba" if sport == "basketball" else "soccer/eng.1"
        lname = "NBA" if sport == "basketball" else "Premier League (type League name if different)"

    return {"espnPath": path, "leagueName": lname, "teamA": team_a, "teamB": team_b, "warnings": warnings}

def fetch_espn_team_stats(espn_path: str, target_name: str):
   teams_url = "https://espn.com" + espn_path + "/teams?limit=500"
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
 sched_url = "https://espn.com" + espn_path + "/teams/" + str(team_id) + "/schedule"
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
                opp_name = opp.get("team", {}).get("displayName", "Opponent")
                opp_id = str(opp.get("id", opp_name))
                completed.append({
                    "for": my_pts,
                    "against": opp_pts,
                    "diff": my_pts - opp_pts,
                    "res": res_char,
                    "opp_id": opp_id,
                    "opp_name": opp_name,
                    "score_str": f"{int(my_pts)}-{int(opp_pts)} ({res_char})"
                })

    if not completed:
        raise ValueError(f"No completed matches found yet for {matched_team['displayName']}.")

    recent = completed[-10:]
    last5 = [g["res"] for g in completed[-5:]]

    season_for = sum(g["for"] for g in completed) / len(completed)
    season_against = sum(g["against"] for g in completed) / len(completed)
    recent_for = sum(g["for"] for g in recent) / len(recent)
    recent_against = sum(g["against"] for g in recent) / len(recent)

    return matched_team["displayName"], last5, season_for, recent_for, season_against, recent_against, completed

@app.get("/api/matchup")
def matchup(
    sport: str = Query(...),
    teamA: str = Query(...),
    teamB: str = Query(...),
    league: str | None = None,
    support: str = "normal",
    season: str | None = None
):
    try:
        info = resolve_global_matchup(sport, teamA, teamB, league)
        path = info["espnPath"]

        name_a, last5_a, s_for_a, r_for_a, s_ag_a, r_ag_a, games_a = fetch_espn_team_stats(path, info["teamA"])
        name_b, last5_b, s_for_b, r_for_b, s_ag_b, r_ag_b, games_b = fetch_espn_team_stats(path, info["teamB"])

        # Compare up to 5 most recent Common Opponents (Team C, D, E, F, G)
        map_a = {g["opp_id"]: g for g in games_a}
        common_opps = []
        for g_b in reversed(games_b):
            oid = g_b["opp_id"]
            if oid in map_a:
                g_a = map_a[oid]
                common_opps.append({
                    "opponent": g_a["opp_name"],
                    "scoreA": g_a["score_str"],
                    "scoreB": g_b["score_str"],
                    "edgeDiff": g_a["diff"] - g_b["diff"]
                })
                if len(common_opps) >= 5:
                    break

        avg_common_edge = (sum(c["edgeDiff"] for c in common_opps) / len(common_opps)) if common_opps else 0.0
        if common_opps:
            if avg_common_edge > 0.25:
                common_summary = f"Common Opponent Edge: {name_a} performed better by +{avg_common_edge:.2f} goals/pts per game."
            elif avg_common_edge < -0.25:
                common_summary = f"Common Opponent Edge: {name_b} performed better by +{abs(avg_common_edge):.2f} goals/pts per game."
            else:
                common_summary = "Common Opponent Edge: Even performance against shared opponents."
        else:
            common_summary = ""

        # Home Supporter Advantage + Common Opponent Adjustment into the Calculator
        if sport == "basketball":
            est_pace = 98.0 if "nba" in path else 70.0
            scale = 100.0 / est_pace
            hca_map = {"strong": 4.5, "normal": 3.0, "neutral": 0.0}
            hca = hca_map.get(support, 3.0)
            common_adj = max(-3.5, min(3.5, avg_common_edge * 0.35))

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
                "hcaAdj": hca,
                "commonOppAdjA": round(common_adj / 2, 2),
                "commonOppAdjB": round(-common_adj / 2, 2),
                "totalLine": round((s_for_a + s_for_b + s_ag_a + s_ag_b) / 2, 1)
            }
        else:
            sup_home = {"strong": 1.15, "normal": 1.08, "neutral": 1.00}.get(support, 1.08)
            sup_away = {"strong": 0.90, "normal": 0.95, "neutral": 1.00}.get(support, 0.95)
            common_factor = max(-0.15, min(0.15, avg_common_edge * 0.06))

            model_inputs = {
                "homeSeasonNpxg": round(s_for_a, 3),
                "homeRecentNpxg": round(r_for_a, 3),
                "homeSeasonNpxga": round(s_ag_a, 3),
                "homeRecentNpxga": round(r_ag_a, 3),
                "awaySeasonNpxg": round(s_for_b, 3),
                "awayRecentNpxg": round(r_for_b, 3),
                "awaySeasonNpxga": round(s_ag_b, 3),
                "awayRecentNpxga": round(r_ag_b, 3),
                "squadAdjHome": round(sup_home + common_factor, 3),
                "squadAdjAway": round(sup_away - common_factor, 3),
            }

        return {
            "league": info["leagueName"],
            "resolved": {"teamA": {"name": name_a}, "teamB": {"name": name_b}},
            "last5": {"teamA": last5_a, "teamB": last5_b},
            "commonOpponents": common_opps,
            "commonSummary": common_summary,
            "modelInputs": model_inputs,
            "warnings": info.get("warnings", [])
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

