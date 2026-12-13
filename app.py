import os
import json
import requests
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from google import genai

app = FastAPI()

@app.get("/")
def home():
    if os.path.exists("public/index.html"):
        return FileResponse("public/index.html")
    return FileResponse("index.html")

import os
import json
import requests
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from google import genai

app = FastAPI()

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


