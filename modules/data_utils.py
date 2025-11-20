import pandas as pd
import os

def load_or_create_past_projects(path="data/past_projects_demo.csv"):
    os.makedirs("data", exist_ok=True)
    if os.path.exists(path):
        return pd.read_csv(path)
    data = [
        {"id":1, "title":"Coal mine methane recovery", "abstract":"Study on methane capture in underground coal mines."},
        {"id":2, "title":"Coal seam mapping", "abstract":"Satellite-based seam mapping for exploration."},
        {"id":3, "title":"Ash beneficiation", "abstract":"Reducing ash content using new processing methods."},
        {"id":4, "title":"Dust suppression", "abstract":"Water mist system for safety improvement."},
        {"id":5, "title":"Automation in coal mining", "abstract":"AI-based automation to improve miner efficiency."},
    ]
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)
    return df

def financial_checks(total, equip, manpower, other):
    if total <= 0:
        return {"ok": False, "remarks": "Invalid total", "scores": {"financial_pct": 0}}
    eq_pct = (equip / total) * 100
    mp_pct = (manpower / total) * 100
    score = 0
    score += 50 if eq_pct <= 40 else 0
    score += 50 if mp_pct <= 60 else 0
    remarks = []
    if eq_pct > 40:
        remarks.append(f"Equipment {eq_pct:.1f}% > 40%")
    if mp_pct > 60:
        remarks.append(f"Manpower {mp_pct:.1f}% > 60%")
    return {"ok": eq_pct <= 40 and mp_pct <= 60, "remarks": "; ".join(remarks) or "OK", "scores": {"financial_pct": score, "eq_pct": eq_pct, "mp_pct": mp_pct}}
