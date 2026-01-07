import os
import pickle
import numpy as np
import pandas as pd
from fuzzywuzzy import fuzz, process
from sentence_transformers import util
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NAMASTE_PATH = os.path.join(BASE_DIR, "NAMASTE_sampled_100_each.xlsx")
ICD_CSV = os.path.join(BASE_DIR, "SimpleTabulation-ICD-11-MMS-en.csv")

ICD_EMB_NPY = os.path.join(BASE_DIR, "icd_embeddings.npy")
ICD_TITLES_PKL = os.path.join(BASE_DIR, "icd_titles.pkl")

FUZZY_THRESHOLD = 85
SEMANTIC_THRESHOLD = 0.70

namaste_df = pd.read_excel(NAMASTE_PATH, engine="openpyxl").fillna("")
icd_df = pd.read_csv(ICD_CSV).fillna("")

namaste_df["description"] = (
    namaste_df.get("Short_definition", "").fillna("") + " " +
    namaste_df.get("Long_definition", "").fillna("")
).str.strip()

_icd_titles = icd_df["Title"].fillna("").astype(str).tolist()
_icd_titles_lower = [t.lower().strip() for t in _icd_titles]

_model = None
_icd_embeddings = None

def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def _ensure_icd_embeddings():
    global _icd_embeddings
    if _icd_embeddings is not None:
        return _icd_embeddings

    if os.path.exists(ICD_EMB_NPY):
        emb_np = np.load(ICD_EMB_NPY)
        _icd_embeddings = torch.from_numpy(emb_np)
        return _icd_embeddings

    model = _get_model()
    emb_np = model.encode(_icd_titles, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    np.save(ICD_EMB_NPY, emb_np)
    with open(ICD_TITLES_PKL, "wb") as f:
        pickle.dump(_icd_titles, f)
    _icd_embeddings = torch.from_numpy(emb_np)
    return _icd_embeddings

def _fuzzy_match(term: str):
    if not term or str(term).strip() == "":
        return None, None, None, None
    match_lower, score = process.extractOne(term.lower().strip(), _icd_titles_lower, scorer=fuzz.token_sort_ratio)
    if match_lower and score >= FUZZY_THRESHOLD:
        try:
            idx = _icd_titles_lower.index(match_lower)
            return idx, icd_df.iloc[idx]["Code"], icd_df.iloc[idx]["Title"], int(score)
        except ValueError:
            return None, None, None, None
    return None, None, None, None

def _semantic_match(text: str):
    if not text or str(text).strip() == "":
        return None, None, None, None
    icd_emb = _ensure_icd_embeddings()
    model = _get_model()
    q_emb = model.encode([text], convert_to_tensor=True)
    sims = util.cos_sim(q_emb, icd_emb)[0]
    best_idx = int(torch.argmax(sims).item())
    best_score = float(sims[best_idx].item())
    if best_score >= SEMANTIC_THRESHOLD:
        return best_idx, icd_df.iloc[best_idx]["Code"], icd_df.iloc[best_idx]["Title"], best_score
    return None, None, None, None

def map_namaste_to_icd(namc_code: str):
    if namc_code is None:
        return {"message": "namc_code is required"}

    row = namaste_df.loc[namaste_df["NAMC_CODE"].astype(str) == str(namc_code)]
    if row.empty:
        return {"message": f"NAMC_CODE '{namc_code}' not found"}

    row = row.iloc[0]
    namc_term = str(row["NAMC_TERM"])
    description = str(row.get("description", "")).strip()
    query_text = description if description else namc_term

    # 1. exact
    try:
        exact_idx = _icd_titles_lower.index(namc_term.lower().strip())
    except ValueError:
        exact_idx = None
    if exact_idx is not None:
        return {
            "namc_code": str(namc_code),
            "namc_term": namc_term,
            "icd_code": icd_df.iloc[exact_idx]["Code"],
            "icd_term": icd_df.iloc[exact_idx]["Title"],
            "match_percent": 100,
            "method": "exact"
        }

    # 2. fuzzy
    f_idx, f_code, f_title, f_score = _fuzzy_match(namc_term)

    # 3. semantic
    s_idx, s_code, s_title, s_score = _semantic_match(query_text)

    # combine
    if f_code and s_code and f_code == s_code:
        return {
            "namc_code": str(namc_code),
            "namc_term": namc_term,
            "icd_code": f_code,
            "icd_term": f_title,
            "match_percent": int(f_score),
            "method": f"fuzzy+semantic ({f_score}% / {round(s_score*100,1)}%)"
        }

    if f_code:
        return {
            "namc_code": str(namc_code),
            "namc_term": namc_term,
            "icd_code": f_code,
            "icd_term": f_title,
            "match_percent": int(f_score),
            "method": "fuzzy"
        }

    if s_code:
        return {
            "namc_code": str(namc_code),
            "namc_term": namc_term,
            "icd_code": s_code,
            "icd_term": s_title,
            "match_percent": round(s_score * 100, 1),
            "method": "semantic"
        }

    return {
        "namc_code": str(namc_code),
        "namc_term": namc_term,
        "icd_code": None,
        "icd_term": None,
        "match_percent": 0,
        "method": "no_match",
        "message": "No reliable match found"
    }
