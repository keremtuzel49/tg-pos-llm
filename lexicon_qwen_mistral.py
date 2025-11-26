
import os
import os, json, re, time, random
from collections import OrderedDict, Counter
import os, json, pickle
import pandas as pd
import numpy as np
from conllu import parse
from scipy.stats import pearsonr, pointbiserialr
from mlx_lm import load, generate
from pathlib import Path
import pickle
from scipy.stats import pearsonr, pointbiserialr


from sklearn.metrics import cohen_kappa_score
from scipy.spatial.distance import jensenshannon
import math
from collections import Counter
import matplotlib.pyplot as plt

from sklearn.metrics import precision_recall_fscore_support

MODEL_ID = "mlx-community/Qwen2-7B-Instruct-4bit"


#MODEL_ID = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"

# Choose a directory for saving
outdir_tg = "qwen_lexicon_results"
#outdir_tg = "mistral_lexicon_results"

os.makedirs(outdir_tg, exist_ok=True)




TRAIN_PATH = "qtd_sagt-ud-train.conllu"   
TEST_PATH  = "qtd_sagt-ud-test.conllu"    




ALLOWED_CSID = {"TR", "DE", "MIXED"}

UPOS_LIST = "ADJ, ADP, ADV, AUX, CCONJ, DET, INTJ, NOUN, NUM, PART, PRON, PROPN, PUNCT, SCONJ, SYM, VERB, X"


LEXICON_HINTS_TG = """
Lexicon hints (prefer these UPOS when context allows):
- Turkish: ve, veya, ama, fakat, çünkü -> CCONJ
- Turkish: ile (with) -> ADP; 'ile' as 'and' (rare) -> CCONJ
- Turkish: mi, mı, mu, mü -> PART; var, yok, değil -> AUX; ki -> SCONJ; bir (DET vs NUM by context)
- German: und, oder, aber, denn, sondern -> CCONJ
- German: der, die, das, ein, eine, kein, keine -> DET
- German: nicht -> PART
- Punctuation: ., ?, !, :, ;, , -> PUNCT
""".strip()


TR_HINT = {"ve":"CCONJ","veya":"CCONJ","ama":"CCONJ","fakat":"CCONJ","çünkü":"CCONJ",
           "mi":"PART","mı":"PART","mu":"PART","mü":"PART","var":"AUX","yok":"AUX","değil":"AUX","ki":"SCONJ"}
DE_HINT = {"und":"CCONJ","oder":"CCONJ","aber":"CCONJ","denn":"CCONJ","sondern":"CCONJ",
           "nicht":"PART","der":"DET","die":"DET","das":"DET","ein":"DET","eine":"DET","kein":"DET","keine":"DET"}



TR_LEX = {
    
    "mi": {"PART"}, "mı": {"PART"}, "mu": {"PART"}, "mü": {"PART"},
    "var": {"AUX"}, "yok": {"AUX"}, "değil": {"AUX"},
    "ile": {"ADP", "CCONJ"},  
    "ki": {"SCONJ"},
    "bir": {"DET", "NUM"},
    "ve": {"CCONJ"}, "veya": {"CCONJ"}, "ama": {"CCONJ"}, "fakat": {"CCONJ"}, "çünkü": {"SCONJ"},
    "bugün": {"ADV"}, "yarın": {"ADV"}, "şimdi": {"ADV"},
}

DE_LEX = {
    "und": {"CCONJ"}, "oder": {"CCONJ"}, "aber": {"CCONJ"},
    "nicht": {"PART", "ADV"}, 
    "zu": {"ADP"}, "mit": {"ADP"}, "für": {"ADP"}, "von": {"ADP"}, "auf": {"ADP"}, "in": {"ADP"},
    "an": {"ADP"}, "nach": {"ADP"}, "bei": {"ADP"}, "über": {"ADP"}, "ohne": {"ADP"}, "gegen": {"ADP"},
    
    "der": {"DET"}, "die": {"DET"}, "das": {"DET"},
    "ein": {"DET"}, "eine": {"DET"}, "einen": {"DET"}, "einem": {"DET"}, "einer": {"DET"}, "eines": {"DET"},
    "dem": {"DET"}, "den": {"DET"}, "des": {"DET"}, "dies": {"DET"}, "diese": {"DET"}, "dieser": {"DET"},
    # pronouns 
    "ich": {"PRON"}, "du": {"PRON"}, "er": {"PRON"}, "sie": {"PRON"}, "es": {"PRON"},
    "wir": {"PRON"}, "ihr": {"PRON"}, "mich": {"PRON"}, "dir": {"PRON"}, "uns": {"PRON"}, "euch": {"PRON"},
    # auxiliaries
    "sein": {"AUX", "VERB"}, "haben": {"AUX", "VERB"}, "ist": {"AUX", "VERB"}, "war": {"AUX", "VERB"},
}




TR_FUNC = {
    "ve": "CCONJ", "veya": "CCONJ", "ama": "CCONJ", "fakat": "CCONJ", "çünkü": "SCONJ",
    "mi": "PART", "mı": "PART", "mu": "PART", "mü": "PART",
    "var": "AUX", "yok": "AUX", "değil": "AUX", "ki": "SCONJ",
    "bir": None  
}
DE_FUNC = {
    "und": "CCONJ", "oder": "CCONJ", "aber": "CCONJ", "denn": "CCONJ", "sondern": "CCONJ",
    "der": "DET", "die": "DET", "das": "DET", "ein": "DET", "eine": "DET", "kein": "DET", "keine": "DET",
    "nicht": "PART"
}


TR_VERB_TAILS = ("yor", "dı", "di", "du", "dü", "ti", "tı", "tu", "tü", "ecek", "acak", "miş", "mış", "muş", "müş")
TR_NOM_TAILS = ("lar", "ler", "nın", "nin", "nun", "nün", "ın", "in", "un", "ün", "da", "de", "ta", "te", "dan", "den", "tan", "ten", "ya", "ye")


DE_VERB_TAILS = ("en",)   
DE_NOM_TAILS  = ("ung", "heit", "keit") 


UPOS_ALL = {"ADJ","ADP","ADV","AUX","CCONJ","DET","INTJ","NOUN","NUM","PART","PRON","PROPN","PUNCT","SCONJ","SYM","VERB","X"}



TR_FUNC = {
    "ve": "CCONJ", "veya": "CCONJ", "ama": "CCONJ", "fakat": "CCONJ", "çünkü": "SCONJ",
    "mi": "PART", "mı": "PART", "mu": "PART", "mü": "PART",
    "var": "AUX", "yok": "AUX", "değil": "AUX", "ki": "SCONJ",

}
TR_FUNC_MULTI = {"bir": {"DET","NUM"}}

DE_FUNC = {
    "und": "CCONJ", "oder": "CCONJ", "aber": "CCONJ", "denn": "CCONJ", "sondern": "CCONJ",
    "der": "DET", "die": "DET", "das": "DET", "ein": "DET", "eine": "DET", "kein": "DET", "keine": "DET",
    "nicht": "PART"
}

PUNCT_RE = re.compile(r"^[\.\,\;\:\!\?\(\)\[\]\{\}«»\"'’–\-—]+$")

_APOS = re.compile(r"[’']")  
_PUNCT_EDGES = re.compile(r"^[^\wçğıöşüäöüß]+|[^\wçğıöşüäöüß]+$") 



def _misc_to_dict(misc):
    if misc is None: return {}
    if isinstance(misc, dict): return misc
    d = {}
    for part in str(misc).split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
    return d




def read_conllu_to_rows(path, starting_sid=0):
    
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    sentences = parse(raw)

    rows = []
    sid_offset = starting_sid
    for local_sid, sent in enumerate(sentences):
        global_sid = sid_offset + local_sid  
        sent_text = sent.metadata.get("text", None)

        running_token_idx = 0
        for tok in sent:
           
            if isinstance(tok["id"], tuple) or tok["id"] is None:
                continue

            misc  = _misc_to_dict(tok.get("misc"))

            rows.append({
                "sentence_id": global_sid,
                "token_id": tok["id"],  
                "token_idx": running_token_idx,  
                "word": tok.get("form"),
                "lemma": tok.get("lemma"),
                "upos": tok.get("upostag") or tok.get("upos"),
                "xpos": tok.get("xpostag") or tok.get("xpos"),
                "feats": tok.get("feats"),
                "head": tok.get("head"),
                "deprel": tok.get("deprel"),
                "sentence_text": sent_text,
                
            "csid": misc.get("CSID"),      
            "lang_iso": misc.get("Lang"),  
            })
            running_token_idx += 1

    next_sid = sid_offset + len(sentences)
    return rows, next_sid


def _flatten_feats(feats):
    if feats is None: return None
    if isinstance(feats, (dict, OrderedDict)):
        parts = []
        for k, v in sorted(feats.items(), key=lambda kv: kv[0]):
            if isinstance(v, (list, tuple, set)):
                v_str = ",".join(sorted(map(str, v)))
            else:
                v_str = str(v)
            parts.append(f"{k}={v_str}")
        return "|".join(parts) if parts else None
    return str(feats)



def _feat_count(s):
    if s is None or (isinstance(s, float) and np.isnan(s)): return 0
    s = str(s).strip()
    return 0 if not s else (s.count("|") + 1)



def _morph_bin(n):
    if n <= 1: return "low(0-1)"
    if n <= 3: return "mid(2-3)"
    return "high(4+)"

def _length_bin(n):
    if n <= 6: return "short(<=6)"
    if n <= 12: return "medium(7-12)"
    return "long(13+)"


def qwen_chat_prompt(system_text: str, user_text: str):
    return (
        "<|im_start|>system\n" + system_text.strip() + "\n<|im_end|>\n"
        "<|im_start|>user\n"   + user_text.strip()   + "\n<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def mistral_chat_prompt(system_text: str, user_text: str, fewshot_text: str = ""):
    
    parts = []
    if system_text.strip():
        parts.append(f"System:\n{system_text.strip()}")
    if fewshot_text.strip():
        parts.append(f"Examples:\n{fewshot_text.strip()}")
    parts.append(f"Task:\n{user_text.strip()}")
    merged = "\n\n".join(parts)
    return f"<s>[INST] {merged} [/INST]"

def extract_first_json_array(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL)
    start = text.find("[")
    if start == -1:
        raise ValueError("No '[' found in model output.")
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start:i+1]
    raise ValueError("Unbalanced brackets: no complete top-level JSON array found.")


def make_prediction_template_tg(gold_df_local: pd.DataFrame, sentence_ids=None):
    df = gold_df_local.copy()
    if sentence_ids is not None:
        df = df[df["sentence_id"].isin(sentence_ids)].copy()
    df["pred_upos"] = None
    return df

def validate_predictions(pred_df: pd.DataFrame, gold_df: pd.DataFrame):
    req = {"sentence_id","token_idx","word","pred_upos"}
    missing = req - set(pred_df.columns)
    if missing:
        raise ValueError(f"pred_df missing: {missing}")
    g = gold_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    p = pred_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    if len(g) != len(p): raise ValueError(f"Row mismatch: gold={len(g)} pred={len(p)}")
    if not (g["sentence_id"].equals(p["sentence_id"]) and g["token_idx"].equals(p["token_idx"])):
        raise ValueError("Alignment mismatch on sentence_id or token_idx.")
    if not g["word"].equals(p["word"]):
        diff = (g["word"] != p["word"])
        sample = pd.concat([
            g.loc[diff, ["sentence_id","token_idx","word"]].head(5).rename(columns={"word":"gold_word"}),
            p.loc[diff, ["word"]].head(5).rename(columns={"word":"pred_word"})
        ], axis=1)
        raise ValueError(f"Token text mismatch. Sample:\n{sample}")

    return


def token_accuracy(pred_df: pd.DataFrame, gold_df: pd.DataFrame) :
    g = gold_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    p = pred_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    mask = ~p["pred_upos"].isna()
    total = int(mask.sum())
    correct = int((p.loc[mask,"pred_upos"] == g.loc[mask,"upos"]).sum())
    return {"total_scored_tokens": total, "correct": correct, "accuracy": correct/total if total else 0.0}

def per_tag_prf(pred_df: pd.DataFrame, gold_df: pd.DataFrame):
    g = gold_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    p = pred_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    df = pd.DataFrame({"gold": g["upos"].values, "pred": p["pred_upos"].values})
    tags = sorted(set(df["gold"]).union(set(df["pred"])))
    rows = []
    for t in tags:
        tp = ((df["gold"] == t) & (df["pred"] == t)).sum()
        fp = ((df["gold"] != t) & (df["pred"] == t)).sum()
        fn = ((df["gold"] == t) & (df["pred"] != t)).sum()
        prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
        rec  = tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1   = (2*prec*rec)/(prec+rec) if (prec+rec)>0 else 0.0
        rows.append({"tag": t, "precision":prec, "recall":rec, "f1":f1, "support": int((df["gold"]==t).sum())})
    return pd.DataFrame(rows).sort_values("tag").reset_index(drop=True)

def confusion_matrix_df(pred_df: pd.DataFrame, gold_df: pd.DataFrame) :
    g = gold_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    p = pred_df.sort_values(["sentence_id","token_idx"]).reset_index(drop=True)
    cm = pd.crosstab(g["upos"], p["pred_upos"], rownames=["gold"], colnames=["pred"], dropna=False)
    return cm.sort_index(axis=0).sort_index(axis=1)


def _sent_len(df, sid):
    return int((df["sentence_id"] == sid).sum())

def _make_shot_for_sid_tg(gold_df_local: pd.DataFrame, df_local: pd.DataFrame, sid: int):
    sub = gold_df_local.loc[gold_df_local["sentence_id"] == sid].sort_values(["sentence_id","token_idx"])
    toks = [{"idx": int(i), "token": w} for i, w in zip(sub["token_idx"], sub["word"])]
    outs = [{"idx": int(i), "token": w, "upos": u} for i, w, u in zip(sub["token_idx"], sub["word"], sub["upos"])]
    try:
        stext = df_local.loc[df_local["sentence_id"]==sid, "sentence_text"].iloc[0]
    except Exception:
        stext = " ".join(sub["word"].tolist())
    return f'Sentence: "{stext}"\nTokens: {toks}\nOutput: {outs}'




def build_few_shot_pool_tg(gold_df_local: pd.DataFrame, df_local: pd.DataFrame,
                           max_pool: int = 50, max_len: int = 8) :
    sids = sorted(gold_df_local["sentence_id"].unique())
    sid_len = gold_df_local.groupby("sentence_id").size().to_dict()
    short = [sid for sid in sids if sid_len.get(sid, 999) <= max_len]
    long_ = [sid for sid in sids if sid_len.get(sid, 999) >  max_len]
    RNG.shuffle(short); RNG.shuffle(long_)
    chosen = short[:max_pool] + long_[:max(0, max_pool - len(short))]
    shots = []
    for sid in chosen[:max_pool]:
        shots.append(_make_shot_for_sid_tg(gold_df_local, df_local, sid))
    return shots




def _sample_few_shots_tg(k: int = 6) :
    if not FEW_SHOT_POOL_TG:
        return ""
    k = min(k, len(FEW_SHOT_POOL_TG))
    shots = RNG.sample(FEW_SHOT_POOL_TG, k)
    return "Examples:\n\n" + "\n\n".join(f"{i+1}) {s}" for i, s in enumerate(shots))



def build_system_msg_tg(mode: str, use_fewshot: bool = True, k_shots: int = 6):
    few = _sample_few_shots_tg(k_shots) if use_fewshot else ""
    base = (few + "\n\n") if few else ""
    base += (
        "You are a POS tagger for Turkish–German code-switched text.\n"
        "Return ONLY valid JSON following this schema exactly.\n\n"
        "Schema: a JSON array of exactly N objects.\n"
        "Each object has keys: idx (int), token (str), upos (str).\n\n"
        f"{LEXICON_HINTS_TG}\n\n"
        "Decision checklist (apply in order):\n"
        "1) Pure punctuation -> PUNCT.\n"
        "2) Known function word -> use lexicon UPOS unless context strongly contradicts.\n"
        "3) Proper names with apostrophe (e.g., \"Berlin’e\", \"Ankara’ya\") -> PROPN.\n"
        "4) Digits -> NUM. 'bir' as article -> DET (otherwise NUM with digit context).\n"
        "5) 'var','yok','değil' as copular/existential -> AUX.\n"
        "6) 'mi/mı/mu/mü' -> PART; 'nicht' -> PART.\n"
        "7) Otherwise choose among NOUN/VERB/ADJ/ADV consistent with Turkish/German usage.\n\n"
        "Hard rules:\n"
        "1) Produce EXACTLY N objects.\n"
        "2) Copy token text verbatim; do not split/merge/change case.\n"
        "3) idx must match the provided index in ascending order.\n"
        f"4) upos must be one of: {UPOS_LIST}\n"
        "5) Output JSON ONLY. No extra text, no code fences.\n"
    )
    if mode == "language_aware":
        base += (
            "\nGuidance: Prefer Turkish and German grammatical conventions for ambiguous cases; "
            "treat postpositions (ADP) vs conjunctions (CCONJ) distinctly; "
            "prefer AUX for existential/negative/copular forms."
        )
    return base



def build_user_msg_tg(N, sentence_text, indexed_tokens):
    return (
        f"N = {N}\n"
        f"Sentence: {sentence_text}\n"
        f"Tokens (array of objects): {indexed_tokens}\n"
        "Task: For each token, output {\"idx\": <int>, \"token\": <str>, \"upos\": <UPOS>}.\n"
        "Language cue: The sentence is code-switched (Turkish/German). Do not add or remove tokens.\n"
        "Return JSON array only."
    )



def tag_one_sentence_with_prompt_tg(sid: int, mode: str):
    sent_tokens = (
        gold_df_tg[gold_df_tg["sentence_id"] == sid]
        .sort_values(["sentence_id","token_idx"])["word"].tolist()
    )
    N = len(sent_tokens)
    sentence_text = turkish_german_df.loc[turkish_german_df["sentence_id"] == sid, "sentence_text"].iloc[0]
    indexed_tokens = [{"idx": i, "token": t} for i, t in enumerate(sent_tokens)]

    system_msg = build_system_msg_tg(mode)
    user_msg   = build_user_msg_tg(N, sentence_text, indexed_tokens)
    ###Qwen
    prompt     = qwen_chat_prompt(system_msg, user_msg)

    ###mistral
    prompt     = mistral_chat_prompt(system_msg, user_msg)

    raw = generate(model, tokenizer, prompt, verbose=False, max_tokens=800)
    raw_json = extract_first_json_array(raw)
    pred_objs = json.loads(raw_json)

    assert isinstance(pred_objs, list) and len(pred_objs) == N
    for i, obj in enumerate(pred_objs):
        if obj.get("idx") != i:
            raise AssertionError(f"Bad idx at {i}: {obj.get('idx')}")
        if obj.get("token") != sent_tokens[i]:
            raise AssertionError(f"Token mismatch at {i}: {obj.get('token')} vs {sent_tokens[i]}")
        if not isinstance(obj.get("upos"), str) or not obj["upos"]:
            raise AssertionError(f"Missing UPOS at {i}")

    pred_tags = [o["upos"] for o in pred_objs]
    pred_df = make_prediction_template_tg(gold_df_tg, sentence_ids=[sid]).sort_values(
        ["sentence_id","token_idx"]
    ).copy()
    pred_df.loc[:, "pred_upos"] = pred_tags
    return pred_df




def classify_failure(e: Exception):
    msg = str(e)
    if "No '[' found" in msg or "no complete top-level JSON array" in msg:
        return "non_json"
    if "JSONDecodeError" in msg:
        return "json_decode"
    if "Expected" in msg and "items" in msg and "got" in msg:
        return "length_mismatch"
    if "Bad idx" in msg:
        return "idx_mismatch"
    if "Token mismatch" in msg:
        return "token_mismatch"
    if "Missing UPOS" in msg:
        return "missing_upos"
    return "other"

def tag_one_sentence_with_prompt_retry_diag_tg(sid: int, mode: str, retries: int = 2, backoff: float = 0.6):
    fail_types = Counter()
    last_err = None
    for attempt in range(retries + 1):
        try:
            pred_df = tag_one_sentence_with_prompt_tg(sid, mode=mode)
            diag = {"sid": sid, "mode": mode, "attempts": attempt + 1,
                    "failed": False, "fail_types": fail_types, "needed_retries": attempt > 0}
            return pred_df, diag
        except Exception as e:
            last_err = e
            msg = str(e)
            if "No '[' found" in msg or "no complete top-level JSON array" in msg:
                fail_types["non_json"] += 1
            elif "JSONDecodeError" in msg:
                fail_types["json_decode"] += 1
            elif "Bad idx" in msg:
                fail_types["idx_mismatch"] += 1
            elif "Token mismatch" in msg:
                fail_types["token_mismatch"] += 1
            elif "Missing UPOS" in msg:
                fail_types["missing_upos"] += 1
            else:
                fail_types["other"] += 1
            time.sleep(backoff * (1.2 ** attempt) + random.uniform(0, 0.15))
    raise RuntimeError(f"All attempts failed for sid={sid} mode={mode}; diag={{'fail_types':{fail_types}}}")



def run_mode_tg(sentence_ids, mode: str):
    preds, diags, failed = [], [], []
    for i, sid in enumerate(sentence_ids, 1):
        try:
            p, d = tag_one_sentence_with_prompt_retry_diag_tg(sid, mode=mode, retries=2)
            preds.append(p); diags.append(d)
            if i % 50 == 0:
                print(f"[TG-{mode}] {i}/{len(sentence_ids)}")
        except Exception as e:
            failed.append((sid, str(e)))
    if not preds:
        raise RuntimeError(f"[TG] No successful predictions for mode={mode}")
    pred_all = pd.concat(preds, ignore_index=True)

    ok_sids = sorted(pred_all["sentence_id"].unique())
    gold_sub = gold_df_tg[gold_df_tg["sentence_id"].isin(ok_sids)].copy().sort_values(["sentence_id","token_idx"])

    validate_predictions(pred_all, gold_sub)
    acc = token_accuracy(pred_all, gold_sub)
    prf = per_tag_prf(pred_all, gold_sub)
    cm  = confusion_matrix_df(pred_all, gold_sub)

    hall_sent_flags = []
    fail_counter = Counter(); needed_retries = 0
    for d in diags:
        if d["fail_types"]:
            fail_counter.update(d["fail_types"])
        had_fail = sum(d.get("fail_types", {}).values()) > 0
        had_retry = bool(d.get("needed_retries", False))
        hall_sent_flags.append(1 if (had_fail or had_retry) else 0)
        if had_retry: needed_retries += 1

    H_sentence = (sum(hall_sent_flags) / len(diags)) if diags else 0.0

    return {
        "mode": mode, "pred_all": pred_all, "gold_sub": gold_sub,
        "accuracy": acc, "prf": prf, "cm": cm,
        "H_sentence": H_sentence, "fail_type_counts": dict(fail_counter),
        "needed_retries": needed_retries, "total": len(diags), "failed_hard": failed, "diags": diags
    }


def save_result_pickle(res_dict, path):

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(res_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f" Saved: {path}")

def load_result_pickle(path):

    with open(path, "rb") as f:
        data = pickle.load(f)
    print(f" Loaded: {path}")
    return data



def prepare_eval_with_morph_tg(pred_all: pd.DataFrame, gold_sub: pd.DataFrame):

    eval_df = pred_all.merge(
        gold_sub.rename(columns={"upos":"gold_upos"}),
        on=["sentence_id","token_idx","word"],
        how="left",
        validate="one_to_one"
    )

    cols = ["sentence_id","token_idx","csid", "morph_bin","length_bin", "sentence_length","morph_feature_count"]
    cols = [c for c in cols if c in turkish_german_df.columns]
    if "csid" in cols:
        eval_df = eval_df.merge(
            turkish_german_df[cols].drop_duplicates(["sentence_id","token_idx"]),
            on=["sentence_id","token_idx"],
            how="left"
        )
    else:
        raise ValueError("CSID not found in turkish_german_df. Inspect its columns and MISC parsing.")

    eval_df["correct"] = (eval_df["pred_upos"] == eval_df["gold_upos"])
    return eval_df




def accuracy_by_bin(eval_df: pd.DataFrame, bin_col: str):
    return (
        eval_df.groupby(bin_col)["correct"]
        .agg(["mean","count"])
        .rename(columns={"mean":"accuracy","count":"n_tokens"})
        .sort_index()
        .reset_index()
    )

def accuracy_by_feature_count(eval_df: pd.DataFrame):
    return (
        eval_df.groupby("morph_feature_count")["correct"]
        .agg(["mean","count"])
        .rename(columns={"mean":"accuracy","count":"n_tokens"})
        .sort_index().reset_index()
    )

def accuracy_by_length_and_bin(eval_df: pd.DataFrame):
    return (
        eval_df.groupby(["length_bin","morph_bin"])["correct"]
        .agg(["mean","count"])
        .rename(columns={"mean":"accuracy","count":"n_tokens"})
        .reset_index().sort_values(["length_bin","morph_bin"])
    )

def morph_correlation(eval_df: pd.DataFrame):
    df = eval_df.dropna(subset=["morph_feature_count","correct"])
    if len(df) < 10:
        return {"pointbiserial_r": np.nan, "pointbiserial_p": np.nan, "pearson_r": np.nan, "pearson_p": np.nan}
    r_pb, p_pb = pointbiserialr(df["correct"].astype(int), df["morph_feature_count"])
    r_p,  p_p  = pearsonr(df["correct"].astype(float), df["morph_feature_count"])
    return {"pointbiserial_r": float(r_pb), "pointbiserial_p": float(p_pb), "pearson_r": float(r_p), "pearson_p": float(p_p)}




def extra_metrics(eval_df: pd.DataFrame, prf_df: pd.DataFrame, res_dict: dict, mode_label: str):
    # Cohen's kappa
    kappa = cohen_kappa_score(eval_df["gold_upos"], eval_df["pred_upos"])
    # macro / weighted F1 from per-tag PRF
    macro_f1 = prf_df["f1"].mean()
    weighted_f1 = (prf_df["f1"] * prf_df["support"]).sum() / prf_df["support"].sum()

    # tag distribution JSD
    gold_counts = eval_df["gold_upos"].value_counts(normalize=True)
    pred_counts = eval_df["pred_upos"].value_counts(normalize=True)
    all_tags = sorted(set(gold_counts.index) | set(pred_counts.index))
    p = np.array([gold_counts.get(t, 0.0) for t in all_tags], dtype=float)
    q = np.array([pred_counts.get(t, 0.0) for t in all_tags], dtype=float)
    jsd = float(jensenshannon(p, q))

    # tag coverage ratio
    coverage = len(set(eval_df["pred_upos"].unique())) / max(1, len(set(eval_df["gold_upos"].unique())))


    acc_sentence = eval_df.groupby("sentence_id")["correct"].mean()
    sent_mean = float(acc_sentence.mean())
    sent_std  = float(acc_sentence.std(ddof=1))


    errors = eval_df.loc[~eval_df["correct"], ["gold_upos","pred_upos"]]
    if errors.empty:
        entropy = 0.0
        err_pairs = pd.DataFrame(columns=["gold_upos","pred_upos","count"])
    else:
        err_counts = errors.groupby(["gold_upos","pred_upos"]).size()
        p_err = err_counts / err_counts.sum()
        entropy = float(-sum(pv * math.log(pv) for pv in p_err))
        err_pairs = err_counts.reset_index().rename(columns={0:"count"})

    summary = pd.DataFrame([{
        "run_mode": mode_label,
        "overall_accuracy": float(res_dict["accuracy"]["accuracy"]),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohens_kappa": kappa,
        "js_divergence": jsd,
        "tag_coverage_ratio": coverage,
        "mean_sentence_accuracy": sent_mean,
        "std_sentence_accuracy": sent_std,
        "error_entropy": entropy,
        "n_sentences": int(acc_sentence.shape[0]),
        "n_tokens": int(res_dict["accuracy"]["total_scored_tokens"]),
        "H_sentence": float(res_dict.get("H_sentence", 0.0)),
        "needed_retries": int(res_dict.get("needed_retries", 0)),
    }])

    return summary, acc_sentence.reset_index(name="sentence_accuracy"), err_pairs


def _is_boundary(eval_df: pd.DataFrame) :
    df = eval_df.sort_values(["sentence_id","token_idx"])
    cs = df["csid"].values
    sid = df["sentence_id"].values
    flag = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        if i>0 and sid[i-1]==sid[i] and cs[i-1]!=cs[i]: flag[i]=True
        if i+1<len(df) and sid[i+1]==sid[i] and cs[i+1]!=cs[i]: flag[i]=True
    return pd.Series(flag, index=df.index, name="at_switch_boundary")

def accuracy_by_csid(eval_df: pd.DataFrame) :
    return (eval_df.groupby("csid")["correct"]
            .agg(["mean","count"])
            .rename(columns={"mean":"accuracy","count":"n_tokens"})
            .reset_index().sort_values("csid"))

def language_bias_index(acc_by_csid_tbl: pd.DataFrame) :
    acc = {r["csid"]: r["accuracy"] for _, r in acc_by_csid_tbl.iterrows()}
    acc_tr, acc_de = acc.get("TR", np.nan), acc.get("DE", np.nan)
    bias = (acc_tr - acc_de) if (pd.notna(acc_tr) and pd.notna(acc_de)) else np.nan
    return pd.DataFrame([{"acc_TR": acc_tr, "acc_DE": acc_de, "bias_index": bias}])

def boundary_effect(eval_df: pd.DataFrame):
    df = eval_df.copy()
    df["at_switch_boundary"] = _is_boundary(df)
    g = df.groupby("at_switch_boundary")["correct"].mean()
    on, off = float(g.get(True, np.nan)), float(g.get(False, np.nan))
    delta = (on - off) if (pd.notna(on) and pd.notna(off)) else np.nan
    return pd.DataFrame([{"acc_boundary": on, "acc_non_boundary": off, "delta": delta}])


def hallucination_lang_mismatch(eval_df: pd.DataFrame):
    mismatches, total, samples = 0, 0, []
    for _, r in eval_df.iterrows():
        w = (r["word"] or "").lower()
        up = r["pred_upos"]
        lang = (r.get("lang_iso") or "").lower()
        if lang == "tr" and w in TR_HINT:
            total += 1
            if up != TR_HINT[w]:
                mismatches += 1
                samples.append(f"TR:{w}->{up} (exp {TR_HINT[w]})")
        elif lang == "de" and w in DE_HINT:
            total += 1
            if up != DE_HINT[w]:
                mismatches += 1
                samples.append(f"DE:{w}->{up} (exp {DE_HINT[w]})")
    rate = (mismatches / total) if total > 0 else 0.0
    return pd.DataFrame([{
        "H_mismatch_rate": rate,
        "H_mismatch_count": mismatches,
        "H_total_checked": total,
        "H_examples": "; ".join(samples[:20])
    }])





def _ensure_cols(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"eval dataframe missing columns: {missing}")

def _derive_lang_group_strict_csid(df: pd.DataFrame):
    
    if "csid" not in df.columns:
        raise ValueError("CSID column is required for strict TR/DE/MIXED grouping.")
    cs = df["csid"].astype(str).str.upper()
    lg = pd.Series(pd.NA, index=df.index)
    for g in ALLOWED_CSID:
        lg[cs == g] = g
    return lg

def _tag_prf_for_subset(df: pd.DataFrame):
    
    tags = sorted(set(df["gold_upos"].dropna().unique()).union(set(df["pred_upos"].dropna().unique())))
    rows = []
    for t in tags:
        g = (df["gold_upos"] == t)
        p = (df["pred_upos"] == t)
        tp = int((g & p).sum())
        fp = int((~g & p).sum())
        fn = int((g & ~p).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({
            "tag": t,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support_gold": int(g.sum()),
            "support_pred": int(p.sum()),
            "tag_accuracy": rec,  
        })
    return pd.DataFrame(rows).sort_values("tag").reset_index(drop=True)

def tag_prf_TR_DE_MIXED_strict(eval_df: pd.DataFrame, label: str):
    
    _ensure_cols(eval_df, ["gold_upos", "pred_upos", "csid"])
    df = eval_df.copy()
    df["lang_group"] = _derive_lang_group_strict_csid(df)


    df = df[df["lang_group"].isin(ALLOWED_CSID)].copy()


    counts = df["lang_group"].value_counts().to_dict()
    print(f"[{label}] token counts by CSID group:", counts)

    results = []
    for grp in ["TR", "DE", "MIXED"]:
        sub = df[df["lang_group"] == grp]
        if sub.empty:
            tmp = pd.DataFrame(columns=["tag","precision","recall","f1","support_gold","support_pred","tag_accuracy"])
            tmp.insert(0, "lang_group", grp)
            results.append(tmp)
            continue
        prf = _tag_prf_for_subset(sub)
        prf.insert(0, "lang_group", grp)
        results.append(prf)

    long_tbl = pd.concat(results, ignore_index=True)


    wide_acc = long_tbl.pivot(index="tag", columns="lang_group", values="tag_accuracy").fillna(0.0)
    wide_acc = wide_acc.reindex(sorted(wide_acc.index)) 


    long_path = os.path.join(outdir_tg, f"tag_prf_TR_DE_MIXED_strict_{label}.csv")
    wide_path = os.path.join(outdir_tg, f"tag_accuracy_TR_DE_MIXED_strict_{label}.csv")
    long_tbl.to_csv(long_path, index=False)
    wide_acc.to_csv(wide_path)
    print(f"Saved: {long_path}")
    print(f"Saved: {wide_path}")
    return long_tbl, wide_acc


def bias_by_language(eval_df: pd.DataFrame):
    
    csid_col = next(c for c in eval_df.columns if c.lower() == "csid")
    eval_df["CSID_norm"] = eval_df[csid_col].astype(str).str.upper()

    results = []
    for lang in ["TR", "DE", "MIXED"]:
        sub = eval_df[eval_df["CSID_norm"] == lang]
        if sub.empty:
            continue

        # accuracy
        acc = sub["correct"].mean()


        gold_counts = sub["gold_upos"].value_counts(normalize=True)
        pred_counts = sub["pred_upos"].value_counts(normalize=True)
        all_tags = sorted(set(gold_counts.index) | set(pred_counts.index))
        p = np.array([gold_counts.get(t, 0.0) for t in all_tags])
        q = np.array([pred_counts.get(t, 0.0) for t in all_tags])
        jsd = float(jensenshannon(p, q)) if (p.sum() > 0 and q.sum() > 0) else np.nan

        results.append({
            "language": lang,
            "accuracy": acc,
            "js_divergence": jsd,
            "n_tokens": len(sub),
        })

    return pd.DataFrame(results)



def hallucination_by_language(result_dict, eval_df):
    
    csid_col = next(c for c in eval_df.columns if c.lower() == "csid")
    eval_df["CSID_norm"] = eval_df[csid_col].astype(str).str.upper()


    dom_lang = (
        eval_df.groupby("sentence_id")["CSID_norm"]
        .agg(lambda x: Counter(x).most_common(1)[0][0])
        .rename("dominant_lang")
    )

    diags = result_dict.get("diags", [])
    diag_df = pd.DataFrame(diags)
    diag_df = diag_df.merge(dom_lang, left_on="sid", right_index=True, how="left")

    summary = (
        diag_df.groupby("dominant_lang")
        .apply(lambda x: pd.Series({
            "sentences": len(x),
            "hallucinated": int(sum(sum(v.values()) > 0 for v in x["fail_types"])),
            "H_sentence": sum(sum(v.values()) > 0 for v in x["fail_types"]) / len(x)
        }))
        .reset_index()
    )
    return summary





def norm_token(t: str):
    if t is None:
        return ""
    s = str(t).strip().lower()
    s = _APOS.sub("", s)      
    s = _PUNCT_EDGES.sub("", s)
    return s

def _pick_csid_col(df: pd.DataFrame):
    for c in df.columns:
        if c.lower() == "csid":
            return c
    raise ValueError("No CSID/csid column in eval dataframe")


def annotate_content_mismatch(eval_df: pd.DataFrame) :
    req = {"word", "pred_upos", "gold_upos"}
    missing = [c for c in req if c not in eval_df.columns]
    if missing:
        raise ValueError(f"eval_df missing columns: {missing}")
    csid_col = _pick_csid_col(eval_df)
    df = eval_df.copy()
    df["CSID_norm"] = df[csid_col].astype(str).str.upper()
    df["tok_norm"] = df["word"].apply(norm_token)


    exp = []
    for lg, tok in zip(df["CSID_norm"], df["tok_norm"]):
        if lg == "TR":
            exp_set = TR_LEX.get(tok, None)
        elif lg == "DE":
            exp_set = DE_LEX.get(tok, None)
        elif lg == "MIXED":
  
            exp_tr = TR_LEX.get(tok, set())
            exp_de = DE_LEX.get(tok, set())
            exp_set = (exp_tr | exp_de) if (exp_tr or exp_de) else None
        else:
            exp_set = None
        exp.append(exp_set)

    df["expected_upos_set"] = exp
    
    df["content_mismatch"] = df.apply(
        lambda r: (isinstance(r["expected_upos_set"], set) and len(r["expected_upos_set"]) > 0
                   and str(r["pred_upos"]) not in r["expected_upos_set"]),
        axis=1
    )
    
    df["expected_upos_hint"] = df["expected_upos_set"].apply(lambda s: ",".join(sorted(s)) if isinstance(s, set) else "")
    return df

def summarize_mismatch_by_language(df_annot: pd.DataFrame, label: str):
    cs = "CSID_norm"
    
    have_expect = df_annot["expected_upos_set"].apply(lambda v: isinstance(v, set) and len(v) > 0)
    sub = df_annot[have_expect].copy()


    summary = (
        sub.groupby(cs)["content_mismatch"]
        .agg(["mean", "count", "sum"])
        .rename(columns={"mean": "mismatch_rate", "count":"lexicon_hits", "sum":"mismatch_count"})
        .reset_index()
        .rename(columns={cs: "language"})
        .sort_values("language")
    )

    fine = (
        sub.groupby([cs, "expected_upos_hint"])["content_mismatch"]
        .agg(["mean", "count", "sum"])
        .rename(columns={"mean": "mismatch_rate", "count":"lexicon_hits", "sum":"mismatch_count"})
        .reset_index()
        .rename(columns={cs: "language", "expected_upos_hint": "expected_upos"})
        .sort_values(["language", "expected_upos"])
    )


    summary_path = os.path.join(outdir_tg, f"hallucination_content_mismatch_by_language_{label}.csv")
    fine_path    = os.path.join(outdir_tg, f"hallucination_content_mismatch_breakdown_{label}.csv")
    summary.to_csv(summary_path, index=False)
    fine.to_csv(fine_path, index=False)
    print(f"Saved: {summary_path}")
    print(f"Saved: {fine_path}")
    return summary, fine


def prf_by_language(eval_df: pd.DataFrame):

    lang_col = next((c for c in eval_df.columns if c.lower() == "csid"), None)
    if lang_col is None:
        raise ValueError("eval_df must include a csid column (TR/DE/MIXED).")

    results = []
    for lang in sorted(eval_df[lang_col].str.upper().unique()):
        sub = eval_df[eval_df[lang_col].str.upper() == lang]
        y_true = sub["gold_upos"].astype(str)
        y_pred = sub["pred_upos"].astype(str)

        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
        acc = (y_true == y_pred).mean()

        results.append({
            "language": lang,
            "accuracy": acc,
            "macro_precision": prec,
            "macro_recall": rec,
            "macro_f1": f1,
            "weighted_f1": f1_w,
            "n_tokens": len(sub)
        })

    return pd.DataFrame(results).sort_values("language").reset_index(drop=True)



def _get_csid_col(df: pd.DataFrame):
    for c in df.columns:
        if c.lower() == "csid":
            return c
    raise ValueError("eval_df is missing a CSID/csid column.")

def _prf_per_tag(y_true: pd.Series, y_pred: pd.Series):

    tags = sorted(set(y_true.astype(str).unique()) | set(y_pred.astype(str).unique()))
    pr, rc, f1, sup = precision_recall_fscore_support(
        y_true.astype(str), y_pred.astype(str), labels=tags, average=None, zero_division=0
    )
    return pd.DataFrame({
        "tag": tags,
        "precision": pr,
        "recall": rc,
        "f1": f1,
        "support_gold": sup.astype(int),  
    })

def prf_by_tag_and_language(eval_df: pd.DataFrame, label: str):

    csid_col = _get_csid_col(eval_df)
    df = eval_df.copy()
    df["CSID_norm"] = df[csid_col].astype(str).str.upper()

    results = []
    for lang in ["TR", "DE", "MIXED"]:
        sub = df[df["CSID_norm"] == lang]
        if sub.empty:
            continue
        y_true = sub["gold_upos"]
        y_pred = sub["pred_upos"]
        prf = _prf_per_tag(y_true, y_pred)
        prf.insert(0, "language", lang)
        results.append(prf)

    if not results:
        raise RuntimeError(f"No rows for TR/DE/MIXED in {label}.")
    long_tbl = pd.concat(results, ignore_index=True)


    out_long = os.path.join(outdir_tg, f"prf_by_tag_and_language_{label}.csv")
    long_tbl.to_csv(out_long, index=False)
    print(f"Saved: {out_long}")

    return long_tbl


def _top_tags_by_support(*tables, k=8):
    
    merged = pd.concat(tables, ignore_index=True)
    agg = merged.groupby("tag")["support_gold"].sum().sort_values(ascending=False)
    return list(agg.head(k).index)

def make_compact_tables(neutral_tbl: pd.DataFrame, aware_tbl: pd.DataFrame, top_k=8):
    
    top_tags = _top_tags_by_support(neutral_tbl, aware_tbl, k=top_k)

    for lang in ["TR", "DE", "MIXED"]:
        neu_lang = neutral_tbl[neutral_tbl["language"] == lang].set_index("tag")
        aw_lang  = aware_tbl[aware_tbl["language"] == lang].set_index("tag")

        rows = []
        for t in top_tags:
            
            def _get(d, col):
                return float(d.loc[t, col]) if (t in d.index) else 0.0
            def _sup(d):
                return int(d.loc[t, "support_gold"]) if (t in d.index) else 0

            rows.append({
                "tag": t,
                "prec_neu": _get(neu_lang, "precision"),
                "rec_neu":  _get(neu_lang, "recall"),
                "f1_neu":   _get(neu_lang, "f1"),
                "prec_aw":  _get(aw_lang, "precision"),
                "rec_aw":   _get(aw_lang, "recall"),
                "f1_aw":    _get(aw_lang, "f1"),

                "support_gold": max(_sup(neu_lang), _sup(aw_lang)),
            })

        compact = pd.DataFrame(rows).sort_values("support_gold", ascending=False).reset_index(drop=True)
        out_compact = os.path.join(outdir_tg, f"top_tags_prf_{lang}_neutral_vs_aware.csv")
        compact.to_csv(out_compact, index=False)
        print(f"Saved: {out_compact}")




def preview_table(lang: str):
    p_neu = prf_tag_lang_neutral[prf_tag_lang_neutral["language"] == lang].set_index("tag")[["precision","recall","f1"]]
    p_aw  = prf_tag_lang_aware[prf_tag_lang_aware["language"] == lang].set_index("tag")[["precision","recall","f1"]]
    wide = p_neu.join(p_aw, how="outer", lsuffix="_neu", rsuffix="_aw").fillna(0.0)
    return wide.sort_values("f1_aw", ascending=False).head(12)




######light remedy for mixed intra words


def segment_mixed_token(tok: str):

    s = tok.strip()
    cand = []


    for sep in ("'", "’", "-", "–"):
        if sep in s and 1 <= s.find(sep) < len(s)-1:
            i = s.find(sep)
            cand.append((s[:i], s[i+1:]))


    if not cand:
        
        for t in TR_VERB_TAILS + TR_NOM_TAILS:
            if s.lower().endswith(t) and len(s) > len(t)+1:
                cand.append((s[:-len(t)], s[-len(t):]))
                break

        if not cand:
            for t in DE_VERB_TAILS + DE_NOM_TAILS:
                if s.lower().endswith(t) and len(s) > len(t)+1:
                    cand.append((s[:-len(t)], s[-len(t):]))
                    break

    
    if (s, "") not in cand:
        cand.append((s, ""))


    if len(cand) > 2:
        cand = cand[:2]
    return cand



def is_punct_like(w: str) :
    return all(ch in ".,;:!?()[]{}«»\"'’–-—" for ch in w)

def candidate_upos_for_mixed(token: str, left_tag: str|None, right_tag: str|None, segs: list[tuple[str,str]]):
    t = token.lower()


    if token.isdigit():
        return ["NUM"]
    if is_punct_like(token):
        return ["PUNCT"]


    if t in TR_FUNC and TR_FUNC[t]:
        return [TR_FUNC[t]]
    if t in DE_FUNC and DE_FUNC[t]:
        return [DE_FUNC[t]]

    cand = set()


    for stem, tail in segs:
        low_tail = tail.lower()
        if any(low_tail.endswith(x) for x in TR_VERB_TAILS):
            cand.update(["VERB", "AUX"])
        if any(low_tail.endswith(x) for x in TR_NOM_TAILS):
            cand.update(["NOUN", "ADJ", "PROPN"])
        if any(low_tail.endswith(x) for x in DE_VERB_TAILS):
            cand.update(["VERB"])
        if any(low_tail.endswith(x) for x in DE_NOM_TAILS):
            cand.update(["NOUN", "PROPN"])


    if not cand:
       
        if any(sep in token for sep in ("'", "’")) and token[:1].isupper():
            cand.update(["PROPN","NOUN"])
        else:
            cand.update(["NOUN","VERB","ADJ"])


    if left_tag == "DET":
        cand.update(["NOUN","PROPN","ADJ"])
        cand.discard("VERB")
    if right_tag == "NOUN":
        cand.update(["ADJ","DET","NUM","PROPN"])
    if right_tag == "VERB":
        cand.update(["AUX","PART","ADV"])


    if t == "bir":
        cand = (cand - {"NOUN","ADJ","VERB"}) | {"DET","NUM"}


    ordered = [x for x in ["AUX","VERB","NOUN","PROPN","ADJ","DET","NUM","PART","ADV","SCONJ","CCONJ","ADP","PRON","PUNCT","SYM","INTJ","X"] if x in cand]
    if not ordered:
        ordered = ["X"]
    return ordered[:4]  # cap to 4



def build_system_mixed():
    return (
        "You are a POS tagger for Turkish–German code-switched text.\n"
        "Return ONLY valid JSON array with exactly ONE object: {\"upos\": <UPOS>}.\n"
        "Choose the UPOS ONLY from the provided Allowed list.\n"
        "Do not invent tokens. Do not change input text."
    )

def build_user_mixed(token, segs, left_ctx, right_ctx, candidates):
    return (
        f'Target token: "{token}"\n'
        f"Proposed segmentations: {segs}\n"
        f"Left context (token/tag): {left_ctx}\n"
        f"Right context (token/tag): {right_ctx}\n"
        f"Allowed UPOS (choose exactly one): {candidates}\n"
        "Output JSON: [{\"upos\": \"...\"}]"
    )

def llm_choose_upos_for_mixed(token_row, df_pred, window=2):
    
    sid = int(token_row["sentence_id"])
    tid = int(token_row["token_idx"])
    tok = token_row["word"]


    sent_sub = df_pred[df_pred["sentence_id"]==sid].sort_values("token_idx")
    left_slice  = sent_sub[(sent_sub["token_idx"] >= tid-window) & (sent_sub["token_idx"] < tid)]
    right_slice = sent_sub[(sent_sub["token_idx"] > tid) & (sent_sub["token_idx"] <= tid+window)]
    left_ctx  = [(r["word"], r.get("pred_upos", None))  for _, r in left_slice.iterrows()]
    right_ctx = [(r["word"], r.get("pred_upos", None))  for _, r in right_slice.iterrows()]


    left_tag  = left_ctx[-1][1] if left_ctx else None
    right_tag = right_ctx[0][1] if right_ctx else None

    segs = segment_mixed_token(tok)
    cand = candidate_upos_for_mixed(tok, left_tag, right_tag, segs)

    system_msg = build_system_mixed()
    user_msg   = build_user_mixed(tok, segs, left_ctx, right_ctx, cand)
    ###Qwen
    prompt     = qwen_chat_prompt(system_msg, user_msg)
    ##mistral
    #prompt     = mistral_chat_prompt(system_msg, user_msg)

    raw = generate(model, tokenizer, prompt, verbose=False, max_tokens=120)
    js  = extract_first_json_array(raw)
    obj = json.loads(js)
    if not isinstance(obj, list) or not obj or "upos" not in obj[0]:

        return cand[0]
    up = str(obj[0]["upos"]).strip().upper()

    if up not in cand:
        up = cand[0]
    return up



def local_consistency_fix(df_pred, sid, tid):
    sent = df_pred[df_pred["sentence_id"]==sid].sort_values("token_idx")
    irow = sent[sent["token_idx"]==tid]
    if irow.empty: return
    idx = irow.index[0]
    tag = df_pred.at[idx, "pred_upos"]

    left_idx= sent[sent["token_idx"]==tid-1].index
    right_idx = sent[sent["token_idx"]==tid+1].index
    left_tag = df_pred.at[left_idx[0], "pred_upos"] if len(left_idx) else None
    right_tag = df_pred.at[right_idx[0], "pred_upos"] if len(right_idx) else None


    if tag == "DET" and left_tag == "DET":
        if right_tag in ("NOUN","PROPN"):
            df_pred.at[idx, "pred_upos"] = "ADJ"
            return


    if tag == "DET" and right_tag not in ("NOUN","PROPN","ADJ"):
        df_pred.at[idx, "pred_upos"] = "ADJ"
        return


    w = df_pred.at[idx, "word"]
    if tag == "PROPN" and (not w[:1].isupper()) and ("'" not in w and "’" not in w):
        df_pred.at[idx, "pred_upos"] = "NOUN"
        return


def apply_mixed_repair(pred_df: pd.DataFrame, tg_tokens_df: pd.DataFrame) :
    df = pred_df.merge(
        tg_tokens_df[["sentence_id","token_idx","csid"]],
        on=["sentence_id","token_idx"], how="left"
        ).sort_values(["sentence_id","token_idx"]).reset_index(drop=True)



    mixed_mask = df["csid"].astype(str).str.upper() == "MIXED"
    mixed_rows = df[mixed_mask]

    if mixed_rows.empty:
        print("No MIXED tokens found; nothing to repair.")
        return df.drop(columns=["csid"])

    for i, row in mixed_rows.iterrows():
        sid = int(row["sentence_id"]); tid = int(row["token_idx"])
        try:
            up_new = llm_choose_upos_for_mixed(row, df)
            df.at[i, "pred_upos"] = up_new
            local_consistency_fix(df, sid, tid)
        except Exception as e:

            pass

    return df.drop(columns=["csid"])




# -----------------------------
# Hallucination-by-content 
# -----------------------------

def normalize_str(x):
    return str(x).strip().lower()

def expected_upos_set_for_piece(piece: str):
   
    p = normalize_str(piece)
    if p in TR_FUNC:   return {TR_FUNC[p]}
    if p in TR_FUNC_MULTI: return set(TR_FUNC_MULTI[p])
    if p in DE_FUNC:   return {DE_FUNC[p]}
    return set()

def find_anchor_expected_upos(token: str, csid: str, segs: list[tuple[str,str]]|None = None):

    t = normalize_str(token)

    if t in TR_FUNC:         return ({TR_FUNC[t]}, token)
    if t in TR_FUNC_MULTI:   return (set(TR_FUNC_MULTI[t]), token)
    if t in DE_FUNC:         return ({DE_FUNC[t]}, token)


    if str(csid).upper() == "MIXED" and segs:
        for stem, tail in segs:
            for piece in (stem, tail):
                exp = expected_upos_set_for_piece(piece)
                if exp:
                    return (exp, piece)
    return (set(), None)

def is_punct_like(word: str):
    return bool(PUNCT_RE.match(str(word)))

def hallucination_measures(eval_df: pd.DataFrame,
                           tg_tokens_df: pd.DataFrame,
                           label: str,
                           segment_fn):

    df = eval_df.copy()

    if "csid" not in df.columns:
        df = df.merge(tg_tokens_df[["sentence_id","token_idx","csid"]],
                      on=["sentence_id","token_idx"], how="left")
    df["csid"] = df["csid"].astype(str).str.upper()
    df["word_lc"] = df["word"].astype(str).str.lower()

    recs = []
    for i, r in df.iterrows():
        w    = r["word"]
        csid = r["csid"]
        pred = str(r["pred_upos"])

      
        is_punct = is_punct_like(w)
        is_num   = str(w).isdigit()
        h2_flag  = ((is_punct and pred != "PUNCT") or (is_num and pred != "NUM"))


        segs = None
        if csid == "MIXED":
            segs = segment_fn(w)  
        exp_set, matched_piece = find_anchor_expected_upos(w, csid, segs)

        has_anchor   = len(exp_set) > 0
        mismatch_h1  = (has_anchor and pred not in exp_set)
        mismatch_h3  = (csid == "MIXED" and has_anchor and pred not in exp_set)

        recs.append({
            "sentence_id": r["sentence_id"],
            "token_idx": r["token_idx"],
            "word": w,
            "csid": csid,
            "pred_upos": pred,
            "is_punct": is_punct,
            "is_num": is_num,
            "H2_punct_num_misuse": int(h2_flag),
            "has_anchor": int(has_anchor),
            "H1_anchor_mismatch": int(mismatch_h1),
            "H3_mixed_anchor_mismatch": int(mismatch_h3),
            "anchor_expected": "|".join(sorted(exp_set)) if exp_set else "",
            "anchor_piece": matched_piece if matched_piece else ""
        })

    H = pd.DataFrame(recs)


    def _rate(num, den): return (num/den) if den else np.nan

    overall = {
        "label": label,
        "H1_mismatch_rate_overall": _rate(H["H1_anchor_mismatch"].sum(), H["has_anchor"].sum()),
        "H2_punct_num_misuse_rate_overall": _rate(H["H2_punct_num_misuse"].sum(), len(H)),
        "H3_mixed_anchor_mismatch_rate": _rate(H["H3_mixed_anchor_mismatch"].sum(), (H["csid"]=="MIXED").mul(H["has_anchor"]==1).sum()),
        "n_tokens": len(H),
        "n_anchor_checked": int(H["has_anchor"].sum()),
        "n_mixed_anchor_checked": int(((H["csid"]=="MIXED") & (H["has_anchor"]==1)).sum())
    }
    overall_df = pd.DataFrame([overall])


    by_csid = (H.groupby("csid").apply(lambda g: pd.Series({
                    "H1_mismatch_rate": _rate(g["H1_anchor_mismatch"].sum(), g["has_anchor"].sum()),
                    "H2_punct_num_misuse_rate": _rate(g["H2_punct_num_misuse"].sum(), len(g)),
                    "anchor_checked": int(g["has_anchor"].sum()),
                    "n_tokens": len(g)
                }))
              .reset_index()
              .rename(columns={"csid":"CSID"}))


    return {
        "detail": H,
        "overall": overall_df,
        "by_csid": by_csid
    }




def _safe_div(a, b):
    return (a / b) if b else 0.0

def prf_per_tag(sub_df: pd.DataFrame):
    
    gold = sub_df["gold_upos"].astype(str)
    pred = sub_df["pred_upos"].astype(str)
    tags = sorted(set(gold) | set(pred))
    rows = []
    for t in tags:
        tp = int(((gold == t) & (pred == t)).sum())
        fp = int(((gold != t) & (pred == t)).sum())
        fn = int(((gold == t) & (pred != t)).sum())
        prec = _safe_div(tp, tp + fp)
        rec  = _safe_div(tp, tp + fn)
        f1   = _safe_div(2 * prec * rec, (prec + rec)) if (prec + rec) else 0.0
        rows.append({"tag": t, "precision": prec, "recall": rec, "f1": f1, "support": int((gold == t).sum())})
    return pd.DataFrame(rows).sort_values("tag").reset_index(drop=True)

def macro_weighted_f1(per_tag_df: pd.DataFrame):
    if per_tag_df.empty:
        return 0.0, 0.0
    macro = per_tag_df["f1"].mean()
    w = per_tag_df["support"].sum()
    weighted = float((per_tag_df["f1"] * per_tag_df["support"]).sum() / w) if w else 0.0
    return float(macro), float(weighted)


def overall_pr_re_f1(sub_df: pd.DataFrame):
    
    gold = sub_df["gold_upos"].astype(str)
    pred = sub_df["pred_upos"].astype(str)
    tp = np.sum(gold == pred)
    fp = np.sum(gold != pred)   
    fn = fp                     
    prec = _safe_div(tp, tp + fp)
    rec  = _safe_div(tp, tp + fn)
    f1   = _safe_div(2 * prec * rec, prec + rec) if (prec + rec) else 0.0
    return float(prec), float(rec), float(f1)
def prf_for_mixed(eval_df: pd.DataFrame):
    
    df = eval_df.copy()
    df["csid"] = df["csid"].astype(str).str.upper()
    mix = df[df["csid"] == "MIXED"].copy()
    if mix.empty:
        return {
            "accuracy": np.nan,
            "n_tokens": 0,
            "per_tag": pd.DataFrame(columns=["tag","precision","recall","f1","support"]),
            "macro_f1": np.nan,
            "weighted_f1": np.nan
        }
    acc = float(mix["correct"].mean())
    per_tag = prf_per_tag(mix)
    macro_f1, weighted_f1 = macro_weighted_f1(per_tag)
    prec, rec, micro_f1 = overall_pr_re_f1(mix)
    return {
        "accuracy": acc,
        "n_tokens": int(len(mix)),
        "per_tag": per_tag,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "precision": prec,
        "recall": rec,
        "micro_f1": micro_f1
    }

def _brief(label, d):
    print(f"{label}: ACC={d['accuracy']*100:.1f}%  Macro-F1={d['macro_f1']:.2f}  Weighted-F1={d['weighted_f1']:.2f}  (n={d['n_tokens']})")


def to_row(name, d):
    return {
        "run": name,
        "accuracy": d["accuracy"],
        "precision": d["precision"],
        "recall": d["recall"],
        "macro_f1": d["macro_f1"],
        "weighted_f1": d["weighted_f1"],
        "micro_f1": d["micro_f1"],
        "n_tokens": d["n_tokens"]
    }


def add_csid(df_pred, meta):
    return df_pred.merge(meta[["sentence_id","token_idx","csid"]], on=["sentence_id","token_idx"], how="left")

def acc_by_lang(eval_df):
    return (eval_df.groupby(eval_df["csid"].str.upper())["correct"]
            .agg(["mean","count"]).rename(columns={"mean":"accuracy","count":"n_tokens"})
            .reset_index().sort_values("csid"))



def add_lang_bucket(eval_df):
    df = eval_df.copy()
    df["lang_bucket"] = df["csid"].apply(map_lang_bucket)
    df = df[df["lang_bucket"].isin(["Turkish","German","Mixed"])]
    return df





def confusion_by_language(eval_df_lang, normalize_rows=True):
    
    tags = sorted(set(eval_df_lang["gold_upos"]) | set(eval_df_lang["pred_upos"]))


    cm_counts = pd.crosstab(
        eval_df_lang["gold_upos"],
        eval_df_lang["pred_upos"],
        dropna=False
    ).reindex(index=tags, columns=tags, fill_value=0)

    if not normalize_rows:
        return cm_counts


    row_sums = cm_counts.sum(axis=1).replace(0, np.nan)  
    cm_pct = (cm_counts.T / row_sums).T * 100.0
    return cm_pct


def map_lang_bucket(csid_val):
    
    if csid_val == "TR":
        return "Turkish"
    elif csid_val == "DE":
        return "German"
    elif csid_val == "MIXED":
        return "Mixed"
    else:
        return None



def plot_confusion_heatmap(cm_df, lang_name, prompt_name, save_prefix):
    
    tags = cm_df.index.tolist()
    M = cm_df.values.astype(float)

    plt.figure(figsize=(7,6))
    plt.imshow(M, aspect="auto")
    plt.colorbar(label="Row-normalized %")
    plt.xticks(range(len(tags)), tags, rotation=45, ha="right")
    plt.yticks(range(len(tags)), tags)
    plt.title(f"Normalized Confusion Matrix – {lang_name} ({prompt_name})")
    plt.xlabel("Predicted UPOS")
    plt.ylabel("Gold UPOS")
    plt.tight_layout()

    outfile = os.path.join(outdir_tg, f"{save_prefix}_confusion_heatmap.png")
    plt.savefig(outfile, dpi=300)
    plt.show()

    print("Saved figure:", outfile)


###### run files
model, tokenizer = load(MODEL_ID)
print("Model loaded:", MODEL_ID)

RNG = random.Random(42)

all_rows = []
sid_cursor = 0

train_rows, sid_cursor = read_conllu_to_rows(TRAIN_PATH, starting_sid=sid_cursor)
all_rows.extend(train_rows)

test_rows, sid_cursor = read_conllu_to_rows(TEST_PATH, starting_sid=sid_cursor)
all_rows.extend(test_rows)


turkish_german_df = pd.DataFrame(all_rows).sort_values(
    ["sentence_id", "token_idx"]
).reset_index(drop=True)


turkish_german_df["feats_flat"] = turkish_german_df["feats"].apply(_flatten_feats)
turkish_german_df["token_idx"]  = turkish_german_df.groupby("sentence_id").cumcount()

sent_len_tg = (
    turkish_german_df.groupby("sentence_id")["word"].count()
    .rename("sentence_length").reset_index()
)
turkish_german_df = turkish_german_df.merge(sent_len_tg, on="sentence_id", how="left")
turkish_german_df["morph_feature_count"] = turkish_german_df["feats_flat"].apply(_feat_count)
turkish_german_df["morph_bin"]  = turkish_german_df["morph_feature_count"].apply(_morph_bin)
turkish_german_df["length_bin"] = turkish_german_df["sentence_length"].apply(_length_bin)


gold_df_tg = turkish_german_df[["sentence_id","token_idx","word","upos"]].copy().sort_values(["sentence_id","token_idx"])
FEW_SHOT_POOL_TG = build_few_shot_pool_tg(gold_df_tg, turkish_german_df, max_pool=50, max_len=8)
tg_sids = sorted(gold_df_tg["sentence_id"].unique())  # all train sentences
###test run
#tg_sids = sorted(gold_df_tg["sentence_id"].unique())[:50]

res_tg_neutral = run_mode_tg(tg_sids, mode="neutral")
res_tg_aware = run_mode_tg(tg_sids, mode="language_aware")



eval_tg_neutral = prepare_eval_with_morph_tg(res_tg_neutral["pred_all"], res_tg_neutral["gold_sub"])
eval_tg_aware   = prepare_eval_with_morph_tg(res_tg_aware["pred_all"],   res_tg_aware["gold_sub"])



acc_morph_tg_neu  = accuracy_by_bin(eval_tg_neutral, "morph_bin")
acc_morph_tg_aware= accuracy_by_bin(eval_tg_aware,   "morph_bin")
acc_feat_tg_neu   = (eval_tg_neutral.groupby("morph_feature_count")["correct"]
                     .agg(["mean","count"]).rename(columns={"mean":"accuracy","count":"n_tokens"}).reset_index())
acc_feat_tg_aware = (eval_tg_aware.groupby("morph_feature_count")["correct"]
                     .agg(["mean","count"]).rename(columns={"mean":"accuracy","count":"n_tokens"}).reset_index())
acc_lenmorph_tg_neu = accuracy_by_length_and_bin(eval_tg_neutral)
acc_lenmorph_tg_aware = accuracy_by_length_and_bin(eval_tg_aware)



corr_neutral = morph_correlation(eval_tg_neutral)
corr_aware   = morph_correlation(eval_tg_aware)



overall_acc_neutral = pd.DataFrame([res_tg_neutral["accuracy"]])
overall_acc_aware   = pd.DataFrame([res_tg_aware["accuracy"]])


prf_neutral = res_tg_neutral["prf"].copy()
prf_aware   = res_tg_aware["prf"].copy()
cm_neutral  = res_tg_neutral["cm"].copy()
cm_aware    = res_tg_aware["cm"].copy()



hall_neutral = pd.DataFrame([{
    "H_sentence": res_tg_neutral["H_sentence"],
    "needed_retries": res_tg_neutral["needed_retries"],
    "total_sentences": res_tg_neutral["total"],
    **{f"fail_{k}": v for k, v in res_tg_neutral["fail_type_counts"].items()}
}])
hall_aware = pd.DataFrame([{
    "H_sentence": res_tg_aware["H_sentence"],
    "needed_retries": res_tg_aware["needed_retries"],
    "total_sentences": res_tg_aware["total"],
    **{f"fail_{k}": v for k, v in res_tg_aware["fail_type_counts"].items()}
}])


summary_tg_neu, acc_sent_tg_neu, err_pairs_tg_neu = extra_metrics(eval_tg_neutral, res_tg_neutral["prf"], res_tg_neutral, "neutral")
summary_tg_aw , acc_sent_tg_aw , err_pairs_tg_aw  = extra_metrics(eval_tg_aware,   res_tg_aware["prf"],   res_tg_aware,   "language_aware")


pd.DataFrame([res_tg_neutral["accuracy"]]).to_csv(f"{outdir_tg}/overall_accuracy_neutral.csv", index=False)
pd.DataFrame([res_tg_aware["accuracy"]]).to_csv(f"{outdir_tg}/overall_accuracy_language_aware.csv", index=False)
res_tg_neutral["prf"].to_csv(f"{outdir_tg}/prf_neutral.csv", index=False)
res_tg_aware["prf"].to_csv(f"{outdir_tg}/prf_language_aware.csv", index=False)
res_tg_neutral["cm"].to_csv(f"{outdir_tg}/confusion_neutral.csv")
res_tg_aware["cm"].to_csv(f"{outdir_tg}/confusion_language_aware.csv")
eval_tg_neutral.to_csv(f"{outdir_tg}/eval_neutral_tokenwise.csv", index=False)
eval_tg_aware.to_csv(f"{outdir_tg}/eval_language_aware_tokenwise.csv", index=False)

acc_morph_tg_neu.to_csv(f"{outdir_tg}/acc_by_morphbin_neutral.csv", index=False)
acc_morph_tg_aware.to_csv(f"{outdir_tg}/acc_by_morphbin_language_aware.csv", index=False)
acc_feat_tg_neu.to_csv(f"{outdir_tg}/acc_by_featurecount_neutral.csv", index=False)
acc_feat_tg_aware.to_csv(f"{outdir_tg}/acc_by_featurecount_language_aware.csv", index=False)
acc_lenmorph_tg_neu.to_csv(f"{outdir_tg}/acc_by_len_x_morph_neutral.csv", index=False)
acc_lenmorph_tg_aware.to_csv(f"{outdir_tg}/acc_by_len_x_morph_language_aware.csv", index=False)

pd.concat([summary_tg_neu, summary_tg_aw], ignore_index=True).to_csv(f"{outdir_tg}/tg_summary_both_modes.csv", index=False)
acc_sent_tg_neu.to_csv(f"{outdir_tg}/tg_sentence_accuracy_neutral.csv", index=False)
acc_sent_tg_aw.to_csv(f"{outdir_tg}/tg_sentence_accuracy_language_aware.csv", index=False)
err_pairs_tg_neu.to_csv(f"{outdir_tg}/tg_error_pairs_neutral.csv", index=False)
err_pairs_tg_aw.to_csv(f"{outdir_tg}/tg_error_pairs_language_aware.csv", index=False)
print("Saved TG standard outputs under:", outdir_tg)



acc_by_csid_neu = accuracy_by_csid(eval_tg_neutral)
acc_by_csid_aw  = accuracy_by_csid(eval_tg_aware)
bias_neu = language_bias_index(acc_by_csid_neu)
bias_aw  = language_bias_index(acc_by_csid_aw)
bound_neu = boundary_effect(eval_tg_neutral)
bound_aw  = boundary_effect(eval_tg_aware)
hall_neu  = hallucination_lang_mismatch(eval_tg_neutral)
hall_aw   = hallucination_lang_mismatch(eval_tg_aware)

acc_by_csid_neu.to_csv(f"{outdir_tg}/acc_by_csid_neutral.csv", index=False)
acc_by_csid_aw.to_csv(f"{outdir_tg}/acc_by_csid_language_aware.csv", index=False)
bias_neu.to_csv(f"{outdir_tg}/bias_index_neutral.csv", index=False)
bias_aw.to_csv(f"{outdir_tg}/bias_index_language_aware.csv", index=False)
bound_neu.to_csv(f"{outdir_tg}/boundary_effect_neutral.csv", index=False)
bound_aw.to_csv(f"{outdir_tg}/boundary_effect_language_aware.csv", index=False)
hall_neu.to_csv(f"{outdir_tg}/hallucination_content_neutral.csv", index=False)
hall_aw.to_csv(f"{outdir_tg}/hallucination_content_language_aware.csv", index=False)




tag_long_neu_s, tag_wide_neu_s = tag_prf_TR_DE_MIXED_strict(eval_tg_neutral, label="neutral")
tag_long_awa_s, tag_wide_awa_s = tag_prf_TR_DE_MIXED_strict(eval_tg_aware,   label="language_aware")


bias_tg_neutral = bias_by_language(eval_tg_neutral)
bias_tg_aware   = bias_by_language(eval_tg_aware)



hall_tg_neutral = hallucination_by_language(res_tg_neutral, eval_tg_neutral)
hall_tg_aware   = hallucination_by_language(res_tg_aware,   eval_tg_aware)


bias_tg_neutral.to_csv(f"{outdir_tg}/bias_neutral_by_language.csv", index=False)
bias_tg_aware.to_csv(f"{outdir_tg}/bias_language_aware_by_language.csv", index=False)
hall_tg_neutral.to_csv(f"{outdir_tg}/hallucination_neutral_by_language.csv", index=False)
hall_tg_aware.to_csv(f"{outdir_tg}/hallucination_language_aware_by_language.csv", index=False)


ann_neu = annotate_content_mismatch(eval_tg_neutral)
ann_aw  = annotate_content_mismatch(eval_tg_aware)

sum_neu, fine_neu = summarize_mismatch_by_language(ann_neu, label="neutral")
sum_aw,  fine_aw  = summarize_mismatch_by_language(ann_aw,  label="language_aware")




prf_lang_neutral = prf_by_language(eval_tg_neutral)
prf_lang_aware   = prf_by_language(eval_tg_aware)


prf_lang_neutral.to_csv(f"{outdir_tg}/prf_by_language_neutral.csv", index=False)
prf_lang_aware.to_csv(f"{outdir_tg}/prf_by_language_language_aware.csv", index=False)



prf_tag_lang_neutral = prf_by_tag_and_language(eval_tg_neutral, label="neutral")
prf_tag_lang_aware   = prf_by_tag_and_language(eval_tg_aware,   label="language_aware")


make_compact_tables(prf_tag_lang_neutral, prf_tag_lang_aware, top_k=8)



turkish_german_df = turkish_german_df.sort_values(["sentence_id", "token_idx"]).copy()


turkish_german_df["is_boundary"] = (
    turkish_german_df.groupby("sentence_id")["csid"].shift() != turkish_german_df["csid"]
)
turkish_german_df["is_boundary"] |= (
    turkish_german_df.groupby("sentence_id")["csid"].shift(-1) != turkish_german_df["csid"]
)

eval_aware = pd.read_csv(f"{outdir_tg}/eval_language_aware_tokenwise.csv")

eval_aware = eval_aware.merge(
    turkish_german_df[["sentence_id", "token_idx", "is_boundary"]],
    on=["sentence_id", "token_idx"],
    how="left"
)

boundary_acc = eval_aware.groupby("is_boundary")["correct"].mean().reset_index()



pred_neu = res_tg_neutral["pred_all"].copy()
pred_aw  = res_tg_aware["pred_all"].copy()


tg_tokens_df = eval_tg_neutral[["sentence_id","token_idx","csid","word"]].drop_duplicates()

pred_neu_fixed = apply_mixed_repair(pred_neu, tg_tokens_df)
pred_aw_fixed  = apply_mixed_repair(pred_aw,  tg_tokens_df)



validate_predictions(pred_neu_fixed, res_tg_neutral["gold_sub"])
validate_predictions(pred_aw_fixed,  res_tg_aware["gold_sub"])

acc_neu_fixed = token_accuracy(pred_neu_fixed, res_tg_neutral["gold_sub"])
acc_aw_fixed  = token_accuracy(pred_aw_fixed,  res_tg_aware["gold_sub"])



eval_neu_fixed = add_csid(pred_neu_fixed, tg_tokens_df).merge(
    res_tg_neutral["gold_sub"].rename(columns={"upos":"gold_upos"}),
    on=["sentence_id","token_idx","word"], how="left"
)
eval_neu_fixed["correct"] = (eval_neu_fixed["pred_upos"] == eval_neu_fixed["gold_upos"])

eval_aw_fixed = add_csid(pred_aw_fixed, tg_tokens_df).merge(
    res_tg_aware["gold_sub"].rename(columns={"upos":"gold_upos"}),
    on=["sentence_id","token_idx","word"], how="left"
)
eval_aw_fixed["correct"] = (eval_aw_fixed["pred_upos"] == eval_aw_fixed["gold_upos"])





pred_neu_fixed.to_csv(f"{outdir_tg}/pred_neutral_mixed_repaired.csv", index=False)
pred_aw_fixed.to_csv(f"{outdir_tg}/pred_aware_mixed_repaired.csv", index=False)
eval_neu_fixed.to_csv(f"{outdir_tg}/eval_neutral_tokenwise_mixed_repaired.csv", index=False)
eval_aw_fixed.to_csv(f"{outdir_tg}/eval_aware_tokenwise_mixed_repaired.csv", index=False)

acc_by_lang(eval_neu_fixed).to_csv(f"{outdir_tg}/accuracy_neutral_by_language_mixed_repaired.csv", index=False)
acc_by_lang(eval_aw_fixed).to_csv(f"{outdir_tg}/accuracy_aware_by_language_mixed_repaired.csv", index=False)




meas_before = hallucination_measures(eval_tg_aware,      tg_tokens_df, label="before_repair_aware", segment_fn=segment_mixed_token)
meas_after  = hallucination_measures(eval_aw_fixed,      tg_tokens_df, label="after_repair_aware",  segment_fn=segment_mixed_token)


meas_before["detail"].to_csv(os.path.join(outdir_tg, "halluc_content_detail_before.csv"), index=False)
meas_before["overall"].to_csv(os.path.join(outdir_tg, "halluc_content_overall_before.csv"), index=False)
meas_before["by_csid"].to_csv(os.path.join(outdir_tg, "halluc_content_bycsid_before.csv"), index=False)

meas_after["detail"].to_csv(os.path.join(outdir_tg, "halluc_content_detail_after.csv"), index=False)
meas_after["overall"].to_csv(os.path.join(outdir_tg, "halluc_content_overall_after.csv"), index=False)
meas_after["by_csid"].to_csv(os.path.join(outdir_tg, "halluc_content_bycsid_after.csv"), index=False)




res_mix_neu_before = prf_for_mixed(eval_tg_neutral)
res_mix_aw_before  = prf_for_mixed(eval_tg_aware)
res_mix_neu_after  = prf_for_mixed(eval_neu_fixed)
res_mix_aw_after   = prf_for_mixed(eval_aw_fixed)



# Per-tag PRF tables
res_mix_neu_before["per_tag"].to_csv(os.path.join(outdir_tg, "mixed_per_tag_prf_neutral_before.csv"), index=False)
res_mix_neu_after["per_tag"].to_csv (os.path.join(outdir_tg, "mixed_per_tag_prf_neutral_after.csv"),  index=False)
res_mix_aw_before["per_tag"].to_csv (os.path.join(outdir_tg, "mixed_per_tag_prf_aware_before.csv"),   index=False)
res_mix_aw_after["per_tag"].to_csv  (os.path.join(outdir_tg, "mixed_per_tag_prf_aware_after.csv"),    index=False)



summary_rows = [
    to_row("neutral_before", res_mix_neu_before),
    to_row("neutral_after",  res_mix_neu_after),
    to_row("aware_before",   res_mix_aw_before),
    to_row("aware_after",    res_mix_aw_after),
]
pd.DataFrame(summary_rows).to_csv(os.path.join(outdir_tg, "mixed_summary_prf_before_after.csv"), index=False)




eval_curr = eval_tg_neutral     
prompt_label = "Neutral"  

eval_lang = add_lang_bucket(eval_curr)


for lang_name in ["Turkish", "German", "Mixed"]:
    sub = eval_lang[eval_lang["lang_bucket"] == lang_name]

    if sub.empty:
        print(f"[WARN] No data for {lang_name} in this eval frame.")
        continue

    
    cm_pct = confusion_by_language(sub, normalize_rows=True)


    csv_out = os.path.join(
        outdir_tg,
        f"confusion_{lang_name.lower()}_{prompt_label.replace(' ','_')}.csv"
    )
    cm_pct.round(2).to_csv(csv_out)
    print("Saved table:", csv_out)


    plot_confusion_heatmap(
        cm_pct,
        lang_name=lang_name,
        prompt_name=prompt_label,
        save_prefix=f"{lang_name.lower()}_{prompt_label.replace(' ','_')}"
    )



eval_curr = eval_tg_aware     
prompt_label = "Language Aware"  

eval_lang = add_lang_bucket(eval_curr)


for lang_name in ["Turkish", "German", "Mixed"]:
    sub = eval_lang[eval_lang["lang_bucket"] == lang_name]

    if sub.empty:
        print(f"[WARN] No data for {lang_name} in this eval frame.")
        continue

   
    cm_pct = confusion_by_language(sub, normalize_rows=True)


    csv_out = os.path.join(
        outdir_tg,
        f"confusion_{lang_name.lower()}_{prompt_label.replace(' ','_')}.csv"
    )
    cm_pct.round(2).to_csv(csv_out)
    print("Saved table:", csv_out)


    plot_confusion_heatmap(
        cm_pct,
        lang_name=lang_name,
        prompt_name=prompt_label,
        save_prefix=f"{lang_name.lower()}_{prompt_label.replace(' ','_')}"
    )



