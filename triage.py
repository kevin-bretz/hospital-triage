import pandas as pd
import numpy as np
import warnings
import joblib
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

import json
import os
import sys
import time
import urllib.request

warnings.filterwarnings("ignore")

# see README for how to run !!

LLM_MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:7b"
N_CASES = int(sys.argv[2]) if len(sys.argv) > 2 else 100
GUARD = sys.argv[3] if len(sys.argv) > 3 else "both"
TEMPERATURE = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0   # 0 -> always the most likely answer
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0              # seed of the LLM (stability runs use 1 to 3)
THRESHOLD = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0     # 0.7 -> abstain if under 70% of the trees agree
EXTRAS = sys.argv[7] if len(sys.argv) > 7 else ""
LIVER = "liver" in EXTRAS                                        # extension 4
RETRIEVAL = "retrieval" in EXTRAS                                # extension 5
CASE_SEED = 0                                                    # same 300 patients in every run
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")   # Ollama on another machine -> set OLLAMA_URL
DISEASES = ["diabetes", "breast_cancer", "heart"] + (["liver"] if LIVER else [])
# prefix of the files in results/, e.g. qwen2.5-7b_300_both or qwen2.5-7b_300_both_u0.7 or qwen2.5-7b_300_both_liver
RUN = (f"{LLM_MODEL.replace(':', '-').replace('/', '-')}_{N_CASES}_{GUARD}" + (f"_t{TEMPERATURE:g}_s{SEED}" if TEMPERATURE or SEED else "")
       + (f"_u{THRESHOLD:g}" if THRESHOLD else "") + (f"_{EXTRAS}" if EXTRAS else ""))
# the example decision in make_case_text. an answer with exactly these values = the model did not look at the patient
EXAMPLE = {"routes": ["diabetes", "heart"], "primary": "heart", "confidence": {"diabetes": 0.35, "heart": 0.72, "breast_cancer": 0.05}}
SYSTEM_MESSAGE = ("You are the triage planner of a hospital simulation. Decide from this patient's feature values which "
                  "diagnostic pathways to run. The JSON in the prompt only shows the output format: its routes, primary and "
                  "confidence numbers are placeholders and must not be copied. Give your own confidence per pathway between 0 and 1.")
llm_calls = {"n": 0, "seconds": 0.0}   # for the time per call in the summary


def call_llm_fn(prompt: str) -> str:
    # one prompt to the LLM, returns its raw text answer
    # the LLM runs locally in Ollama: free, no quota, the patient text stays on this machine
    # format json + temperature 0 + fixed seed -> a patient gets the same routes on every run
    # Ollama not reachable -> this raises, and the planner keeps the case in the queue
    start = time.time()
    messages = [{"role": "user", "content": prompt}]
    if GUARD in ("system", "both"):
        messages.insert(0, {"role": "system", "content": SYSTEM_MESSAGE})
    body = {"model": LLM_MODEL, "messages": messages, "stream": False,
            "format": "json", "options": {"temperature": TEMPERATURE, "seed": SEED}}
    request = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        answer = json.load(response)
    llm_calls["n"] += 1
    llm_calls["seconds"] += time.time() - start
    return answer["message"]["content"]


def make_case_text(pid, d_row, b_row, h_row):
    # d_row, b_row, h_row are 1D arrays (same as you pass to models)
    # Keep it short; it’s triage, not a full report.
    return f"""
Patient {pid}. You are a triage assistant.
You must decide which diagnostic pathway(s) to run: diabetes, breast_cancer or heart.

Patient features:
age={h_row[0]}, sex={h_row[1]}, cp={h_row[2]}, trestbps={h_row[3]}, chol={h_row[4]},
fbs={h_row[5]}, rest ecg={h_row[6]}, thalach={h_row[7]}, exang={h_row[8]}, oldpeak={h_row[9]},
slope={h_row[10]}, ca={h_row[11]},
Pregnancies={d_row[0]}, Glucose={d_row[1]}, Blood Pressure={d_row[2]}, Skin Thickness={d_row[3]},
Insulin={d_row[4]}, BMI={d_row[5]}, Diabetes Pedigree Function={d_row[6]}.
Breast features: mean radius={b_row[0]:.3f}, mean texture={b_row[1]:.3f}, mean perimeter={b_row[2]:.3f}, mean area={b_row[3]:.3f}, mean smoothness={b_row[4]:.3f}.

Output JSON only.
Output format (example):
{{
  "routes": ["diabetes", "heart"],
  "primary": "heart",
  "confidence": {{"diabetes": 0.35, "heart": 0.72, "breast_cancer": 0.05}},
  "notes": "Brief triage rationale."
}}
""".strip()


# ==========================================
# STEP 1: Define Custom Scheduler (like RandomActivation)
# ==========================================

class CustomScheduler:
    def __init__(self, model):
        self.model = model
        self.agents = []

    def add(self, agent):
        self.agents.append(agent)

    def step(self):
        for agent in self.agents:
            agent.step()

# ==========================================
# STEP 2: Define Agent Classes
# ==========================================

class BaseAgent:
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model

class LLMPlannerAgent(BaseAgent):
    """
    An agent that uses an LLM to triage cases into diagnostic pathways.

    per case: ask the LLM -> parse the JSON -> check it
    answer unusable -> ask once more and say why
    still unusable -> all executors, primary None, fallback flag (so no patient is dropped)
    LLM not reachable -> the case stays in the queue for the next step
    """
    def __init__(self, unique_id, model, call_llm_fn):
        super().__init__(unique_id, model)
        self.role = "llm_planner"
        self.call_llm = call_llm_fn

    def _extract_json(self, text):
        # first {...} object in the answer
        # raw_decode stops at its closing brace, so text or a second object behind it does no harm
        # (the skeleton's greedy regex would have swallowed both)
        start = text.find("{")
        if start == -1:
            print("No json!")
            raise ValueError("No JSON object found in LLM output.")
        return json.JSONDecoder().raw_decode(text[start:])[0]

    def _check(self, decision):
        # parsed JSON -> clean decision, or ValueError with the reason (the reason goes into the second ask)
        routes = decision.get("routes")
        if not isinstance(routes, list):
            raise ValueError("routes must be a list")
        routes = [str(r).strip().lower().replace(" ", "_") for r in routes]
        unknown = [r for r in routes if r not in DISEASES]
        if unknown:
            raise ValueError("unknown route " + ", ".join(unknown) + "; the routes are " + ", ".join(DISEASES))
        routes = [d for d in DISEASES if d in routes]   # fixed order, no duplicates
        if not routes:
            raise ValueError("routes is empty; choose at least one pathway")
        primary = str(decision.get("primary", "")).strip().lower().replace(" ", "_")
        if primary not in routes:
            raise ValueError("primary must be one of the routes")
        confidence = decision.get("confidence", {})
        if not isinstance(confidence, dict):
            confidence = {}
        confidence = {d: float(confidence[d]) for d in DISEASES if d in confidence}
        clean = {"routes": routes, "primary": primary, "confidence": confidence, "notes": str(decision.get("notes", ""))}
        # copy of the example = same routes, same primary, same three confidences
        clean["copied_example"] = (routes == EXAMPLE["routes"] and primary == EXAMPLE["primary"]
                                   and {d: round(c, 2) for d, c in confidence.items()} == EXAMPLE["confidence"])
        if clean["copied_example"] and GUARD in ("check", "both"):
            raise ValueError("the answer repeats the example values of the format description instead of a decision for this patient")
        return clean

    def decide(self, prompt):
        # ask, check, ask a second time if needed, otherwise fall back to all routes
        reason = ""
        for attempt in range(2):
            text = self.call_llm(prompt if attempt == 0 else
                                 prompt + "\n\nYour previous answer could not be used (" + reason + "). Output only the JSON object described above.")
            try:
                decision = self._check(self._extract_json(text))
                decision.update({"retries": attempt, "fallback": False, "raw": text})
                return decision
            except (ValueError, TypeError) as e:   # broken JSON is a ValueError too. TypeError e.g. a confidence of null
                reason = str(e)
        return {"routes": list(DISEASES), "primary": None, "confidence": {}, "notes": "fallback: " + reason,
                "copied_example": False, "retries": 1, "fallback": True, "raw": text}

    def step(self):
        if not self.model.case_queue:
            print("No queued cases to triage.")
            return

        remaining = []
        for case in self.model.case_queue:
            pid, payload = case  # payload is dict with data per domain + text
            prompt = payload["text"]

            # Call LLM and parse response
            try:
                decision = self.decide(prompt)
            except Exception as e:       # LLM not reachable -> keep the case for the next step
                print(f"[{self.role}] LLM call failed for patient {pid} ({e}); the case stays in the queue")
                remaining.append(case)
                continue

            # store triage decision in model context
            self.model.triage_log.append({
                    "PatientID": pid,
                    "routes": decision["routes"],
                    "primary": decision["primary"],
                    "confidence": decision["confidence"],
                    "labels": payload["labels"],
                    "retries": decision["retries"],
                    "fallback": decision["fallback"],
                    "copied_example": decision["copied_example"],
                    "notes": decision["notes"],
                    "raw": decision["raw"],
                })
            # for the verifier (the labels are only there for the scoring)
            self.model.context[f"case_{pid}"] = {"data": payload["data"], "routes": decision["routes"],
                                                 "labels": payload["labels"]}

            # Route to appropriate executors based on LLM decision
            for disease in decision["routes"]:
                self.model.context[f"task_{disease}_{pid}"] = {
                    "id": pid, "description": f"Analyze {disease} data", "data": payload["data"][disease],
                    "y_true": payload["labels"][disease], "triage": decision, "source": "llm"}
            print(f"[{self.role}] Patient {pid}: routes {decision['routes']}, primary {decision['primary']}"
                  + (" (fallback)" if decision["fallback"] else "") + (" (retried)" if decision["retries"] else ""))

        self.model.case_queue = remaining


class VerifierAgent(BaseAgent):
    """
    extension 1: verifier
    one fixed screening rule per disease. rule fires and the LLM left that pathway out -> the verifier adds the task
    the rules are triggers for a test, not a diagnosis:
      diabetes -> 2-hour glucose >= 140 (impaired glucose tolerance)
      heart    -> exercise angina (exang), ST depression (oldpeak) >= 2 or a vessel seen on fluoroscopy (ca >= 1)
      breast   -> mean nucleus radius >= 15
      liver    -> total bilirubin above 1.2 mg/dL or AST above 40 U/L
    every added task is logged, so we can count how often the LLM missed a rule
    """
    RULES = {
        "diabetes": lambda data: data["diabetes"][1] >= 140,
        "heart": lambda data: data["heart"][8] == 1 or data["heart"][9] >= 2.0 or data["heart"][11] >= 1,
        "breast_cancer": lambda data: data["breast_cancer"][0] >= 15,
        "liver": lambda data: data["liver"][2] > 1.2 or data["liver"][6] > 40,
    }

    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.role = "verifier"

    def step(self):
        for key in [k for k in self.model.context if k.startswith("case_")]:
            case = self.model.context.pop(key)
            pid = key[len("case_"):]
            triggered = [d for d in DISEASES if self.RULES[d](case["data"])]
            added = [d for d in triggered if d not in case["routes"]]
            for disease in added:
                self.model.context[f"task_{disease}_{pid}"] = {
                    "id": pid, "description": f"Analyze {disease} data (added by the verifier)",
                    "data": case["data"][disease], "y_true": case["labels"][disease], "triage": None, "source": "verifier"}
                print(f"[{self.role}] Patient {pid}: added {disease}, the screening rule fired and the LLM did not route it")
            self.model.verifier_log.append({"PatientID": pid, "rules": triggered, "added": added})


class ExecutorAgent(BaseAgent):
    def __init__(self, unique_id, model, disease, clf):
        super().__init__(unique_id, model)
        self.disease = disease
        self.role = f"executor_{disease}"
        self.clf = clf

    def step(self):
        for key in list(self.model.context.keys()):
            if key.startswith(f"task_{self.disease}"):
                task = self.model.context.pop(key)
                y_pred = int(self.clf.predict([task["data"]])[0])
                y_true = int(task.get("y_true", -1))

                # extension 2: uncertainty threshold + abstention
                # predict_proba = share of the trees that vote for each class, the max = how sure the forest is of y_pred
                certainty = float(self.clf.predict_proba([task["data"]])[0].max())
                if certainty < THRESHOLD:
                    # too unsure -> no result, a review request for the human reviewer instead
                    self.model.context[f"review_{self.disease}_{task['id']}"] = {
                        "PatientID": task["id"], "Disease": self.disease, "y_true": y_true,
                        "y_suggested": y_pred, "certainty": round(certainty, 2)}
                else:
                    result_id = f"result_{self.disease}_{task['id']}"
                    self.model.context[result_id] = {
                        "task_id": task["id"],
                        "prediction": y_pred,
                        "agent": self.role
                    }

                # the forest's prediction is logged for every task, also the abstained ones
                # -> the confusion matrices are the same with and without a threshold
                self.model.results.append({
                    "PatientID": task["id"],
                    "Disease": self.disease,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "triage_primary": (task.get("triage") or {}).get("primary", None),
                    "source": task["source"]
                })
                print(f"[{self.role}] Executed task {task['id']} → prediction: {y_pred}"
                      + (" (abstained)" if certainty < THRESHOLD else ""))


class HumanReviewAgent(BaseAgent):
    """
    extension 3: human in the loop
    a simulated doctor who decides the cases an executor abstained on
    simulated with the true label -> always right. that is the best case, a real doctor makes mistakes too
    so the numbers say how much work is handed over and how many of the forest's errors are in it
    """
    def step(self):
        for key in [k for k in self.model.context if k.startswith("review_")]:
            review = self.model.context.pop(key)
            self.model.context["result_" + key[len("review_"):]] = {
                "task_id": review["PatientID"], "prediction": review["y_true"], "agent": "human_reviewer"}
            self.model.review_log.append(review)
            print(f"[human_reviewer] Patient {review['PatientID']} {review['Disease']}: forest said {review['y_suggested']}"
                  f" (certainty {review['certainty']}), decision {review['y_true']}")

# ==========================================
# STEP 3: Define the Mesa Model
# ==========================================

class MCPMesaModel:
    def __init__(self, X_d, X_b, X_h, clf_d, clf_b, clf_h, test_index):
        self.schedule = CustomScheduler(self)
        self.context = {}
        self.case_queue = []
        self.results = []
        self.triage_log = []
        self.verifier_log = []
        self.review_log = []
        self.notes_retrieved = 0
        rng = np.random.default_rng(CASE_SEED)
        rng_liver = np.random.default_rng(CASE_SEED + 1)   # own generator, so the other three rows stay the same 300 patients

        # Add cases to queue (patients)
        # our changes: the rows come from the test part of the split (the forests never saw them)
        # and the id is a running number (the baseline's 4-digit uuid prefixes collided)
        for i in range(N_CASES):
            pid = f"{i + 1:04d}"
            idx_d = int(rng.choice(test_index["diabetes"]))
            d_row = X_d.loc[idx_d].values
            y_d_true = int(y_d.loc[idx_d])

            idx_b = int(rng.choice(test_index["breast"]))
            b_row = X_b.loc[idx_b].values
            y_b_true = int(y_b[idx_b])

            idx_h = int(rng.choice(test_index["heart"]))
            h_row = X_h.loc[idx_h].values
            y_h_true = int(y_h.loc[idx_h])

            payload = {
                "text": make_case_text(pid, d_row, b_row, h_row),
                "data": {
                    "diabetes": d_row,
                    "breast_cancer": b_row,
                    "heart": h_row
                },
                "labels": {
                    "diabetes": y_d_true,
                    "breast_cancer": y_b_true,
                    "heart": y_h_true
                }
            }

            # extension 4: a fourth disease
            # the patient also gets a liver row. make_case_text is not touched, the liver values go behind its text
            # (without the liver row's age and sex, the text already has those from the heart row)
            if LIVER:
                idx_l = int(rng_liver.choice(test_index["liver"]))
                l_row = X_l.loc[idx_l].values
                payload["data"]["liver"] = l_row
                payload["labels"]["liver"] = int(y_l.loc[idx_l])
                payload["text"] += ("\n\nThere is a fourth pathway: liver. Liver features: "
                                    + ", ".join(f"{name}={value}" for name, value in zip(X_l.columns[2:], l_row[2:]))
                                    + ".\nUse the same JSON format, with liver as a possible route and in the confidence.")

            # extension 5: retrieval
            # knowledge.csv = one guideline note per feature with the value from which it applies
            # look up the notes that apply to this patient and put them behind the prompt
            if RETRIEVAL:
                values = dict(zip(X_d.columns, d_row)) | dict(zip(X_b.columns, b_row)) | dict(zip(X_h.columns, h_row))
                if LIVER:
                    values = values | dict(zip(X_l.columns, l_row))
                notes = [k.note for k in knowledge.itertuples() if values.get(k.feature, 0) >= k.at_least]
                if notes:
                    payload["text"] += "\n\nReference notes that apply to this patient:\n- " + "\n- ".join(notes)
                self.notes_retrieved += len(notes)

            self.case_queue.append((pid, payload))

        # Add agents
        # Replaces 3 planners with 1 LLM planner
        # order within a step: planner -> verifier -> executors -> human reviewer
        self.schedule.add(LLMPlannerAgent("planner_llm", self, call_llm_fn))
        self.schedule.add(VerifierAgent("verifier", self))

        self.schedule.add(ExecutorAgent("executor_diabetes", self, "diabetes", clf_d))
        self.schedule.add(ExecutorAgent("executor_breast_cancer", self, "breast_cancer", clf_b))
        self.schedule.add(ExecutorAgent("executor_heart", self, "heart", clf_h))
        if LIVER:
            self.schedule.add(ExecutorAgent("executor_liver", self, "liver", clf_liver))
        self.schedule.add(HumanReviewAgent("human_reviewer", self))

    def step(self):
        self.schedule.step()


# ==========================================
# STEP 4: Run Simulation
# ==========================================

# Diabetes
diabetes = pd.read_csv("data/pima-indians-diabetes.data.csv",
                       names=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
                              "DiabetesPedigreeFunction", "Age", "Outcome"])
X_d, y_d = diabetes.drop("Outcome", axis=1), diabetes["Outcome"]

# Breast Cancer
breast = load_breast_cancer()
X_b = pd.DataFrame(breast.data, columns=breast.feature_names)
y_b = breast.target  # 0 = malignant, 1 = benign

# Heart (duplicates dropped like in train_models.py, otherwise the saved test rows point to other patients)
heart = pd.read_csv("data/heart.csv").drop_duplicates().reset_index(drop=True)
X_h, y_h = heart.drop("target", axis=1), heart["target"]

# Liver (extension 4), read exactly like in train_models.py. only used with the liver extra
liver = pd.read_csv("data/ilpd.csv", names=["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphatase",
                                            "ALT", "AST", "Total_Proteins", "Albumin", "AG_Ratio", "Selector"])
liver = liver.dropna().drop_duplicates().reset_index(drop=True)
liver["Gender"] = (liver["Gender"] == "Male").astype(int)
X_l, y_l = liver.drop("Selector", axis=1), (liver["Selector"] == 1).astype(int)   # 1 = liver disease

# the guideline notes for the retrieval (extension 5)
knowledge = pd.read_csv("data/knowledge.csv")

# load models from files, and the test rows that were kept out of the training
clf_diabetes = joblib.load("model/diabetes.pkl")
clf_breast = joblib.load("model/breast.pkl")
clf_heart = joblib.load("model/heart.pkl")
clf_liver = joblib.load("model/liver.pkl")
split = json.load(open("model/split.json"))
test_index = {name: split[name]["test_index"] for name in ["diabetes", "breast", "heart", "liver"]}


model = MCPMesaModel(X_d, X_b, X_h, clf_diabetes, clf_breast, clf_heart, test_index)

for step in range(3):
    print(f"\n========== MESA STEP {step + 1} ==========")
    model.step()

# no patient got a triage decision -> the LLM was not reachable in any of the steps
# stop with a clear message, the analysis below needs at least one decision
if not model.triage_log:
    sys.exit(f"No patient was triaged. Is Ollama running at {OLLAMA_URL}, and is the model there (ollama pull {LLM_MODEL})?")

# ==========================================
# STEP 5: Analyse the results
# ==========================================

os.makedirs("results", exist_ok=True)
results_df = pd.DataFrame(model.results)
print("\nResults Collected:", len(results_df))
print(results_df.head())

# Analyse the triage performance

triage_df = pd.DataFrame(model.triage_log)
verifier_df = pd.DataFrame(model.verifier_log)
print("Triage Collected:", len(triage_df))
print(triage_df.head())
triage_df.to_csv(f"results/{RUN}_triage.csv", index=False)
results_df.to_csv(f"results/{RUN}_results.csv", index=False)
verifier_df.to_csv(f"results/{RUN}_verifier.csv", index=False)

# positive = the disease is present
# that is label 1 for diabetes but label 0 for breast cancer (malignant) and heart (see train_models.py)
# the positive labels are read from model/split.json
POSITIVE = {name: split[name]["positive_label"] for name in ["diabetes", "breast", "heart", "liver"]}
POSITIVE["breast_cancer"] = POSITIVE.pop("breast")
# one True/False table per question, a row per patient and a column per disease
positive = pd.DataFrame({d: [t[d] == POSITIVE[d] for t in triage_df["labels"]] for d in DISEASES})   # has the disease
routed = pd.DataFrame({d: [d in r for r in triage_df["routes"]] for d in DISEASES})                  # the LLM routed it
rules = pd.DataFrame({d: [d in r for r in verifier_df["rules"]] for d in DISEASES})                  # the rule fired
system = routed | rules         # what reached an executor = LLM routes + verifier additions
primary = triage_df["primary"]


def scores(flags, name):
    # precision, recall and F1 of a routing decision per disease, against the dataset labels
    rows = []
    for d in DISEASES:
        tp = int((flags[d] & positive[d]).sum())
        fp = int((flags[d] & ~positive[d]).sum())
        fn = int((~flags[d] & positive[d]).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"routing": name, "disease": d, "routed": int(flags[d].sum()), "positive": int(positive[d].sum()),
                     "precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0})
    return rows


table = pd.DataFrame(scores(routed, "LLM") + scores(system, "LLM + verifier") + scores(rules, "rules only")
                     + scores(pd.DataFrame({d: [True] * len(triage_df) for d in DISEASES}), "route everything"))
print("\n=== Triage against the dataset labels (positive = disease present) ===")
print(table.to_string(index=False))
table.to_csv(f"results/{RUN}_triage_scores.csv", index=False)

# does the LLM react to the features the rules look at?
# -> how often it routes a disease when the rule fires and when it does not
reacts = {d: {"routed when the rule fires": round(float(routed[d][rules[d]].mean()), 3) if rules[d].any() else None,
              "routed when it does not": round(float(routed[d][~rules[d]].mean()), 3) if (~rules[d]).any() else None}
          for d in DISEASES}
n_positive = positive.sum(axis=1)
primary_hit = [bool(p) and positive.loc[i, p] for i, p in enumerate(primary)]
summary = {
    "model": LLM_MODEL, "patients": len(triage_df), "llm_calls": llm_calls["n"], "seconds_per_call": round(llm_calls["seconds"] / max(1, llm_calls["n"]), 2),
    "guard": GUARD, "retried": int(triage_df["retries"].sum()), "fallbacks": int(triage_df["fallback"].sum()),
    "copied_example": int(triage_df["copied_example"].sum()),
    "routes_per_patient": triage_df["routes"].apply(len).value_counts().sort_index().to_dict(),
    "primary_counts": primary.value_counts(dropna=False).to_dict(),
    "primary_is_a_present_disease": round(float(np.mean(primary_hit)), 3),
    "patients_with_no_present_disease": int((n_positive == 0).sum()),
    "patients_with_several_present_diseases": int((n_positive >= 2).sum()),
    "llm_route_rate_by_rule": reacts,
    "verifier_added_tasks": int(verifier_df["added"].apply(len).sum()),
    "verifier_added_that_were_positive": int(sum(positive.loc[i, d] for i, a in enumerate(verifier_df["added"]) for d in a)),
    "executor_test_accuracy": {name: round(split[name]["test_accuracy"], 3) for name in ["diabetes", "breast", "heart"]},
}

# extension 2 + 3: what the threshold and the reviewer change, per disease
# how many tasks were handed over, how many of the forest's errors were among them, accuracy without and with the reviewer
if THRESHOLD:
    review_df = pd.DataFrame(model.review_log, columns=["PatientID", "Disease", "y_true", "y_suggested", "certainty"])
    review_df.to_csv(f"results/{RUN}_review.csv", index=False)
    rows = []
    for d in DISEASES:
        sub = results_df[results_df["Disease"] == d]
        ref = review_df[review_df["Disease"] == d]
        errors = int((sub["y_pred"] != sub["y_true"]).sum())
        caught = int((ref["y_suggested"] != ref["y_true"]).sum())   # errors the reviewer corrects
        rows.append({"disease": d, "tasks": len(sub), "referred": len(ref), "forest_errors": errors, "errors_referred": caught,
                     "accuracy_forest": round(1 - errors / max(1, len(sub)), 3),
                     "accuracy_with_reviewer": round(1 - (errors - caught) / max(1, len(sub)), 3)})
    print(f"\n=== Abstention below a certainty of {THRESHOLD:g}, and the simulated reviewer ===")
    print(pd.DataFrame(rows).to_string(index=False))
    summary["threshold"] = THRESHOLD
    summary["human_review"] = rows
if RETRIEVAL:
    summary["retrieved_notes_per_patient"] = round(model.notes_retrieved / N_CASES, 2)

print("\n=== Run summary ===")
print(json.dumps(summary, indent=1))
json.dump(summary, open(f"results/{RUN}_summary.json", "w"), indent=1)

# Executor models: confusion matrices
# top row = the cases that reached the executor in the simulation, bottom row = all test rows (from step 0)
fig, axes = plt.subplots(2, len(DISEASES), figsize=(10 * len(DISEASES) / 3, 6.2))
names = {"diabetes": ["no diabetes", "diabetes"], "breast_cancer": ["malignant", "benign"], "heart": ["disease", "no disease"],
         "liver": ["no liver disease", "liver disease"]}
for j, d in enumerate(DISEASES):
    sub = results_df[results_df["Disease"] == d]
    print(f"\n=== executor {d}: {len(sub)} routed cases ===")
    if len(sub):   # with very few patients an executor can have no task at all, then there is nothing to report
        print(classification_report(sub["y_true"].astype(int), sub["y_pred"].astype(int), digits=3, zero_division=0))
    cm = confusion_matrix(sub["y_true"].astype(int), sub["y_pred"].astype(int), labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=names[d]).plot(ax=axes[0, j], colorbar=False)
    axes[0, j].set_title(f"{d}: {len(sub)} routed cases")
    cm_test = np.array(split["breast" if d == "breast_cancer" else d]["test_confusion_matrix"])
    ConfusionMatrixDisplay(cm_test, display_labels=names[d]).plot(ax=axes[1, j], colorbar=False)
    axes[1, j].set_title(f"{d}: all {cm_test.sum()} test rows")
plt.tight_layout()
plt.savefig(f"results/{RUN}_confusion.png", dpi=150)
plt.close()

# Triage precision and recall per disease, the LLM against the baselines
plot_df = table.melt(id_vars=["routing", "disease"], value_vars=["precision", "recall"], var_name="metric", value_name="value")
g = sns.catplot(data=plot_df, x="disease", y="value", hue="routing", col="metric", kind="bar", height=3.2, aspect=1.2)
g.set(ylim=(0, 1))
plt.savefig(f"results/{RUN}_triage.png", dpi=150)
plt.close()
print(f"\nSaved results/{RUN}_triage.csv, _results.csv, _verifier.csv, _triage_scores.csv, _summary.json, _confusion.png, _triage.png"
      + (", _review.csv" if THRESHOLD else ""))
