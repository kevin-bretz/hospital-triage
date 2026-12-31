# Multi-Agent Hospital Triage

A simulated hospital where a language model reads a patient's measurements and decides which specialists should see
them. Solo project for the Agentic LLMs course at Leiden University, by Kevin Bretz. Each specialist is a random forest for
diabetes, breast cancer or heart disease, and all agents work through one shared context. The trained forests are also on
Hugging Face: [kevin-bretz/hospital-triage](https://huggingface.co/kevin-bretz/hospital-triage).

This is an exercise in checking agents. It is not a medical tool.

## Results

The model was not triaging at all. With the plain prompt, Qwen2.5 7B copied the example decision for all 300 patients,
which sent everyone to the diabetes and heart specialists and nobody to the breast cancer one. A verifier agent with one
screening rule per disease sent 80 more patients to the breast cancer specialist, and 78 of them had the disease.

| Patients with the disease who were sent to its specialist | Language model alone | With the verifier |
|---|---|---|
| Diabetes | 100% | 100% |
| Breast cancer | 0% | 71% |
| Heart disease | 100% | 100% |

The 100% only means that everyone was sent there.

## Contents

- `train_models.py` trains the forests on 80% of each dataset and saves them in `model/`. The simulation only uses the
  other 20%.
- `triage.py` is the simulation: the language model planner, the verifier, the specialists, a simulated human reviewer and
  the analysis.
- `data/` has the public datasets (Pima Indians Diabetes, Heart Disease and the Indian Liver Patient Dataset, breast cancer
  comes with scikit-learn). `knowledge.csv` has ten guideline notes for the retrieval option, they are AI generated.
- `model/` has the trained forests and `split.json` with the held-out rows.
- `results/` has the output of every run.

## Setup (Python 3.10 to 3.13)

    git clone https://github.com/kevin-bretz/hospital-triage
    cd hospital-triage
    python -m venv venv
    source venv/bin/activate          # Windows: venv\Scripts\activate
    pip install -r requirements.txt

The language model runs locally in [Ollama](https://ollama.com). Install it, run `ollama pull qwen2.5:7b` and keep it
running. If it runs on another machine, set `OLLAMA_URL` to its address.

## Running

    python train_models.py                    # optional, the trained models are included
    python triage.py qwen2.5:7b 300 none      # the plain prompt, about 10 minutes for 300 patients
    python triage.py qwen2.5:7b 300 both      # with both guards against copied answers

The arguments of `triage.py`, in this order:

1. model, for example `qwen2.5:7b` or `llama3.1:8b`
2. number of patients
3. guard against answers that copy the example in the prompt: `none`, `check` (ask again once), `system` (system message)
   or `both`
4. temperature (default 0)
5. seed of the language model (default 0)
6. threshold (default 0, off): a specialist that is less certain than this hands the case to the simulated human reviewer
7. extras (default none): `liver` (a fourth disease), `retrieval` (guideline notes in the prompt) or `liver+retrieval`

Every run writes its tables and plots into `results/`, with the settings in the file name.

## Note

The project started from a course skeleton, which provided the simulation loop, the prompt and the first version of the
training script. The language model planner's checks, the verifier, the reviewer, the liver and retrieval options, the
held-out split and the analysis were added in this project.
