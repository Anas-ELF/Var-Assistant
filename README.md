# VAR Assistant

You describe a football incident in English and get the offence, the card and the restart, with the Law and the PDF page of the IFAB Laws of the Game 2026/27 that support it. If the description is ambiguous the incident is escalated to the referee, and anything that is not football is refused.

Project for the Artificial Intelligence course at Université Internationale de Rabat (2026), done with Yahia EL KHADRAJ. It is a student project, not a refereeing tool.

## How it works

1. **Classify** the incident with a fine-tuned DistilBERT (6 categories).
2. **Retrieve** the 5 closest passages of Laws 1-17 with TF-IDF.
3. **Extract the facts** with Gemini (JSON).
4. **Decide** with Gemini, using the full text of Laws 1-17.
5. **Verify** with Python rules: the cited page must belong to the cited Law, and the answer is escalated if the facts are uncertain or the classifier is not confident (< 0.30).

The web app, the command line and the evaluation all go through `VarAssistant.run`.

## Results

30 test cases written and frozen before building the system: 24 clear, 3 ambiguous, 3 out of scope. A clear case counts only if offence, card and restart are all correct.

| Configuration | Decision | Right PDF page | Ambiguous / out of scope |
|---|---|---|---|
| Gemini alone | 24/24 | 0/24 | 6/6 |
| Gemini + full Laws | 24/24 | 8/24 | 6/6 |
| First design (top-5 passages only) | 7/24 | 6/24 | 6/6 |
| Full system without classifier | 24/24 | 16/24 | 6/6 |
| Full system | 24/24 | 17/24 | 6/6 |

Gemini alone already gets the decisions right on this set, so the gain is the citation and the escalation, not the decision. The 16 vs 17 difference is within run-to-run variation.

These numbers come from the course notebook (one run, all cases in one request). They have not been re-measured with this version of the code yet.

## Installation

Python 3.10+ and a Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey)).

```bash
git clone https://github.com/Anas-ELF/var-assistant.git
cd var-assistant
pip install -r requirements.txt        # add requirements-app.txt for the web interface
pip install -e .
cp .env.example .env                   # put your key in .env
```

The Laws of the Game are not included (copyright IFAB). Download the English PDF from [theifab.com](https://www.theifab.com), then:

```bash
python scripts/build_corpus.py path/to/laws_of_the_game.pdf
python scripts/train_classifier.py     # a GPU helps; or use notebooks/colab_demo.ipynb
```

## Usage

```bash
python -m var_assistant "A defender pulls the striker's shirt just outside the box."
python app.py                          # http://127.0.0.1:7860
python scripts/evaluate.py --runs 3
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run offline with a fake Gemini. CI runs ruff, pytest and pip-audit.

## Limitations

- Text only, English only, Laws 1-17.
- 30 test cases, and the training incidents are synthetic.
- Incidents are sent to the Gemini API, so do not type personal data.

Next step: short match videos, with Gemini describing the clip before the same pipeline decides.

## License

Code under the [MIT license](LICENSE). The datasets in `data/` are under CC BY 4.0.
