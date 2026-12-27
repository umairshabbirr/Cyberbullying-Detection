# Intelligent Cyberbullying and Online Harassment Detection

[![tests](https://github.com/umairshabbirr/Cyberbullying-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/umairshabbirr/Cyberbullying-Detection/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)

An NLP system that reads an English message, decides whether it is abusive, names the type of abuse and highlights the words that raised the score. The trained model runs offline in any modern browser, with nothing to install.

**Result: on 63,941 unseen Wikipedia comments, it finds 88% of the abusive ones, with an F1 of 0.65 and a ROC AUC of 0.965.**

➡️ **[See the full study with charts and results in the notebook](Cyberbullying_Detection.ipynb)**

![The app marking an insulting message as bullying](docs/images/app.png)

## Try it

Download the repository (**Code → Download ZIP**), extract it and double-click `START_HERE.html`. It checks one message or a whole file, and no message leaves your computer.

From the command line, with Python 3.8+ and no packages:

```bash
python detector.py "you are so stupid"
python detector.py --csv messages.csv results.csv
```

| Message | Verdict | Score |
|---|---|---|
| You are so stupid, nobody likes you | Bullying (insult) | 100% |
| I'm going to kill you | Bullying (threat) | 99% |
| Go back to your country, we don't want you here | Unsure, a person should check | 67% |
| I hate homework so much | Not bullying | 24% |
| Nice job, genius. | Not bullying (a miss: it is sarcasm) | 4% |

## Main finding: the data mattered more than the model

The project began with the popular Kaggle *Cyberbullying Classification* dataset (47,692 tweets). Checking it first showed that its labels often follow the topic, not the abuse:

- 99% of its "age" bullying tweets contain "school" or "bull(y)", and many are victims describing what happened to them.
- 1,490 different texts are labelled both bullying and not bullying.
- 83% of the tweets are labelled bullying, far from real life.

The same simple model, trained on each dataset and tested on the same 860 human-labelled tweets:

| Training data | Accuracy | Macro F1 | ROC AUC |
|---|---|---|---|
| Kaggle | 0.534 | 0.520 | 0.615 |
| **Jigsaw** | **0.745** | **0.689** | **0.774** |

The final model therefore trains on two human-labelled datasets instead: Jigsaw Toxic Comments and OLID tweets.

## Results on the official test sets

| Test set | Accuracy | Precision | Recall | F1 | Macro F1 | ROC AUC |
|---|---|---|---|---|---|---|
| Wikipedia comments (63,941) | 0.908 | 0.515 | 0.878 | 0.650 | 0.798 | 0.965 |
| Tweets (860) | 0.817 | 0.717 | 0.571 | 0.636 | 0.757 | 0.848 |

**Why not quote the 91% accuracy alone?** About 90% of the Wikipedia comments are harmless, so a model that never flags anything would score about the same. Precision, recall and F1 show the real trade-off.

![Confusion matrices for the Wikipedia and tweet test sets](results/confusion_matrices.png)

Models compared on validation data:

| Model | Wikipedia F1 | Tweets macro F1 |
|---|---|---|
| Keyword list (no training) | 0.564 | 0.617 |
| Naive Bayes | 0.740 | 0.691 |
| Logistic regression (words) | 0.790 | 0.724 |
| **Logistic regression (words + letter pieces), chosen** | **0.824** | **0.745** |

## How it works

```mermaid
flowchart LR
    M[Message] --> C[Clean text] --> F["Words, word pairs,<br/>3-5 letter pieces"] --> T[TF-IDF] --> L[Logistic regression] --> V[Verdict, score, type]
```

- **Letter pieces** catch misspellings such as "stuuupid".
- **Five classifiers** share the features: bullying yes/no, insult, threat, identity hate and obscene.
- **The cut-off (0.71)** is chosen on validation data, never on the test sets. Scores from 0.50 up to it are shown as "unsure".
- **Portable model:** the weights are exported to JSON, so plain Python and plain JavaScript can both run it without scikit-learn.

## Repeat the training

```bash
git clone https://github.com/umairshabbirr/Cyberbullying-Detection.git
cd Cyberbullying-Detection
pip install -r requirements.txt

python -m pytest       # tests
python get_data.py     # downloads the OLID tweets
python train.py        # trains, tests, and rebuilds the model and the app
```

The Jigsaw data is included. The tweets are not: see [data/README.md](data/README.md).

## Project structure

```
START_HERE.html                The app, with the model inside
detector.py                    The detector: text cleaning, features, prediction
train.py                       Training, evaluation, export of the model and app
get_data.py                    Downloads the tweet data
Cyberbullying_Detection.ipynb  Data check, model comparison, error analysis
template.html                  The app page without the model
data/  model/  results/        Data, trained model, tables and charts
tests/                         Automated tests, run on every push
```

## Limitations

- **False alarms:** about half of the Wikipedia comments it flags are harmless. A person should review what it flags.
- **Missed abuse:** it misses 43% of abusive tweets, especially sarcasm and indirect insults.
- **English only.**
- **One message at a time:** it cannot see repetition or who holds power over whom, which are part of the definition of bullying. "Bullying" here means that human raters found the message abusive.
- **Possible bias:** neutral mentions of groups of people can still score too high.
- The notebook has an optional DistilBERT section. It has not been fully trained, so no result is claimed for it.

## Skills shown

Python · NLP · scikit-learn · pandas · NumPy · Matplotlib · TF-IDF · text classification · dataset auditing · model evaluation · error analysis · JavaScript · pytest · GitHub Actions

## Credits

University project-based learning (PBL) project for Natural Language Processing, by **Umair Shabbir** ([@umairshabbirr](https://github.com/umairshabbirr)).

An AI coding assistant wrote much of the code and documentation.

## License

Code is released under the [MIT License](LICENSE). The datasets have their own terms, listed in [data/README.md](data/README.md). The data files contain offensive language.
