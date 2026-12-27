# Data

**Warning:** these files contain offensive language.

| File | Rows | In this repository | Source |
|---|---|---|---|
| `train.csv.gz` | 83,583 | Yes | Jigsaw: all abusive comments up to 1,000 characters and a sample of the others |
| `validation.csv.gz` | 15,938 | Yes | Jigsaw |
| `test.csv.gz` | 63,941 | Yes | Jigsaw, official test set |
| `tweets_train.csv.gz`, `tweets_validation.csv.gz`, `tweets_test.csv.gz` | 11,916 / 1,324 / 860 | No, run `python get_data.py` | OLID, TweetEval version |
| `original_kaggle_dataset.csv.gz` | 47,692 | No, optional | Kaggle *Cyberbullying Classification* |

Tweets are not redistributed here because they are other people's posts and some include usernames.

## Getting the tweets

From the repository root, run `python get_data.py`. It downloads the OLID tweets from [TweetEval](https://github.com/cardiffnlp/tweeteval).

The Kaggle data is only needed to repeat the dataset comparison in the notebook. To include it, download `cyberbullying_tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification), save it in this folder and run `python get_data.py` again.

## Sources and licences

- **Jigsaw Toxic Comment Classification Challenge** (Jigsaw/Conversation AI, 2018). Labels are CC0. The comment text comes from Wikipedia and is under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Changes made here: long comments were removed, harmless training comments were sampled, and the files were re-split.
- **OLID / OffensEval 2019** (Zampieri et al., 2019), in the version from TweetEval (Barbieri et al., 2020).
- **Cyberbullying Classification** (Wang, Fu and Lu, *SOSNet*, 2020), CC BY 4.0.
