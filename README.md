# News Category Classification

## Project Overview

This project uses Natural Language Processing (NLP) and machine learning to classify news articles into predefined categories. It converts the article text into numerical features using `CountVectorizer` and trains a **Multinomial Naive Bayes** classifier to predict the category of a news article.

## Project Workflow

1. Import the required Python libraries.
2. Load the news classification dataset using Pandas.
3. Separate the input text (`text`) and target label (`category`).
4. Split the dataset into training and testing sets:
   - Training set: 75%
   - Testing set: 25%
   - `random_state=37`
5. Convert text into a bag-of-words feature matrix with `CountVectorizer`.
6. Build a Scikit-learn pipeline containing:
   - `CountVectorizer`
   - `MultinomialNB`
7. Train the model on the training data.
8. Predict categories for test articles and a sample news text.
9. Evaluate the model using a confusion matrix, accuracy score, and classification report.

## Dataset

The notebook expects a CSV dataset named:

`news_category_classification_dataset.csv`

The code uses these columns:

| Column | Description |
|---|---|
| `text` | News article text used as the model input |
| `category` | Category label to be predicted |

Make sure the CSV file contains both columns. The dataset itself is not included in this repository/notebook upload, so provide the file separately.

## Requirements

- Python 3
- pandas
- scikit-learn
- Jupyter Notebook or Google Colab

Install the dependencies:

```bash
pip install pandas scikit-learn
```

## How to Run in Google Colab

1. Upload `news_classification.ipynb` to Google Colab.
2. Upload `news_category_classification_dataset.csv` to your Google Drive, or place it in the Colab runtime.
3. Update the `pd.read_csv(...)` path in the notebook to match the location of your CSV file.
4. Run the notebook cells from top to bottom.

For a CSV uploaded directly to the Colab session, the loading code can be:

```python
import pandas as pd

data = pd.read_csv("/content/news_category_classification_dataset.csv")
```

If the file is stored in Google Drive, mount Drive first and use its correct path:

```python
from google.colab import drive
drive.mount("/content/drive")

data = pd.read_csv("/content/drive/MyDrive/path/to/news_category_classification_dataset.csv")
```

## Model Evaluation

The notebook evaluates predictions using:

- **Confusion Matrix:** Shows correct and incorrect predictions for each category.
- **Accuracy Score:** Reports the overall proportion of correct predictions.
- **Classification Report:** Shows precision, recall, F1-score, and support for each category.

The actual scores depend on the dataset and its contents. Run the notebook to obtain the results.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLP (Natural Language Processing)
- Count Vectorization
- Multinomial Naive Bayes
- Google Colab / Jupyter Notebook

## Project Files

```text
.
├── news_classification.ipynb
├── news_category_classification_dataset.csv   # Required dataset
└── README.md
```

## Note

The notebook contains an initial exploratory `CountVectorizer` cell that attempts to vectorize the training DataFrame directly. The later model pipeline correctly vectorizes the `text` column. If the exploratory cell produces an error, skip that cell and continue with the pipeline section.
