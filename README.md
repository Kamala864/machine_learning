# Is AI Changing US Employment?

CS 7830 Machine Learning (Fall 2026), Wright State University. Kamala Joshi and Diwakar Dahal.

Since ChatGPT launched in November 2022, have occupations that use AI the most changed differently from the rest? We study 756 occupations with regression (employment and wage change), classification (grew vs shrank) and clustering (job types).  We use May 2016 to May 2019 as a pre-ChatGPT placebo. 



## Data

Each row is one occupation (2018 SOC code), not one person.

| Source | Provides |
|---|---|
| Anthropic Economic Index | AI exposure |
| BLS OEWS | Employment and median wage (2016, 2019, 2022, 2025) |
| O*NET | Job zone, education, 35 skills |

## Structure

```
data/raw/                   downloaded source files
data/processed/             merged table (occupations.csv)
src/build_dataset.py        merge the sources into one table
src/features.py             shared features (PCA on skills, outcomes)
src/analysis/eda.py         exploratory analysis    
src/regression.py           exposure vs job change  
src/classification.py       grew vs shrank          
src/clustering.py           job types              
results/                    figures and tables
reports/                    final report

```

## Run

```
pip install -r requirements.txt
python src/build_dataset.py
python src/analysis/eda.py
python src/regression.py
python src/classification.py
python src/clustering.py
```

