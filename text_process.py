import pandas as pd
import tqdm
import re
import emoji
from cleantext.clean import clean
from textwrap import fill
import os

def full_clean(text):
    # 1. Clean basic text using clean-text
    text = clean(
        text,
        lower=True,
        no_punct=True,
        no_urls=True,
        no_emails=True,
        no_phone_numbers=True,
        no_currency_symbols=True,
        no_line_breaks=True,
        replace_with_url="",
        replace_with_email="",
        replace_with_phone_number="",
        replace_with_currency_symbol="",
    )

    # 2. Remove emojis
    text = emoji.replace_emoji(text, replace='')  # removes emojis

    # 3. Remove non-ASCII/unicode characters
    text = text.encode('ascii', 'ignore').decode('ascii')

    # 4. Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text

files = ['000_00003.parquet','000_00004.parquet']

for f in files:
    path = os.path.join("Dataset",f)
    pq = pd.read_parquet(path)
    file = open("12gb-miniAlpha-dataset.txt",'a')
    for i in tqdm.tqdm(range(pq.shape[0])):
        data = str(pq.iloc[i]['text'])
        file.write(full_clean(data))
    file.close()