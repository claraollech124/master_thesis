import pandas as pd
from openai import OpenAI
import random

client = OpenAI(api_key="")

df = pd.read_csv("forced_choice_deutsch.csv")

df_answers = df.copy()
df_answers['answer'] = pd.Series()

for index, row in df_answers.iterrows():

    if random.random() < 0.5:
        a_text = row["sent_x"]
        b_text = row["sent_y"]

        a_original = "sent_x"
        b_original = "sent_y"

    else:
        a_text = row["sent_y"]
        b_text = row["sent_x"]

        a_original = "sent_y"
        b_original = "sent_x"

    prompt = f"""
Welcher der zwei Sätze wirkt natürlicher bzw. wahrscheinlicher?
Antworte bitte klar nur mit A oder B.

A: {a_text}
B: {b_text}
"""
    response = client.responses.create(
        model="gpt-5.5",
        input=prompt
    )

    answer = response.output_text.strip()
   
    df_answers.at[index, "answer"] = answer
    df_answers.at[index, "A_war"] = a_original
    df_answers.at[index, "B_war"] = b_original

df_answers.to_csv("../answer_data/answers_forced_choice_deutsch3.csv", index=False)