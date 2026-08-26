import pandas as pd
from openai import OpenAI
import random

# add key here
client = OpenAI(api_key="")

df = pd.read_csv("forced_choice_englisch.csv")
df_answers = df.copy()
df_answers['answer'] = pd.Series()

for index, row in df_answers.iterrows():

    # zufällig tauschen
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
Which of the two sentences sounds more natural or probable?
Answer clearly with only A or B.

A: {a_text}
B: {b_text}
"""
    # generate answer
    response = client.responses.create(
        model="gpt-5.5",
        input=prompt
    )

    answer = response.output_text.strip()
    # safe answer
    df_answers.at[index, "answer"] = answer
    df_answers.at[index, "A_war"] = a_original
    df_answers.at[index, "B_war"] = b_original

df_answers.to_csv("../answer_data/answers_forced_choice_englisch3.csv", index=False)