import pandas as pd
import random
from anthropic import Anthropic

client = Anthropic(api_key="")

df = pd.read_csv("forced_choice_englisch.csv")
df_answers = df.copy()

df_answers["answer"] = ""
df_answers["A_war"] = ""
df_answers["B_war"] = ""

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
Which of the two sentences sounds more natural or probable?
Answer clearly with only A or B.

A: {a_text}
B: {b_text}
"""

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=500,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    answer = response.content[0].text.strip()

    df_answers.at[index, "answer"] = answer
    df_answers.at[index, "A_war"] = a_original
    df_answers.at[index, "B_war"] = b_original

df_answers.to_csv("../answer_data/answers_englisch_claude_3.csv", index=False)