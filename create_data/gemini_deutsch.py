import pandas as pd
import random
import time

from google import genai
from google.genai.errors import ServerError

client = genai.Client(api_key="")

df = pd.read_csv("forced_choice_deutsch.csv")
df_answers = df.copy()

df_answers["answer"] = ""
df_answers["A_war"] = ""
df_answers["B_war"] = ""

for index, row in df_answers.iterrows():

    print(f"{index + 1}/{len(df_answers)}")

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

Antworte ausschließlich mit A oder B.

A: {a_text}

B: {b_text}
"""

    answer = "ERROR"

    for attempt in range(5):

        try:

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )

            answer = response.text.strip()
            break

        except ServerError as e:

            if "503" in str(e) or "UNAVAILABLE" in str(e):

                wait_time = 10 * (attempt + 1)

                print(
                    f"503 bei Zeile {index}. "
                    f"Versuch {attempt + 1}/5. "
                    f"Warte {wait_time} Sekunden..."
                )

                time.sleep(wait_time)

            else:

                print(
                    f"ServerError bei Zeile {index}: {e}"
                )

                break

        except Exception as e:

            print(
                f"Anderer Fehler bei Zeile {index}: {e}"
            )

            break

    df_answers.at[index, "answer"] = answer
    df_answers.at[index, "A_war"] = a_original
    df_answers.at[index, "B_war"] = b_original

    df_answers.to_csv(
        "../answer_data/answers_gemini_deutsch_2.csv",
        index=False
    )
    time.sleep(1)

print("Fertig")

df_answers.to_csv(
    "../answer_data/answers_gemini_deutsch_2.csv",
    index=False
)