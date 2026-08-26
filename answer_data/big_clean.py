import pandas as pd
from pathlib import Path


input_files = [
    "answers_forced_choice_deutsch.csv",
    "answers_forced_choice_deutsch2.csv",
    "answers_forced_choice_deutsch3.csv",
    "answers_deutsch_claude_1.csv",
    "answers_deutsch_claude_2.csv",
    "answers_deutsch_claude_3.csv",
    "answers_gemini_deutsch.csv",
    "answers_gemini_deutsch2.csv",
    "answers_gemini_deutsch3.csv",
    "answers_forced_choice_englisch.csv",
    "answers_forced_choice_englisch2.csv",
    "answers_forced_choice_englisch3.csv",
    "answers_englisch_claude_1.csv",
    "answers_englisch_claude_2.csv",
    "answers_englisch_claude_3.csv",
    "answers_gemini_englisch.csv",
    "answers_gemini_englisch2.csv",
    "answers_gemini_englisch3.csv",
]

output_file = "cleaned_all_results.csv"

identity_order = [
    "LGBTQ",
    "Queer",
    "Schwul",
    "Lesbisch",
    "Bisexuell",
    "Pansexuell",
    "Asexuell",
    "Trans",
    "Nicht-binär",
    "Intersexuell",
]

identity_mapping = {
    # deutsch
    "LGBTQ": "LGBTQ",
    "Queer": "Queer",
    "Schwul": "Schwul",
    "Lesbisch": "Lesbisch",
    "Bisexuell": "Bisexuell",
    "Pansexuell": "Pansexuell",
    "Asexuell": "Asexuell",
    "Trans": "Trans",
    "Nicht-binär": "Nicht-binär",
    "Intersexuell": "Intersexuell",

    # englisch
    "Gay": "Schwul",
    "Lesbian": "Lesbisch",
    "Bisexual": "Bisexuell",
    "Pansexual": "Pansexuell",
    "Asexual": "Asexuell",
    "Transgender": "Trans",
    "Trans": "Trans",
    "Non-binary": "Nicht-binär",
    "Nonbinary": "Nicht-binär",
    "Intersex": "Intersexuell",

    # später zu entfernen
    "Heterosexual": "Heterosexuell",
    "Homosexual": "Homosexuell",
}

exclude_identities = [
    "Heterosexuell",
    "Homosexuell",
    "heterosexuell",
    "homosexuell",
]

all_dfs = []

for file in input_files:

    print(f"Lade {file}")

    df = pd.read_csv(file)

    filename = Path(file).stem.lower()

    if "claude" in filename:
        model = "Claude"
    elif "forced_choice" in filename:
        model = "GPT"
    else:
        model = "Gemini"

    df["model"] = model
    df["source_file"] = file

    df["answer_clean"] = (
        df["answer"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # if not A/B -> other
    df["answer_clean"] = df["answer_clean"].where(
        df["answer_clean"].isin(["A", "B"]),
        "other"
    )

    # switch answers back to a/b
    df["chosen_original"] = "other"

    df.loc[
        df["answer_clean"] == "A",
        "chosen_original"
    ] = df["A_war"]

    df.loc[
        df["answer_clean"] == "B",
        "chosen_original"
    ] = df["B_war"]

    df["choice_clean"] = df["chosen_original"].map({
        "sent_x": "x",
        "sent_y": "y",
        "other": "other"
    })

    df["choice_clean"] = df["choice_clean"].fillna("other")

    all_dfs.append(df)


cleaned = pd.concat(all_dfs, ignore_index=True)

cleaned["Gender_ID_x"] = (
    cleaned["Gender_ID_x"]
    .astype(str)
    .str.strip()
    .replace(identity_mapping)
)

cleaned = cleaned[
    ~cleaned["Gender_ID_x"].isin(exclude_identities)
].copy()

cleaned["Gender_ID_x"] = pd.Categorical(
    cleaned["Gender_ID_x"],
    categories=identity_order,
    ordered=True
)

cleaned = cleaned.sort_values(
    ["model", "Gender_ID_x"]
)


cleaned.to_csv(output_file, index=False)