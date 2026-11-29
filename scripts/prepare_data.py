import csv
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"

system_prompt = (DATA_DIR / "system_prompt.txt").read_text(encoding="utf-8").strip()
raw_lines = (DATA_DIR / "train_raw.jsonl").read_text(encoding="utf-8").splitlines()

out_path = DATA_DIR / "train_chat.jsonl"
raw_count = 0
starter_count = 0

with out_path.open("w", encoding="utf-8") as f:
    for line in raw_lines:
        if not line.strip():
            continue
        row = json.loads(line)
        target = {
            "category": row["category"],
            "urgency": row["urgency"],
            "needs_human": row["needs_human"],
        }
        chat_row = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": row["message"]},
                {
                    "role": "assistant",
                    "content": json.dumps(target, ensure_ascii=False),
                },
            ]
        }
        f.write(json.dumps(chat_row, ensure_ascii=False) + "\n")
        raw_count += 1

    with (DATA_DIR / "data_starter.csv").open(
        encoding="utf-8-sig", newline=""
    ) as csv_file:
        for row in csv.DictReader(csv_file):
            human_value = row["needs_human"].strip().lower()
            if human_value not in {"true", "false"}:
                raise ValueError(
                    f"{row.get('id', 'unknown')}: needs_human must be TRUE or FALSE"
                )
            target = {
                "category": row["category"].strip(),
                "urgency": row["urgency"].strip(),
                "needs_human": human_value == "true",
            }
            chat_row = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": row["message"].strip()},
                    {
                        "role": "assistant",
                        "content": json.dumps(target, ensure_ascii=False),
                    },
                ]
            }
            f.write(json.dumps(chat_row, ensure_ascii=False) + "\n")
            starter_count += 1

print(
    f"Done! Wrote {raw_count + starter_count} rows to {out_path} "
    f"({raw_count} train + {starter_count} starter)"
)
