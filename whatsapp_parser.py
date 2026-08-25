import re
import pandas as pd

# Handles common WhatsApp export styles such as:
# [25/08/2026, 9:30 AM] Name: message
# 25/08/2026, 9:30 am - Name: message
PATTERNS = [
    re.compile(r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}\s*[APap][Mm])\]\s*([^:]+):\s*(.*)$"),
    re.compile(r"^(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}\s*[APap][Mm])\s*-\s*([^:]+):\s*(.*)$"),
]

def parse_whatsapp_txt(path):
    rows = []
    current = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            match = None
            for pattern in PATTERNS:
                m = pattern.match(line)
                if m:
                    match = m
                    break
            if match:
                if current:
                    rows.append(current)
                date, time, sender, message = match.groups()
                current = {
                    "date": date,
                    "time": time,
                    "sender": sender.strip(),
                    "message": message.strip()
                }
            elif current:
                current["message"] += " " + line.strip()
    if current:
        rows.append(current)
    return pd.DataFrame(rows)