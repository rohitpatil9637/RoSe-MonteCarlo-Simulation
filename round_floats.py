import re

with open('dashboard_mini.html', 'r') as f:
    text = f.read()

def round_match(match):
    val = float(match.group(0))
    # format to 1 decimal place, or int if whole
    return f"{val:.1f}"

# Find any number with a decimal point and more than 1 digit after it
text = re.sub(r'\d+\.\d{2,}', round_match, text)

with open('dashboard_micro.html', 'w') as f:
    f.write(text)
