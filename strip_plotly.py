import json
import re

with open('dashboard_compact.html', 'r') as f:
    text = f.read()

# removing layout.template from fig1, fig2, fig3
for i in range(1, 4):
    match = re.search(f'var fig{i} = ({{.*?}});', text)
    if match:
        data = json.loads(match.group(1))
        if 'layout' in data and 'template' in data['layout']:
            del data['layout']['template']
        text = text.replace(match.group(1), json.dumps(data))

with open('dashboard_mini.html', 'w') as f:
    f.write(text)
