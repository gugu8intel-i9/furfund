import json,re
cells=[]
for block in re.split(r'^# %%', open('train.py').read(), flags=re.M)[1:]:
    head,_,body=block.partition('\n'); body=body.strip('\n'); md='markdown' in head
    if md: body='\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n'))
    c=dict(cell_type='markdown' if md else 'code', metadata={}, source=body.splitlines(True))
    if not md: c.update(outputs=[], execution_count=None)
    cells.append(c)
json.dump(dict(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},nbformat=4,nbformat_minor=4),open('furfund_notebook.ipynb','w'),indent=1)
