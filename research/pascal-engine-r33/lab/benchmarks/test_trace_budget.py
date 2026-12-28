# SPDX-License-Identifier: MIT
import io
from trace_budget import summary,rows
r=summary({256:13000,257:11000,258:9900},{256:10000,257:10000,259:9000},256)
assert r['matched']==2 and r['left_only']==r['right_only']==1
assert r['mean_saved_us']==2000 and r['phase'][0]['median_saved_us']==3000
for t in ('position,wall_us\n1,nan\n','position,wall_us\n1,1\n1,2\n'):
    try: rows(io.StringIO(t))
    except ValueError: pass
    else: raise AssertionError('invalid trace accepted')
print('PASS: matched-residue accounting, duplicate positions and NaN rejected')
