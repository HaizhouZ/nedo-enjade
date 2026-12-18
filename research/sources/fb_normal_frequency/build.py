from pathlib import Path
import shutil,os,difflib,concurrent.futures,hashlib,json
from training import build_pair_contact as tool
d=tool.dst
old=Path.home()/'Documents/nedo/.enjade-training'
assert d.resolve()!=old.resolve()
(d/'ready').unlink(missing_ok=True)
for sub in ('build','src'):
 shutil.copytree(old/sub,d/sub,dirs_exist_ok=True,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
if not (d/'pyproject.toml').exists():(d/'pyproject.toml').symlink_to(old/'pyproject.toml')
p=d/'src/enjade/contact/response.py'
s=p.read_text()

fields=d/'src/enjade/common/fields.py'
st=fields.read_text()
assert ' = 15\n' not in st.split('class ShapeField:')[0]
fields.write_text(st.replace('    fb_inverse = 14','    fb_inverse = 14\n    normal_inverse = 15'))
new=s.replace('predictor=None, inv_scale=0.01):\n    incoming','predictor=None, inv_scale=0.01, normal_inverse=None):\n    incoming').replace('    fn, normal_stiffness = normal_response(depth, incoming, compliance, abs(form), soft_width, inv_scale)', '''    inv_n = inv_scale
    if cutlass.const_expr(normal_inverse is not None):
        inv_n = normal_inverse
    fn, normal_stiffness = normal_response(depth, incoming, compliance, abs(form), soft_width, inv_n)''')
assert new.count('normal_inverse')==3
p.write_text(new)
mesh=d/'src/enjade/contact/contact_area.py'
t=mesh.read_text()
t=t.replace('tangent_compliance, width, predictor, inv_scale):','tangent_compliance, width, predictor, inv_scale, normal_inverse):').replace('tangent_compliance, hessian, width, predictor, inv_scale','tangent_compliance, hessian, width, predictor, inv_scale, normal_inverse')
t=t.replace('                _evaluate_response_values(','''                normal_inverse = cutlass.Int32(arg_integration_integers[world, Field.normal_inverse]).bitcast(cutlass.Float32)
                if normal_inverse <= 0.0:
                    normal_inverse = contact_response.fb_inverse(arg_integration_integers, world)
                _evaluate_response_values(''').replace('raw, contact_response.fb_inverse(arg_integration_integers, world))','raw, contact_response.fb_inverse(arg_integration_integers, world), normal_inverse)')
assert 'Field.normal_inverse' in t
mesh.write_text(t)
tool.build('contact_contact_area')
tool.finish()
Path('ready_check').touch()
