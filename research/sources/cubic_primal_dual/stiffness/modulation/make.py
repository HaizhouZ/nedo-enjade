from pathlib import Path
import os,shutil,sys,subprocess
base=Path(__file__).resolve().parents[2]
os.chdir(base)
dst=base.parent/'fb_normal_frequency'
if (dst/'ready_check').exists():sys.exit(0)
dst.mkdir(exist_ok=True)
(dst/'training').mkdir(exist_ok=True)
for key in ['geom.npz','rollout']:
 if not (dst/key).is_symlink():(dst/key).symlink_to((base/key).readlink())
for key in ['training/__init__.py','training/build_pair_contact.py','training/pair_contact.py','fb.py','arena.py','fixed_sampler.py','fixed_physics.py','triton_graph.py','yielding.py','evaluate.py','sphere.py','env.sh','run']:
 shutil.copyfile(key,dst/key)
s=Path('build.py').read_text().split("a=s.index(")[0]
s+="""
fields=d/'src/enjade/common/fields.py'
st=fields.read_text()
assert ' = 15\\n' not in st.split('class ShapeField:')[0]
fields.write_text(st.replace('    fb_inverse = 14','    fb_inverse = 14\\n    normal_inverse = 15'))
new=s.replace('predictor=None, inv_scale=0.01):\\n    incoming','predictor=None, inv_scale=0.01, normal_inverse=None):\\n    incoming').replace('    fn, normal_stiffness = normal_response(depth, incoming, compliance, abs(form), soft_width, inv_scale)', '''    inv_n = inv_scale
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
"""
(dst/'build.py').write_text(s)
subprocess.run([sys.executable,'-u','build.py'],cwd=dst,env=dict(os.environ,ENJADE_ROOT=str(Path.home()/'Documents/enjade')),check=True)
