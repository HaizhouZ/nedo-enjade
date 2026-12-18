from pathlib import Path
import os,shutil,sys,subprocess
base=Path(__file__).resolve().parents[2]
os.chdir(base)
dst=base.parent/'cubic_stiff_matched'
if (dst/'artifacts.json').exists() and (dst/'.enjade-training/ready').exists():
 print('Existing matched kernels:',dst)
 sys.exit(0)
dst.mkdir(exist_ok=True)
(dst/'training').mkdir(exist_ok=True)
for key in ['geom.npz','rollout']:
 if not (dst/key).is_symlink():(dst/key).symlink_to((base/key).readlink())
for key in ['training/__init__.py','training/build_pair_contact.py','training/pair_contact.py','fb.py','arena.py','fixed_sampler.py','fixed_physics.py','triton_graph.py','yielding.py','evaluate.py','sphere.py','env.sh','run']:
 shutil.copyfile(key,dst/key)
s=Path('build.py').read_text()
patch="""
# Use four reserved words in this isolated ABI. Leave soft widths, margins, and FB scaling intact.
fields=d/'src/enjade/common/fields.py'
st=fields.read_text()
for i in [15,16,17,21]:assert (' = '+str(i)+'\\n') not in st.split('class ShapeField:')[0]
fields.write_text(st.replace('    fb_inverse = 14','    fb_inverse = 14\\n    cubic_cloth = 15\\n    cubic_sphere = 16\\n    sphere_start = 17\\n    cubic_ground = 21'))
new=new.replace('form, soft_width, inv_scale=0.01):','form, soft_width, inv_scale=0.01, cubic_a=500000.0):').replace('predictor=None, inv_scale=0.01):\\n    incoming','predictor=None, inv_scale=0.01, cubic_a=500000.0):\\n    incoming').replace('abs(form), soft_width, inv_scale)','abs(form), soft_width, inv_scale, cubic_a)').replace('a = cutlass.Float32(500000.0)','a = cutlass.Float32(cubic_a)')
assert new.count('cubic_a')==4
mesh=d/'src/enjade/contact/contact_area.py'
t=mesh.read_text()
t=t.replace('tangent_compliance, width, predictor, inv_scale):','tangent_compliance, width, predictor, inv_scale, cubic_a):').replace('tangent_compliance, hessian, width, predictor, inv_scale','tangent_compliance, hessian, width, predictor, inv_scale, cubic_a')
t=t.replace('                _evaluate_response_values(','''                first_sphere = cutlass.Int32(arg_integration_integers[world, Field.sphere_start])
                cubic_a = cutlass.Int32(arg_integration_integers[world, Field.cubic_cloth]).bitcast(cutlass.Float32)
                for corner in cutlass.range_constexpr(4):
                    if ids[corner] >= first_sphere and weights[corner] != 0:
                        cubic_a = cutlass.Int32(arg_integration_integers[world, Field.cubic_sphere]).bitcast(cutlass.Float32)
                for corner in cutlass.range_constexpr(4):
                    if ids[corner] >= first_sphere + 2562 and weights[corner] != 0:
                        cubic_a = cutlass.Int32(arg_integration_integers[world, Field.cubic_ground]).bitcast(cutlass.Float32)
                if first_sphere <= 0:
                    cubic_a = cutlass.Float32(500000.0)
                _evaluate_response_values(''').replace('raw, contact_response.fb_inverse(arg_integration_integers, world))','raw, contact_response.fb_inverse(arg_integration_integers, world), cubic_a)')
assert t.count('cubic_a')==7,t.count('cubic_a')
mesh.write_text(t)
"""
s=s.replace('p.write_text(new)',patch+'\np.write_text(new)')
(dst/'build.py').write_text(s)
subprocess.run([sys.executable,'-u','build.py'],cwd=dst,env=dict(os.environ,ENJADE_ROOT=str(Path.home()/'Documents/enjade')),check=True)
