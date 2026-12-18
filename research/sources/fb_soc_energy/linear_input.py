"""Ablate only input soft clipping in the non-fused NeDO feature path."""
import nedo.nn.network as network
def identity(x):
    return x
def activate():
    network.soft_clip = identity
if __name__=='__main__':
    import fb,sys,json
    from pathlib import Path
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    marker=out/'features.json'
    if (out/'checkpoint.pt').exists() and not marker.exists():
        raise RuntimeError('Refusing to resume an unmarked experiment')
    marker.write_text(json.dumps(dict(soft_clip=False,gradient='shared current free RMS',displacement='previous per-axis scale',heads='unchanged',entrypoint='linear_input.py')))
    activate()
    assert fb.node_features.__globals__['feature_channels'].__globals__['soft_clip'] is identity
    fb.main()
