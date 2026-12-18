# SOC-FB primal Schur training

Run `bash start.sh` from this directory on the local GPU. The 500000 updates start at seed 317 with a fresh network and optimizer. Only train/checkpoint.pt in this directory is eligible for resume. Save interval is 10000 updates. The fixed 60 independent frames and continuous rotation run follow training. The prior 210k results are archived comparisons, never training inputs. The model receives the condensed RHS, previous gradient, previous update and recurrent NeDO scale. There is no learned force output.

## Contact equation

Freeze the contact stencil J, frame, incoming physical force (Lk,Tk), compliance c>0, q=fb_inverse>0, width w, and friction coefficient m during one outer correction. A new timestep or contact starts with zero incoming force. Let y=(g,s) be trial gap from the proximity boundary and tangential displacement relative to the timestep reference. For m>0 use length coordinates

    a=(c L,c T/m)
    b=(g + min(q c L,w) + m |s|,m s)
    b_reg=b + q (a-a_k)
    Phi=sqrt_Jordan(a² + b_reg²) - a - b_reg.

The added proximal term is a choice of solver regularization. It vanishes at a fixed point. Its coefficient reuses q. The post-trial SOC merit uses b, with no increment term. At finite iterations the regularized equations can be satisfied without exact physical complementarity. At m=0 only scalar normal complementarity remains and T=0.

## Branch solve and elimination

Set r=q c, A=r Lk-g-m |s| and B=r Tk/m-m s. Let H(y,d) be the nonnegative solution of d L+min(r L,w)=y when y is positive, and zero otherwise. It is y/(d+r) in the compliant interval and (y-w)/d on the hard branch. Set L0=H(A,r).

- If |B| <= r L0, then L=L0 and T=m B/r.
- Otherwise L=H(A+|B|,2r) and T=m L B/|B|. Zero load gives separation.

These formulas follow from Lorentz cone complementarity for (a,b_reg). They define F(y). Away from switches implicit differentiation gives C=partial_force Phi, G=partial_y Phi, K=C^-1 G=-F'(y). The Triton implementation differentiates the branch formulas, including De Saxcé slip norm and radius terms. All nine entries of K are retained. At switching surfaces it uses one branch and the zero subgradient of the slip norm at zero.

For bulk residual r_b and tangent A_b, the one-step linear system is

    A_b d - J^T lambda_linear = -r_b
    C lambda_linear + G J d = C F(y).

Elimination gives (A_b + J^T K J)d = -r_b + J^T F(y). The GNN approximates the primal step from this RHS. No global Schur matrix is assembled. Training and inference both substitute the actual d back into F(y+Jd), with the same incoming force. They recompute the branch and use its derivative rather than extrapolate F(y)-K(y)Jd across a switch. Native enjade force recovery is disabled. The solver keeps geometry, DAT and contact detection. After geometry refresh, matched slot keys retain the recovered world force, newly activated contacts start at zero. The next outer uses the new force as its linearization state.

## Training and checks

The loss is half the squared post-trial physical imbalance in the inverse bulk diagonal metric plus half the squared unregularized SOC-FB residual divided by c. D only weights the loss. It is absent from the multiplier solve. The VJP uses the updated branch transpose, the original J for recovery and the refreshed J for direct geometry terms. Pairing, basis, c and weights are frozen for a single derivative. Enjade's local shell tangent approximates the nonlinear bulk derivative. No gradients cross outer updates.

- `bash run check_schur.py` checks local values, implicit Jacobians, the coupled dense solve versus elimination, switches, frictionless contacts and merit partials.
- `bash run audit.py` checks real mesh assembly, trial substitution, key matching and training gradients using two scene families.
- `python status.py` reads training logs. From the runtime in env.sh use check_start.py and check_checkpoint.py to verify initialization and saved parameters.
