"""Train on the nonlinear post-trial force residual in a frozen pre-trial metric."""
import fb
from primal_dual import ResidualOperator, ResidualBatch
from natural_metric import FrozenMetric

OBJECTIVE = ('Post-trial equilibrium 0.5 r^T A_pre^-1 r (J) plus SOC-FB merit (J); '
             'frozen free/free enjade Schur metric. Differentiate recovered multipliers.')


class NaturalOperator(ResidualOperator):
    requires_full_refresh=True

    def __init__(self,be,owners,n,train):
        super().__init__(be,owners,n,train)
        self.metric={o:FrozenMetric(o,n) for o in owners}

    def recover(self,full):
        for metric in self.metric.values():
            metric.freeze()
        super().recover(full)

    def equilibrium_seed(self,o,r):
        return self.metric[o].solve(r)


class NaturalBatch(ResidualBatch):
    def metrics(self):
        record=super().metrics()
        record['dynamics_natural_J']=record.pop('dynamics_half_sum_squared_N2')
        errors=[float(m.relative_error) for m in self.pool.world.local.metric.values()]
        record['metric_solve_max_relative_residual']=max(errors)
        return record


if __name__=='__main__':
    fb.Operator=NaturalOperator
    fb.Batch=NaturalBatch
    if fb.os.environ.get('PD_REPORTING')=='1':
        from pd_reporting import TrainingReport
        folder=fb.Path(fb.sys.argv[1])
        folder.mkdir(parents=True,exist_ok=True)
        report=TrainingReport(folder,OBJECTIVE,natural=True)
        try:
            fb.main(OBJECTIVE,report.record,report.checkpoint)
        finally:
            report.run.finish()
    else:
        fb.main(OBJECTIVE)
